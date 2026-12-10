"""Select engineered features for fixed-capacity XGBoost on forward training folds."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from .baseline import XGB, metrics, threshold
from .common import CFG, ROOT, RES, SEED, digest, dump
from .data_audit import load
from .design import Design
from .efe_search import make_fold
from .feature_program import FORMULAS, SYMBOLS
from .preprocessing import ALLOWED, positive_label


def prepare_folds(train, windows):
    folds = []
    for window in windows:
        left = train.loc[train.PurchDate <= window["train_end"]]
        right = train.loc[train.PurchDate.between(window["valid_start"], window["valid_end"])]
        assert left.PurchDate.max() < right.PurchDate.min()
        pair, _ = make_fold(left, right)
        folds.append(pair)
    return folds


def design_matrix(block, names):
    original, labels, generated = block
    if not names:
        return original, labels
    return np.column_stack([original, *(generated[n] for n in names)]), labels


def forward_scores(folds, names, params):
    probabilities, fold_ap = [], []
    for train, valid in folds:
        x, y = design_matrix(train, names)
        xv, yv = design_matrix(valid, names)
        model = XGBClassifier(**params).fit(x, y)
        risk = model.predict_proba(xv)[:, 1].astype(float)
        probabilities.append(risk)
        fold_ap.append(float(average_precision_score(yv, risk)))
    return fold_ap, np.concatenate(probabilities)


def screen(folds, params):
    rows, oof = [], {}

    def evaluate(names, stage):
        names = tuple(sorted(names))
        assert len(names) <= 5 and names not in oof
        fold_ap, oof[names] = forward_scores(folds, names, params)
        rows.append(dict(candidate_id=f"X{len(rows):02d}", stage=stage, features=list(names),
                         feature_count=len(names), mean_ap=float(np.mean(fold_ap)),
                         **{f"fold_{i}_ap": ap for i, ap in enumerate(fold_ap, 1)}))

    evaluate((), "identity")
    for name in FORMULAS:
        evaluate((name,), "single")
    rank_key = lambda r: (-r["mean_ap"], r["feature_count"], r["features"])
    best = [r["features"][0] for r in sorted(rows[1:], key=rank_key)[:5]]
    print("Single-feature screening complete:", best, flush=True)
    for pair in combinations(best, 2):
        evaluate(pair, "pair")
    for ranks in [(0, 1, 2), (0, 1, 3), (0, 2, 4), (0, 1, 2, 3), (0, 1, 2, 3, 4)]:
        evaluate([best[i] for i in ranks], "subset")
    assert len(rows) == 30
    ranking = sorted(rows, key=rank_key)
    return rows, oof, ranking[0], next(r for r in ranking if r["feature_count"])


def paired_ap(frame, pairs):
    # Pre-sort once. Each draw gives the same integer weight to all purchases on a date.
    y = frame.y.to_numpy()
    dates, group = np.unique(frame.date, return_inverse=True)
    rankings = {}
    for name in {s for pair in pairs for s in pair}:
        risk = frame[name].to_numpy()
        order = np.argsort(-risk, kind="stable")
        ends = np.r_[np.flatnonzero(np.diff(risk[order])), len(y)-1]
        rankings[name] = order, ends

    def calculate(weights):
        ap = {}
        for name, (order, ends) in rankings.items():
            w = weights[order]
            tp = np.cumsum(w*y[order])[ends]
            n = np.cumsum(w)[ends]
            precision = np.divide(tp, n, out=np.zeros(len(n)), where=n > 0)
            ap[name] = np.dot(np.diff(np.r_[0, tp]), precision) / tp[-1]
        return ap

    point = calculate(np.ones(len(y), dtype=int))
    for name, ap in point.items():
        np.testing.assert_allclose(ap, average_precision_score(y, frame[name]), atol=1e-12)
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(1000):
        counts = np.bincount(rng.integers(len(dates), size=len(dates)), minlength=len(dates))
        weights = counts[group]
        positives = np.dot(weights,y)
        if 0 < positives < weights.sum():
            ap = calculate(weights)
            samples.append([ap[b]-ap[a] for a,b in pairs])
    lower, upper = np.quantile(samples, [.025, .975], axis=0)
    return pd.DataFrame([dict(baseline=a, with_features=b, delta_ap=point[b]-point[a],
                              lower_95=lower[i], upper_95=upper[i], dates=len(dates),
                              replicates=len(samples), skipped=1000-len(samples))
                         for i,(a,b) in enumerate(pairs)])


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    if (out / "validation_metrics.csv").exists():
        raise SystemExit("This run already has results. Reproduce with --output-dir NEW_DIRECTORY.")
    bounds = json.loads((CFG / "splits.json").read_text())
    prev_tuning = json.loads((RES / "tuning/selected.json").read_text())
    models = {"original": XGB, "tuned_check": XGB | prev_tuning["XGBoost"]["tuned"]["params"]}
    cart_names = tuple(json.loads((CFG / "feature_freeze.json").read_text())["names"])
    dump(out / "protocol.json", dict(
        primary="original", params=models, folds=bounds["inner"], formulas=FORMULAS, symbols=SYMBOLS,
        budget=30, search="Identity; all 14 singles; all pairs of top 5 singles; top-rank subsets 123,124,135,1234,12345",
        criterion="Mean of three forward-fold AP scores, then fewer features, then lexicographic names",
        cutoff="Maximum F1 on pooled forward out-of-fold scores, smallest threshold in a tie",
        arms="Identity, previous CART selection, best nonempty XGB set; Identity also eligible to win",
        secondary="Previously tuned XGB configuration uses exactly the same frozen feature sets; no reselection",
        outer="Existing development validation period. No formal test loaded.",
        implementation=digest(ROOT / "src/feature_program.py")))
    train = load("train")
    folds = prepare_folds(train, bounds["inner"])
    y_oof = np.concatenate([right[1] for _, right in folds])
    rows, cache, winner, best_nonempty = screen(folds, models["original"])
    history = pd.DataFrame(rows)
    history["delta_vs_identity"] = history.mean_ap - history.iloc[0].mean_ap
    history.features = history.features.map(lambda names: json.dumps(names))
    history.to_csv(out / "inner_candidates.csv", index=False)
    groups = {"identity": (), "cart_selected": cart_names, "xgb_best_nonempty": tuple(best_nonempty["features"])}
    cutoffs = {}
    for config, params in models.items():
        cuts = {}
        for arm, names in groups.items():
            if config == "original":
                risk = cache[names]
            else:
                _, risk = forward_scores(folds, names, params)
            cuts[arm] = threshold(y_oof, risk)
        cutoffs[config] = cuts
    dump(out / "selection.json", dict(winner=winner, best_nonempty=best_nonempty, groups=groups,
                                      thresholds=cutoffs, selected_formulas={n: FORMULAS[n] for n in best_nonempty["features"]}))
    print("Frozen before loading outer validation:", winner, flush=True)

    validation = load("validation")
    assert train.PurchDate.max() < validation.PurchDate.min()
    all_scores = pd.DataFrame(dict(date=validation.PurchDate.dt.strftime("%Y-%m-%d"), y=positive_label(validation)))
    results, pairs = [], []
    for config, params in models.items():
        for arm, names in groups.items():
            design = Design(names).fit(train[ALLOWED])
            x, xv = [design.transform(d[ALLOWED]) for d in (train, validation)]
            model = XGBClassifier(**params).fit(x, positive_label(train))
            risk = model.predict_proba(xv)[:, 1].astype(float)
            cut = cutoffs[config][arm]
            key = f"{config}_{arm}"
            all_scores[key] = risk
            top = np.argsort(-risk, kind="stable")[:int(np.ceil(.1*len(risk)))]
            results.append(dict(config=config, arm=arm, features=json.dumps(names),
                                top10_hits=int(all_scores.y.iloc[top].sum()), top10_n=len(top),
                                **metrics(all_scores.y, risk, cut)))
            if config == "original" and arm in ("identity", "xgb_best_nonempty"):
                joblib.dump(dict(design=design, model=model, threshold=cut), out / f"{arm}.joblib", compress=3)
        pairs.append((f"{config}_identity", f"{config}_xgb_best_nonempty"))

    paired_ap(all_scores, pairs).to_csv(out / "paired_ap.csv", index=False)
    all_scores.to_csv(out / "validation_scores.csv", index=False)
    summary = pd.DataFrame(results)
    summary.to_csv(out / "validation_metrics.csv", index=False)
    print(summary[["config","arm","ap","roc_auc","recall","precision_top10"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RES / "xgb_feature_screen")
    run(parser.parse_args().output_dir)
