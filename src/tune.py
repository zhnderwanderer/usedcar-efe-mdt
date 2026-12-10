"""Paired exploratory tuning. Freeze all choices before reading the outer validation set."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from licketysplit import ThresholdGuessBinarizer
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier
from tree_again import MDTChain
from xgboost import XGBClassifier

from .baseline import CART, XGB, metrics, threshold
from .common import CFG, ROOT, RES, SEED, digest, dump
from .data_audit import load
from .design import Design
from .evaluate import bootstrap
from .mdt_model import Cascade
from .preprocessing import ALLOWED, positive_label
from .train_mdt import BIN, CHAIN

OUT = RES / "tuning"
FAMILIES = ("CART", "XGBoost", "MDT")
FEATURES = ("original", "efe")
COVERAGE_FLOOR = .90


def configurations():
    grids = {
        "CART": [dict(max_depth=d, min_samples_leaf=n, criterion=c)
                 for d, n, c in product((3, 4, 5), (50, 150), ("gini", "entropy"))],
        "XGBoost": [dict(max_depth=d, n_estimators=n, learning_rate=r, min_child_weight=m)
                    for d, (n, r), m in product((3, 4, 5), ((180, .06), (400, .04)), (1, 8))],
        "MDT": [dict(defer_tree_type="weightedsep", lambda_leaf=penalty, eta_defer=eta)
                for penalty, eta in product((.00015, .00001), (.0005, .005, .02))],
    }
    grids["MDT"].extend(dict(defer_tree_type="sklearn", sklearn_defer_tree_params={"min_samples_leaf": n},
                             eta_defer=eta) for n, eta in product((50, 150), (.0005, .005, .02)))
    return grids


@dataclass
class Fold:
    design: Design
    x: pd.DataFrame
    xv: pd.DataFrame
    y: np.ndarray
    yv: np.ndarray
    fallback: XGBClassifier
    binarizer: ThresholdGuessBinarizer
    bb_train: np.ndarray
    bb_val: np.ndarray

    @classmethod
    def create(cls, train, valid, names):
        assert train.PurchDate.max() < valid.PurchDate.min()
        design = Design(names).fit(train[ALLOWED])
        x, xv = (design.transform(data[ALLOWED]) for data in (train, valid))
        y, yv = map(positive_label, (train, valid))
        fallback = XGBClassifier(**XGB).fit(x, y)
        binarizer = ThresholdGuessBinarizer(**BIN).fit(x, y)
        return cls(design, x, xv, y, yv, fallback, binarizer, fallback.predict(x), fallback.predict(xv))


def fit_score(family, opts, fold):
    if family == "CART":
        model = DecisionTreeClassifier(**(CART | opts)).fit(fold.x, fold.y)
    elif family == "XGBoost":
        model = XGBClassifier(**(XGB | opts)).fit(fold.x, fold.y)
    else:
        official = MDTChain(**(CHAIN | opts)).fit(fold.x, fold.y, bb_pred=fold.bb_train,
                                                   binarizer=fold.binarizer)
        model = Cascade.export(official, fold.fallback, fold.x, fold.y)
        route = model.route(fold.xv)
        hard, deferred = official.predict_with_eventual_deferral(fold.xv, bb_pred=fold.bb_val)
        np.testing.assert_array_equal(hard, route["official_class"])
        np.testing.assert_array_equal(deferred, route["stage_used"] == "fallback")
        return model, route["score"], route["stage_used"]
    return model, model.predict_proba(fold.xv)[:, 1], None


def search(train, bounds, names, grids):
    rows = []
    out_of_fold = defaultdict(list)
    truth = []
    for i, window in enumerate(bounds, 1):
        left = train[train.PurchDate <= window["train_end"]]
        right = train[train.PurchDate.between(window["valid_start"], window["valid_end"])]
        truth.append(positive_label(right))
        for arm, program in names.items():
            fold = Fold.create(left, right, program)
            for family, opts_list in grids.items():
                for cid, opts in enumerate(opts_list):
                    _, scores, stages = fit_score(family, opts, fold)
                    assert np.isfinite(scores).all()
                    out_of_fold[family, cid, arm].append(scores)
                    rows.append(dict(family=family, candidate=cid, arm=arm, fold=i, n=len(right),
                                     ap=average_precision_score(fold.yv, scores),
                                     coverage=np.mean(stages != "fallback") if stages is not None else np.nan))
                print(f"Fold {i} | {arm} | {family} complete", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "inner_folds.csv", index=False)
    logs = pd.DataFrame(rows)
    scores = logs.groupby(["family", "candidate", "arm"]).agg(ap=("ap","mean"), coverage=("coverage","mean")).unstack()
    limits = scores["coverage"].min(axis=1)
    summary = pd.DataFrame(dict(mean_ap=scores["ap"].mean(axis=1), ap_original=scores["ap"]["original"],
                                ap_efe=scores["ap"]["efe"], min_arm_coverage=limits)).reset_index()
    summary.to_csv(OUT / "inner_selection.csv", index=False)
    chosen = {}
    for fam in FAMILIES:
        options = summary[summary.family == fam]
        if fam == "MDT":
            eligible = options[options.min_arm_coverage >= COVERAGE_FLOOR]
            options = eligible if len(eligible) else options[options.min_arm_coverage == options.min_arm_coverage.max()]
        winner = options.sort_values(["mean_ap", "candidate"], ascending=[False, True]).iloc[0]
        chosen[fam] = int(winner.candidate)
    # Include the original settings as a paired reference and apply the same threshold procedure.
    ref = {"CART": 0, "XGBoost": grids["XGBoost"].index(dict(max_depth=4,n_estimators=180,
                                    learning_rate=.06,min_child_weight=1)), "MDT": 0}
    picks = {}
    for fam in FAMILIES:
        picks[fam] = {}
        for variant, cid in (("reference", ref[fam]), ("tuned", chosen[fam])):
            cut = {arm: threshold(np.concatenate(truth), np.concatenate(out_of_fold[fam,cid,arm]))
                   for arm in FEATURES}
            picks[fam][variant] = dict(candidate=cid, params=grids[fam][cid], threshold=cut)
    return picks


def outer(train, valid, names, picks):
    (OUT / "models").mkdir(exist_ok=True)
    rows = []
    scores = pd.DataFrame({"date": valid.PurchDate, "y": positive_label(valid)})
    for arm, program in names.items():
        f = Fold.create(train, valid, program)
        for fam, variants in picks.items():
            for label, spec in variants.items():
                model, risk, stages = fit_score(fam, spec["params"], f)
                cut = spec["threshold"][arm]
                key = f"{fam}_{arm}_{label}"
                scores[key] = np.asarray(risk, dtype=np.float64)
                result = dict(family=fam, arm=arm, variant=label, candidate=spec["candidate"],
                              **metrics(f.yv, risk, cut))
                if stages is not None:
                    result.update(coverage=float(np.mean(stages != "fallback")), tree1=int(sum(stages=="tree1")),
                                  tree2=int(sum(stages=="tree2")), fallback=int(sum(stages=="fallback")),
                                  stages=len(model.stages))
                    scores[key+"_stage"] = stages
                if label == "tuned":
                    joblib.dump(dict(design=f.design, model=model, threshold=cut),
                                OUT/"models"/f"{fam}_{arm}.joblib", compress=3)
                rows.append(result)
    scores.to_csv(OUT / "validation_scores.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "validation_metrics.csv", index=False)
    return scores, table


def intervals(scores, table):
    # Project bootstrap evaluates three paired AP/recall contrasts and one MDT coverage contrast.
    results = []
    for comparison in ("tuned_efe_minus_tuned_original", "tuned_minus_reference_original", "tuned_minus_reference_efe"):
        p = scores[["date","y"]].copy()
        cfg = dict(seed=SEED, bootstrap_date_replicates=1000, models={})
        routes = []
        for i, fam in enumerate(FAMILIES, 1):
            if comparison == "tuned_efe_minus_tuned_original":
                sides = [("original","tuned"), ("efe","tuned")]
            else:
                arm = comparison.rsplit("_",1)[-1]
                sides = [(arm,"reference"), (arm,"tuned")]
            for prefix, (arm, label) in zip(("B","E"), sides):
                key = prefix+str(i)
                old = f"{fam}_{arm}_{label}"
                p[key] = scores[old]
                cut = table[(table.family==fam)&(table.arm==arm)&(table.variant==label)].threshold.item()
                cfg["models"][key] = dict(threshold=cut)
                if fam=="MDT":
                    routes.append(pd.DataFrame(dict(id=key,stage_used=scores[old+"_stage"])))
        ci = bootstrap(p, cfg, pd.concat(routes))
        ci["comparison"] = comparison
        ci["family"] = ci.original.str[-1].map(dict(zip(("1","2","3"),FAMILIES)))
        results.append(ci.drop(columns=["original","evolved"]))
    pd.concat(results,ignore_index=True).to_csv(OUT/"paired_intervals.csv",index=False)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    OUT = parser.parse_args().output_dir.resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"validation_metrics.csv").exists():
        raise SystemExit(f"Results already exist in {OUT}; use --output-dir to reproduce in a new directory.")
    freeze = json.loads((CFG/"feature_freeze.json").read_text())
    assert digest(ROOT/"src/feature_program.py")==freeze["implementation_sha256"]
    assert digest(ROOT/"features/best_program.py")==freeze["wrapper_sha256"]
    bounds = json.loads((CFG/"splits.json").read_text())["inner"]
    grids = configurations()
    names = {"original": [], "efe": freeze["names"]}
    dump(OUT/"protocol.json",dict(seed=SEED, folds=bounds, features=names, grids=grids, mdt_fallback=XGB,
         selection="common parameters maximizing average AP across both arms and all three folds; ties: smallest candidate index",
         coverage_rule="each MDT arm mean inner coverage >= 0.90; if infeasible maximize worst-arm mean coverage first",
         threshold="pooled forward out-of-fold F1 maximum per variant and feature arm, smallest threshold in tie",
         outer="existing previously used validation period; exploratory, never load formal test data"))
    train = load("train")
    chosen = search(train, bounds, names, grids)
    dump(OUT/"selected.json",chosen)
    scores, table = outer(train, load("validation"), names, chosen)
    intervals(scores, table)
    print(table[["family","arm","variant","ap","recall","precision","coverage"]].to_string(index=False))

if __name__=="__main__":
    main()
