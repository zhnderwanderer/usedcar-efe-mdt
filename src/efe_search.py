from itertools import combinations
from importlib.metadata import version
from time import perf_counter
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,recall_score,roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from .common import ROOT, RES, REP, CFG, SEED, digest, dump, status
from .preprocessing import ALLOWED, NUM, Processor, positive_label
from .feature_program import Program, FORMULAS, SYMBOLS, archive
from .data_audit import load,date_chunks
from .baseline import CART, Design

def make_fold(a,b):
    base=Processor().fit(a[ALLOWED])
    # Each one-column program uses the same fold-local imputation.
    generated=[{},{}]
    for name in FORMULAS:
        pg=Program([name]).fit(a[NUM])
        for store,frame in zip(generated,(a,b)):
            store[name]=pg.transform(frame[NUM])[name].to_numpy()
    pair=[(base.transform(f[ALLOWED]),positive_label(f),gen) for f,gen in zip((a,b),generated)]
    state=dict(train_end=str(a.PurchDate.max().date()),valid_start=str(b.PurchDate.min().date()),
               median=base.medians,categories=base.levels,encoded_columns=list(pair[0][0].columns))
    return [(matrix.to_numpy(),y,gen) for matrix,y,gen in pair],state

def evaluate(names,folds):
    scores=[]
    for train,val in folds:
        def assemble(part):
            x,y,features=part
            extra=[features[n] for n in names]
            return (np.column_stack([x]+extra) if extra else x), y
        x,y=assemble(train)
        xv,yv=assemble(val)
        for n in names:
            if np.ptp(train[2][n])==0: raise ValueError(f"constant {n}")
        for i,j in combinations(names,2):
            if abs(np.corrcoef(train[2][i],train[2][j])[0,1])>.995:
                raise ValueError(f"redundant {i}/{j}")
        model=DecisionTreeClassifier(**CART).fit(x,y)
        p=model.predict_proba(xv)[:,1]
        scores.append(dict(ap=average_precision_score(yv,p),roc_auc=roc_auc_score(yv,p),
                           recall=recall_score(yv,p>=.5,zero_division=0)))
    return scores

def offspring(parents,seen,rng,count):
    pool=[]
    for row in parents:
        old=set(row["_names"])
        proposals=[old|{k} for k in FORMULAS]+[old-{k} for k in old]
        proposals += [(old-{k})|{v} for k in sorted(old) for v in FORMULAS]
        for other in parents:
            proposals.append(old|set(other["_names"]))
        choices=sorted({tuple(sorted(s)) for s in proposals if 0<len(s)<=5}-seen)
        rng.shuffle(choices)
        pool.append((row["candidate_id"],choices))
    out=[]
    while len(out)<count and any(options for _,options in pool):
        for parent,options in pool:
            while options and options[-1] in seen:
                options.pop()
            if options and len(out)<count:
                child=options.pop()
                seen.add(child)
                out.append((parent,child))
    return out

def main():
    train=load("train")
    blocks=date_chunks(train,[.25,.5,.75])
    frames=[make_fold(train.iloc[np.concatenate(blocks[:i])],train.iloc[blocks[i]]) for i in range(1,4)]
    folds,states=zip(*frames)
    dump(CFG/"inner_preprocessing.json",states)
    checkpoint=RES/"efe_checkpoint.json"
    inputs=[ROOT/"data/processed/train.parquet",CFG/"inner_preprocessing.json"]
    inputs.extend(ROOT/"src"/name for name in ("efe_search.py","feature_program.py","preprocessing.py","baseline.py","data_audit.py"))
    signature={str(path.relative_to(ROOT)):digest(path) for path in inputs}
    signature.update({pkg:version(pkg) for pkg in ("numpy","pandas","scikit-learn")})
    resume=[]
    if checkpoint.exists():
        previous=json.loads(checkpoint.read_text())
        if previous["signature"]==signature:
            resume=previous["rows"]
    rng=np.random.default_rng(SEED)
    seeds=[(),("miles_per_year",),("auction_discount",),("cost_per_mile",),("retail_margin",),
           ("auction_condition_spread",),("mileage_age_load",),("retail_uplift",)]
    jobs=[("",s) for s in seeds]
    seen=set(seeds)
    rows=[]
    folder=ROOT/"features/candidates"
    folder.mkdir(exist_ok=True,parents=True)
    for generation in range(4):
        for parent,names in jobs:
            start=perf_counter()
            cid=f"C{len(rows):02}"
            path=folder/f"{cid}.py"
            path.write_text(archive(names))
            row=dict(candidate_id=cid,parent_id=parent,generation=generation,code_path=str(path.relative_to(ROOT)),
                     formula_list=json.dumps({n:FORMULAS[n] for n in names}),feature_count=len(names),seed=SEED,
                     _names=names,error="",score_mean=np.nan,score_std=np.nan)
            if len(rows)<len(resume):
                old=resume[len(rows)]
                if (old["candidate_id"],old["parent_id"],tuple(old["_names"]))!=(cid,parent,names):
                    raise ValueError("搜索检查点的亲本与当前候选不一致")
                rows.append(dict(old,_names=names))
                continue
            try:
                details=evaluate(names,folds)
                ap=[f["ap"] for f in details]
                row.update(folds=json.dumps(details),mean_ap=np.mean(ap),score_mean=np.mean(ap)-.002*len(names),
                           score_std=np.std(ap),mean_roc=np.mean([f["roc_auc"] for f in details]),
                           mean_recall=np.mean([f["recall"] for f in details]))
            except ValueError as exc:
                row["error"]=str(exc)
            row["runtime"]=perf_counter()-start
            rows.append(row)
            records=[{k:(None if isinstance(v,float) and not np.isfinite(v) else v)
                      for k,v in record.items()} for record in rows]
            dump(checkpoint,dict(signature=signature,rows=records))
            pd.DataFrame(rows).drop(columns="_names").to_csv(RES/"efe_search_history.csv",index=False)
        ranking=sorted((r for r in rows if not r["error"]),key=lambda r:(-r["score_mean"],r["candidate_id"]))
        if len(rows)==30: break
        jobs=offspring(ranking[:3],seen,rng,min(8,30-len(rows)))
    assert len(rows)==30
    pd.DataFrame(rows).drop(columns="_names").to_csv(RES/"efe_search_history.csv",index=False)
    val=load("validation")
    shortlist=[]
    for row in ranking[:3]:
        design=Design(row["_names"]).fit(train[ALLOWED])
        model=DecisionTreeClassifier(**CART).fit(design.transform(train[ALLOWED]),positive_label(train))
        p=model.predict_proba(design.transform(val[ALLOWED]))[:,1]
        shortlist.append(dict(candidate_id=row["candidate_id"],names=list(row["_names"]),inner_score=row["score_mean"],
                              validation_ap=float(average_precision_score(positive_label(val),p))))
    shortlist.sort(key=lambda r:(-r["validation_ap"],len(r["names"]),r["candidate_id"]))
    best=shortlist[0]
    path=ROOT/"features/best_program.py"
    path.write_text(archive(best["names"]))
    dump(CFG/"feature_freeze.json",dict(**best,wrapper_sha256=digest(path),implementation_sha256=digest(ROOT/"src/feature_program.py")))
    dump(RES/"efe_top3.json",shortlist)
    txt=["# 冻结的 EFE-inspired 特征","",f"程序 {best['candidate_id']}。使用本地确定性变异与组合，种子 42。训练内部三折 AP 均值减去每项 0.002 的复杂度代价，前三名按验证 AP 选择，同分取最少特征，再按编号。每代以累计得分前三作亲本，程序数为 8、8、8、6。","",
         f"Identity 内层 AP 为 {rows[0]['mean_ap']:.5f}。最终程序内层评分 {best['inner_score']:.5f}，验证 AP {best['validation_ap']:.5f}。","",
         *[f"- `{n} = {FORMULAS[n]}`" for n in best["names"]],"","符号映射", "",*[f"- `{k}` → `{v}`" for k,v in SYMBOLS.items()]]
    (REP/"evolved_features.md").write_text("\n".join(txt)+"\n")
    status("P2",f"已评估 {len(rows)} 个程序，根据验证 AP 冻结 {best['candidate_id']}。")

if __name__=="__main__":
    main()

