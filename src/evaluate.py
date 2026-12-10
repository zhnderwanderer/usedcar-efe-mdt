import json
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score
from .common import ROOT, MOD, CFG, RES, DATA, REP, digest, dump, status
from .data_audit import load
from .baseline import metrics
from .preprocessing import ALLOWED, positive_label

def evaluate_once():
    receipt=RES/"test_receipt.json"
    lock=CFG/"final.yaml"
    conf=yaml.safe_load(lock.read_text())
    files=[RES/"test_predictions.csv",RES/"route_records_test.csv"]
    signature={str(p.relative_to(ROOT)):digest(p) for p in
               [lock,DATA/"processed/test.parquet",ROOT/"src/mdt_model.py",ROOT/"src/feature_program.py",
                ROOT/"src/preprocessing.py",ROOT/"src/design.py"]}
    for key,spec in conf["models"].items():
        if digest(ROOT/spec["path"])!=spec["sha256"]:
            raise ValueError(f"冻结模型校验失败 {key}")
    if receipt.exists():
        prev=json.loads(receipt.read_text())
        if prev["signature"]!=signature or prev["outputs"]!={p.name:digest(p) for p in files}:
            raise RuntimeError("正式评估已有记录；在独立目录复现实验，保留原结果。")
        return
    test=load("test")
    pred=pd.DataFrame(dict(case_id=[f"V{i:05d}" for i in range(1,len(test)+1)],
                           date=test.PurchDate.dt.strftime("%Y-%m-%d"),y=positive_label(test)))
    routes=[]
    for key,spec in sorted(conf["models"].items()):
        pack=joblib.load(ROOT/spec["path"])
        x=pack["design"].transform(test[ALLOWED])
        if key.endswith("3"):
            route=pack["model"].route(x)
            table=pd.concat([pred[["case_id","date","y"]],pd.DataFrame(route)],axis=1)
            table.insert(0,"id",key)
            p=route["score"]
            table["prediction"]=(p>=spec["threshold"]).astype(int)
            routes.append(table)
        else:
            p=pack["model"].predict_proba(x)[:,1]
        pred[key]=p
    pred.to_csv(files[0],index=False)
    pd.concat(routes,ignore_index=True).to_csv(files[1],index=False)
    dump(receipt,dict(signature=signature,outputs={p.name:digest(p) for p in files},
                      test_rows=len(test),formal_passes=1))

def bootstrap(pred,conf,routes):
    y=pred.y.to_numpy()
    _,date_index=np.unique(pred.date,return_inverse=True)
    n_dates=int(date_index.max()+1)
    replicate_count=conf["bootstrap_date_replicates"]
    rng=np.random.default_rng(conf["seed"])
    rankings={}
    for key in conf["models"]:
        s=pred[key].to_numpy()
        order=np.argsort(-s,kind="stable")
        ends=np.r_[np.flatnonzero(np.diff(s[order])),len(s)-1]
        rankings[key]=(order,ends,s>=conf["models"][key]["threshold"])
    cover={k:(routes[routes.id==k].stage_used!="fallback").to_numpy() for k in ("B3","E3")}
    def statistics(w):
        out={}
        pos=w@y
        for k,(order,ends,alert) in rankings.items():
            cw=w[order]
            tp=np.cumsum(cw*y[order])[ends]
            n=np.cumsum(cw)[ends]
            precision=np.divide(tp,n,out=np.zeros(len(n),float),where=n>0)
            out[k,"ap"]=np.dot(np.diff(np.r_[0,tp]),precision)/pos
            out[k,"recall"]=np.dot(w,y*alert)/pos
        for k,v in cover.items():
            out[k,"tree_coverage"]=np.dot(w,v)/w.sum()
        return out
    pairs=[(f"B{i}",f"E{i}",metric) for i in range(1,4) for metric in ("ap","recall")]+[("B3","E3","tree_coverage")]
    point=statistics(np.ones(len(y),int))
    for k in rankings:
        assert np.isclose(point[k,"ap"],average_precision_score(y,pred[k]),atol=1e-12)
    diffs=[]
    skipped=0
    for _ in range(replicate_count):
        counts=np.bincount(rng.integers(n_dates,size=n_dates),minlength=n_dates)
        w=counts[date_index]
        if (w@y) in (0,w.sum()):
            skipped+=1
            continue
        stats=statistics(w)
        diffs.append([stats[b,m]-stats[a,m] for a,b,m in pairs])
    rows=[]
    for j,(a,b,m) in enumerate(pairs):
        lo,hi=np.quantile(np.asarray(diffs)[:,j],[.025,.975])
        rows.append(dict(original=a,evolved=b,metric=m,delta=point[b,m]-point[a,m],
                         ci_low=lo,ci_high=hi,groups=n_dates,replicates=len(diffs),skipped=skipped))
    return pd.DataFrame(rows)

def main():
    cached=(RES/"test_receipt.json").exists()
    evaluate_once()
    conf=yaml.safe_load((CFG/"final.yaml").read_text())
    pred=pd.read_csv(RES/"test_predictions.csv",float_precision="round_trip")
    routes=pd.read_csv(RES/"route_records_test.csv",float_precision="round_trip")
    rows=[]
    stages=[]
    for key,spec in sorted(conf["models"].items()):
        row=dict(id=key,**metrics(pred.y,pred[key].to_numpy(),spec["threshold"]))
        if key.endswith("3"):
            group=routes[routes.id==key]
            assert group.case_id.is_unique and group.case_id.tolist()==pred.case_id.tolist()
            assert np.array_equal(group.score,pred[key])
            for stage in ("tree1","tree2","fallback"):
                g=group[group.stage_used==stage]
                stages.append(dict(id=key,stage=stage,n=len(g),fraction=len(g)/len(pred),
                                   bad_rate=g.y.mean(),error_rate=g.prediction.ne(g.y).mean()))
            row["tree_coverage"]=group.stage_used.ne("fallback").mean()
            row["fallback_rate"]=1-row["tree_coverage"]
            row["avg_model_calls"]=group.model_calls.mean()
            row["avg_tree_node_checks"]=group.tree_node_checks.mean()
        rows.append(row)
    tests=pd.DataFrame(rows)
    tests.to_csv(RES/"test_metrics.csv",index=False)
    stage_frame=pd.DataFrame(stages)
    assert np.allclose(stage_frame.groupby("id").fraction.sum(),1)
    stage_frame.to_csv(RES/"stage_summary.csv",index=False)
    dev=pd.read_csv(RES/"development_metrics.csv")
    pd.concat([dev,tests.assign(split="test")],ignore_index=True).sort_values(["id","split"]).to_csv(RES/"experiment_matrix.csv",index=False)
    bootstrap(pred,conf,routes).to_csv(RES/"paired_comparisons.csv",index=False)
    message="已校验并复用正式预测，重算指标与日期分组区间。" if cached else "冻结模型正式测试完成，日期分组配对区间与逐车路径已导出。"
    status("P4",message)

if __name__=="__main__":
    main()

