import json
import platform
from importlib.metadata import version
import joblib
import numpy as np
import pandas as pd
import yaml
from licketysplit import ThresholdGuessBinarizer
from tree_again import MDTChain
from .common import RES, REP, CFG, ROOT, MOD, SEED, dump, digest, status
from .baseline import CART, XGB, train_pair, threshold, metrics
from .preprocessing import ALLOWED, positive_label
from .data_audit import load
from .mdt_model import Cascade

GRID=[0.,.0005,.002,.008,.025]
TARGET=.35
CHAIN=dict(task="classification",training_method="top_down",depth_budget=3,max_stages=2,
           defer_tree_type="weightedsep",lambda_leaf=.00015,lookahead_k=1,c=.5,
           random_state=SEED,same_binarization=True,retrain_black_box=False)
BIN=dict(n_estimators=32,max_depth=2,random_state=SEED,column_elimination=False)

def main():
    train,val=load("train"),load("validation")
    freeze=json.loads((CFG/"feature_freeze.json").read_text())
    assert digest(ROOT/"features/best_program.py")==freeze["wrapper_sha256"]
    assert digest(ROOT/"src/feature_program.py")==freeze["implementation_sha256"]
    secondary=train_pair(train,val,freeze["names"],"efe")
    base=pd.concat([pd.read_csv(RES/"baselines.csv"),pd.DataFrame(secondary)],ignore_index=True)
    rows=[]
    saved={}
    for key,arm in [("B3","original"),("E3","efe")]:
        bundle=joblib.load(MOD/f"xgb_{arm}.joblib")
        design,bb=bundle["design"],bundle["model"]
        x,xv=[design.transform(f[ALLOWED]) for f in (train,val)]
        y,yv=map(positive_label,(train,val))
        binarizer=ThresholdGuessBinarizer(**BIN).fit(x,y)
        bb_train,bb_val=bb.predict(x),bb.predict(xv)
        for eta in GRID:
            official=MDTChain(**CHAIN,eta_defer=eta)
            official.fit(x,y,bb_pred=bb_train,binarizer=binarizer)
            model=Cascade.export(official,bb,x,y)
            for label,data,target,bb_pred in [("train",x,y,bb_train),("validation",xv,yv,bb_val)]:
                route=model.route(data)
                hard,defer=official.predict_with_eventual_deferral(data,bb_pred=bb_pred)
                np.testing.assert_array_equal(route["official_class"],hard)
                np.testing.assert_array_equal(route["stage_used"]=="fallback",defer)
            t=threshold(yv,route["score"])
            rate=float((route["stage_used"]=="fallback").mean())
            rows.append(dict(id=key,eta=eta,fallback_rate=rate,tree_coverage=1-rate,n_stages=len(model.stages),
                             stop=official.stop_reason_,**metrics(yv,route["score"],t)))
            saved[key,eta]=dict(design=design,model=model,threshold=t)
            print(key,eta,len(model.stages),rate,rows[-1]["ap"],flush=True)
    grid=pd.DataFrame(rows)
    grid.to_csv(RES/"validation_tradeoff.csv",index=False)
    # Shared eta minimizes the worse of the two distances to the target fallback budget.
    ordered=sorted(GRID,key=lambda e:(max(abs(grid.loc[grid.eta==e,"fallback_rate"]-TARGET)),
                                      -grid.loc[grid.eta==e,"ap"].mean(),e))
    chosen=ordered[0]
    for key,arm in [("B3","original"),("E3","efe")]:
        pack=saved[key,chosen]
        joblib.dump(pack,MOD/f"mdt_{arm}.joblib",compress=3)
        for label,df in [("train",train),("validation",val)]:
            route=pack["model"].route(pack["design"].transform(df[ALLOWED]))
            base=pd.concat([base,pd.DataFrame([dict(id=key,split=label,**metrics(positive_label(df),route["score"],pack["threshold"]),
                                     tree_coverage=(route["stage_used"]!="fallback").mean())])],ignore_index=True)
        dump(REP/f"tree_rules_{arm}.json",pack["model"].stages)
    base.to_csv(RES/"development_metrics.csv",index=False)
    paths={key:str(MOD/f"{tag}_{arm}.joblib") for arm,p in [("original","B"),("efe","E")]
           for key,tag in [(p+"1","cart"),(p+"2","xgb"),(p+"3","mdt")]}
    from pathlib import Path
    final=dict(seed=SEED,python=platform.python_version(),source="training.csv",fields=ALLOWED,cart=CART,xgb=XGB,
               feature_freeze=freeze,tree_again=version("tree-again"),mdt=CHAIN,binarizer=BIN,eta_grid=GRID,
               chosen_eta=chosen,validation_target_fallback=TARGET,selection="minimize max absolute validation fallback distance to 0.35, tie: highest mean AP, then smaller eta",
               probability="Jeffreys-smoothed reached training-leaf frequency; fallback XGB probability",
               threshold_rule="maximum validation F1, smallest threshold on ties",bootstrap_date_replicates=1000,
               models={key:dict(path=str(Path(path).relative_to(ROOT)),sha256=digest(Path(path)),
                                threshold=float(base[(base.id==key)&(base.split=="validation")].iloc[0].threshold)) for key,path in paths.items()})
    (CFG/"final.yaml").write_text(yaml.safe_dump(final,sort_keys=False,allow_unicode=True))
    status("P3",f"官方 MDT 路由与导出模型已逐行核对；已冻结六组模型、阈值与共同 eta={chosen}。")

if __name__=="__main__":
    main()

