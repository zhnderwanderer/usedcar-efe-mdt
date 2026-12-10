"""Describe observed cases from the frozen pass; no model selection."""
import json
import joblib
import numpy as np
import pandas as pd
import yaml
from .common import ROOT, MOD, RES, CFG
from .data_audit import load
from .preprocessing import ALLOWED, AA, RA

def cart_path(model,x):
    tree=model.tree_
    out=[]
    for node in model.decision_path(x).indices:
        j=tree.feature[node]
        if j>=0:
            f=x.columns[j]
            cut=tree.threshold[node]
            out.append(f"{f} {'<=' if x.iloc[0,j]<=cut else '>'} {cut:.8g}")
    return " & ".join(out)

def make_cases():
    p=pd.read_csv(RES/"test_predictions.csv",float_precision="round_trip").set_index("case_id")
    routes=pd.read_csv(RES/"route_records_test.csv",float_precision="round_trip")
    r={k:g.set_index("case_id") for k,g in routes.groupby("id")}
    cfg=yaml.safe_load((CFG/"final.yaml").read_text())
    labels={k:p[k]>=cfg["models"][k]["threshold"] for k in cfg["models"]}
    roles={"CART 直接判对":(labels["B1"]==p.y)&(p.y==0),
           "CART 漏报、MDT 转交后判对":(labels["B1"]!=p.y)&(labels["E3"]==p.y)&(p.y==1)&(r["E3"].stage_used=="fallback"),
           "CART 与 MDT 共同漏报":(labels["B1"]!=p.y)&(labels["E3"]!=p.y)&(p.y==1),
           "加入特征后 MDT 路由改变":r["B3"].stage_used!=r["E3"].stage_used,
           "加入特征后 CART 决策改变":labels["B1"]!=labels["E1"]}
    test=load("test")
    b,e=[joblib.load(MOD/name) for name in ["cart_original.joblib","cart_efe.joblib"]]
    rows=[]
    seen=set()
    for role,mask in roles.items():
        choices=p.index[mask & ~p.index.isin(seen)]
        if not len(choices): continue
        ix=choices[0]
        seen.add(ix)
        raw=test.iloc[[p.index.get_loc(ix)]]
        xb=b["design"].transform(raw[ALLOWED])
        xe=e["design"].transform(raw[ALLOWED])
        row=dict(case_id=ix,role=role,truth=int(p.loc[ix,"y"]))
        for col in ["Make","WheelType","VehicleAge","VehOdo","VehBCost",AA,RA]:
            row[col]=raw.iloc[0][col]
        for col in e["design"].program.names:
            row[col]=float(xe.iloc[0][col])
        for key in ("B1","E1","B3","E3"):
            row[key+"_score"]=p.loc[ix,key]
            row[key+"_prediction"]=int(labels[key][ix])
        row.update(B1_path=cart_path(b["model"],xb),E1_path=cart_path(e["model"],xe),
                   B3_path=r["B3"].loc[ix,"rule_path"],E3_path=r["E3"].loc[ix,"rule_path"])
        rows.append(row)
    cases=pd.DataFrame(rows)
    cases.to_csv(RES/"cases.csv",index=False)
    return cases

