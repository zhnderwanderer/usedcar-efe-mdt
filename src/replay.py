import argparse
import json
import re
import joblib
import pandas as pd
from .common import MOD,RES
from .data_audit import load
from .preprocessing import ALLOWED

def main():
    parser=argparse.ArgumentParser(description="回放一个匿名测试样本的冻结 MDT 路径")
    parser.add_argument("case_id")
    parser.add_argument("--model",choices=["B3","E3"],default="E3")
    args=parser.parse_args()
    if not re.fullmatch("V[0-9]{5}",args.case_id):
        parser.error("请输入 results/route_records_test.csv 中的 case_id")
    test=load("test")
    i=int(args.case_id[1:])-1
    if not 0<=i<len(test): parser.error("编号超出测试范围")
    arm={"B3":"original","E3":"efe"}[args.model]
    pack=joblib.load(MOD/f"mdt_{arm}.joblib")
    x=pack["design"].transform(test.iloc[[i]][ALLOWED])
    out=pack["model"].route(x)
    print(json.dumps(dict(case_id=args.case_id,model=args.model,stage=out["stage_used"][0],path=out["rule_path"][0],
                          risk=float(out["score"][0]),threshold=pack["threshold"],prediction=int(out["score"][0]>=pack["threshold"])),
                     ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()

