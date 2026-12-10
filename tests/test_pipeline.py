import json
import importlib.util
import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.tree import DecisionTreeClassifier
from src.baseline import CART,threshold
from src.common import ROOT,CFG,RES,MOD,digest
from src.data_audit import load,date_chunks
from src.design import Design
from src.feature_program import Program,FORMULAS
from src.preprocessing import ALLOWED,NUM,Processor
from src.mdt_model import Cascade

@pytest.mark.parametrize("field",["IsBadBuy","RefId","RefID","KickDate","MMRCurrentRetailCleanPrice","PurchDate","BYRNO","WarrantyCost","unexpected"])
def test_input_contract(field):
    x=load("train")[ALLOWED].head(10).assign(**{field:0})
    with pytest.raises(ValueError,match="非白名单"):
        Processor().fit(x)
    with pytest.raises(ValueError,match="非白名单"):
        Program().fit(x[NUM+[field]])

def test_time_and_inner_folds():
    frames=[load(k) for k in ("train","validation","test")]
    assert sum(map(len,frames))==72983
    assert pd.concat(frames).RefId.is_unique
    for a,b in zip(frames,frames[1:]):
        assert a.PurchDate.max()<b.PurchDate.min()
    chunks=date_chunks(frames[0],[.25,.5,.75])
    for a,b in zip(chunks,chunks[1:]):
        assert frames[0].iloc[a].PurchDate.max()<frames[0].iloc[b].PurchDate.min()

def test_state_and_output_dimensions():
    train,val,test=[load(s).iloc[:350].copy() for s in ("train","validation","test")]
    design=Design(["miles_per_year"]).fit(train[ALLOWED])
    state=joblib.hash(design)
    val["IsBadBuy"]=val.IsBadBuy.sample(frac=1,random_state=42).to_numpy()
    test["IsBadBuy"]=1-test.IsBadBuy
    val.loc[val.index[0],"Make"]="NEW_UNSEEN_BRAND"
    val.loc[val.index[0],"VehOdo"]=np.inf
    test.loc[test.index[0],"VehicleAge"]=-1
    matrices=[design.transform(f[ALLOWED]) for f in (train,val,test)]
    assert matrices[0].columns.equals(matrices[1].columns) and matrices[1].columns.equals(matrices[2].columns)
    assert all(np.isfinite(x).all().all() for x in matrices)
    assert matrices[1].iloc[0]["Make=UNKNOWN"]==1
    assert matrices[1].iloc[0].VehOdo==design.base.medians["VehOdo"]
    assert matrices[2].iloc[0].VehicleAge_missing==1
    assert joblib.hash(design)==state==joblib.hash(Design(["miles_per_year"]).fit(train[ALLOWED]))

def test_candidates_and_freeze():
    h=pd.read_csv(RES/"efe_search_history.csv")
    assert len(h)==h.candidate_id.nunique()==30 and h.feature_count.max()<=5
    assert h.iloc[0].feature_count==0 and h.parent_id.notna().any()
    a,b=[load(p)[NUM].head(70) for p in ("train","validation")]
    b=b.copy()
    b.iloc[0,:]=np.nan
    for row in h.itertuples():
        spec=importlib.util.spec_from_file_location(row.candidate_id,ROOT/row.code_path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        pg=module.build_feature_program().fit(a)
        x,y=pg.transform(a),pg.transform(b)
        assert x.columns.equals(y.columns) and len(x.columns)==row.feature_count
        assert np.isfinite(y.to_numpy()).all()
    with pytest.raises(ValueError):
        Program(list(FORMULAS)[:6])
    frozen=json.loads((CFG/"feature_freeze.json").read_text())
    assert digest(ROOT/"features/best_program.py")==frozen["wrapper_sha256"]
    assert digest(ROOT/"src/feature_program.py")==frozen["implementation_sha256"]

def test_tree_determinism_and_threshold():
    df=load("train").iloc[:2500]
    x=Processor().fit(df[ALLOWED]).transform(df[ALLOWED])
    a,b=[DecisionTreeClassifier(**CART).fit(x,df.IsBadBuy).predict_proba(x)[:,1] for _ in range(2)]
    np.testing.assert_array_equal(a,b)
    assert threshold(df.IsBadBuy,a)==threshold(df.IsBadBuy,b)

def test_frozen_inference_never_fits(monkeypatch):
    from sklearn.tree import DecisionTreeClassifier
    from xgboost import XGBClassifier
    def forbidden(*args,**kwargs): pytest.fail("推理调用了 fit")
    for cls in (Design,Processor,Program,DecisionTreeClassifier,XGBClassifier):
        monkeypatch.setattr(cls,"fit",forbidden)
    raw=load("validation").iloc[::95][ALLOWED]
    for spec in yaml.safe_load((CFG/"final.yaml").read_text())["models"].values():
        pack=joblib.load(ROOT/spec["path"])
        x=pack["design"].transform(raw)
        if isinstance(pack["model"],Cascade):
            route=pack["model"].route(x)
            assert set(route["stage_used"])<={"tree1","tree2","fallback"}
            assert len(route["score"])==len(raw) and np.isfinite(route["score"]).all()
        else:
            assert np.isfinite(pack["model"].predict_proba(x)).all()

def test_test_receipt_and_routes():
    from src.evaluate import evaluate_once
    receipt=json.loads((RES/"test_receipt.json").read_text())
    assert receipt["formal_passes"]==1
    evaluate_once()  # Verify and reuse the stored pass.
    p=pd.read_csv(RES/"test_predictions.csv",float_precision="round_trip")
    routes=pd.read_csv(RES/"route_records_test.csv",float_precision="round_trip")
    assert len(routes)==2*len(p)
    for k,g in routes.groupby("id"):
        assert g.case_id.is_unique and g.case_id.tolist()==p.case_id.tolist()
        assert np.array_equal(g.score,p[k])
        assert g.rule_path.notna().all()
    assert np.allclose(pd.read_csv(RES/"stage_summary.csv").groupby("id").fraction.sum(),1)
    paired=pd.read_csv(RES/"paired_comparisons.csv")
    assert (paired.replicates+paired.skipped==1000).all()

def test_two_stage_defer_path():
    # The fitted data triggered early stopping. Exercise the full supported chain as well.
    from types import SimpleNamespace
    def leaf(conditions,action,risk): return dict(conditions=conditions,action=action,risk=risk)
    model=Cascade([[leaf([("x",1,True)],0,.1),leaf([("x",1,False)],"defer",.2)],
                   [leaf([("x",2,True)],1,.8),leaf([("x",2,False)],"defer",.3)]],
                  SimpleNamespace(predict_proba=lambda x:np.tile([.3,.7],(len(x),1))))
    result=model.route(pd.DataFrame(dict(x=[1.,2.,3.]),index=[5,7,90]))
    assert result["stage_used"].tolist()==["tree1","tree2","fallback"]
    assert result["model_calls"].tolist()==[1,2,3]
    np.testing.assert_allclose(result["score"],[.1,.8,.7])

