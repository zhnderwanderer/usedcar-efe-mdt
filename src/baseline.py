import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                            balanced_accuracy_score, confusion_matrix)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from .common import RES, MOD, SEED, status
from .data_audit import load
from .design import Design
from .preprocessing import ALLOWED, positive_label

CART = dict(max_depth=3,min_samples_leaf=50,random_state=SEED)
XGB = dict(max_depth=4,n_estimators=180,learning_rate=.06,subsample=1.,colsample_bytree=1.,
           random_state=SEED,n_jobs=2,tree_method="hist",eval_metric="logloss")

def threshold(y,p):
    precision,recall,ts=precision_recall_curve(y,p)
    f1=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-15)
    return float(ts[np.argmax(f1)])

def metrics(y,p,t):
    y=np.asarray(y)
    tn,fp,fn,tp=map(int,confusion_matrix(y,p>=t,labels=[0,1]).ravel())
    top=np.argsort(-p,kind="stable")[:int(np.ceil(len(y)*.1))]
    return dict(n=len(y),positive_rate=float(y.mean()),ap=average_precision_score(y,p),roc_auc=roc_auc_score(y,p),
                recall=tp/(tp+fn),precision=tp/max(1,tp+fp),f1=2*tp/max(1,2*tp+fp+fn),
                balanced_accuracy=balanced_accuracy_score(y,p>=t),precision_top10=y[top].mean(),
                threshold=t,tn=tn,fp=fp,fn=fn,tp=tp)

def train_pair(train,val,names,suffix):
    design=Design(names).fit(train[ALLOWED])
    x,xv=[design.transform(f[ALLOWED]) for f in (train,val)]
    y,yv=map(positive_label,(train,val))
    rows=[]
    prefix="B" if suffix=="original" else "E"
    for number,(tag,model) in enumerate([("cart",DecisionTreeClassifier(**CART)),("xgb",XGBClassifier(**XGB))],1):
        model.fit(x,y)
        pv=model.predict_proba(xv)[:,1]
        t=threshold(yv,pv)
        joblib.dump(dict(design=design,model=model,threshold=t),MOD/f"{tag}_{suffix}.joblib",compress=3)
        for split,truth,scores in [("train",y,model.predict_proba(x)[:,1]),("validation",yv,pv)]:
            rows.append(dict(id=prefix+str(number),split=split,**metrics(truth,scores,t)))
    return rows

def main():
    rows=train_pair(load("train"),load("validation"),(),"original")
    pd.DataFrame(rows).to_csv(RES/"baselines.csv",index=False)
    status("P1","CART 与 XGBoost 已拟合，训练、验证指标及模型已保存。")

if __name__=="__main__":
    main()

