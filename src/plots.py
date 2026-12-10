import json
import re
import joblib
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve,roc_curve
from sklearn.tree import plot_tree
from .common import FIG, MOD, RES, REP
from .preprocessing import AA,RA
from .cases import make_cases

TEAL="#087e79"
ORANGE="#bd552a"
DARK="#263847"
COLORS={"B1":"#6b798b","B2":"#2877ac","B3":ORANGE,"E1":"#803e78","E2":"#244253","E3":TEAL}
LABELS={"B1":"B1  CART","B2":"B2  XGBoost","B3":"B3  MDT","E1":"E1  CART + EFE","E2":"E2  XGBoost + EFE","E3":"E3  MDT + EFE"}
def save(fig,name):
    fig.savefig(FIG/(name+".png"),dpi=200,bbox_inches="tight",facecolor="white")
    fig.savefig(FIG/(name+".pdf"),bbox_inches="tight",facecolor="white")
    plt.close(fig)
def axis(ax):
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y",color="#dce2e5",lw=.7)
    ax.set_axisbelow(True)
def short(name):
    return {AA:"Auction valuation",RA:"Retail valuation","mileage_age_load":"log(1 + miles) × (age + 1)",
            "WheelType=MISSING":"Wheel type missing","WheelType_missing":"Wheel type missing"}.get(name,name)

def tradeoff():
    tab=pd.read_csv(RES/"validation_tradeoff.csv")
    fig,axes=plt.subplots(1,2,figsize=(9.5,3.9),layout="constrained")
    for ax,metric,title in zip(axes,["ap","roc_auc"],["Average precision","ROC area"]):
        for key,color,marker in [("B3",ORANGE,"o"),("E3",TEAL,"s")]:
            group=tab[tab.id==key].drop_duplicates(["fallback_rate",metric]).sort_values("fallback_rate")
            ax.plot(group.fallback_rate,group[metric],linestyle=":",lw=1.1,color=color)
            ax.scatter(group.fallback_rate,group[metric],s=55,marker=marker,facecolor="white" if key=="B3" else color,
                       edgecolor=color,label=LABELS[key],zorder=3)
        axis(ax)
        ax.set(xlim=(-.025,1.05),xlabel="Share referred to XGBoost",ylabel=title)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(frameon=False,loc="upper left")
    fig.suptitle("Referral cost produces two distinct operating points",fontweight="bold")
    save(fig,"validation_tradeoff")

def ranking(pred,stats):
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    for key in ["B1","E1","B2","E2","B3","E3"]:
        score=pred[key]
        precision,recall,_=precision_recall_curve(pred.y,score)
        fpr,tpr,_=roc_curve(pred.y,score)
        style=dict(color=COLORS[key],linestyle="-" if key.startswith("B") else "--",linewidth=1.5)
        axes[0].step(recall,precision,where="post",label=f"{key}  {stats.loc[key,'ap']:.3f}",**style)
        axes[1].plot(fpr,tpr,label=f"{key}  {stats.loc[key,'roc_auc']:.3f}",**style)
    axes[0].axhline(pred.y.mean(),ls=":",color="black",lw=1)
    axes[1].plot([0,1],[0,1],ls=":",color="black",lw=1)
    for ax,xt,yt,title in zip(axes,["Recall","False positive rate"],["Precision","True positive rate"],["Precision–recall","ROC"]):
        axis(ax)
        ax.set(xlabel=xt,ylabel=yt,title=title,xlim=(0,1),ylim=(0,1.025))
    axes[0].legend(title="Average precision",ncols=2,fontsize=8,loc="upper right",frameon=False)
    axes[1].legend(title="ROC area",ncols=2,fontsize=8,loc="lower right",frameon=False)
    save(fig,"test_pr_roc")

def confusion(stats):
    fig,axes=plt.subplots(2,3,figsize=(9,5.7),layout="constrained")
    for ax,key in zip(axes.ravel(),["B1","B2","B3","E1","E2","E3"]):
        m=stats.loc[key,["tn","fp","fn","tp"]].to_numpy(dtype=int).reshape(2,2)
        frac=m/m.sum(axis=1,keepdims=True)
        ax.imshow(frac,cmap="Blues",vmin=0,vmax=1,aspect="auto")
        for (i,j),n in np.ndenumerate(m):
            ax.text(j,i,f"{n:,}\n{frac[i,j]:.1%}",ha="center",va="center",color="white" if frac[i,j]>.55 else DARK)
        ax.set(title=LABELS[key],xticks=[0,1],yticks=[0,1],xlabel="Predicted class",ylabel="Actual class")
        ax.tick_params(length=0)
    fig.suptitle("Held-out purchases • counts and within-class shares",fontweight="bold")
    save(fig,"test_confusion")

def evolution():
    h=pd.read_csv(RES/"efe_search_history.csv")
    fig,ax=plt.subplots(figsize=(8.3,3.6),layout="constrained")
    for gen,g in h.groupby("generation"):
        ax.scatter(g.index,g.score_mean,s=33,color=[DARK,TEAL,ORANGE,"#76678e"][gen],label=f"Generation {gen}")
    ax.step(h.index,h.score_mean.cummax(),where="post",color=DARK,lw=1,label="Best so far")
    ax.axhline(h.score_mean.iloc[0],color="#546675",ls=":",label="Identity")
    axis(ax)
    ax.set(xlabel="Candidate in evaluation order",ylabel="Mean forward-fold AP − 0.002 × feature count")
    ax.legend(loc="upper center",fontsize=8,ncols=3,bbox_to_anchor=(.5,-.15),frameon=False)
    ax.set_title("Search history on the training period",fontweight="bold")
    save(fig,"efe_search")

def trees(cases):
    pack=joblib.load(MOD/"cart_efe.joblib")
    names=[short(s) for s in pack["model"].feature_names_in_]
    fig,ax=plt.subplots(figsize=(15.5,6.4),layout="constrained")
    plot_tree(pack["model"],feature_names=names,class_names=["ordinary","bad buy"],filled=True,rounded=True,
              impurity=False,precision=2,fontsize=8,ax=ax)
    ax.set_title("E1 • depth-3 CART fitted on the training period",fontweight="bold")
    save(fig,"cart_efe")
    # Draw the actual first stage. Build coordinates from decoded paths.
    stage=json.loads((REP/"tree_rules_efe.json").read_text())[0]
    tree={}
    for leaf in stage:
        node=tree
        for field,cut,left in leaf["conditions"]:
            node["title"]=f"{short(field)}\n≤ {cut:,.2f}?"
            node=node.setdefault(bool(left),{})
        node["leaf"]="Refer to XGBoost" if leaf["action"]=="defer" else f"Tree decision\nRisk {leaf['risk']:.1%}"
    example=cases.loc[cases.E3_path.str.contains("XGBoost")].iloc[0]
    fig,ax=plt.subplots(figsize=(9,4.6),layout="constrained")
    ax.set(xlim=(0,1),ylim=(-.2,1.1))
    ax.axis("off")
    picked=int(re.search(r"T1\.L(\d+)",example.E3_path).group(1))-1
    choices=[v[2] for v in stage[picked]["conditions"]]
    def draw(node,x,y,dx,path=()):
        if "leaf" in node:
            txt=node["leaf"]
        else:
            txt=node["title"]
            for yes in (True,False):
                child_x=x+(-dx if yes else dx)
                child_y=y-.36
                nextpath=path+(yes,)
                selected=tuple(choices[:len(nextpath)])==nextpath
                ax.plot([x,child_x],[y,child_y],color=TEAL if selected else "#9caeb4",lw=3 if selected else 1,zorder=0)
                ax.text((x+child_x)/2,(y+child_y)/2+.035,"Yes" if yes else "No",fontsize=9,color=DARK)
                draw(node[yes],child_x,child_y,dx*.50,nextpath)
        ax.text(x,y,txt,ha="center",va="center",fontsize=11,bbox=dict(boxstyle="round,pad=.48",
                facecolor="#e4f2ef" if "leaf" in node else "#ebf0f4",edgecolor="#8ca4a7"))
    draw(tree,.52,.91,.27)
    text=f"Observed case {example.case_id}  •  auction valuation ${example[AA]:,.0f}  •  risk {example.E3_score:.1%}  •  predicted {example.E3_prediction}  •  observed {example.truth}"
    ax.text(.5,-.09,text,ha="center",color=DARK,fontweight="bold")
    ax.set_title("E3 • first-stage referral rules",fontweight="bold")
    save(fig,"mdt_case")
def main():
    mpl.rcParams.update({"font.size":10,"axes.titlesize":13,"axes.labelcolor":DARK,"text.color":DARK,
                         "pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    cases=make_cases()
    pred=pd.read_csv(RES/"test_predictions.csv",float_precision="round_trip")
    stats=pd.read_csv(RES/"test_metrics.csv").set_index("id")
    tradeoff()
    ranking(pred,stats)
    confusion(stats)
    evolution()
    trees(cases)

if __name__=="__main__":
    main()

