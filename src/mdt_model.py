"""Portable execution of the authors' decoded MDT paths and training-leaf risk estimates."""
from dataclasses import dataclass
import numpy as np

@dataclass
class Cascade:
    stages: list
    fallback: object

    @classmethod
    def export(cls, official, fallback, x, y):
        stages=[]
        active=np.ones(len(x),bool)
        for idx in range(len(official.stages_)):
            paths,actions=official.get_decoded_stage_path_tuples(idx)
            leaves=[]
            defer=np.zeros(len(x),bool)
            for conditions,action in zip(paths,actions):
                region=cls.mask(x,conditions)
                reached=active & region
                # If an exported leaf is unreachable in training, back off to its full region.
                pool=reached if reached.any() else region
                risk=float((y[pool].sum()+.5)/(pool.sum()+1)) if pool.any() else float(y.mean())
                leaves.append(dict(conditions=conditions,action=action,training_reached=int(reached.sum()),risk=risk))
                if action=="defer":
                    defer |= reached
            stages.append(leaves)
            active=defer
        return cls(stages,fallback)

    @staticmethod
    def mask(x,conditions):
        hit=np.ones(len(x),bool)
        for feature,cut,left in conditions:
            v=x[feature].to_numpy()
            hit &= (v<=cut) if left else (v>cut)
        return hit

    def route(self,x):
        n=len(x)
        stage=np.full(n,"fallback",object)
        path=np.full(n,"",object)
        score=np.full(n,np.nan)
        hard=np.full(n,-1,int)
        node_checks=np.zeros(n,int)
        model_calls=np.zeros(n,int)
        active=np.ones(n,bool)
        for i,leaves in enumerate(self.stages,1):
            if not active.any(): break
            ix=np.flatnonzero(active)
            reached=x.iloc[ix]
            hits=np.zeros(len(ix),int)
            model_calls[ix]+=1
            for k,leaf in enumerate(leaves,1):
                match=self.mask(reached,leaf["conditions"])
                hits+=match
                ids=ix[match]
                action=leaf["action"]
                node_checks[ids]+=len(leaf["conditions"])
                rule=" & ".join(f"{f} {'<=' if left else '>'} {cut:.12g}" for f,cut,left in leaf["conditions"]) or "ALL"
                msg=f"T{i}.L{k} [{rule}] => {action}"
                path[ids]=[old+" | "+msg if old else msg for old in path[ids]]
                if action!="defer":
                    active[ids]=False
                    hard[ids]=int(action)
                    score[ids]=leaf["risk"]
                    stage[ids]=f"tree{i}"
            if not np.all(hits==1): raise RuntimeError("叶路径未构成互斥且完备的分区")
        if active.any():
            model_calls[active]+=1
            score[active]=self.fallback.predict_proba(x.loc[active])[:,1]
            hard[active]=(score[active]>.5).astype(int)
            path[active]=[old+" | XGBoost" for old in path[active]]
        assert np.isfinite(score).all() and (hard>=0).all()
        return dict(score=score,stage_used=stage,rule_path=path,official_class=hard,
                    model_calls=model_calls,tree_node_checks=node_checks)

