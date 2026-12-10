"""Small fixed arithmetic grammar. Expressions come only from this module."""
import numpy as np
import pandas as pd
from .preprocessing import NUM, AA, AC, RA, RC, check_fields, clean_numeric

SYMBOLS = dict(odo="VehOdo", age="VehicleAge", cost="VehBCost", aa=AA, ac=AC, ra=RA, rc=RC)
FORMULAS = {
    "miles_per_year": "odo / (age + 1)",
    "auction_discount": "(aa - cost) / maximum(aa, 100)",
    "cost_per_mile": "cost / (odo + 1000)",
    "retail_margin": "(ra - cost) / maximum(ra, 100)",
    "auction_condition_spread": "(ac - aa) / maximum(aa, 100)",
    "retail_condition_spread": "(rc - ra) / maximum(ra, 100)",
    "auction_gap_usd": "cost - aa",
    "retail_uplift": "(ra - aa) / maximum(aa, 100)",
    "mileage_age_load": "log1p(odo) * (age + 1)",
    "cost_per_year": "cost / (age + 1)",
    "cost_vs_clean": "(cost - ac) / maximum(ac, 100)",
    "value_per_mile": "ra / (odo + 1000)",
    "retail_gap_usd": "ra - cost",
    "clean_retail_uplift": "(rc - ac) / maximum(ac, 100)",
}
class Program:
    def __init__(self, names=()):
        if len(set(names)) != len(names) or len(names)>5 or set(names)-set(FORMULAS):
            raise ValueError("非法特征程序")
        self.names = tuple(names)

    def fit(self,x):
        check_fields(x.columns,NUM)
        self.medians = {col:float(clean_numeric(x[col]).median()) for col in SYMBOLS.values()}
        return self

    def transform(self,x):
        check_fields(x.columns,NUM)
        values = {key:clean_numeric(x[col]).fillna(self.medians[col]) for key,col in SYMBOLS.items()}
        values.update(maximum=np.maximum, log1p=np.log1p)
        out = pd.DataFrame(index=x.index)
        for name in self.names:
            out[name] = eval(FORMULAS[name], {"__builtins__":{}}, values)
        out = out.astype(np.float32)
        if not np.isfinite(out.to_numpy()).all():
            raise ValueError("生成值非有限")
        return out

def archive(names):
    return ('"""Frozen feature program. Run from project root."""\n'
            'from src.feature_program import Program\n\n'
            + '\n'.join(f'# {n} = {FORMULAS[n]}' for n in names)
            + f'\n\ndef build_feature_program():\n    return Program({tuple(names)!r})\n')

