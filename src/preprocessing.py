import numpy as np
import pandas as pd

AA = "MMRAcquisitionAuctionAveragePrice"
AC = "MMRAcquisitionAuctionCleanPrice"
RA = "MMRAcquisitionRetailAveragePrice"
RC = "MMRAcquisitonRetailCleanPrice"
NUM = ["VehYear", "VehicleAge", "VehOdo", "VehBCost", AA, AC, RA, RC]
CAT = ["Auction", "Make", "Model", "Trim", "SubModel", "Color", "Transmission", "WheelType",
       "Nationality", "Size", "VNST", "IsOnlineSale"]
ALLOWED = NUM + CAT

def check_fields(columns, allowed=ALLOWED):
    extras = set(columns) - set(allowed)
    if extras:
        raise ValueError(f"非白名单字段 {sorted(extras)}")

def clean_numeric(x):
    a = pd.to_numeric(x, errors="coerce").astype(float)
    return a.where(np.isfinite(a) & (a >= 0))

def clean_category(x):
    return (x.astype("string").str.strip().str.upper()
            .replace({"": pd.NA, "NULL": pd.NA, "?": pd.NA, "N/A": pd.NA}))

class Processor:
    def fit(self, x):
        check_fields(x.columns)
        self.medians = {k: float(clean_numeric(x[k]).median()) for k in NUM}
        if not np.isfinite(list(self.medians.values())).all():
            raise ValueError("训练列全缺失")
        self.levels = {}
        for k in CAT:
            vals = clean_category(x[k]).dropna().value_counts().rename_axis("level").reset_index(name="n")
            vals = vals[vals.n >= 30].sort_values(["n","level"], ascending=[False,True])
            self.levels[k] = vals.level.head(16).tolist()
        return self

    def transform(self, x):
        check_fields(x.columns)
        out = {}
        for k in NUM:
            v = clean_numeric(x[k])
            out[k] = v.fillna(self.medians[k])
            out[k + "_missing"] = v.isna()
        for k, levels in self.levels.items():
            v = clean_category(x[k]).fillna("MISSING")
            v = v.where(v.isin(levels + ["MISSING"]), "UNKNOWN")
            for level in levels + ["MISSING", "UNKNOWN"]:
                # Escape XGBoost's reserved characters in category-derived names.
                name = str(level).replace("[","(").replace("]",")").replace("<","LT")
                out[k + "=" + name] = v.eq(level)
        return pd.DataFrame(out, index=x.index, dtype=np.float32)

def positive_label(frame):
    return frame.IsBadBuy.to_numpy(dtype=int)

