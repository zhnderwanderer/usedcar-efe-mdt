import numpy as np
import pandas as pd
from .common import DATA, CFG, REP, ROOT, dump, fetch, status
from .preprocessing import NUM, CAT, ALLOWED, AA, AC, RA, RC, clean_numeric, clean_category, Processor

MIRROR = "https://raw.githubusercontent.com/quarbby/Don-t-Get-Kicked/ab86c104688ab66aec9481c6bad13213ee7d1eb4/data/"
SOURCES = [
    ("training.csv", MIRROR + "training.csv", "d21f5285e91e6e7534a9d5c44781a6e22f9948c3c775b06fb1ed97a9101ccb35"),
    ("Carvana_Data_Dictionary.txt", MIRROR + "Carvana_Data_Dictionary.txt", "1891c0659cb5842e24f4f59ff40f36bb3ad89305b59be8179680a7c8a6c57925"),
    ("kick.pq", "https://data.openml.org/datasets/0004/41162/dataset_41162.pq", "0cc49df3b51fbf8ad91f99d554304c3e50b82e03ce2e5d929094894a6fd9e310")
]
def date_chunks(frame, fractions):
    counts = frame.PurchDate.value_counts().sort_index().cumsum()
    ends = [counts.index[np.argmin(abs(counts.to_numpy() - f * len(frame)))] for f in fractions]
    return np.split(np.arange(len(frame)), [int(counts[e]) for e in ends])

def load(split):
    return pd.read_parquet(DATA / "processed" / f"{split}.parquet")

def main():
    for folder in [DATA/"raw",DATA/"processed",REP,CFG]:
        folder.mkdir(exist_ok=True, parents=True)
    for args in SOURCES:
        fetch(*args)
    d = pd.read_csv(DATA/"raw/training.csv", dtype="string")
    cross = pd.read_parquet(DATA/"raw/kick.pq")
    assert len(d) == len(cross) == 72983 and set(d) - set(cross) == {"RefId"}
    assert d.RefId.notna().all() and d.RefId.is_unique and set(d.IsBadBuy) == {"0","1"}
    # Audit representation changes in OpenML column by column. Train exclusively on CSV.
    mismatch = {}
    numeric = set(NUM + ["RefId","BYRNO","VNZIP1","WheelTypeID","IsOnlineSale","WarrantyCost","IsBadBuy"])
    numeric.update(k for k in d if k.startswith("MMR"))
    for k in cross:
        if k == "PurchDate":
            a = pd.to_datetime(d[k],format="%m/%d/%Y")
            b = pd.to_datetime(cross[k],unit="s")
        elif k in numeric:
            a,b = [pd.to_numeric(v.astype("string"), errors="coerce").astype(float) for v in (d[k],cross[k])]
        else:
            a,b = [clean_category(v) for v in (d[k],cross[k])]
        mismatch[k] = int((~(a.eq(b).fillna(False) | (a.isna() & b.isna()))).sum())
    assert mismatch["IsBadBuy"] == mismatch["PurchDate"] == 0
    rawshape = list(d.shape)
    for k in d:
        d[k] = clean_category(d[k])
    miss = d.isna().sum().rename("missing").to_frame()
    miss["rate"] = miss["missing"]/len(d)
    miss.to_csv(REP/"missingness.csv",index_label="source_field")
    policies = {"RefId":"拍卖流水号，仅用于核验索引", "PurchDate":"购车日期，仅用于分段、配对和审计",
                "IsBadBuy":"标签，可避免的不良采购", "BYRNO":"买家编号，避免实体记忆",
                "PRIMEUNIT":"高缺失且交易时点不明", "AUCGUART":"高缺失且交易时点不明",
                "WarrantyCost":"字典只给出保修期限和价格，报价时点不明",
                "WheelTypeID":"保留轮型描述，舍弃重复编码","TopThreeAmericanName":"制造商派生分组，保留 Make",
                "VNZIP1":"首版采用州，舍弃细粒度邮编"}
    dictionary = {parts[0]:parts[1].strip() for line in (DATA/"raw/Carvana_Data_Dictionary.txt").read_text().splitlines()
                  if len(parts:=line.split(None,1))==2}
    rows=[]
    for k in d:
        mapped = {"RefId":"RefID","VNZIP1":"VNZIP"}.get(k,k)
        reason = policies.get(k)
        if k.startswith("MMRCurrent"): reason = "当前日估价，交易时点无法确认"
        if k in ALLOWED: reason = "交易时点估价" if k in [AA,AC,RA,RC] else ("交易完成时已支付" if k=="VehBCost" else "车辆固有属性或交易信息")
        assert reason and mapped in dictionary
        rows.append((k,mapped,k in ALLOWED,reason,dictionary[mapped],mismatch.get(k)))
    pd.DataFrame(rows,columns=["source_field","dictionary_field","used","reason","definition","openml_mismatches"]).to_csv(REP/"field_availability.csv",index=False)
    d.PurchDate = pd.to_datetime(d.PurchDate, format="%m/%d/%Y",errors="raise")
    assert d.PurchDate.notna().all()
    d.IsBadBuy = d.IsBadBuy.astype(int)
    bad = {}
    for k in NUM:
        clean = clean_numeric(d[k])
        bad[k] = int((clean.isna() & d[k].notna()).sum())
        d[k] = clean
    full = int(d.duplicated().sum())
    key = [k for k in d if k not in ("RefId","IsBadBuy")]
    copies = d.duplicated(key,keep=False)
    near = int(d.duplicated(["PurchDate","Make","Model","VehYear","VehOdo","VehBCost"], keep=False).sum())
    # Distinct auction IDs can represent repeat purchases. Collapse only identical IDs and fields.
    d = d.drop_duplicates().sort_values(["PurchDate","RefId"],kind="stable").reset_index(drop=True)
    parts = date_chunks(d,[.6,.8])
    stats = {}
    for split,ix in zip(["train","validation","test"],parts):
        f = d.iloc[ix][["RefId","PurchDate","IsBadBuy"]+ALLOWED].reset_index(drop=True)
        stats[split] = dict(start=str(f.PurchDate.min().date()),end=str(f.PurchDate.max().date()),n=len(f),positive=int(f.IsBadBuy.sum()),rate=float(f.IsBadBuy.mean()))
        assert f.IsBadBuy.nunique()==2
        f.to_parquet(DATA/"processed"/f"{split}.parquet",index=False)
    assert stats["train"]["end"] < stats["validation"]["start"] <= stats["validation"]["end"] < stats["test"]["start"]
    train = load("train")
    inner = date_chunks(train,[.25,.5,.75])
    folds = [dict(train_end=str(train.iloc[inner[i][-1]].PurchDate.date()),
                  valid_start=str(train.iloc[inner[i+1][0]].PurchDate.date()),valid_end=str(train.iloc[inner[i+1][-1]].PurchDate.date())) for i in range(3)]
    proc = Processor().fit(train[ALLOWED])
    cols = proc.transform(train[ALLOWED].head()).columns
    assert all(cols.equals(proc.transform(load(s)[ALLOWED].head()).columns) for s in ("validation","test"))
    dump(CFG/"splits.json",dict(outer=stats,inner=folds))
    log = dict(raw_shape=rawshape,unique_ids=d.RefId.nunique(),exact_duplicates=full,matching_non_id_inputs=int(copies.sum()),
               near_duplicate_rows=near,invalid_numeric=bad,zero_values={k:int(d[k].eq(0).sum()) for k in NUM},
               normalized_numeric_ranges={k:[float(d[k].min()),float(d[k].max())] for k in NUM},
               openml_row_mismatches_by_field=mismatch,sources=SOURCES)
    dump(REP/"cleaning_log.json",log)
    note = f"""# 数据与时点审计

训练源为 Kaggle 有标签 CSV 的固定提交镜像，共 {rawshape[0]:,} 行、{rawshape[1]} 列。OpenML 41162 v1 有 {cross.shape[1]} 列，省略 RefId，日期按 Unix 秒表示。逐行规范化对照结果见字段表；有差异的列及数量为 { {k:v for k,v in mismatch.items() if v} }。68 条有差异的成交成本在 OpenML 中缺失，在 CSV 中有值。两份文件独立核对，建模只读 CSV。源 URL 与 SHA-256 记录在 cleaning_log.json。[竞赛](https://www.kaggle.com/competitions/DontGetKicked/data) · [OpenML](https://www.openml.org/d/41162) · [字段字典]({SOURCES[1][1]})

购车日期解析率 100%，{d.RefId.nunique():,} 个唯一流水号。正类 {d.IsBadBuy.sum():,} 辆（{d.IsBadBuy.mean():.2%}）。预测时点为拍卖成交后立即复核。20 个输入保留成交成本、收购时四项估价、已知车辆和交易属性。拒绝未知字段，保留源拼写 MMRAcquisitonRetailCleanPrice。字典中 KickDate、AcquisitionType 未出现在 CSV。WarrantyCost 缺少报价时点依据，予以排除。

全行重复 {full} 行。同日同款、年份、里程和成交成本均相同的疑似重复共 {near} 行；除标签和流水号外全部字段相同共 {int(copies.sum())} 行。不同流水号缺乏车辆身份凭据，保留可能存在的重复交易。规范非法数值为缺失，共 {sum(bad.values())} 个。零估价保留，构造比值时使用分母下限；极端成本、里程保留。各列范围及零值见清洗日志。

{pd.DataFrame(stats).T.to_markdown()}

PRIMEUNIT 缺失 {miss.loc['PRIMEUNIT','rate']:.2%}，AUCGUART 缺失 {miss.loc['AUCGUART','rate']:.2%}。全部字段见 missingness.csv。数值缺失按训练折中位数填补并单列标志；类别统一大小写与空白，每列保留出现至少 30 次的前 16 类，其余归 UNKNOWN，缺失归 MISSING。填补值、词表及列序均在训练折确定。按完整购买日选最接近累计行数比例的边界，内部折采用四个连续时间块，逐次扩展前三个训练窗口。"""
    (REP/"data_audit.md").write_text(note+"\n")
    status("P0","数据身份、字段白名单、日期边界和训练折处理器通过核验。")

if __name__=="__main__":
    main()

