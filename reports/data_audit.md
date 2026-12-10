# 数据与时点审计

训练源为 Kaggle 有标签 CSV 的固定提交镜像，共 72,983 行、34 列。OpenML 41162 v1 有 33 列，省略 RefId，日期按 Unix 秒表示。逐行规范化对照结果见字段表；有差异的列及数量为 {'VehBCost': 68}。68 条有差异的成交成本在 OpenML 中缺失，在 CSV 中有值。两份文件独立核对，建模只读 CSV。源 URL 与 SHA-256 记录在 cleaning_log.json。[竞赛](https://www.kaggle.com/competitions/DontGetKicked/data) · [OpenML](https://www.openml.org/d/41162) · [字段字典](https://raw.githubusercontent.com/quarbby/Don-t-Get-Kicked/ab86c104688ab66aec9481c6bad13213ee7d1eb4/data/Carvana_Data_Dictionary.txt)

购车日期解析率 100%，72,983 个唯一流水号。正类 8,976 辆（12.30%）。预测时点为拍卖成交后立即复核。20 个输入保留成交成本、收购时四项估价、已知车辆和交易属性。拒绝未知字段，保留源拼写 MMRAcquisitonRetailCleanPrice。字典中 KickDate、AcquisitionType 未出现在 CSV。WarrantyCost 缺少报价时点依据，予以排除。

全行重复 0 行。同日同款、年份、里程和成交成本均相同的疑似重复共 18 行；除标签和流水号外全部字段相同共 0 行。不同流水号缺乏车辆身份凭据，保留可能存在的重复交易。规范非法数值为缺失，共 0 个。零估价保留，构造比值时使用分母下限；极端成本、里程保留。各列范围及零值见清洗日志。

|            | start      | end        |     n |   positive |     rate |
|:-----------|:-----------|:-----------|------:|-----------:|---------:|
| train      | 2009-01-05 | 2010-03-29 | 43807 |       5313 | 0.121282 |
| validation | 2010-03-30 | 2010-08-18 | 14642 |       1802 | 0.123071 |
| test       | 2010-08-19 | 2010-12-30 | 14534 |       1861 | 0.128045 |

PRIMEUNIT 缺失 95.32%，AUCGUART 缺失 95.32%。全部字段见 missingness.csv。数值缺失按训练折中位数填补并单列标志；类别统一大小写与空白，每列保留出现至少 30 次的前 16 类，其余归 UNKNOWN，缺失归 MISSING。填补值、词表及列序均在训练折确定。按完整购买日选最接近累计行数比例的边界，内部折采用四个连续时间块，逐次扩展前三个训练窗口。
