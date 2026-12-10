# 冻结的 EFE-inspired 特征

程序 C06。使用本地确定性变异与组合，种子 42。训练内部三折 AP 均值减去每项 0.002 的复杂度代价，前三名按验证 AP 选择，同分取最少特征，再按编号。每代以累计得分前三作亲本，程序数为 8、8、8、6。

Identity 内层 AP 为 0.37536。最终程序内层评分 0.38004，验证 AP 0.35800。

- `mileage_age_load = log1p(odo) * (age + 1)`

符号映射

- `odo` → `VehOdo`
- `age` → `VehicleAge`
- `cost` → `VehBCost`
- `aa` → `MMRAcquisitionAuctionAveragePrice`
- `ac` → `MMRAcquisitionAuctionCleanPrice`
- `ra` → `MMRAcquisitionRetailAveragePrice`
- `rc` → `MMRAcquisitonRetailCleanPrice`
