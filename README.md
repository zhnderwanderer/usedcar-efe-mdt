# 二手车拍卖采购风险复核

预测美国二手车商家在拍卖成交后的可避免不良采购（IsBadBuy）。训练与推理均由传统机器学习模型完成。主实验比较清洗后的 20 项输入和加入冻结组合特征后的输入，分别使用 CART、XGBoost 和官方 MDT。完整结果见[中文课程报告](report/课程设计报告.md)。

[下载含原始数据的完整项目包](https://github.com/zhnderwanderer/usedcar-efe-mdt/releases/download/v1.0.0/usedcar-efe-mdt-v1.0.0.zip) · [数据来源与许可](data/数据来源.md)

第一次打开项目，请先读[项目导读](项目导读.md)，其中有一个真实车辆的判断路径、三段数据的位置、主实验与两轮补充实验的对照，以及模型回放和复现入口。解压完整交付包后可以直接读取数据、回放车辆。通过 Git 获取源码时，请先运行下方的独立目录复现命令以生成数据分段。

## 查看结果

- [时间划分与泄漏审计](reports/data_audit.md) · [全部字段的可用性](reports/field_availability.csv)
- [六组测试指标](results/test_metrics.csv) · [训练、验证、测试总表](results/experiment_matrix.csv) · [日期配对置信区间](results/paired_comparisons.csv)
- [全部候选](results/efe_search_history.csv) · [冻结特征](reports/evolved_features.md) · [验证集转交代价扫描](results/validation_tradeoff.csv)
- [逐车路由](results/route_records_test.csv) · [匿名案例](results/cases.csv) · [规则与叶子风险](reports/tree_rules_efe.json)
- [主结果摘要](reports/final_results.md) · [PNG 与矢量 PDF 图](figures/) · [配置与模型哈希](configs/final.yaml) · [环境处理记录](BLOCKERS.md)

## 运行

在项目根目录执行以下命令，可校验已有正式预测的哈希，重算配对区间、图表、中文报告并运行测试。

```bash
./run_all.sh
```

在新的空目录从数据下载开始重跑全流程，保持本次正式实验封存。第二个参数可以指定任意新的空目录。使用当前项目已安装的环境时无需再次安装。

```bash
./run_all.sh --reproduce ../usedcar-reproduction
```

新机器需要 CPython 3.12、C++17 编译工具链和 curl。macOS 安装 Xcode Command Line Tools 后，在有源码和锁文件的项目目录运行以下命令。也可将 PYTHON_BASE 设为 Python 3.12 的绝对路径。安装 tree-again 时 pip 会构建原生扩展。第一次运行需要网络以获取 PyPI 包、CSV、数据字典和 OpenML 对照文件。锁文件对应 macOS arm64 实验环境。

```bash
PYTHON_BASE=python3.12 ./run_all.sh --reproduce ../usedcar-clean-run
```

只复核数据、搜索历史和配置选择时，可在新目录运行开发阶段。此模式结束于 P3。

```bash
./run_all.sh --development-only ../usedcar-development
```

数据下载链接及 SHA-256 在 src/data_audit.py 和 reports/cleaning_log.json。如需离线运行，可预先将三个校验匹配的文件放入 data/raw/，然后在该项目目录运行 ./run_all.sh。已安装的其他解释器可通过环境变量 PYTHON 指定，需包含 requirements.txt 的锁定版本。若只拷贝了源码，应在新工作目录运行，或使用上面的独立目录命令。

## 数据与复现约定

- 全部实验使用同一个有标签 CSV。OpenML 文件仅用于逐行核验。按完整购车日取最接近 60%、80% 的累计行数边界。训练窗内的中位数、类别表、独热列、候选程序和 MDT 二值化边界都独立拟合。
- 本地 EFE-inspired 搜索预算为 30 个程序，3 个扩展窗口，复杂度代价为每项 0.002。训练折的中位数、词表和编码列序在 configs/inner_preprocessing.json。搜索中断时可重新运行 src.efe_search，数据、实现和依赖签名相符时从逐候选检查点恢复。可从 features/candidates/ 载入任意候选的 build_feature_program()，以训练 NUM 白名单列 fit，随后对同列的任何子集 transform。
- MDT 使用 tree-again 0.1.2 的 MDTChain、WeightedSeparable 和真实 defer 叶。黑盒与对应 XGBoost 对照共享模型。官方模型返回离散类别，本实验按到达直接决策叶的训练样本估计风险分数，以便统一计算 AP。全部阶段规则、风险和阈值随模型保存。
- 六组都在配置冻结后评估测试窗。测试收据保留配置、模型输入、推理代码及输出签名。当前目录重复执行会读取冻结预测。独立复现目录会产生自己的运行记录。
- 数据文件和虚拟环境默认不纳入 Git。结果 CSV 中的车号为测试窗内的匿名行号。相应的 PurchDate、阈值、阶段、完整比较条件、风险分数和预测均可对应查询。

已在独立 Python 环境从头复现至配置冻结，六个模型文件的 SHA-256、三折搜索结果、验证指标和路由规则均一致。[复现核验](reports/reproduction_check.json)

## 回放单车路径

以下例子从本地测试分段载入一辆匿名车，用已保存的 E3 预处理和模型重放。模型无需标签即可推理。

```bash
bash -c 'source runtime.sh; "$PYTHON" -m src.replay V02842 --model E3'
```

## 方法来源

[EFE 论文](https://arxiv.org/abs/2607.01548) · [EFE-Tab 作者代码](https://github.com/egetaga/EFE/tree/main/EFE-Tab) · [MDT 论文](https://arxiv.org/abs/2606.30995) · [MDT 作者实现](https://github.com/zakk-h/MDT) · [竞赛数据](https://www.kaggle.com/competitions/DontGetKicked/data) · [OpenML 版本](https://www.openml.org/d/41162)

