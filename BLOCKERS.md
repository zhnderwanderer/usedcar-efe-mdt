# 运行记录与处理

- Kaggle 的无凭据下载请求返回 HTTP 401。使用固定 Git 提交的有标签 CSV，另以 OpenML 41162 v1 逐行核验 33 个共有字段。两者日期和标签一致，OpenML 的 68 条成交成本为空，而 CSV 保留金额。数据来源、哈希及全部字段差异见 [清洗日志](reports/cleaning_log.json)。
- EFE 使用任务书模式 B。候选种子由 Codex 编写，本地算子依据内层得分选择亲本、增删替换和组合。远程模型调用为 0 次，复现无需 API 密钥。
- macOS arm64 上 Python 3.12.16 从源码构建 tree-again 0.1.2 的 C++17 扩展成功。XGBoost 最初找不到 libomp.dylib，运行入口从 scikit-learn 的已安装 wheel 定位同一 OpenMP 运行库。imodels 导入时缺少 six，显式安装并锁定版本。基础安装、原生构建和兼容修复日志均在 [日志目录](reports/logs/)。
- 第一次保存的基线预处理类属于 Python 的 __main__ 模块，跨模块载入失败。已将其放入 src.design，使用同一训练、验证数据重新拟合并校验，发生在正式测试之前。原始错误保存在 [重试日志](reports/logs/p3-serialization-retry.log)。
- 使用官方 MDTChain 的 WeightedSeparable 分类树和外部 XGBoost 回退。作者接口提供硬标签和转交动作，本实验为 AP 增加训练叶风险分数。每个配置均验证导出的规则与官方实现的原始分类及最终转交掩码逐行相同。允许两级，第二级因 no_shrinkage 被官方训练器丢弃。五个代价设置只产生两种验证工作点。

