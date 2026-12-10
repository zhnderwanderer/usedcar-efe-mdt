"""Generate both Chinese reports from archived tables and frozen configuration."""
import json
import pandas as pd
import yaml
from .common import ROOT,CFG,REP,RES,MOD,status
from .feature_program import FORMULAS

def table(df,columns,labels):
    return df.loc[:,columns].rename(columns=dict(zip(columns,labels))).to_markdown(index=False,floatfmt=".4f",missingval="—")

def main():
    conf=yaml.safe_load((CFG/"final.yaml").read_text())
    stats=pd.read_csv(RES/"test_metrics.csv").set_index("id",drop=False)
    pairs=pd.read_csv(RES/"paired_comparisons.csv")
    splits=json.loads((CFG/"splits.json").read_text())["outer"]
    h=pd.read_csv(RES/"efe_search_history.csv")
    short=pd.DataFrame(json.loads((RES/"efe_top3.json").read_text()))
    stages=pd.read_csv(RES/"stage_summary.csv")
    grid=pd.read_csv(RES/"validation_tradeoff.csv")
    cases=pd.read_csv(RES/"cases.csv")
    rules={k:json.loads((REP/f"tree_rules_{k}.json").read_text()) for k in ("original","efe")}
    rate=pairs[pairs.metric=="tree_coverage"].iloc[0]
    ap=pairs[(pairs.metric=="ap")&(pairs.original=="B3")].iloc[0]
    b,e=stats.loc["B3"],stats.loc["E3"]
    found=conf["feature_freeze"]
    leaves=[(g,i+1,len(tree),max(len(leaf["conditions"]) for leaf in tree)) for g,chain in rules.items() for i,tree in enumerate(chain)]
    positive=int(e.tp+e.fn)
    N=int(e.n)
    tree_counts=stages.loc[stages.stage=="tree1"].set_index("id").n
    net_tree=int(tree_counts["E3"]-tree_counts["B3"])
    summary=(f"在 {N:,} 辆按时间留出的测试车上，加入冻结特征后，MDT 的浅树覆盖率由 {b.tree_coverage:.2%} 升至 {e.tree_coverage:.2%}，"
             f"净增加 {net_tree} 辆。"
             f"覆盖率差为 {rate.delta*100:+.2f} 个百分点（按购车日配对的 95% 区间 {rate.ci_low*100:+.2f} 至 {rate.ci_high*100:+.2f}）。"
             f"AP 从 {b.ap:.4f} 变为 {e.ap:.4f}，差值 {ap.delta:+.4f}（95% 区间 {ap.ci_low:+.4f} 至 {ap.ci_high:+.4f}）。"
             f"两组分别找出 {int(b.tp)} 和 {int(e.tp)} 笔不良采购，坏车召回由 {b.recall:.2%} 变为 {e.recall:.2%}。")
    metrics_table=table(stats,["id","ap","roc_auc","recall","precision","f1","balanced_accuracy","precision_top10"],
                       ["组别","AP","ROC-AUC","坏车召回","坏车精确率","F1","平衡准确率","前 10% 命中率"])
    comparison_table=table(pairs,["original","evolved","metric","delta","ci_low","ci_high"],["原始","加入特征","指标","差值","95% 下界","95% 上界"])
    (REP/"final_results.md").write_text(f"""# 正式测试结果

{summary}

{metrics_table}

B1、B2、B3 依次为原始输入的 CART、XGBoost、MDT。E1、E2、E3 分别加入同一个冻结特征。各组正类阈值在同一验证窗上按 F1 选定。

{comparison_table}

[完整报告与案例](../report/课程设计报告.md) · [逐车分数](../results/test_predictions.csv) · [分阶段结果](../results/stage_summary.csv) · [冻结配置](../configs/final.yaml)
""")
    periods=pd.DataFrame(splits).T.rename_axis("split").reset_index()
    stage_lines=[]
    for row in stages.itertuples():
        if row.n:
            stage_lines.append([row.id,row.stage,str(row.n),f"{row.fraction:.2%}",f"{row.bad_rate:.2%}",f"{row.error_rate:.2%}"])
        else:
            stage_lines.append([row.id,row.stage,"0","0.00%","—","—"])
    stage_table=pd.DataFrame(stage_lines,columns=["模型","终止阶段","车辆数","占比","其中坏车率","最终误判率"]).to_markdown(index=False)
    history=short.copy()
    history["names"]=[" + ".join(v) or "Identity" for v in history.names]
    evolution_table=table(history,["candidate_id","names","inner_score","validation_ap"],["候选","新增特征","内层惩罚后得分","外层验证 AP"])
    vals=grid[(grid.eta==0)|(grid.eta==conf["chosen_eta"])].sort_values(["id","eta"])
    devtable=table(vals,["id","eta","fallback_rate","ap","roc_auc","recall"],["组别","转交代价","回退率","AP","ROC-AUC","召回"])
    case_view=cases.copy()
    for col in ["VehicleAge","VehOdo","VehBCost"]:
        if (case_view[col]%1==0).all(): case_view[col]=case_view[col].astype(int)
    case_table=table(case_view,["case_id","role","VehicleAge","VehOdo","VehBCost","mileage_age_load","truth","B1_prediction","E1_prediction","E3_prediction"],
                     ["车辆","取例条件","车龄","里程（英里）","成本（美元）","组合特征","实际","B1","E1","E3"])
    c0=cases[cases.role=="CART 直接判对"].iloc[0]
    c1=cases[cases.role=="加入特征后 CART 决策改变"].iloc[0]
    c2=cases[cases.role=="CART 漏报、MDT 转交后判对"].iloc[0]
    c3=cases[cases.role=="加入特征后 MDT 路由改变"].iloc[0]
    testlog=(REP/"logs/tests.log")
    tests=testlog.read_text().strip().splitlines()[-1] if testlog.exists() else "见测试运行日志"
    report=f"""# 基于进化特征工程与多阶段决策树的二手车采购风险预测

## 摘要

{summary}本次实验支持“浅树能多处理一小部分采购”的判断。区间包含轻微的 AP 损失，且事前没有规定业务可接受的损失界限，因此无法据此确认风险识别等效。单独使用原始特征的 XGBoost 在六组中 AP 最高，为 {stats.loc['B2','ap']:.4f}。

## 1　研究问题与使用场景

美国二手车商家买下拍卖车辆后，部分采购会因机械、产权或其他问题成为可避免的不良采购。本文在交易刚完成时对采购记录评分，以供商家复核。此时成交成本和收购时点的市场估价已经可用。浅树能给复核人员一条清楚的规则，XGBoost 能为其余车辆提供更细的风险排序。研究问题是，在同一回退模型和转交代价下，增加少量可解释特征能否扩大浅树覆盖，同时保持风险识别能力。

## 2　数据、预测时点与划分

有标签 CSV 含 72,983 行、34 列，正类 8,976 笔，占 12.30%。数据字典将 IsBadBuy 定义为可避免的不良采购。OpenML 41162 v1 与 CSV 的全部日期和标签按行一致，OpenML 省略流水号，并缺失了 CSV 中有值的 68 条成交成本。本实验全程使用同一份 CSV，数据校验值与逐列差异均有归档。[数据审计](../reports/data_audit.md) · [字段字典与可用性](../reports/field_availability.csv)

输入含 8 个数值字段、12 个类别字段。原始拼写 MMRAcquisitonRetailCleanPrice 表示收购时点、较好车况的零售估价。当前日估价、买家编号、保修报价等被拦截。PRIMEUNIT 和 AUCGUART 各缺失 95.32%。全行重复 0 条，同日同款且里程、年份和成本相同的近重复记录共 18 行；缺少车辆身份凭据，保留不同采购流水。数值字段在训练折内以中位数填补，保留缺失标志。类别按训练折词表合并低频项并独热编码。零收购估价保留并在比值分母设置下限。[缺失表](../reports/missingness.csv) · [清洗日志](../reports/cleaning_log.json)

{table(periods,["split","start","end","n","positive","rate"],["集合","起始日","结束日","车辆数","坏车数","坏车率"])}

以累计行数确定接近 60% / 20% / 20% 的完整日期边界。训练窗再切为四个时间块，前一块训练、下一块验证，然后向前扩展，共三个验证折。外层验证用于选择前三程序之一、共同转交代价及六组的报警阈值。正式测试使用最后一段的 {positive:,} 个正例。[外层与内层边界](../configs/splits.json)

## 3　基础模型与评价

CART 最大深度 3，叶子至少 50 辆。XGBoost 使用 180 棵深度 4 的树，学习率 0.06，行列采样率均为 1。两者均以购车时点可用的相同输入拟合。正类比例约为八分之一，本文采用 sklearn 的 average_precision_score，以召回增量对各段精确率加权。ROC-AUC 衡量随机抽取一对正负例时的排序能力。

每组在验证集上最大化坏车 F1 选择报警阈值，并列时取较小阈值。阈值冻结后计算测试召回、精确率、F1、平衡准确率与混淆矩阵。前 10% 命中率按分数降序取前 ceil(0.1N) 辆，分数相同时保留预先固定的日期、流水号排序。浅树有大量同分车辆，这一指标会受同分顺序影响。

## 4　特征搜索与转交方法

```mermaid
flowchart LR
  A[成交时已知的字段] --> B[训练折填补与类别编码]
  A --> C[训练内三折搜索组合特征]
  C --> D[验证窗冻结一个程序]
  B --> E[训练浅树与黑盒]
  D --> E
  E --> F[第一棵 MDT 树]
  F -->|直接决策| I[叶子风险分数]
  F -->|转交| G[下一棵树或 XGBoost]
  G --> H[冻结阈值复核]
  I --> H
```

**EFE-inspired 搜索。** 借用 EFE 的程序化变换和“评价反馈决定下一代”机制。Codex 写入有限算子库，后续使用确定性增删、替换和组合。固定浅 CART 为评价器，适应度等于三折平均 AP 减去 0.002 × 新增数。共 {len(h)} 个程序，每个最多 5 项，四代预算为 8、8、8、6。训练期先选适应度前三，再比较验证 AP。Identity 的内层 AP 为 {h.iloc[0].mean_ap:.4f}。有 {int((h.score_mean<h.iloc[0].score_mean).sum())} 个候选适应度低于 Identity，失败候选 {h.error.notna().sum()} 个。[EFE 论文](https://arxiv.org/abs/2607.01548) · [作者评价器与接口](https://github.com/egetaga/EFE/tree/main/EFE-Tab) · [含每折指标的搜索历史](../results/efe_search_history.csv)

{evolution_table}

冻结的 `mileage_age_load = log1p(VehOdo) × (VehicleAge + 1)` 压缩里程尺度，并允许同一树分支同时按车龄和里程分组。另一个入围公式 `cost_per_year = VehBCost / (VehicleAge + 1)` 反映成本相对车龄的差异。两式组合在内层的惩罚后得分最高，验证集选择了里程与车龄的单项程序 {found['candidate_id']}。最终程序来自初始种群，本实验无法把它相对 Identity 的变化单独归因于后续变异。[冻结代码](../features/best_program.py) · [公式与原字段映射](../reports/evolved_features.md)

![训练内的全部候选及历史最佳分数](../figures/efe_search.png)

**官方 MDT。** 采用 tree-again {conf['tree_again']} 的 MDTChain、top_down 与 WeightedSeparable。训练集上用 32 棵深度 2 的提升树提议二值分割点，每级深度预算 3，最大 2 级，以对应 B2 或 E2 的 XGBoost 硬分类反馈学习直接决策叶和转交叶。保留作者的路径和提前停止规则。两组均尝试第二级，因剩余转交样本数没有缩小而提前停止，实际都是一棵深度 {leaves[0][3]}、{leaves[0][2]} 个叶子的转交树。[MDT 论文](https://arxiv.org/abs/2606.30995) · [作者实现](https://github.com/zakk-h/MDT)

**连续风险分数。** 官方分类接口给出离散类别。为计算 AP，直接决策叶的分数取到达该叶的训练正例数加 0.5，再除以训练样本数加 1。转交样本直接使用对应 XGBoost 的概率。逐车记录同时保存官方硬分类和验证阈值产生的最终报警，两者用途不同。导出的规则在训练和验证窗逐行核对官方硬类别与转交掩码。推理只对被转交车辆调用黑盒。

## 5　实验设计与验证结果

B1、B2、B3 分别使用清洗输入训练 CART、XGBoost、MDT。E1、E2、E3 在相同输入上增加同一个冻结特征。每对比较共享时间窗、种子 42、模型容量。MDT 扫描 5 个转交代价，在两组共用一个代价的约束下，选择两组验证回退率到参考目标 35% 的最大绝对距离最小者，并列时比较平均 AP，再取较小代价。35% 是实验设定，实际可达性由学到的叶子决定。

{devtable}

代价为 0 时全部交给 XGBoost；其余四个代价在各自组内产生相同结果。选中共同代价 {conf['chosen_eta']}，两组验证回退率约 4%，均未接近预设的 35%。图中虚线只连接实测工作点，中间位置没有单独观测。[全部验证配置](../results/validation_tradeoff.csv)

![两个验证工作点上的回退率与分类质量](../figures/validation_tradeoff.png)

## 6　正式测试结果

{metrics_table}

原始 XGBoost 的前 10% 命中率为 {stats.loc['B2','precision_top10']:.2%}，全测试窗坏车率为 {e.positive_rate:.2%}。浅 CART 加入特征后召回从 {stats.loc['B1','recall']:.2%} 升至 {stats.loc['E1','recall']:.2%}，精确率从 {stats.loc['B1','precision']:.2%} 降至 {stats.loc['E1','precision']:.2%}。同一特征对三个模型的作用并不一致。[六组完整指标、阈值与混淆矩阵](../results/test_metrics.csv)

![测试集 PR 与 ROC](../figures/test_pr_roc.png)

![六组混淆矩阵，数字为辆数和实际类别内占比](../figures/test_confusion.png)

### 6.1　转交比例与识别能力

{stage_table}

E3 平均每车调用 {e.avg_model_calls:.3f} 个模型，浅树内平均比较 {e.avg_tree_node_checks:.3f} 次。B3 对应 {b.avg_model_calls:.3f} 和 {b.avg_tree_node_checks:.3f} 次；模型调用计数中一次 XGBoost 推理计 1 次，内部 180 棵树的判断不计入浅树比较数。第二级车辆数为零，该阶段的坏车率、误判率无分母。E3 直接决策车辆中仍有 {stages[(stages.id=='E3')&(stages.stage=='tree1')].iloc[0].bad_rate:.2%} 为真实不良采购。直接叶分数相同，限制了高覆盖配置的风险排序能力。[阶段汇总](../results/stage_summary.csv) · [逐车路由与规则](../results/route_records_test.csv)

### 6.2　配对统计

{comparison_table}

差值均为 E 减 B。对测试窗 {int(rate.groups)} 个购车日有放回抽样，同一天的全部交易一起进入重采样，两组使用相同权重。{int(rate.replicates)} 次有效重采样，空类跳过 {int(rate.skipped)} 次，区间取 2.5% 与 97.5% 分位数。覆盖率差可与 0 区分；MDT 的 AP 差区间跨 0。区间以这次训练和模型选择为条件，未包含重新训练或未来市场漂移的波动。[配对比较](../results/paired_comparisons.csv)

## 7　匿名车辆、规则与误差

在时间顺序测试表中，每种预设类型取第一辆尚未展示的车。下面展示取例条件，检查单车完整字段、分数和四组路径可打开案例 CSV。[逐例明细](../results/cases.csv)

{case_table}

- **组合特征如何改变浅树。** {c0.case_id} 的车龄 {c0.VehicleAge:.0f} 年、里程 {c0.VehOdo:,.0f} 英里，组合值 {c0.mileage_age_load:.2f}，E1 给出 {c0.E1_score:.2%} 的分数，实际为普通采购。{c1.case_id} 的车龄 {c1.VehicleAge:.0f} 年、里程 {c1.VehOdo:,.0f} 英里，组合值 {c1.mileage_age_load:.2f}。在轮型已知的分支，它越过 E1 的 89.96 分割点，分数升至 {c1.E1_score:.2%} 并触发报警，实际为普通采购。较老的车即使里程较低，也可因车龄项进入不同叶子。
- **一次转交找回的正例。** {c2.case_id} 的收购时拍卖均价为 {c2.MMRAcquisitionAuctionAveragePrice:,.0f} 美元，高于 E3 树的 15,577.50 美元分割点。该车由 XGBoost 给出 {c2.E3_score:.2%}，达到报警阈值 {e.threshold:.2%}，与不良采购标签一致。B1 给出的分数为 {c2.B1_score:.2%}，漏报了这辆车。
- **一次节省的回退。** {c3.case_id} 的收购零售均价为 {c3.MMRAcquisitionRetailAveragePrice:,.0f} 美元，B3 在此处转交；收购拍卖均价为 {c3.MMRAcquisitionAuctionAveragePrice:,.0f} 美元且轮型已知，E3 直接放行，实际为普通采购。冻结组合值没有出现在 E3 的显式分裂条件中，两个训练输入下的转交树选取了不同的估价字段。仅凭这次对照无法确定变化的单一机制。

![E3 真实树，高亮为匿名车辆实际路径](../figures/mdt_case.png)

![E1 浅 CART 的全部分裂与决策叶](../figures/cart_efe.png)

## 8　讨论与结论

{summary}如果目标是优先找全不良采购，E3 在 {positive:,} 个正例中漏掉 {int(e.fn):,} 笔，同期 B2 漏掉 {int(stats.loc['B2','fn']):,} 笔。高覆盖率只说明很多车辆能由浅树作出判断。采购复核是否可以接受这样的漏报率，还需要损失金额、复核成本和容量约束。

数据来自 2009—2010 年美国拍卖业务，标签涉及可避免的商业不良采购。事故认定、个人购车亏损和其他市场的风险需要各自的标签与验证。轮型缺失出现在显著分支上，可能与录入流程有关，业务机制和跨时期稳定性尚待确认。部分字段的时点依据仅来自字典；本次使用单次时间切分、单个随机种子，也没有独立比较随机搜索或对变异算子作因果归因。五次代价试验只覆盖了两种转交行为，结果不能外推到任意回退预算。

## 复现与材料

项目入口为 `./run_all.sh`；从头在新目录复现可执行 `./run_all.sh --reproduce ../usedcar-reproduction`。环境为 Python {conf['python']} 与 tree-again {conf['tree_again']}。当前自动化测试结果为 `{tests}`。模型文件含输入处理器和冻结阈值，任意匿名车的推理路线可由 `src.replay` 重放。[运行说明](../README.md) · [冻结配置](../configs/final.yaml) · [单次正式评估收据](../results/test_receipt.json) · [运行记录](../STATUS.md)
"""
    (ROOT/"report/课程设计报告.md").write_text(report)
    status("P5","中文课程报告、六类图、环境锁、结果表和复现说明已生成。")

if __name__=="__main__":
    main()

