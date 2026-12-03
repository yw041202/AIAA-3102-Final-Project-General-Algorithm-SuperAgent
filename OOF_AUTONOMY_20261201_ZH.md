# 完整表格集成与 OOF 自主调度：实现及实验结果

> 本文及证据保留推送前的验收快照；“未推送”与 `github_pushed=false` 描述验收时状态，后续发布状态以 PR #6 为准。

实施与验收跨越 2026-12-01–02；目录及 run ID 保留任务启动日标识。修改目前仅在本地 `feat/tabular-oof-autonomy` 分支，尚未提交或推送 GitHub。

## 实现范围

- 统一 A→C→D 入口支持最多 16 个展开成员、最多 8 种候选配置、5 个部署预设种子；紧凑 groups 自动展开并保留组权重。规则契约包含目标编码、分组子模型、序数/交叉/条件/聚合特征。
- A 在模型族覆盖之后安排固定多种子与五折学习式融合机会；必需阶段在成功或两次已执行尝试后解除要求，之后仍可自主提出同类实验。LLM 选择候选、规则、参数及融合方式；D 不在请求内部自动筛选验证集最佳组合。
- OOF 的等权评估、非负权重和 Logistic Stacking 使用共同训练折；相同原始特征行不跨折，每折重新拟合完整处理流程。最终全量训练的候选/种子与 OOF 列一一对应。阈值固定 0.5。元模型训练拟合分数不冒充无偏 CV。
- 新增按内容/源码/依赖/种子/折划分校验的 OOF 和完整基模型缓存；损坏或不完整缓存拒绝加载。训练账本逐次预留全局/分组分类器拟合，失败或中断不返还；目标编码内部统计不算分类器拟合，元模型拟合另记。
- Coupon 配置 14 次规划调用、最多前 6 轮模型族覆盖、patience=5、800 次 raw-tabular 分类器拟合/运行、400 次/实验、4 CPU 线程和 1800 秒单实验超时。学校 API 累计 ¥20/任务账本保持不变。
- 未硬编码 Coupon 的参考方案，没有把固定方案或历史测试分数输入规划器。没有推送 GitHub。

## 固定 16 成员方案：统一接口验收

验证 accuracy **77.1921%**；16 成员、5 种 seed，实际 26 次全局/分组分类器拟合。独立重载及旧参考产物对比：ID/标签一致，最大概率差 0。仅使用 train/validation，付费 LLM 调用 0。

这证明新接口能完整表达并执行 D 的参考方案；它不是自主 Agent 成绩，也没有重新声称或测量该固定方案的测试 78.64%。

## 完整自主 Coupon 运行

| 项目 | 结果 |
|---|---|
| run ID | `oof_dec1_coupon` |
| 最终模型 | `tabular_ensemble`，1 个成员 |
| 验证 accuracy | 75.4680% |
| 最终测试 accuracy | 77.3749%（2537 条） |
| 相比前一轮测试 77.5719% | -0.1971 个百分点 |
| LLM 调用 / 课程费用 | 11 / ¥0.142020 |
| 停止原因 | `patience` |
| 成功训练 / 无效方案拒绝 | 9 / 2 |

模型只按验证主指标选出，锁定后评测测试集。独立 C 进程重载预测 CSV 与原输出逐字节一致。测试分数是本次实测，不是保证每次重跑的成绩；未用测试成绩重选或补跑搜索。

本次证明自主调度已打通，**未证明准确率提高**。两次五折 simplex 融合的验证准确率为 75.4187% 和 75.2217%，均未超过单 LightGBM 的 75.4680%；最强融合在 2,030 条验证样本上少预测正确 1 条。模型选择因此符合既定规则。LLM 没有自主选择 16 成员方案：本轮最多展开 5 个成员；16 成员能力另由固定接口验收证明。

虽然本轮与上一轮的验证 accuracy 相同，选中的 LightGBM 参数并不相同：本轮为 600 棵树、31 个叶节点、学习率 0.05、空 numeric_columns；上一轮为 700 棵树、127 个叶节点、学习率 0.03、显式 7 个数值列。因此，两轮测试预测和分数可以不同。独立重载一致性只比较同一已保存模型的两次预测，不表示新一轮 Agent 与旧一轮预测相同。

两次拒绝都发生在训练前：第 7 次调用包含未支持的特征规则，第 11 次调用带有顶层 `note` 字段。它们仍计入付费调用和错误记录。两次 OOF 的 LightGBM 种子预测相关系数约 0.985，显示本轮增加种子的差异较小；这只是本次候选的诊断，不能推断所有强集成都无效。

资源口径：41 次是 raw-tabular 账本中的全局/分组分类器拟合；另有 4 次常规模型基线拟合和 2 次融合元模型拟合，分别见实验反馈。启动时的合成数据健康探测不属于课程数据训练。课程费用 ¥0.142020 仅对应本轮 11 次 LLM 调用，累计账本保留此前消费。

验证附加指标：balanced_accuracy=74.3804%, f1_macro=74.6344%, precision_macro=75.2062%, recall_macro=74.3804%。

自主阶段与训练计数：

```json
{
  "enabled": true,
  "required_stage": null,
  "successful": [
    "multiseed",
    "oof_fusion"
  ],
  "attempts": {
    "multiseed": 2,
    "oof_fusion": 2
  },
  "training_budget": {
    "classifier_fit_calls": 41,
    "completed": 41,
    "limit": 800
  },
  "skip_reasons": {},
  "failure_limited": [],
  "instruction": "When required_stage is set, propose a raw tabular experiment satisfying it; no stop. multiseed: fixed fusion, >=2 allowed seeds for at least one identical candidate. oof_fusion: >=2 distinct candidate specifications, fusion method simplex/logistic with five common folds. Choose members from validation feedback, OOF diversity and resource budget; no predetermined winner."
}
```

| 实验 | 模型/融合 | 成员 | 验证 accuracy | 状态 |
|---|---|---:|---:|---|
| experiment_001 | random_forest/fixed | — | 74.7291% | success |
| experiment_002 | logistic_regression/fixed | — | 66.3054% | success |
| experiment_003 | catboost/fixed | — | 73.1034% | success |
| experiment_004 | tabular_ensemble/fixed | 1 | 75.4680% | success |
| experiment_005 | tabular_ensemble/fixed | 5 | 75.2217% | success |
| experiment_006 | tabular_ensemble/simplex | 4 | 75.4187% | success |
| experiment_007 | rejected/fixed | — | — | error |
| experiment_008 | tabular_ensemble/fixed | 3 | 75.0246% | success |
| experiment_009 | tabular_ensemble/simplex | 3 | 75.2217% | success |
| experiment_010 | hist_gradient_boosting/fixed | — | 75.3695% | success |
| experiment_011 | rejected/fixed | — | — | error |

最终参数：

```json
{
  "name": "tabular_ensemble",
  "params": {
    "members": [
      {
        "candidate": {
          "algorithm": "lightgbm",
          "encoding": "native",
          "params": {
            "n_estimators": 600,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 20,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_lambda": 1.0,
            "n_jobs": 4
          },
          "rules": {
            "numeric_columns": []
          }
        },
        "seed": 42,
        "weight": 1
      }
    ],
    "threshold": 0.5
  }
}
```

## 验证与边界

- 最终源码 A/D 跨平台检查汇总：207 项，失败/错误/跳过均为 0。初次 198 通过、6 项因视觉权重路径未配置而跳过的 XML 也保留；最终 Windows 检查带已有官方视觉权重，明确不执行两个不稳定的 XGBoost 检查；这两项在 Linux 补测。混合 Windows 进程原生退出的记录保留，不把它算作通过。一次补测的路径选择器未生效，仍触发 XGBoost；最终改用已验证的选择清单，明确选中 205/207 项，本机排除的两项由 Linux 覆盖。依赖锁检查与 pip check 通过。
- 首轮实现的 21 项测试与后续扩展测试均保留；最终回归包含真实 C 自主阶段检查、OOF 对齐、缓存/预算/种子/权重边界和既有文本、图像流程。未重新训练完整 Headlines/DeBERTa 课程任务。
- XGBoost 在本机先通过部分诊断，随后再次在独立/混合进程中以 3221226505 退出，根因未确定。没有伪称修复，也没有降级依赖。本轮 Windows 自主运行在配置中明确禁用 XGBoost；两个相关检查在同源码、同版本 XGBoost 的 Linux 环境补测。
- 训练缓存和模型权重保留在本地 runs/oof-dec1 与 runs/released，不加入证据目录；目录只包含元数据、调用/执行记录、预测与核验。
- 累计 API 账本保留历史条目，仅追加本轮记录；费用不含云 GPU 或电费。此次新实验使用本机 CPU。
- 工程验收仍标记 official_result=false，待团队确认最终提交版本。

源码 SHA-256：`aa009ac4f6dedc93a7f0b9bbe17e8fc60b40a510508bc25b9e8cbed7b71d1e23`。完整证据：[验收目录](review-evidence/oof-autonomy-20261201/README.md)。
