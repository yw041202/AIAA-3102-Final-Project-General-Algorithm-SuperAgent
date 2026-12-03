# 模型族探索策略：2026-12-01 完整实跑结果

> 本页和证据文件记录推送前的实验验收快照；`github_pushed=false` 保留原始记录含义，当前发布状态以 GitHub PR 为准。

本轮使用 DeepSeek-V4.1-Flash、增强摘要、seed=42、最多 10 次规划调用；前最多 6 轮覆盖模型族，之后按验证集反馈细调。搜索过程中没有人工调整候选或参数，也没有以测试集成绩选模。

| 任务 | 最终模型 | 验证 accuracy | 测试 accuracy | 测试样本数 | LLM 调用 | 本轮课程口径费用 |
|---|---|---:|---:|---:|---:|---:|
| coupon | LightGBM（单成员） | 75.4680% | 77.5719% | 2537 | 10 | ¥0.110491 |
| headlines | DeBERTa-base | 78.1915% | 75.3094% | 3232 | 10 | ¥0.069016 |

本轮共 20 次 LLM 调用，课程口径费用合计 ¥0.179507；不含 GPU 服务费用。历史账本按任务合并，保留原有记录，未重复计入本轮调用。

## 验证集附加指标

| 任务 | Balanced accuracy | Macro F1 | Macro precision | Macro recall |
|---|---:|---:|---:|---:|
| coupon | 74.4216% | 74.6622% | 75.1790% | 74.4216% |
| headlines | 78.1870% | 78.1826% | 78.1797% | 78.1870% |

以上附加指标来自验证集；测试集表格中的分数是最终 accuracy。

## 每轮实验与模型族覆盖

### coupon

成功训练 8 次，记录失败实验 2 次；停止原因：`max_steps`。选中 `experiment_008`。

| 实验 | 模型 | 状态 | 验证 accuracy |
|---|---|---|---:|
| experiment_001 | logistic_regression | success | 66.3054% |
| experiment_002 | random_forest | success | 74.7291% |
| experiment_003 | catboost | success | 74.5813% |
| experiment_004 | tabular_ensemble/lightgbm | success | 75.3695% |
| experiment_005 | tabular_ensemble/xgboost | error | — |
| experiment_006 | tabular_ensemble/xgboost | error | — |
| experiment_007 | tabular_ensemble/lightgbm | success | 74.8768% |
| experiment_008 | tabular_ensemble/lightgbm | success | 75.4680% |
| experiment_009 | tabular_ensemble/lightgbm+lightgbm | success | 75.4187% |
| experiment_010 | tabular_ensemble/lightgbm | success | 74.5813% |

成功覆盖：bagged_trees, encoded_non_tree, lightgbm, native_or_classic_boosting。

最终模型参数：

```json
{
  "name": "tabular_ensemble",
  "params": {
    "threshold": 0.5,
    "members": [
      {
        "candidate": {
          "algorithm": "lightgbm",
          "encoding": "native",
          "params": {
            "n_estimators": 700,
            "learning_rate": 0.03,
            "num_leaves": 127,
            "min_child_samples": 10,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_lambda": 1.0,
            "n_jobs": 4
          },
          "rules": {
            "numeric_columns": [
              "temperature",
              "has_children",
              "toCoupon_GEQ5min",
              "toCoupon_GEQ15min",
              "toCoupon_GEQ25min",
              "direction_same",
              "direction_opp"
            ]
          }
        },
        "seed": 42,
        "weight": 1
      }
    ]
  }
}
```

### headlines

成功训练 8 次，记录失败实验 2 次；停止原因：`max_steps`。选中 `experiment_006`。

| 实验 | 模型 | 状态 | 验证 accuracy |
|---|---|---|---:|
| experiment_001 | — | error | — |
| experiment_002 | logistic_regression | error | — |
| experiment_003 | deberta_pair/small | success | 73.1915% |
| experiment_004 | deberta_pair/base | success | 76.7021% |
| experiment_005 | logistic_regression | success | 67.6596% |
| experiment_006 | deberta_pair/base | success | 78.1915% |
| experiment_007 | deberta_pair/base | success | 77.4468% |
| experiment_008 | deberta_pair/base | success | 77.4468% |
| experiment_009 | deberta_pair/base | success | 77.8723% |
| experiment_010 | deberta_pair/base | success | 75.7447% |

成功覆盖：pretrained_text/base, pretrained_text/small, sparse_text。

最终模型参数：

```json
{
  "name": "deberta_pair",
  "params": {
    "size": "base",
    "epochs": 4,
    "batch_size": 8,
    "eval_batch_size": 16,
    "gradient_accumulation": 2,
    "learning_rate": 1.5e-05,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "max_length": 96,
    "patience": 2,
    "swap_augmentation": true,
    "symmetric_prediction": true,
    "precision": "fp16",
    "gradient_checkpointing": false
  }
}
```

## 结果解释与未解决问题

- Coupon 本轮测试 77.5719%，上一轮 legacy 搜索为 75.6405%，提升约 1.93 个百分点。本轮选择的是单个 LightGBM，不是 D 的完整 16 成员参考集成。
- Headlines 本轮测试 75.3094%，上一轮 legacy 十轮搜索（SVM）测试 67.6361%，提升约 7.67 个百分点。本轮实际训练了 small 和 base，不再仅探索稀疏文本分类器。78.1915% 是验证成绩，不能表述为测试成绩。单次运行的变化不等于稳定的因果收益。
- Coupon 的 XGBoost 两次子进程异常退出（3221226505，无 stderr）；独立小样本 fit 也异常，具体根因尚未确定。该族明确标记为 failure-limited，未冒充成功覆盖。
- Headlines 第 1 次规划返回无效 JSON；第 2 次 LR 请求的 feature_scaling=null 被 D 拒绝，随后成功修正。失败调用也保留在费用账本中。
- 两个最终模型都经 C 独立重新加载并预测，CSV 与对应原始输出逐字节相同。这验证保存/加载的一致性，不代表重新训练得到相同结果；LLM 决策与 GPU 数值计算仍可能使重跑结果变化。
- 当前结果属于本地集成验收（official_result=false），没有提交或推送 GitHub。GPU 实例按用户要求保留。

## 证据与复现

- 逐轮决策、执行结果、选模记录、最终测试评价和 CSV：`review-evidence/coverage-live-20261201/{coupon,headlines}/`。
- 独立预测证明：`coupon-proof.json`、`headlines-proof.json`；预算合并检查：`verification.json`、`ledger-merged.json`。
- 最终模型归档保存在本地忽略目录 `runs/coverage-live-dec1/{coupon,headlines}/model.zip`，不加入 Git。校验值见对应 model-checksum.json。
- 本轮未更改生产代码；此前同源码的 106 项回归测试通过记录位于 `review-evidence/exploration-20261201/verification.json`。

源码指纹：`b0e56aa0fcc5324bed0384aa46ffbe9f50c43c890bd0f29648aa76718bba08a5`。
