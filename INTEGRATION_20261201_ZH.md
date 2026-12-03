# 12 月 1 日整合记录（本地工作中，未推送）

> 本页保留首次整合验收时的状态和旧策略成绩，文中的“未推送”指该验收时点。当前提交包含后续 [A 模型族探索改进](A_EXPLORATION_20261201_ZH.md)；最新完整自主成绩以 [12 月 1 日重跑报告](COVERAGE_RESULTS_20261201_ZH.md) 为准。

## 合并来源

- Update_B：`56de4c0`，字段诊断、文本风格特征、Flash/Pro 对比与逐笔账本。
- PR #4 / feat/partd-deberta：`976e66d`，有序二分类文本对 DeBERTa 候选。
- PR #5 / feat/partd-tabular-ensemble：`f7afbb6`，原始表格模型与融合工具。

本地分支 `integration/december-models-local`。仅交接文档 ABC_HANDOFF.md 有文本冲突，已保留两侧内容；两个本地合并提交用于保留分支历史，没有向 GitHub 推送。

## 接口整合与 A 优化

PR #5 的独立入口不能直接交给原 A 的导出/预测流程。新增 tabular_pipeline 适配器，将原始表格训练、附加指标、产物目录及独立预测统一为 D/C 原有契约。A 可选择 tabular_ensemble，并规划至多四个成员的固定概率融合；仅向二分类 0/1 任务开放。成员种子必须等于任务种子，阈值固定 0.5，最终选型仍由主验证指标决定。OOF/Stacking 研究工具已合并，但当前自动规划入口提供固定成员融合，不声称自主调用了 OOF 搜索驱动。

A 配置新增：

```json
{
  "summary_mode": "enhanced",
  "task_description": "Describe the task objective here",
  "label_semantics": {"0": "Meaning of label 0", "1": "Meaning of label 1"},
  "additional_metrics": ["balanced_accuracy", "f1_macro", "precision_macro", "recall_macro"]
}
```

基础模式 basic 保留 B 的开发摘要；enhanced 增加明确配置的任务目标/标签含义、训练字段 dtype 和最多三条截断训练样例（每条最多 30 列，每值 200 字符）。不加入验证/测试样例，图像不发送本地文件路径样例。真实语义来自任务说明并写入配置，不由任务名称分派分类器。

默认四项附加指标仅需分类标签，因此不会迫使 SVM 开启概率输出。roc_auc/log_loss 可显式加入 additional_metrics，但需选择满足概率/decision-score 及验证类别条件的候选；不伪造不适用指标。完整指标返回规划历史，最终选型仍按主指标进行。

发布任务配置调整到最多 10 轮、patience=5；保留 seed=42、20 元/任务累计预算、600 秒单候选执行超时。LLM 仍可提前 stop。使用 B 对比中当前更合适的 Flash；llm_model 仍可配置，未宣称 Flash 在所有任务优于 Pro。

## 环境与 DeBERTa

新增 requirements-models.lock 固定可选模型及新增传递依赖，叠加现有基础和 CPU vision 锁。未按 D 单独开发的 requirements-tabular.txt 降级团队 pandas/scipy。基础与 vision 环境校验及 pip check 已通过。

```powershell
python -m pip install -r requirements.lock
python -m pip install -r requirements-vision.lock
python -m pip install -r requirements-models.lock
python -m pip install --no-build-isolation -r requirements.txt
python scripts/check_environment.py --vision --models
python -m pip check
```

本机只有 4GB RTX 3050，现有环境是 CPU PyTorch。DeBERTa 的微型离线模型用于接口验收；完整教师数据微调仍需部署已验证的预训练权重及合适 GPU。已在用户提供的点动 RTX 4090 24GB、Ubuntu22.04/CUDA12.4 实例完成部署和验收，使用 Python3.11.5、torch2.6.0+cu124。没有部署时 A 将该候选标为不可用，不能把 CPU 回退运行描述为 DeBERTa 完整成绩。

## 费用

B 的 45 笔新凭证已逐笔核对 call ID、token、模型、计价版本与金额；按 coupon/headlines 规范任务 ID 去重并入本机累计账本（分别 21/24 笔）。保留原始来源 ID 的映射及导入前快照，未改历史费用或不确定预留。Pro 使用 B 原始比较计价版本，日期价格依据仍需团队确认；没有将其改写为 Flash 的计价版本。旧有仅汇总、没有原始凭证的费用仍不冒充已核验记录。

工作记录位于 runs/integration-dec1；最终测试与运行结果见下文。全部结果仍标记为工程验收，正式提交需团队冻结同一版本。

## 已完成的本地验收

全量 281 项：280 通过，1 项 Windows 进程树清理在受限环境失败；同项在允许终止其自建子进程的环境中单独复验通过（2.04 秒）。无跳过，保留两份 XML，不能把初次失败隐去。全量耗时约26分钟。

Coupon 完整自主运行 integration_dec1_cpu 成功，10 次 LLM 调用、¥0.112037；验证 accuracy 76.1084%，最终 test accuracy 75.6405%，2537 条预测。选中 experiment_006 的 HGB；独立重新加载模型生成 CSV 与原结果逐字节一致。成绩低于11月30日历史记录，不能宣称增强摘要/更多轮数已提升准确率。规划器没有被强制选用新候选，未因测试成绩重选或调参。

## 线上验收及最终结果

Linux GPU 上 11 项接口验收通过，覆盖新增 A 配置/表格适配、DeBERTa 微型模型、独立预测和 C 进程清理。两台机器的生产源码指纹均为 `c3bbeb38aaef8adf5925ad7d548ca99eaf7a89567764bc50cc40b407b19e801a`。

| 自主运行 | 选中模型 | 验证 accuracy | 最终 test accuracy | 本轮调用/费用 |
|---|---|---:|---:|---:|
| Coupon / integration_dec1_cpu | HGB | 76.1084% | 75.6405% | 10 / ¥0.112037 |
| Headlines / integration_dec1_gpu | 联合词字符差分 + LR | 69.7872% | 68.0074% | 3 / ¥0.016054 |

Headlines 的 GPU 配置为遵守用户一小时窗口，限定三轮、每个 DeBERTa 候选最多五分钟；公共发布配置仍为十轮。规划器有 DeBERTa-small 可用，但三次实际选择为 LR、校准 Linear SVM、LR；不能称这些测试分数为 DeBERTa 的成绩。两个自主运行均成功，独立重载预测 CSV 与原输出逐字节一致。测试分数没有用于选型或后续调参。与历史结果的比较不是单因素消融，不能据此归因增强摘要或增加轮数。

额外的 DeBERTa 验收是预先固定参数的训练/验证检查，不读取 test 标签、不替换 Agent 选择：small、两个 epoch、bf16、训练交换增强、对称预测。8301 条训练样例扩增为16602条，1038个优化步骤，约202秒；验证940条，accuracy=69.3617%、macro F1=69.3345%、ROC-AUC=0.781456、log_loss=0.560248。重载预测的ID/标签全部一致，概率最大差值0。完整验证模型压缩包保留于本地 runs/integration-dec1/deberta-validation-model.zip（约883MB），不加入 Git。

本次总计13次规划调用，课程计价¥0.128091，无新增不确定费用。云端账本已核对旧条目不变后同步回本地；Coupon累计已结算¥0.6377235、Headlines累计¥0.40802，原不确定预留仍保留。

学校 API 是校园内网服务，云实例无法直接解析/访问；本次使用只监听云端127.0.0.1的临时 SSH TLS 转发，经本机连接原学校端点，保留正常证书校验。凭证仅由本机环境变量读取、经加密 SSH 传入运行进程，没有写入代码或配置。后续云端复现需校园网络或同等受限转发；该部署适配不改变 A/C 生产代码。

证据见 [本次验收目录](review-evidence/integration-20261201/README.md)。增强摘要证据包含至多三条截断训练样例，不包含完整原始教师数据集。当前只在本地整合，未向 GitHub 提交或推送。

GPU 模型压缩包已下载，远端/本地 SHA-256 一致；临时 API 转发已关闭。按用户要求保留实例运行，不执行关机或删除；实例仍可能继续计费。

追加核对：用户随后取消一小时窗口，完成十轮 Headlines 重跑，并复验 D 的固定方案。参见 [追加运行与 PR 成绩核对](FOLLOWUP_20261201_ZH.md)，其中明确记录当前 A 的探索不足及四成员/单种子适配限制。
