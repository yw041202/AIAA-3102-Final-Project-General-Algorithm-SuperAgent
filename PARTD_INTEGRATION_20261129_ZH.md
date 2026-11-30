# PR #2 → PR #3：D 扩展整合与验收

日期：2026-11-29。以 PR #3 的 `adcd608` 为基础，在独立工作树依次引入 D 的 `d4d0a5d`、`0f01a2f`，保留原作者信息，再完成 A 接入、环境锁定、离线回归和真实自主运行。本轮经用户授权发布至 PR #3，不自动合并任何 PR。

## D 工具链验收

D 的生产源码指纹与 PR #2 发布版本完全一致：`b41420d36369065b6fba94edea8f88bc12308818b97a18bf4287f406c0dc4db5`。D 目录中额外保留 PR #3 原有的 7 行旧模型环境测试适配：Python 3.12.4 的历史 fixture 在团队 3.11.5 环境下应拒绝加载，未放宽生产版本或哈希校验。

- 团队独立环境：Windows、CPython **3.11.5**，环境检查和 `pip check` 通过。
- D 完整测试：**69 passed，0 failed / errors / skipped，354.76 秒**，包含真实冻结视觉流水线。
- D 的生成数据示例：CatBoost、HGB、联合文本 LinearSVC 均通过真实 C 子进程训练、保存与独立预测；新预测根目录无标签、无训练文件，预测与保存前一致。
- 两份官方视觉权重经过完整 SHA-256 核验，仅用于技术验收；权重二进制未上传。
- D 工具链验收不调用付费 LLM，不使用老师 test 数据。

[PR #2 的技术批准记录](https://github.com/yw041202/AIAA-3102-Final-Project-General-Algorithm-SuperAgent/pull/2#pullrequestreview-6102718469)对应原提交 `0f01a2f`，说明了测试适配与验收边界。PR #2 保持未合并。该批准不代表外部预训练视觉权重已获课程允许。

## A 接入内容

1. **能力发现与配置契约**：从 D 的 `capabilities` 读取模态、候选、参数和限制。保留 LR/RF，接入线性/RBF SVM、ComplementNB、MLP、Gradient Boosting、表格原生 CatBoost/HGB。未安装 CatBoost 时不向规划器提供该候选。
2. **预处理约束**：原生类别模型显式使用 `encoding=native` 和 `numeric_columns`；文本支持 `word_char`、`char_weight`，禁止该组合再附带 `ngram_range`；NB 拒绝有负值的 difference/standard/SVD 组合。非法结构仍提供具体反馈，不自动猜测修复。
3. **实验反馈**：将 D 的拟合/收敛信息、警告、失败阶段、耗时和图像缓存命中送回下一轮；规划历史有长度限制，完整响应仍保存在 results/。预算、主指标、数据路径、种子和任务身份仍不由 LLM 修改。
4. **可选图像流程**：需显式提供部署端 `vision` 配置及已安装后端、两份校验通过的权重；缺失时在付费规划前失败。LLM 只选择冻结骨干、分类头和变换，不生成本机路径。原图直接交给 D，A 按 D 返回的目录复制模型，统一 predict 自动识别普通/图像产物。
5. **保留自主运行边界**：max_steps=6、patience=3、客户端零自动重试、持久预算、失败记录、验证集选型和选型后最终测试规则均保留。没有按任务名选手写解法。

图像默认未启用。示例配置为 [image.example.json](parta/configs/image.example.json)，实际路径由部署者填写。外部预训练权重是否可用于正式课程结果仍待老师澄清；本轮没有把图像技术验收列为正式任务成绩。

## 环境与离线集成结果

基础锁保留原 **35** 个包版本，增加 **11** 个 CatBoost 相关依赖，共 **46** 个；单独的 `requirements-vision.lock` 固定 **9** 个 CPU 视觉依赖。没有更改原有 NumPy、scikit-learn、pandas、SciPy 等版本。安装与检查命令见 [ENVIRONMENT.md](ENVIRONMENT.md)。

新增 A 回归 **20 项**，覆盖能力过滤、错误预处理组合、各新候选通过 A/C/D 的真实训练预测、SVM 无概率失败后校准恢复、图像显式配置、缓存复用及完整导出。

全套 **238 passed，0 failed / errors / skipped，449.57 秒**。相比旧版本的 184 项，同时纳入了 D 的扩展测试和 A 的新增测试。测试使用假 API key 和独立输出目录。生成图像的 A 闭环中，缓存先未命中再命中，自动选型后产生 9 条无标签输入预测；其规划器是离线测试替身，不能冒充真实 LLM 的图像自主实验。

```powershell
$env:PARTB_ROOT = (Resolve-Path partb).Path
$env:PARTC_ROOT = (Resolve-Path partc).Path
$env:VISION_WEIGHTS_ROOT = (Resolve-Path runs/vision-weights).Path
.\.venv\Scripts\python.exe -m pytest parta/tests partb/tests partc/tests partd/tests --import-mode=importlib --basetemp=runs/tests -q -o addopts=
```

测试目录会由 pytest 清理，不能指向真实实验或账本目录。原始测试 XML、环境清单、D 示例结果、生成图像闭环摘要位于 [验收证据](review-evidence/partd-integration-20261129)。

## 同一源码的两个真实课程任务运行

本轮源码指纹：`5b1edd0750a53d505487877e38729e270c8014f05052d8eb9bffd7e5f098997e`。测试通过后固定源码，使用学校 API `DeepSeek-V4.1-Flash`，以新 run_id `integration29` 串行运行两任务。保留各自 task_id 和原 `runs/released/budget/ledger.json`；运行期间未修改代码或人工决定下一候选。

| 任务 | 自主过程与选型 | 验证 accuracy | 最终 test accuracy | 预测数 | 本轮调用与费用 |
|---|---|---:|---:|---:|---:|
| Coupon | 5 轮，4 次成功；首轮数据准备失败后自动恢复，最终选择 experiment_002 / HGB，按 patience 停止 | 75.7143% | 76.6259% | 2537 | 5 次 / ¥0.031481 |
| Headlines | 6 轮全部成功；最终选择 experiment_006 / 联合词字符 difference + LR，到达 max_steps | 69.7872% | 67.0173% | 3232 | 6 次 / ¥0.028938 |

模型选择只依据验证集。两任务均先锁定 selection、保存并预测，再一次性计算最终 test accuracy；没有基于测试分数追加调参。两份最终模型均在独立进程重新加载，预测 CSV 与原结果逐字节一致。

两任务结果由同一版本完整自主运行产生，但仍标记 `official_result=false`，供组员验收与后续最终版本确认。历史运行保留原指纹；若后续再改变影响执行的代码/配置，应按课程要求重新完整运行，不能将旧分数改标为新版。单次运行不能证明统计意义上的提升。

## 费用与可重放证据

本轮新增 **11 次已结算调用，¥0.060419**，没有新增不确定预留。失败候选所需的规划调用也已计费。

| 本地任务账本 | 当前累计已结算 | 历史不确定预留 |
|---|---:|---:|
| Coupon | ¥0.050726 | ¥0.014576 |
| Headlines | ¥0.053795 | ¥0.010817 |

历史条目逐字段保持不变。新调用按 call ID 与原始日志一一对应，以记录中的课程价格映射独立重算 token 费用一致。连通性测试的单独账本不计入此表；B 另报的 3 次、¥0.003537 仍待原始日志核验，未虚构记录或并入本地账本。

```powershell
.\.venv\Scripts\python.exe review-evidence/partd-integration-20261129/verify_ledger.py
```

证据目录包括：前后账本、核验脚本与结果、两任务完整决策/请求/结果/执行日志、模型 ZIP、预测、独立预测核验、测试 XML 和 SHA-256 清单。模型 ZIP 解压后，可按 Part A README 的独立预测命令复核，原始老师数据与 API key 未加入提交。

## 交叉验收与 PR 处理

- **B**：复核原生类别、联合文本及图像原图输入约定，检查 train-only 拟合、标签/ID 顺序与无标签预测。
- **C**：复核 46 个基础/9 个可选依赖、权重部署、执行反馈、既有预算预留和本轮 11 次费用。
- **D**：复核 A 对 capabilities、合法请求、警告/失败反馈及两类产物的调用，并独立加载新模型比对预测哈希。

PR #3 已包含 D 的两个增量及本轮 A 接入，不需要再次复制 D 目录。PR #2 的技术批准与 PR #3 的整体批准是两项不同验收；待全组决定最终合并路径后，再协调已被纳入的 PR #2，避免重复引入。此轮不自动合并或关闭任何 PR。

AI 使用：本轮集成、代码、测试和说明由 Codex 辅助完成，组员仍需理解实现并将此纳入共同 AI 使用声明。
