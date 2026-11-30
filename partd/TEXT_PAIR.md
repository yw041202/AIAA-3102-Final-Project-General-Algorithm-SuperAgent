# DeBERTa 有序文本对候选

`deberta_pair` 已接入统一的 `train`、`predict`、`capabilities` 和 C 执行器。当前支持**恰好两列有序原文、标签为 0/1、1 表示第一条更优、主指标为 accuracy**的偏好分类；不按课程任务或数据集名称分派。普通单文本分类、多分类不使用此候选。

## 数据、请求与调用

参考 [完整请求](examples/text_pair_request.json)。调用与其他 D 候选相同：

```bash
python partd/run_partd.py train --request /deployment/request.json
python partd/run_partd.py predict --artifact /returned/model --data-root /deployment/data --partb-root /deployment/repository/partb --output /deployment/predictions.csv
```

训练只调用 B 的 `load_development()`，保留 feature_columns 的 A/B 顺序、原文、标签及稳定 ID，不调用 TF-IDF。预测只调用 `load_prediction()`，不读取目标列。也支持原始 CSV 交接：

```json
{
  "source": "text_pair_csv",
  "train_csv": "/deployment/train.csv",
  "validation_csv": "/deployment/val.csv",
  "text_columns": ["text_A", "text_B"],
  "target_column": "label",
  "id_column": "sample_id"
}
```

CSV 模式设置 `preprocessing="text_pair"`；B 模式设置 `preprocessing="partb"`，`data.preprocess_options={}`。路径以请求文件所在目录为基准；传给 C 的命令行路径用绝对路径。训练和验证要求不同文件、0/1 两类、无相同的无序文本对；提供 ID 时不得跨划分重叠。重复实验 ID 或预测输出会报错，不覆盖旧记录。

## 候选参数与选择归属

`model={"name":"deberta_pair","params":{...}}`。可选 `size=small/base`、学习率、epochs、batch_size、eval_batch_size、gradient_accumulation、weight_decay、warmup_ratio、max_length、patience、swap_augmentation、symmetric_prediction、precision、gradient_checkpointing。默认最多 4 轮、学习率 2e-5、长度 128、microbatch 8、累积 4、早停 2 轮；这些是初始候选参数，不是按任务名预选的最终答案。

- 交换增强只扩充训练集：交换两列并将 y 改为 1-y。记录原始与扩充后的行数。
- 对称预测使用 `(p(1|A,B)+1-p(1|B,A))/2`，阈值固定 0.5；推理约需两次前向计算。
- 每轮按验证 accuracy 选择 checkpoint，同分按较低 log loss；其他 D 指标可作为 additional 返回。当前不支持其他主指标的 checkpoint 选择。
- 一个请求只训练一个候选。A 根据 `primary_metric` 自主比较候选、停止和选择最终模型，使用 `artifact.directory` 导出。
- 不读取测试标签，不用测试分数指导搜索。正式成绩须来自最终整合 Agent 的完整自主运行。

## 环境、权重与成本

Python 3.10–3.12；先安装部署对应的 PyTorch 2.6.0，再安装可选依赖。团队基础依赖文件不变。此扩展需要 Transformers 4.51.3 / Tokenizers 0.21.1；其余固定项见 [requirements-deberta.txt](requirements-deberta.txt)。CPU 与 CUDA 构建二选一：

```bash
# CPU 验收或预测环境
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
# GPU 训练环境改用：
# python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r partd/requirements-deberta.txt
```

通过 C 在相同解释器中运行 worker。真实微调建议 CUDA；默认 `deberta.require_cuda=true`，未提供 GPU 时返回明确错误。显式设 false 可允许 CPU；已保存模型预测自动支持 CPU。没有自动远程 SSH 调度：A/C 必须在部署好的执行环境运行，或由 C 外部安排 GPU worker。GPU 空闲不代表停止计费。

在正式自主运行之前下载通用初始化权重，训练及预测阶段强制离线本地加载：

```bash
python partd/run_partd.py text-pair-fetch --size small --weights-root /deployment/weights
python partd/run_partd.py text-pair-fetch --size base --weights-root /deployment/weights
```

官网无法访问时，可显式增加 `--endpoint https://hf-mirror.com`。无论哪个端点，均与仓库中独立保存的官方 Git blob/LFS 校验值比较，不信任镜像自己提供的校验值。官方目录见 [official_sources.json](src/partd/text_pair/official_sources.json)。固定来源：

| 模型 | 官方仓库 | 固定 revision |
| --- | --- | --- |
| small | https://huggingface.co/microsoft/deberta-v3-small | a36c739020e01763fe789b4b85e2df55d6180012 |
| base | https://huggingface.co/microsoft/deberta-v3-base | 8ccc9b6f36199bec6961081d44eb72fb3f7353f3 |

通用预训练权重随后在训练集上全量微调，验证集只用于评估、早停和 checkpoint 选择。使用 Transformers 的 DeBERTa-v2 实现加载 DeBERTa-v3 是正常兼容关系。初始化 `.bin` 使用 torch>=2.6、weights_only=True、trust_remote_code=False；输出保存 safetensors。

## A 的可选启用

本次包含 A 的最小配置/能力发现/请求传递适配；未设置 `deberta` 的原任务配置不会提供此候选。启动配置增加：

```json
"deberta": {
  "weights_root": "/deployment/weights",
  "pairwise_preference": true,
  "require_cuda": true,
  "threads": 4,
  "max_wall_minutes": 180
}
```

`execution_timeout` 至少为训练时间限制秒数加 120，例如上例使用 11400。LLM 只选择模型参数，不生成路径。A 在规划前检查两列文本/accuracy 契约、可选依赖、CUDA 要求和至少一套已校验权重，仅提供可用的 size。缺少条件时记录 unavailable_models；其他候选继续可用。权重或依赖不是在 LLM 规划过程中临时下载。

## 保存、重载与验收

`artifact.directory` 内含 `text_pair.json`（统一适配元信息）、`artifact.json`（引擎清单）、完整 checkpoint/tokenizer、环境、数据 hash 和训练记录。B 模式另存 task_config.json 及 B 源码指纹。复制整个返回目录即可迁移；预测不需要初始化权重、训练 CSV 或旧请求路径。

统一 `predict --input unlabeled.csv` 也可预测原始 CSV；列名及可选 ID 列来自保存状态。默认只输出 sample_id/prediction；加 `--include-probabilities` 输出 probability_0/1。保留输入 ID 和顺序。GPU 默认沿用保存时验证的 batch size 与精度，避免将显式 fp32 候选在重载后悄悄切到 bf16；CPU 使用 fp32。跨硬件/精度仍可能存在数值差异，接近 0.5 时应检查标签一致性。加载检查源码指纹及文件校验值，不重新拟合。仓库里的随机微型模型验收可离线运行：

```bash
python partd/examples/text_pair_demo.py --output /new/path/pair-acceptance
```

该示例生成独立人工 train/val 和无标签预测数据，训练真实微型 DeBERTa，通过 C 的新进程预测，并移走训练/验证与初始权重以证明无依赖。`fixture_only=true` 只用于此类程序验收，A 的 live 运行拒绝它，不能作为 accuracy 实验。

之前独立开发包的源码指纹与本次整合版本不同；本次没有修改或重新标记旧成品模型的指纹。正式运行应使用本版本重新训练，不能绕过校验直接挪用旧模型。原始 78.19% 只是候选开发证据，详见 [实验摘要](TEXT_PAIR_RESULTS.md)。
