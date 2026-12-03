# 原始表格候选与融合工具

本工具扩展 D 的 CPU 候选范围：LightGBM、CatBoost、XGBoost、ExtraTrees，支持显式特征规则、训练内交叉拟合统计、分组模型、种子平均、概率平均和 OOF 融合。当前仅支持标签为 0/1 的二分类。

原独立 `partd.tabular` 入口保留。统一 `tabular_pipeline` 适配器现支持完整固定集成、多种子和 OOF 融合；A 通过 train/predict 调用 `tabular_ensemble`，包装产物包含 tabular_adapter.json，支持主指标与附加指标、B 的预测输入及源码校验。纯独立入口生成的旧包仍须使用独立入口预测。初次整合历史见根目录 INTEGRATION_20261201_ZH.md；当前配置见 [A 的 OOF 调度说明](../parta/README.md#full-tabular-ensembles-and-oof-scheduling)。

## 安装与发现

Python 3.10–3.12；开发验收为 Python 3.12.4。先安装 D，再安装可选依赖：

```bash
python -m pip install -e ./partd
python -m pip install -r partd/requirements-tabular.txt
python -m partd.tabular capabilities
```

四类模型都可用 CPU，不需视觉权重、GPU 或付费 LLM。候选依赖按需导入；保存的产物会校验实际使用的依赖版本、模型文件和本子包源码。

## 单候选请求

```json
{
  "schema_version": 1,
  "data": {
    "source": "partb",
    "config_path": "/absolute/path/config.json",
    "data_root": "/absolute/path/raw_data",
    "partb_root": "/absolute/path/repository/partb",
    "preprocess_options": {}
  },
  "candidate": {
    "algorithm": "lightgbm",
    "encoding": "native",
    "rules": {"numeric_columns": ["amount"]},
    "params": {"n_estimators": 700, "num_leaves": 31, "n_jobs": 4}
  },
  "seeds": [42, 17, 123],
  "output_dir": "/new/absolute/path/experiment"
}
```

所有列名和规则来自请求，代码不按数据集名称查找模型或答案。相对路径按请求 JSON 所在目录解析。数值列必须明确声明；CSV 文本不会被自动猜作数值。CatBoost 使用 `encoding=catboost`（默认）；XGBoost/ExtraTrees 当前只支持 `encoding=onehot`；LightGBM 支持 onehot/native。原始类别、缺失值和未知类别的处理状态一起保存。额外的数值序列映射、类别交叉、条件取值、频次、聚合与求和规则见 `features.py`；它们必须由调用者按列语义显式构造。

B 的 `DataModule.load_development()` 只读取 train/val。`preprocess_options` 必须为空，B 交原始帧，D 在每个训练折拟合专用特征与编码，避免先全量编码再交叉验证。也可使用 `data.source=tabular_csv`，显式提供 `train_csv`、`validation_csv`、`feature_columns`、`target_column`、`id_column`；不接受 test 路径。

```bash
python -m partd.tabular train --request /absolute/path/request.json
python -m partd.tabular predict --artifact /absolute/path/experiment --input /absolute/path/unlabeled.csv --output /new/path/predictions.csv
```

预测 CSV 需 `sample_id` 和清单中的原始特征列；标签列不读取。输出保留 ID 与行顺序，包含 prediction/probability_0/probability_1。模型和预处理只加载、不拟合；不需要训练文件、B 配置或 B 包。产物只可从可信来源加载；源码/版本校验用于复现一致性，不能把 joblib 当作安全交换格式。

## 交叉验证与融合

Python API：`fit_candidate(X_train, y_train, spec, seed)` 返回包含特征处理的完整模型。每个验证折必须重新调用它；不能先在完整数据上拟合词表、频次或目标统计。

`ProbabilityEnsemble(models, weights, threshold)` 对概率平均；`fit_blend(oof, y, method, strength)` 提供等权、非负且和为 1 的权重、或正则化 Logistic Stacking。OOF 矩阵必须只由训练折外预测生成，列对应同一批候选、行与标签严格对齐。Stacking 使用概率的 logit。禁止拿基模型训练内预测训练元模型，也不能用测试标签学习权重、阈值或选型。

`training_oof(X, y, spec, n_splits=5, seed=42, split_seed=61203)` 位于 `partd.tabular.cv`，保证每折重新拟合完整特征处理，相同原始特征行不跨折。这个分组不等于已知真实用户身份。

A 也可在 train 请求中用 `plan` 替换 `candidate/seeds`，指定 `{"members": [{"candidate": {...}, "seed": 42, "weight": 0.5}, ...], "threshold": 0.5}`。D 逐个训练并保存固定融合，不自行挑成员、权重或阈值。每个成员的 candidate 结构与单候选相同。

拟合过权重/阈值后的 OOF 分数不是无偏泛化估计。要报告完整 Stacking 的交叉验证性能，需外层验证、内层生成 OOF；本地研究仅将其作为训练阶段拟合，另用开发验证集比较。最终模型选择仍由 A 完成；`save_bundle` 可保存固定的融合对象，`load_bundle` 与新入口独立预测。

`target_columns` 启用训练内五折 TargetEncoder，训练使用 fit_transform，预测使用 transform。`specialist` 可配置 group_column、weight、min_rows、local_params，未见过的分组回退到全局模型。分组语义由请求提供，不硬编码任务名。默认不启用这两项。

## B/C 真实验收示例

```bash
python partd/examples/tabular_demo.py --output /new/path/tabular-demo --algorithm catboost
```

示例生成自己的小数据，通过 B 读取原始帧、C 新进程训练、保存，再移走原训练/验证文件，通过第二个 C 新进程对无标签输入预测。检查 ID、标签和概率一致。可将算法改为其他三种。示例需要同仓库的 B/C 及其依赖，但模型训练不调用 LLM。

## 按角色对接

- **A：** 统一适配器返回 `event=partd.result`；将主/附加指标、artifact、错误、时长和训练预算送回规划器。先运行 capabilities 再生成合法列规则；不要将开发最优配置变成按任务名查表的答案。当前 A 可规划最多 16 个展开成员、5 个预设种子，以及训练 OOF 的等权/非负权重/Logistic Stacking。D 只执行该次显式计划，不在内部替 A 挑验证集最优组合。原 benchmark 保留为独立开发复现工具。
- **B：** 提供未经编码的原始帧、固定列顺序、标签与唯一且跨 split 不重叠的 ID；`preprocess_options={}`。如需 B 读取预测 NPY 或其他格式，调用 `load_prediction()` 后将原始特征与 ID 写入本入口的预测 CSV；不能先把类别变成数值编码再走原始规则。
- **C：** 安装 requirements-tabular.txt，统一 Python/依赖并重新训练产物；通过 `tabular_worker.py` 的 `train/predict` 参数调用 PythonExecutor。工作环境的 PYTHONPATH 指向仓库 `partd/src`，使用绝对路径并保留 stdout/stderr 与执行日志。设置合适的 CPU 线程、候选数、种子数和超时；本地规模不能代表其他任务耗时。模型训练不需要 API key。

团队最终冻结后，按同一版本重新完成完整自主运行，先选模型后最终评价。开发验证和单独固定模型的测试结果均不能代替老师要求的自主运行证据。

## 开发实验复现

本次优惠券开发的显式候选计划与结果放在 `partd/evidence/tabular-20261201/`，不含原始数据、标签、逐行预测、模型二进制或凭证。`reference-request.json` 是原固定参考方案的请求模板，需替换输入和输出路径；它只作为已发布任务的开发复现示例，不是按任务名自动选择模型的规则。

完整有限搜索可通过下列通用实验驱动复现。`development.json` 提供上文的 `data` 字段；搜索计划显式给出候选，任何列规则必须与自己的数据匹配。

```bash
python partd/examples/tabular_benchmark.py --development /path/development.json --plan partd/evidence/tabular-20261201/search-plan.json --output /new/path/benchmark
```

驱动先按训练三折选每类候选，再做共同五折 OOF 和多种子完整训练，最后在开发验证集比较预先声明的少量组合，保存可加载方案。该脚本是可重复的开发实验，不是正式 Agent 的自主规划流程，也不访问测试集。
