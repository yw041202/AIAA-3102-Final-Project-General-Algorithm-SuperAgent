# DeBERTa 整合发布验收（2026-12-01）

基于 main `2039341` 接入统一 D 接口及 A 的可选配置，未修改 B/C 源码。验收使用人工小数据和随机初始化的微型 DeBERTa，不使用教师数据或付费 LLM。

- Windows CPU：A/B/C/D 回归 **242 项通过**，显式提供 B/C 路径、CatBoost 和固定 ResNet18/EfficientNet-B0 权重；没有因为缺少可选依赖而跳过新旧候选。
- Linux RTX 4090：DeBERTa 五项整合检查及 C 子进程清理检查 **6 项通过**。
- 两个平台分别运行独立示例：真实 C 进程训练、保存、复制模型，移走初始权重和 train/val 文件后，在新 C 进程对无标签输入独立预测成功。
- A 的离线脚本规划器完成发现→训练→读取指标→锁定选择→导出→预测，稳定 ID 和 source_experiment_id 对应；没有调用真实 LLM，因此不作为课程自主运行成绩。
- 独立核算验证指标；确认真实骨干权重更新；校验保存前后预测、交换概率对称性、损坏文件拒绝、重复目录/输出保护、CSV 与 B 两条输入路径。
- 修复重载时精度变化：GPU 默认使用保存时验证的精度和 batch size，不再把 fp32 候选自动改成 bf16；CPU 使用 fp32。
- wheel 构建与隔离目标目录安装成功，官方校验目录随包安装，安装包/源码/Linux 训练产物的引擎指纹一致。已用本地真实官方 small 权重验证全部 5 个初始化文件的校验值。

证据：[Windows 回归](evidence/text-pair-publication-tests.xml)、[Linux GPU](evidence/text-pair-linux-tests.xml)、[发布摘要](evidence/text-pair-publication.json)。接入前的三次教师 train/val 微调成绩单独见 TEXT_PAIR_RESULTS.md，不与本次生成数据验收混淆。

## 已有 C 的 Windows 限制

首次全套回归复现已有 `partc/tests/test_code_executor.py::test_child_process_group_cleaned_up` 在 Windows 上失败；本次未修改 C。Windows 最终回归显式排除此项，其余 242 项全部通过；同一测试在 Linux GPU 实例上通过。GPU 部署使用已验收的 Linux 环境。若团队在 Windows 运行会启动后代进程的长任务，仍需 C 修复并复验整个进程树的超时清理。

Windows 复现环境先安装 TEXT_PAIR.md 的依赖及既有 CatBoost/torchvision 扩展，保持 numpy==1.26.4（绘图库依赖需按团队锁文件约束）。设置 PYTHONPATH、PARTB_ROOT、PARTC_ROOT、VISION_WEIGHTS_ROOT 后运行：

```bash
python -m pytest partd/tests parta/tests partb/tests partc/tests -k "not test_child_process_group_cleaned_up" --basetemp /new/short/path -q
python partd/examples/text_pair_demo.py --output /new/short/demo
```

Linux GPU 环境补跑上述被排除项及 DeBERTa 整合测试；正式发布任务需另外通过最终 Agent 的完整自主运行，不复用本次随机微型模型作性能答案。
