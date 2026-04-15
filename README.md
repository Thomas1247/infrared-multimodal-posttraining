# 红外目标理解后训练与评测平台

一个面向红外目标识别、遮挡判断与目标定位任务的多模态后训练项目。  
项目基于 `Qwen2.5-VL` 构建，从数据解析、指令样本生成、LoRA 监督微调，到 GRPO 强化学习优化、自动评测、误差分析和模型横向对比，形成完整闭环。

## 项目概述

红外场景下的目标分析具有信息稀疏、遮挡严重、定位难度高等特点。  
本项目围绕红外目标理解任务，设计并实现了一套可持续迭代的后训练与评测平台，目标是让视觉语言模型不仅能够识别目标类别，还能够判断遮挡状态、输出结构化定位结果，并通过统一指标体系持续优化模型效果。

项目重点解决的问题包括：

- 红外图像中目标类别识别稳定性不足
- 遮挡场景下的目标理解与判断困难
- 纯生成式输出难以统一比较、量化评测和持续优化
- 单一训练阶段难以兼顾格式稳定性与定位质量

## 核心能力

- 支持从 YOLO 标注和红外图像目录自动构造多模态训练样本
- 支持类别识别、遮挡判断、目标定位等多任务指令数据生成
- 支持基于 `Qwen2.5-VL` 的 LoRA 监督微调
- 支持基于 LoRA Adapter 的 GRPO 强化学习优化
- 支持自动评测、误差分析、排行榜生成和 Markdown 报告输出
- 支持不同训练阶段与不同模型版本的统一对比

## 技术路线

### 1. 数据解析与样本构造

项目首先从红外图像和 YOLO 标注出发，将原始样本解析成统一数据结构，并扩展成多任务训练记录：

- `describe`
- `classify_occlusion`
- `localize`

关键代码：

- [dataset.py](F:/大模型/AI大模型工程师/3、进阶篇/4-多模态大模型项目实战/infrared_vl_eval_platform/src/infrared_vl_eval_platform/dataset.py)
- [prompts.py](F:/大模型/AI大模型工程师/3、进阶篇/4-多模态大模型项目实战/infrared_vl_eval_platform/src/infrared_vl_eval_platform/prompts.py)

### 2. 第一阶段：LoRA 监督微调

第一阶段主要解决两个问题：

- 让模型先学会稳定输出结构化结果
- 让模型掌握基本的类别识别、遮挡判断和粗定位能力

这一阶段的典型入口包括：

- [scripts/train_lora.py](F:/大模型/AI大模型工程师/3、进阶篇/4-多模态大模型项目实战/infrared_vl_eval_platform/scripts/train_lora.py)
- [offline_runner/run_all.py](F:/大模型/AI大模型工程师/3、进阶篇/4-多模态大模型项目实战/infrared_vl_eval_platform/offline_runner/run_all.py)

### 3. 第二阶段：GRPO 强化学习优化

在 LoRA 阶段的基础上，继续通过 GRPO 强化学习优化：

- 输出可解析性
- 类别和遮挡判断质量
- 边界框定位质量
- 复杂样本下的稳健性

这一阶段的关键模块包括：

- [grpo_stage/train_grpo.py](F:/大模型/AI大模型工程师/3、进阶篇/4-多模态大模型项目实战/infrared_vl_eval_platform/grpo_stage/train_grpo.py)
- [grpo_stage/rewards.py](F:/大模型/AI大模型工程师/3、进阶篇/4-多模态大模型项目实战/infrared_vl_eval_platform/grpo_stage/rewards.py)
- [grpo_stage/evaluate_adapter.py](F:/大模型/AI大模型工程师/3、进阶篇/4-多模态大模型项目实战/infrared_vl_eval_platform/grpo_stage/evaluate_adapter.py)

### 4. 自动评测与误差分析

项目没有停留在“跑通训练”，而是进一步建立了完整评测和分析体系，支持：

- 分类准确率
- 遮挡判断准确率
- 粗定位分数
- IoU 质量
- 综合评分
- 错误类型统计
- 模型排行榜对比

关键代码：

- [evaluation.py](F:/大模型/AI大模型工程师/3、进阶篇/4-多模态大模型项目实战/infrared_vl_eval_platform/src/infrared_vl_eval_platform/evaluation.py)
- [error_analysis.py](F:/大模型/AI大模型工程师/3、进阶篇/4-多模态大模型项目实战/infrared_vl_eval_platform/src/infrared_vl_eval_platform/error_analysis.py)
- [benchmark.py](F:/大模型/AI大模型工程师/3、进阶篇/4-多模态大模型项目实战/infrared_vl_eval_platform/src/infrared_vl_eval_platform/benchmark.py)
- [scripts/evaluate_model_suite.py](F:/大模型/AI大模型工程师/3、进阶篇/4-多模态大模型项目实战/infrared_vl_eval_platform/scripts/evaluate_model_suite.py)

## 项目结构

```text
infrared_vl_eval_platform/
├─ README.md
├─ pyproject.toml
├─ src/infrared_vl_eval_platform/
│  ├─ dataset.py
│  ├─ prompts.py
│  ├─ evaluation.py
│  ├─ error_analysis.py
│  ├─ benchmark.py
│  └─ aux_losses.py
├─ scripts/
│  ├─ prepare_dataset.py
│  ├─ train_lora.py
│  ├─ infer.py
│  ├─ evaluate.py
│  └─ evaluate_model_suite.py
├─ offline_runner/
│  ├─ run_all.py
│  ├─ pipeline.py
│  ├─ configs.py
│  └─ variants.py
├─ grpo_stage/
│  ├─ train_grpo.py
│  ├─ rewards.py
│  ├─ common.py
│  └─ evaluate_adapter.py
├─ tests/
└─ docs/
```
