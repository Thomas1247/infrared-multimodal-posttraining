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

## 为什么这个项目有竞争力

这个项目的优势不只是“训练了一个模型”，而是建立了一套完整的后训练基础设施：

- 不是单点实验，而是从数据、训练、评测到分析的闭环平台
- 不是只做分类，而是同时建模类别、遮挡与定位任务
- 不是只做 SFT，而是采用 LoRA + GRPO 的阶段化优化路线
- 不是只看单一指标，而是提供多维评测和误差分析能力
- 不是一次性结果，而是支持模型横向对比和持续迭代

## 建议公开上传的内容

建议保留以下内容作为公开仓库核心：

- `README.md`
- `pyproject.toml`
- `src/`
- `scripts/`
- `offline_runner/`
- `grpo_stage/`
- `tests/`
- `docs/post_training_project_intro.md`
- `docs/github_publish_checklist.md`
- `docs/competition_form_answers.md`

建议不要上传：

- `artifacts/`
- `.tmp/`、`.tmp_tests/`、`.pytest_cache/`
- 大体积中间结果、模型权重、LoRA/GRPO adapter
- 历史实验 notebook
- 私人说明文档、导出后的 docx

## 快速开始

### 1. 安装

```bash
cd infrared_vl_eval_platform
python -m pip install -e .[dev]
```

### 2. 构造数据

```bash
python scripts/prepare_dataset.py \
  --source-dir ../car \
  --source-dir ../pk \
  --source-dir ../SUV \
  --output-dir ./artifacts/prepared
```

### 3. 监督微调

```bash
python scripts/train_lora.py \
  --train-file ./artifacts/prepared/train.jsonl \
  --val-file ./artifacts/prepared/val.jsonl \
  --model-name Qwen/Qwen2.5-VL-7B-Instruct \
  --output-dir ./artifacts/lora_out \
  --max-steps 100
```

### 4. 推理与评测

```bash
python scripts/infer.py \
  --model-name ./artifacts/merged_model \
  --input-jsonl ./artifacts/prepared/test.jsonl \
  --output-file ./artifacts/predictions/test_predictions.jsonl

python scripts/evaluate.py \
  --ground-truth ./artifacts/prepared/test.jsonl \
  --predictions ./artifacts/predictions/test_predictions.jsonl \
  --output-dir ./artifacts/reports
```

## 相关说明文档

- [post_training_project_intro.md](F:/大模型/AI大模型工程师/3、进阶篇/4-多模态大模型项目实战/infrared_vl_eval_platform/docs/post_training_project_intro.md)
- [github_publish_checklist.md](F:/大模型/AI大模型工程师/3、进阶篇/4-多模态大模型项目实战/infrared_vl_eval_platform/docs/github_publish_checklist.md)
- [competition_form_answers.md](F:/大模型/AI大模型工程师/3、进阶篇/4-多模态大模型项目实战/infrared_vl_eval_platform/docs/competition_form_answers.md)

## 衍生方向

这个项目本身聚焦于“模型能力构建与评测”。  
在此基础上，你还可以继续往下游做系统化落地，比如：

- 任务型智能体
- 多视角协同分析
- 可交互的业务分析系统
- 面向真实场景的模型工具链集成

也就是说，这个仓库不仅是一个训练项目，也是一套可持续扩展的能力底座。
