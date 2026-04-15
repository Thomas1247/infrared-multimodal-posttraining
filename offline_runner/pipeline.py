from __future__ import annotations

import copy
import gc
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from infrared_vl_eval_platform.aux_losses import (
    BoxRegressionHead,
    GridClassificationHead,
    box_regression_loss,
    build_box_target,
    build_grid_target,
    extract_last_hidden_state,
    grid_classification_loss,
    infer_hidden_size,
)
from infrared_vl_eval_platform.evaluation import evaluate_predictions, render_markdown_report

from offline_runner.configs import VariantSpec
from offline_runner.variants import prepare_variant_records, write_jsonl


@dataclass(frozen=True)
class RuntimeOptions:
    """离线顺序训练时用到的运行参数。"""

    base_model: str
    output_root: str
    max_steps: int
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    lora_r: int = 16
    logging_steps: int = 2
    seed: int = 42
    max_new_tokens: int = 256
    temperature: float = 0.2
    min_p: float = 0.1
    load_in_4bit: bool = True
    box_loss_weight: float = 0.5
    box_l1_weight: float = 1.0
    box_iou_weight: float = 1.0
    grid_loss_weight: float = 0.5


def clear_runtime_cache() -> None:
    """在组间切换时尽量清理显存和 Python 对象。"""

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, 'ipc_collect'):
                torch.cuda.ipc_collect()
    except ImportError:
        pass


def load_training_runtime():
    """延迟导入 GPU 训练依赖，避免测试环境被强依赖卡住。"""

    from transformers import TrainerCallback
    from unsloth import FastVisionModel, is_bf16_supported
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTConfig, SFTTrainer

    return TrainerCallback, FastVisionModel, is_bf16_supported, UnslothVisionDataCollator, SFTConfig, SFTTrainer


def build_training_example(record: dict) -> dict:
    """把 prepared 记录转换成 Unsloth 视觉对话输入。"""

    with Image.open(record['image']) as raw_image:
        image = raw_image.convert('RGB')

    messages = copy.deepcopy(record['messages'])
    for message in messages:
        for content_item in message.get('content', []):
            if content_item.get('type') == 'image':
                content_item['image'] = image
    return {'messages': messages}


class LazyVisionDataset:
    """懒加载图片，避免在数据集初始化阶段一次性读完全部图片。"""

    def __init__(self, records: list[dict]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        return build_training_example(self.records[index])


class BoxLossDataset(LazyVisionDataset):
    """在标准视觉样本之上附加 box 真值。"""

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        example = build_training_example(record)
        example['box_target'] = build_box_target(record)
        return example


class GridLossDataset(LazyVisionDataset):
    """在标准视觉样本之上附加 3x3 网格标签。"""

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        example = build_training_example(record)
        example['grid_target'] = build_grid_target(record)
        return example


def _move_batch_to_model_device(batch: dict[str, Any], model) -> dict[str, Any]:
    """把张量移动到模型所在设备。"""

    device = next(model.parameters()).device
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if hasattr(value, 'to'):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def _build_progress_callback(TrainerCallback):
    """构造一个简单的控制台日志回调。"""

    class ConsoleProgressCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            logs = logs or {}
            if not logs:
                return
            step = int(getattr(state, 'global_step', 0) or 0)
            max_steps = int(getattr(state, 'max_steps', 0) or 0)
            progress = (step / max_steps * 100.0) if max_steps else 0.0
            parts = [f'step {step}/{max_steps}', f'progress={progress:.1f}%']
            for key in ('loss', 'sft_loss', 'aux_box_loss', 'aux_grid_loss', 'grid_batch_acc', 'learning_rate', 'epoch'):
                if key not in logs:
                    continue
                value = logs[key]
                if isinstance(value, float):
                    if key == 'learning_rate':
                        parts.append(f'lr={value:.6f}')
                    else:
                        parts.append(f'{key}={value:.4f}')
                else:
                    parts.append(f'{key}={value}')
            print('[offline-runner] ' + ' '.join(parts), flush=True)

    return ConsoleProgressCallback


def _build_standard_trainer(model, tokenizer, train_dataset, val_dataset, data_collator, runtime: RuntimeOptions, output_dir: str):
    """构造 baseline / repeat-localize 使用的标准 Trainer。"""

    TrainerCallback, _, is_bf16_supported, _, SFTConfig, SFTTrainer = load_training_runtime()
    callback = _build_progress_callback(TrainerCallback)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        callbacks=[callback()],
        args=SFTConfig(
            per_device_train_batch_size=runtime.batch_size,
            gradient_accumulation_steps=runtime.gradient_accumulation_steps,
            max_steps=runtime.max_steps,
            learning_rate=runtime.learning_rate,
            warmup_steps=5,
            lr_scheduler_type='linear',
            fp16=not is_bf16_supported(),
            bf16=is_bf16_supported(),
            optim='adamw_8bit',
            weight_decay=0.01,
            output_dir=output_dir,
            logging_strategy='steps',
            logging_steps=runtime.logging_steps,
            dataset_kwargs={'skip_prepare_dataset': True},
            report_to='none',
            disable_tqdm=False,
            remove_unused_columns=False,
        ),
    )
    trainer.data_collator = data_collator
    return trainer


def _build_grid_trainer(model, tokenizer, train_dataset, val_dataset, data_collator, runtime: RuntimeOptions, output_dir: str):
    """构造 grid-loss 实验的 Trainer。"""

    TrainerCallback, _, is_bf16_supported, _, SFTConfig, SFTTrainer = load_training_runtime()
    callback = _build_progress_callback(TrainerCallback)

    class GridLossTrainer(SFTTrainer):
        def __init__(self, *args, lambda_grid: float, **kwargs):
            super().__init__(*args, **kwargs)
            self.lambda_grid = lambda_grid
            self._latest_aux_logs: dict[str, float] = {}

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            grid_labels = inputs.pop('grid_labels')
            outputs = model(**inputs, output_hidden_states=True)
            sft_loss = outputs.loss
            pooled_hidden_state = extract_last_hidden_state(outputs)
            grid_logits = model.grid_classification_head(pooled_hidden_state)
            aux_grid_loss = grid_classification_loss(grid_logits, grid_labels.to(grid_logits.device))
            predictions = grid_logits.argmax(dim=-1)
            batch_acc = (predictions == grid_labels.to(grid_logits.device)).float().mean()
            total_loss = sft_loss + self.lambda_grid * aux_grid_loss
            self._latest_aux_logs = {
                'sft_loss': float(sft_loss.detach().cpu()),
                'aux_grid_loss': float(aux_grid_loss.detach().cpu()),
                'grid_batch_acc': float(batch_acc.detach().cpu()),
            }
            if return_outputs:
                outputs.grid_logits = grid_logits.detach()
                return total_loss, outputs
            return total_loss

        def log(self, logs: dict[str, float], *args, **kwargs) -> None:
            merged_logs = dict(logs)
            merged_logs.update(self._latest_aux_logs)
            super().log(merged_logs, *args, **kwargs)

    trainer = GridLossTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        callbacks=[callback()],
        lambda_grid=runtime.grid_loss_weight,
        args=SFTConfig(
            per_device_train_batch_size=runtime.batch_size,
            gradient_accumulation_steps=runtime.gradient_accumulation_steps,
            max_steps=runtime.max_steps,
            learning_rate=runtime.learning_rate,
            warmup_steps=5,
            lr_scheduler_type='linear',
            fp16=not is_bf16_supported(),
            bf16=is_bf16_supported(),
            optim='adamw_8bit',
            weight_decay=0.01,
            output_dir=output_dir,
            logging_strategy='steps',
            logging_steps=runtime.logging_steps,
            dataset_kwargs={'skip_prepare_dataset': True},
            report_to='none',
            disable_tqdm=False,
            remove_unused_columns=False,
        ),
    )
    trainer.data_collator = data_collator
    return trainer


def _build_box_trainer(model, tokenizer, train_dataset, val_dataset, data_collator, runtime: RuntimeOptions, output_dir: str):
    """构造 box-loss 实验的 Trainer。"""

    TrainerCallback, _, is_bf16_supported, _, SFTConfig, SFTTrainer = load_training_runtime()
    callback = _build_progress_callback(TrainerCallback)

    class BoxLossTrainer(SFTTrainer):
        def __init__(self, *args, lambda_box: float, box_l1_weight: float, box_iou_weight: float, **kwargs):
            super().__init__(*args, **kwargs)
            self.lambda_box = lambda_box
            self.box_l1_weight = box_l1_weight
            self.box_iou_weight = box_iou_weight
            self._latest_aux_logs: dict[str, float] = {}

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            box_targets = inputs.pop('box_targets')
            outputs = model(**inputs, output_hidden_states=True)
            sft_loss = outputs.loss
            pooled_hidden_state = extract_last_hidden_state(outputs)
            predicted_boxes = model.box_regression_head(pooled_hidden_state)
            aux_box_loss = box_regression_loss(
                predicted_boxes,
                box_targets.to(predicted_boxes.device),
                l1_weight=self.box_l1_weight,
                iou_weight=self.box_iou_weight,
            )
            total_loss = sft_loss + self.lambda_box * aux_box_loss
            self._latest_aux_logs = {
                'sft_loss': float(sft_loss.detach().cpu()),
                'aux_box_loss': float(aux_box_loss.detach().cpu()),
            }
            if return_outputs:
                outputs.predicted_boxes = predicted_boxes.detach()
                return total_loss, outputs
            return total_loss

        def log(self, logs: dict[str, float], *args, **kwargs) -> None:
            merged_logs = dict(logs)
            merged_logs.update(self._latest_aux_logs)
            super().log(merged_logs, *args, **kwargs)

    trainer = BoxLossTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        callbacks=[callback()],
        lambda_box=runtime.box_loss_weight,
        box_l1_weight=runtime.box_l1_weight,
        box_iou_weight=runtime.box_iou_weight,
        args=SFTConfig(
            per_device_train_batch_size=runtime.batch_size,
            gradient_accumulation_steps=runtime.gradient_accumulation_steps,
            max_steps=runtime.max_steps,
            learning_rate=runtime.learning_rate,
            warmup_steps=5,
            lr_scheduler_type='linear',
            fp16=not is_bf16_supported(),
            bf16=is_bf16_supported(),
            optim='adamw_8bit',
            weight_decay=0.01,
            output_dir=output_dir,
            logging_strategy='steps',
            logging_steps=runtime.logging_steps,
            dataset_kwargs={'skip_prepare_dataset': True},
            report_to='none',
            disable_tqdm=False,
            remove_unused_columns=False,
        ),
    )
    trainer.data_collator = data_collator
    return trainer


def _build_variant_runtime_objects(variant: VariantSpec, runtime: RuntimeOptions, records: dict[str, list[dict]], output_dir: str):
    """根据实验类型构造对应的 dataset、collator 和 trainer。"""

    TrainerCallback, FastVisionModel, _, UnslothVisionDataCollator, _, _ = load_training_runtime()
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=runtime.base_model,
        load_in_4bit=runtime.load_in_4bit,
        use_gradient_checkpointing='unsloth',
    )
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=runtime.lora_r,
        lora_alpha=runtime.lora_r,
        lora_dropout=0,
        bias='none',
        use_rslora=False,
        loftq_config=None,
    )

    if variant.strategy == 'grid_loss':
        hidden_size = infer_hidden_size(model)
        model.grid_classification_head = GridClassificationHead(hidden_size=hidden_size, num_cells=9)

        class GridLossCollator:
            def __init__(self, base_model, base_tokenizer):
                self.base_collator = UnslothVisionDataCollator(base_model, base_tokenizer)

            def __call__(self, features: list[dict]) -> dict[str, Any]:
                import torch

                grid_targets = [feature.pop('grid_target') for feature in features]
                batch = self.base_collator(features)
                batch['grid_labels'] = torch.tensor([target.grid_index for target in grid_targets], dtype=torch.long)
                return batch

        train_dataset = GridLossDataset(records['train'])
        val_dataset = GridLossDataset(records['val']) if records['val'] else None
        data_collator = GridLossCollator(model, tokenizer)
        trainer = _build_grid_trainer(model, tokenizer, train_dataset, val_dataset, data_collator, runtime, output_dir)
    elif variant.strategy == 'box_loss':
        hidden_size = infer_hidden_size(model)
        model.box_regression_head = BoxRegressionHead(hidden_size=hidden_size)

        class BoxLossCollator:
            def __init__(self, base_model, base_tokenizer):
                self.base_collator = UnslothVisionDataCollator(base_model, base_tokenizer)

            def __call__(self, features: list[dict]) -> dict[str, Any]:
                import torch

                box_targets = [feature.pop('box_target') for feature in features]
                batch = self.base_collator(features)
                batch['box_targets'] = torch.tensor([target.normalized_xyxy for target in box_targets], dtype=torch.float32)
                return batch

        train_dataset = BoxLossDataset(records['train'])
        val_dataset = BoxLossDataset(records['val']) if records['val'] else None
        data_collator = BoxLossCollator(model, tokenizer)
        trainer = _build_box_trainer(model, tokenizer, train_dataset, val_dataset, data_collator, runtime, output_dir)
    else:
        train_dataset = LazyVisionDataset(records['train'])
        val_dataset = LazyVisionDataset(records['val']) if records['val'] else None
        data_collator = UnslothVisionDataCollator(model, tokenizer)
        trainer = _build_standard_trainer(model, tokenizer, train_dataset, val_dataset, data_collator, runtime, output_dir)

    FastVisionModel.for_training(model)
    return FastVisionModel, model, tokenizer, trainer


def run_inference_with_loaded_model(
    fast_vision_model,
    model,
    tokenizer,
    records: list[dict],
    output_file: str | Path,
    runtime: RuntimeOptions,
) -> list[dict]:
    """使用当前内存中的已训练模型直接做推理。"""

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fast_vision_model.for_inference(model)

    predictions: list[dict] = []
    with output_file.open('w', encoding='utf-8') as handle:
        for index, record in enumerate(records, start=1):
            user_message = {
                'role': 'user',
                'content': [
                    {'type': 'image'},
                    {'type': 'text', 'text': record['instruction']},
                ],
            }
            prompt = tokenizer.apply_chat_template([user_message], add_generation_prompt=True)
            image = Image.open(record['image']).convert('RGB')
            inputs = tokenizer(
                image,
                prompt,
                add_special_tokens=False,
                return_tensors='pt',
            ).to(model.device)
            outputs = model.generate(
                **inputs,
                max_new_tokens=runtime.max_new_tokens,
                use_cache=True,
                temperature=runtime.temperature,
                min_p=runtime.min_p,
            )
            generated_tokens = outputs[:, inputs['input_ids'].shape[1] :]
            raw_output = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]

            prediction_record = {
                'id': record['id'],
                'task_type': record['task_type'],
                'scene_name': record['scene_name'],
                'raw_output': raw_output,
                'parsed_prediction': None,
            }
            predictions.append(prediction_record)
            handle.write(json.dumps(prediction_record, ensure_ascii=False) + '\n')

            if index % 50 == 0 or index == len(records):
                print(f'  inference progress: {index}/{len(records)}', flush=True)
    return predictions


def run_variant_experiment(variant: VariantSpec, runtime: RuntimeOptions) -> dict:
    """顺序跑完单个实验：训练、保存、推理、评估。"""

    random.seed(runtime.seed)
    clear_runtime_cache()

    records = prepare_variant_records(variant)
    output_dir = Path(runtime.output_root) / variant.train_output_name
    adapter_dir = output_dir / 'lora_adapter'
    report_dir = output_dir / 'reports'
    data_dir = output_dir / 'prepared_variant'
    predictions_file = output_dir / 'predictions.jsonl'
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # 保存该变体实际使用到的数据，方便后续追踪与复现实验。
    write_jsonl(records['train'], data_dir / 'train.jsonl')
    write_jsonl(records['val'], data_dir / 'val.jsonl')
    write_jsonl(records['test'], data_dir / 'test.jsonl')

    fast_vision_model, model, tokenizer, trainer = _build_variant_runtime_objects(
        variant,
        runtime,
        records,
        output_dir=str(output_dir),
    )
    train_result = trainer.train()

    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    (output_dir / 'train_metrics.json').write_text(
        json.dumps(train_result.metrics, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    if variant.strategy == 'grid_loss' and hasattr(model, 'grid_classification_head'):
        import torch

        torch.save(model.grid_classification_head.state_dict(), output_dir / 'grid_classification_head.pt')
    if variant.strategy == 'box_loss' and hasattr(model, 'box_regression_head'):
        import torch

        torch.save(model.box_regression_head.state_dict(), output_dir / 'box_regression_head.pt')

    predictions = run_inference_with_loaded_model(
        fast_vision_model=fast_vision_model,
        model=model,
        tokenizer=tokenizer,
        records=records['test'],
        output_file=predictions_file,
        runtime=runtime,
    )
    summary = evaluate_predictions(records['test'], predictions)
    markdown_report = render_markdown_report(summary)

    (report_dir / 'evaluation_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    (report_dir / 'evaluation_report.md').write_text(
        markdown_report,
        encoding='utf-8',
    )

    result = {
        'name': variant.name,
        'label_zh': variant.label_zh,
        'strategy': variant.strategy,
        'output_dir': str(output_dir),
        'adapter_dir': str(adapter_dir),
        'predictions_file': str(predictions_file),
        'report_dir': str(report_dir),
        'summary': summary,
    }

    # 一个实验结束后显式释放模型对象，方便继续跑下一组。
    del trainer
    del model
    del tokenizer
    clear_runtime_cache()
    return result
