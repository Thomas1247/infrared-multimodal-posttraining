from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='LoRA fine-tuning entrypoint for Qwen2.5-VL on prepared JSONL data.')
    parser.add_argument('--train-file', required=True, help='Prepared train JSONL file.')
    parser.add_argument('--val-file', help='Prepared validation JSONL file.')
    parser.add_argument('--model-name', required=True, help='Base Qwen2.5-VL model name or local path.')
    parser.add_argument('--output-dir', required=True, help='Directory to save LoRA checkpoints.')
    parser.add_argument('--load-in-4bit', action='store_true', help='Load base model in 4-bit mode.')
    parser.add_argument('--max-steps', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--gradient-accumulation-steps', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=2e-4)
    parser.add_argument('--lora-r', type=int, default=16)
    parser.add_argument('--logging-steps', type=int, default=2, help='Print training logs every N steps. Default: 2')
    return parser.parse_args()


def _load_jsonl(path: str | Path) -> list[dict]:
    records: list[dict] = []
    with Path(path).open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_training_example(record: dict) -> dict:
    with Image.open(record['image']) as raw_image:
        image = raw_image.convert('RGB')

    messages = copy.deepcopy(record['messages'])
    for message in messages:
        for content_item in message.get('content', []):
            if content_item.get('type') == 'image':
                content_item['image'] = image
    return {'messages': messages}


class LazyVisionDataset:
    def __init__(self, records: list[dict]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        return build_training_example(self.records[index])


def _prepare_lazy_dataset(records: list[dict]) -> LazyVisionDataset:
    return LazyVisionDataset(records)


def _state_value(state_like: Any, key: str, default: Any = None) -> Any:
    if isinstance(state_like, dict):
        return state_like.get(key, default)
    return getattr(state_like, key, default)


def _format_metric(name: str, value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if name in {'loss', 'eval_loss'}:
            return f'{name}={value:.4f}'
        if name == 'learning_rate':
            return f'lr={value:.6f}'
        if name == 'epoch':
            return f'epoch={value:.2f}'
        return f'{name}={value}'
    return f'{name}={value}'


def format_train_log_message(state_like: Any, logs: dict[str, Any]) -> str:
    global_step = int(_state_value(state_like, 'global_step', 0) or 0)
    max_steps = int(_state_value(state_like, 'max_steps', 0) or 0)
    epoch = _state_value(state_like, 'epoch', None)
    progress = (global_step / max_steps * 100.0) if max_steps else 0.0

    metric_parts: list[str] = []
    for metric_name in ('loss', 'eval_loss', 'learning_rate'):
        formatted = _format_metric(metric_name, logs.get(metric_name))
        if formatted:
            metric_parts.append(formatted)

    epoch_text = _format_metric('epoch', logs.get('epoch', epoch))
    if epoch_text:
        metric_parts.append(epoch_text)

    if not metric_parts:
        return ''

    phase = 'eval' if 'eval_loss' in logs and 'loss' not in logs else 'train'
    return f"[{phase}] step {global_step}/{max_steps} ({progress:.1f}%) " + ' '.join(metric_parts)


def main() -> None:
    args = parse_args()
    try:
        from transformers import TrainerCallback
        from unsloth import FastVisionModel, is_bf16_supported
        from unsloth.trainer import UnslothVisionDataCollator
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            'train_lora.py requires unsloth, trl, transformers, and datasets. '
            'Please install the training runtime in your GPU environment.'
        ) from exc

    class ConsoleProgressCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            message = format_train_log_message(state, logs or {})
            if message:
                print(message, flush=True)

    train_records = _load_jsonl(args.train_file)
    val_records = _load_jsonl(args.val_file) if args.val_file else []

    print(f'Loaded train records: {len(train_records)}', flush=True)
    print(f'Loaded val records: {len(val_records)}', flush=True)
    print(
        'Training config: '
        f'batch_size={args.batch_size}, '
        f'grad_accum={args.gradient_accumulation_steps}, '
        f'max_steps={args.max_steps}, '
        f'logging_steps={args.logging_steps}, '
        f'lr={args.learning_rate}, '
        f'lora_r={args.lora_r}',
        flush=True,
    )

    train_dataset = _prepare_lazy_dataset(train_records)
    eval_dataset = _prepare_lazy_dataset(val_records) if val_records else None
    print('Lazy datasets are ready; images will be loaded during batching.', flush=True)

    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=args.model_name,
        load_in_4bit=args.load_in_4bit,
        use_gradient_checkpointing='unsloth',
    )

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.lora_r,
        lora_alpha=args.lora_r,
        lora_dropout=0,
        bias='none',
        use_rslora=False,
        loftq_config=None,
    )

    FastVisionModel.for_training(model)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        callbacks=[ConsoleProgressCallback()],
        args=SFTConfig(
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_steps=args.max_steps,
            learning_rate=args.learning_rate,
            warmup_steps=5,
            lr_scheduler_type='linear',
            fp16=not is_bf16_supported(),
            bf16=is_bf16_supported(),
            optim='adamw_8bit',
            weight_decay=0.01,
            output_dir=args.output_dir,
            logging_strategy='steps',
            logging_steps=args.logging_steps,
            report_to='none',
            disable_tqdm=False,
            remove_unused_columns=False,
        ),
    )

    train_result = trainer.train()
    print(json.dumps(train_result.metrics, ensure_ascii=False, indent=2), flush=True)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f'LoRA training finished. Artifacts saved to: {args.output_dir}', flush=True)


if __name__ == '__main__':
    main()
