from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
SRC_DIR = PROJECT_ROOT / 'src'
for path in (PROJECT_ROOT, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from grpo_stage.common import build_grpo_dataset, load_peft_vlm_model, load_processor, prepare_grpo_records
from grpo_stage.rewards import RewardConfig, build_reward_functions


def normalize_max_prompt_length(value: int | None) -> int | None:
    """视觉 GRPO 默认不截断 prompt，避免图像 token 数量失配。"""

    if value is None or value <= 0:
        return None
    return int(value)


def validate_grpo_base_model_choice(base_model: str, load_in_4bit: bool) -> None:
    """视觉 GRPO 阶段提前拒绝已知不稳定的 4bit 基座组合。"""

    normalized_base_model = base_model.lower()
    if 'bnb-4bit' in normalized_base_model:
        raise ValueError(
            'GRPO 阶段不建议使用带 `bnb-4bit` 的视觉基座模型。'
            '请改用非量化的 Qwen2.5-VL 基座路径，例如 `/root/autodl-tmp/Qwen2.5-VL-7B-Instruct`。'
        )
    if load_in_4bit:
        raise ValueError(
            'GRPO 阶段当前不支持 `--load-in-4bit`。'
            '请使用 BF16/FP16 的基础视觉模型，再挂载阶段一 adapter 继续训练。'
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='阶段二：基于阶段一 adapter 的 GRPO 强化训练。')
    parser.add_argument('--base-model', required=True, help='基础 Qwen2.5-VL 模型路径。')
    parser.add_argument('--stage1-adapter-dir', required=True, help='阶段一训练好的 adapter 目录。')
    parser.add_argument('--prepared-dir', required=True, help='prepared_full 数据目录。')
    parser.add_argument('--output-dir', required=True, help='阶段二 GRPO 输出目录。')
    parser.add_argument('--task-types', nargs='*', default=['localize', 'describe'], help='参与 GRPO 的任务类型。')
    parser.add_argument('--max-steps', type=int, default=300, help='GRPO 训练步数。')
    parser.add_argument('--per-device-train-batch-size', type=int, default=1)
    parser.add_argument('--gradient-accumulation-steps', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--num-generations', type=int, default=4, help='同一张图每轮采样多少个回答。')
    parser.add_argument(
        '--max-prompt-length',
        type=int,
        default=None,
        help='视觉任务建议保持为空或设为 0，表示不截断 prompt；只有确认 prompt 很长时再手动指定。',
    )
    parser.add_argument('--max-completion-length', type=int, default=192)
    parser.add_argument('--logging-steps', type=int, default=1)
    parser.add_argument('--save-steps', type=int, default=50)
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--top-p', type=float, default=0.9)
    parser.add_argument('--format-reward', type=float, default=0.2)
    parser.add_argument('--iou-weight', type=float, default=0.8)
    parser.add_argument('--classification-reward', type=float, default=0.5)
    parser.add_argument('--invalid-penalty', type=float, default=-1.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--load-in-4bit', action='store_true', help='以 4bit 方式加载基础模型。')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_grpo_base_model_choice(base_model=args.base_model, load_in_4bit=args.load_in_4bit)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    processor = load_processor(base_model=args.base_model, adapter_dir=args.stage1_adapter_dir)
    train_records = prepare_grpo_records(
        prepared_dir=args.prepared_dir,
        split='train',
        task_types=args.task_types,
        processor=processor,
    )
    val_records = prepare_grpo_records(
        prepared_dir=args.prepared_dir,
        split='val',
        task_types=args.task_types,
        processor=processor,
    )

    train_dataset = build_grpo_dataset(train_records)
    eval_dataset = build_grpo_dataset(val_records) if val_records else None
    model = load_peft_vlm_model(
        base_model=args.base_model,
        adapter_dir=args.stage1_adapter_dir,
        load_in_4bit=args.load_in_4bit,
    )
    reward_config = RewardConfig(
        format_reward=args.format_reward,
        iou_weight=args.iou_weight,
        classification_reward=args.classification_reward,
        invalid_penalty=args.invalid_penalty,
    )
    max_prompt_length = normalize_max_prompt_length(args.max_prompt_length)

    from trl import GRPOConfig, GRPOTrainer

    train_config = GRPOConfig(
        output_dir=str(output_dir),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        num_generations=args.num_generations,
        max_prompt_length=max_prompt_length,
        max_completion_length=args.max_completion_length,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        report_to='none',
        remove_unused_columns=False,
        bf16=True,
        gradient_checkpointing=True,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=processor,
        reward_funcs=build_reward_functions(reward_config),
        args=train_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )

    print(
        json.dumps(
            {
                'stage': 'stage2',
                'train_records': len(train_records),
                'val_records': len(val_records),
                'task_types': args.task_types,
                'reward_config': reward_config.to_dict(),
                'max_prompt_length': max_prompt_length,
                'output_dir': str(output_dir),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )

    train_result = trainer.train()
    trainer.save_model(str(output_dir / 'grpo_adapter'))
    processor.save_pretrained(str(output_dir / 'grpo_adapter'))
    (output_dir / 'train_metrics.json').write_text(
        json.dumps(train_result.metrics, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    (output_dir / 'reward_config.json').write_text(
        json.dumps(reward_config.to_dict(), ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    (output_dir / 'dataset_summary.json').write_text(
        json.dumps(
            {
                'task_types': args.task_types,
                'train_records': len(train_records),
                'val_records': len(val_records),
                'max_prompt_length': max_prompt_length,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding='utf-8',
    )
    print(f'GRPO adapter saved to: {output_dir / "grpo_adapter"}', flush=True)


if __name__ == '__main__':
    main()
