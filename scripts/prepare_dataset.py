from __future__ import annotations

import argparse
import json
from pathlib import Path

from infrared_vl_eval_platform.dataset import (
    load_samples_from_sources,
    split_samples,
    summarize_samples,
    write_jsonl,
)
from infrared_vl_eval_platform.prompts import build_task_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Prepare infrared multimodal instruction data from YOLO datasets.')
    parser.add_argument(
        '--source-dir',
        action='append',
        required=True,
        help='Dataset source directory such as ../car, ../pk, or ../SUV. Repeat this argument for multiple sources.',
    )
    parser.add_argument('--output-dir', required=True, help='Directory to store prepared JSONL files and metadata.')
    parser.add_argument('--train-ratio', type=float, default=0.7)
    parser.add_argument('--val-ratio', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = load_samples_from_sources(args.source_dir)
    split_result = split_samples(samples, train_ratio=args.train_ratio, val_ratio=args.val_ratio, seed=args.seed)

    summary = {
        'overall': summarize_samples(samples),
        'splits': {split_name: summarize_samples(split_samples_) for split_name, split_samples_ in split_result.items()},
        'sources': args.source_dir,
    }
    (output_dir / 'dataset_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    for split_name, split_samples_ in split_result.items():
        records = []
        for sample in split_samples_:
            records.extend(build_task_records(sample))
        write_jsonl(records, output_dir / f'{split_name}.jsonl')

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f'Prepared files written to: {output_dir}')


if __name__ == '__main__':
    main()
