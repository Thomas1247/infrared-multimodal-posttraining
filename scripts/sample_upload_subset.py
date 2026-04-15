from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
SRC_DIR = PROJECT_ROOT / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from infrared_vl_eval_platform.subset import sample_and_copy_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Sample a small upload subset from grouped infrared datasets.')
    parser.add_argument(
        '--source-dir',
        action='append',
        required=True,
        help='Source dataset directory. Repeat this argument for car/pk/SUV/model1/model2/model3.',
    )
    parser.add_argument('--output-dir', required=True, help='Output directory for the sampled subset.')
    parser.add_argument('--ratio', type=float, default=0.1, help='Sampling ratio per class-scene group. Default: 0.1')
    parser.add_argument('--stride', type=int, default=None, help='Keep one file every N sorted images per class-scene group.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed. Default: 42')
    parser.add_argument('--min-per-group', type=int, default=1, help='Minimum files per non-empty group in ratio mode. Default: 1')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    summary = sample_and_copy_dataset(
        args.source_dir,
        output_dir,
        ratio=args.ratio,
        seed=args.seed,
        min_per_group=args.min_per_group,
        stride=args.stride,
    )
    summary_path = output_dir / 'sampling_summary.json'
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f'Sampled subset written to: {output_dir}')
    print(f'Summary written to: {summary_path}')


if __name__ == '__main__':
    main()
