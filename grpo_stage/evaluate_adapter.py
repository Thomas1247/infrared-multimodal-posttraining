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

from grpo_stage.common import evaluate_saved_adapter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='评测任意 base model + adapter 组合。')
    parser.add_argument('--base-model', required=True, help='基础 Qwen2.5-VL 模型路径。')
    parser.add_argument('--adapter-dir', required=True, help='待评测 adapter 目录。')
    parser.add_argument('--test-jsonl', required=True, help='prepared test.jsonl 路径。')
    parser.add_argument('--output-dir', required=True, help='评测结果输出目录。')
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--temperature', type=float, default=0.2)
    parser.add_argument('--top-p', type=float, default=0.9)
    parser.add_argument('--load-in-4bit', action='store_true')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = evaluate_saved_adapter(
        base_model=args.base_model,
        adapter_dir=args.adapter_dir,
        test_jsonl=args.test_jsonl,
        output_dir=args.output_dir,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        load_in_4bit=args.load_in_4bit,
    )
    print(json.dumps(summary['score_summary'], ensure_ascii=False, indent=2), flush=True)
    print(f'Report written to: {Path(args.output_dir) / "evaluation_report.md"}', flush=True)


if __name__ == '__main__':
    main()
