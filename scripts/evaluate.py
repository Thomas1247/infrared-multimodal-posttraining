from __future__ import annotations

import argparse
import json
from pathlib import Path

from infrared_vl_eval_platform.evaluation import evaluate_predictions, load_jsonl, render_markdown_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Evaluate model predictions against prepared ground truth JSONL.')
    parser.add_argument('--ground-truth', required=True, help='Prepared ground truth JSONL file.')
    parser.add_argument('--predictions', required=True, help='Prediction JSONL file produced by infer.py or another pipeline.')
    parser.add_argument('--output-dir', required=True, help='Directory to write JSON and Markdown reports.')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ground_truth_records = load_jsonl(args.ground_truth)
    prediction_records = load_jsonl(args.predictions)
    summary = evaluate_predictions(ground_truth_records, prediction_records)
    markdown_report = render_markdown_report(summary)

    (output_dir / 'evaluation_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    (output_dir / 'evaluation_report.md').write_text(
        markdown_report,
        encoding='utf-8',
    )

    print(markdown_report)
    print(f'Reports written to: {output_dir}')


if __name__ == '__main__':
    main()
