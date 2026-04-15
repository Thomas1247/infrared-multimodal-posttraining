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

from infrared_vl_eval_platform.benchmark import build_leaderboard_rows, render_leaderboard_markdown
from offline_runner.configs import build_variant_specs, default_project_paths, resolve_train_preset
from offline_runner.generate_docs import generate_delivery_docs
from offline_runner.pipeline import RuntimeOptions, clear_runtime_cache, run_variant_experiment


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""

    defaults = default_project_paths(PROJECT_ROOT)
    parser = argparse.ArgumentParser(description='离线顺序运行阶段一两组红外多模态训练实验。')
    parser.add_argument('--mode', choices=['smoke', 'formal', 'extended'], default='formal', help='训练预算模式。')
    parser.add_argument('--prepared-dir', default=defaults['prepared_dir'], help='prepared_full 数据目录。')
    parser.add_argument('--model-name', default=defaults['base_model'], help='基础模型路径。')
    parser.add_argument('--output-root', default=defaults['output_root'], help='阶段一实验输出根目录。')
    parser.add_argument('--suite-eval-root', default=defaults['suite_eval_root'], help='多模型总榜输出目录。')
    parser.add_argument('--docs-output-root', default=defaults['docs_output_root'], help='Word 文档输出目录。')
    parser.add_argument('--variants', nargs='*', help='可选，只跑指定实验名。默认跑阶段一两组。')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--gradient-accumulation-steps', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=2e-4)
    parser.add_argument('--lora-r', type=int, default=16)
    parser.add_argument('--logging-steps', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--temperature', type=float, default=0.2)
    parser.add_argument('--min-p', type=float, default=0.1)
    parser.add_argument('--primary-task', default='coarse_localize')
    parser.add_argument('--primary-metric', default='grid_accuracy')
    return parser.parse_args()


def main() -> None:
    """按顺序执行阶段一实验，并输出总榜和文档。"""

    args = parse_args()
    preset = resolve_train_preset(args.mode)
    variant_specs = build_variant_specs(args.prepared_dir)

    if args.variants:
        selected_names = set(args.variants)
        variant_specs = [variant for variant in variant_specs if variant.name in selected_names]
        if not variant_specs:
            raise ValueError('没有匹配到任何实验名，请检查 --variants 参数。')

    runtime = RuntimeOptions(
        base_model=args.model_name,
        output_root=args.output_root,
        max_steps=preset.max_steps,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lora_r=args.lora_r,
        logging_steps=args.logging_steps,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        min_p=args.min_p,
    )

    print(
        json.dumps(
            {
                'stage': 'stage1',
                'mode': preset.name,
                'max_steps': preset.max_steps,
                'prepared_dir': args.prepared_dir,
                'output_root': args.output_root,
                'variants': [variant.name for variant in variant_specs],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )

    run_results: list[dict] = []
    for index, variant in enumerate(variant_specs, start=1):
        print(f'===== [{index}/{len(variant_specs)}] 开始运行 {variant.label_zh} ({variant.name}) =====', flush=True)
        result = run_variant_experiment(variant=variant, runtime=runtime)
        run_results.append(result)
        print(
            json.dumps(
                {
                    'variant': result['name'],
                    'total_score': result['summary']['score_summary']['total_score'],
                    'grade': result['summary']['score_summary']['grade'],
                    'report_dir': result['report_dir'],
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        clear_runtime_cache()

    suite_eval_root = Path(args.suite_eval_root)
    suite_eval_root.mkdir(parents=True, exist_ok=True)
    leaderboard_rows = build_leaderboard_rows(
        run_results,
        primary_task=args.primary_task,
        primary_metric=args.primary_metric,
    )
    leaderboard_markdown = render_leaderboard_markdown(leaderboard_rows)

    (suite_eval_root / 'leaderboard.md').write_text(leaderboard_markdown, encoding='utf-8')
    (suite_eval_root / 'suite_results.json').write_text(
        json.dumps(
            {
                'stage': 'stage1',
                'mode': preset.name,
                'max_steps': preset.max_steps,
                'leaderboard': leaderboard_rows,
                'results': run_results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding='utf-8',
    )
    if leaderboard_rows:
        winner = leaderboard_rows[0]
        (suite_eval_root / 'suite_summary.md').write_text(
            '\n'.join(
                [
                    '# 阶段一多模型总评',
                    '',
                    f"- 最优模型: {winner['name']}",
                    f"- 综合得分: {winner['total_score']:.2f} / 100",
                    f"- 评级: {winner['grade']}",
                    f"- 主指标: {winner['primary_task']}.{winner['primary_metric']} = {winner['primary_score']:.4f}",
                    '',
                    leaderboard_markdown.strip(),
                    '',
                ]
            ),
            encoding='utf-8',
        )

    doc_paths = generate_delivery_docs(
        project_root=PROJECT_ROOT,
        output_dir=args.docs_output_root,
        preset=preset,
        variant_specs=variant_specs,
    )

    print(leaderboard_markdown, flush=True)
    print(
        json.dumps(
            {
                'suite_eval_root': str(suite_eval_root),
                'docs': [str(path) for path in doc_paths],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == '__main__':
    main()
