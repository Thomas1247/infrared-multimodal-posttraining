from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from infrared_vl_eval_platform.benchmark import (
    build_leaderboard_rows,
    ensure_output_dir,
    parse_model_spec,
    render_leaderboard_markdown,
)
from infrared_vl_eval_platform.evaluation import (
    evaluate_predictions,
    load_jsonl,
    render_markdown_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run inference and evaluation for multiple infrared VL models sequentially.')
    parser.add_argument(
        '--model',
        dest='models',
        action='append',
        required=True,
        help='Model spec in the format name=/path/to/model. Repeat this flag for each model.',
    )
    parser.add_argument('--ground-truth', required=True, help='Prepared test JSONL used for inference and evaluation.')
    parser.add_argument('--output-dir', required=True, help='Directory to store per-model predictions and reports.')
    parser.add_argument('--base-model', help='Optional base model path. If provided, each --model path is treated as an adapter directory.')
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--temperature', type=float, default=0.2)
    parser.add_argument('--top-p', type=float, default=0.9)
    parser.add_argument('--min-p', type=float, default=0.1)
    parser.add_argument('--load-in-4bit', action='store_true', help='Load each model in 4-bit mode during inference.')
    parser.add_argument('--primary-task', default='coarse_localize', help='Task used for leaderboard ranking.')
    parser.add_argument('--primary-metric', default='grid_accuracy', help='Metric used for leaderboard ranking.')
    return parser.parse_args()


def parse_prediction_from_output(raw_output: str) -> dict | None:
    text = raw_output.strip()
    start = text.find('{')
    end = text.rfind('}')
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def run_inference_for_model(
    model_name: str,
    records: list[dict],
    output_file: Path,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    min_p: float,
    load_in_4bit: bool,
    base_model: str | None,
) -> list[dict]:
    if base_model:
        from grpo_stage.common import generate_predictions_with_adapter

        return generate_predictions_with_adapter(
            base_model=base_model,
            adapter_dir=model_name,
            records=records,
            output_file=output_file,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            load_in_4bit=load_in_4bit,
        )

    from PIL import Image
    from unsloth import FastVisionModel

    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=model_name,
        load_in_4bit=load_in_4bit,
        use_gradient_checkpointing='unsloth',
    )
    FastVisionModel.for_inference(model)

    predictions: list[dict] = []
    output_file.parent.mkdir(parents=True, exist_ok=True)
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
                max_new_tokens=max_new_tokens,
                use_cache=True,
                temperature=temperature,
                min_p=min_p,
            )
            generated_tokens = outputs[:, inputs['input_ids'].shape[1] :]
            raw_output = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
            parsed_prediction = parse_prediction_from_output(raw_output)
            prediction_record = {
                'id': record['id'],
                'task_type': record['task_type'],
                'scene_name': record['scene_name'],
                'raw_output': raw_output,
                'parsed_prediction': parsed_prediction,
            }
            predictions.append(prediction_record)
            handle.write(json.dumps(prediction_record, ensure_ascii=False) + '\n')
            if index % 50 == 0 or index == len(records):
                print(f'  processed {index}/{len(records)} samples', flush=True)

    del model
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    return predictions


def main() -> None:
    args = parse_args()
    model_specs = [parse_model_spec(item) for item in args.models]
    ground_truth_records = load_jsonl(args.ground_truth)
    output_dir = ensure_output_dir(args.output_dir)

    run_results: list[dict] = []
    for spec in model_specs:
        model_output_dir = ensure_output_dir(output_dir / spec.slug)
        predictions_file = model_output_dir / 'predictions.jsonl'
        report_dir = ensure_output_dir(model_output_dir / 'reports')

        print(f'=== Running model: {spec.name} ===', flush=True)
        print(f'  path: {spec.model_path}', flush=True)
        predictions = run_inference_for_model(
            model_name=spec.model_path,
            records=ground_truth_records,
                output_file=predictions_file,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                min_p=args.min_p,
                load_in_4bit=args.load_in_4bit,
                base_model=args.base_model,
            )
        summary = evaluate_predictions(ground_truth_records, predictions)
        markdown_report = render_markdown_report(summary)
        (report_dir / 'evaluation_summary.json').write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding='utf-8',
        )
        (report_dir / 'evaluation_report.md').write_text(
            markdown_report,
            encoding='utf-8',
        )
        run_results.append(
            {
                'name': spec.name,
                'slug': spec.slug,
                'model_path': spec.model_path,
                'predictions_file': str(predictions_file),
                'report_dir': str(report_dir),
                'summary': summary,
            }
        )

    leaderboard_rows = build_leaderboard_rows(
        run_results,
        primary_task=args.primary_task,
        primary_metric=args.primary_metric,
    )
    leaderboard_markdown = render_leaderboard_markdown(leaderboard_rows)

    top_model = leaderboard_rows[0] if leaderboard_rows else None
    suite_payload = {
        'primary_task': args.primary_task,
        'primary_metric': args.primary_metric,
        'models': run_results,
        'leaderboard': leaderboard_rows,
        'winner': top_model,
    }

    (output_dir / 'suite_results.json').write_text(
        json.dumps(suite_payload, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    (output_dir / 'leaderboard.md').write_text(
        leaderboard_markdown,
        encoding='utf-8',
    )

    if top_model is not None:
        summary_lines = [
            '# 多模型总评',
            '',
            f"- 最优模型: {top_model['name']}",
            f"- 综合得分: {top_model['total_score']:.2f} / 100",
            f"- 评级: {top_model['grade']}",
            f"- 主指标: {top_model['primary_task']}.{top_model['primary_metric']} = {top_model['primary_score']:.4f}",
            '',
            leaderboard_markdown.strip(),
            '',
        ]
        (output_dir / 'suite_summary.md').write_text('\n'.join(summary_lines), encoding='utf-8')

    print(leaderboard_markdown)
    print(f'Suite results written to: {output_dir}', flush=True)


if __name__ == '__main__':
    main()
