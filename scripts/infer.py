from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Batch inference for prepared infrared JSONL tasks.')
    parser.add_argument('--model-name', required=True, help='Merged model path or base model path ready for inference.')
    parser.add_argument('--input-jsonl', required=True, help='Prepared JSONL file.')
    parser.add_argument('--output-file', required=True, help='Output prediction JSONL file.')
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--temperature', type=float, default=0.2)
    parser.add_argument('--min-p', type=float, default=0.1)
    return parser.parse_args()


def _load_jsonl(path: str | Path) -> list[dict]:
    records: list[dict] = []
    with Path(path).open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _parse_json_from_output(raw_output: str) -> dict | None:
    text = raw_output.strip()
    start = text.find('{')
    end = text.rfind('}')
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def main() -> None:
    args = parse_args()
    try:
        from PIL import Image
        from unsloth import FastVisionModel
    except ImportError as exc:
        raise RuntimeError('infer.py requires unsloth and Pillow in the inference environment.') from exc

    records = _load_jsonl(args.input_jsonl)
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=args.model_name,
        load_in_4bit=False,
        use_gradient_checkpointing='unsloth',
    )
    FastVisionModel.for_inference(model)

    with output_path.open('w', encoding='utf-8') as handle:
        for record in records:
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
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
                temperature=args.temperature,
                min_p=args.min_p,
            )
            generated_tokens = outputs[:, inputs['input_ids'].shape[1] :]
            raw_output = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
            parsed_prediction = _parse_json_from_output(raw_output)

            prediction_record = {
                'id': record['id'],
                'task_type': record['task_type'],
                'scene_name': record['scene_name'],
                'raw_output': raw_output,
                'parsed_prediction': parsed_prediction,
            }
            handle.write(json.dumps(prediction_record, ensure_ascii=False) + '\n')

    print(f'Predictions written to: {output_path}')


if __name__ == '__main__':
    main()
