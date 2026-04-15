from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Iterable

from PIL import Image

from infrared_vl_eval_platform.evaluation import evaluate_predictions, parse_prediction_payload, render_markdown_report


def load_jsonl(path: str | Path) -> list[dict]:
    records: list[dict] = []
    with Path(path).open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_processor(base_model: str, adapter_dir: str | None = None):
    from transformers import AutoProcessor

    for candidate in [adapter_dir, base_model]:
        if not candidate:
            continue
        try:
            processor = AutoProcessor.from_pretrained(candidate, trust_remote_code=True)
            if hasattr(processor, 'tokenizer') and processor.tokenizer is not None:
                processor.tokenizer.padding_side = 'left'
            return processor
        except Exception:
            continue
    raise RuntimeError('无法加载 AutoProcessor，请检查 base model 或 adapter 目录。')


def resolve_vlm_model_class():
    import transformers

    for class_name in (
        'Qwen2_5_VLForConditionalGeneration',
        'AutoModelForImageTextToText',
    ):
        model_class = getattr(transformers, class_name, None)
        if model_class is not None:
            return model_class
    raise RuntimeError('当前 transformers 环境缺少可用的 Qwen2.5-VL 模型类。')


def ensure_grpo_model_compatibility(model) -> None:
    """为 GRPOTrainer 补齐部分包装模型缺失的运行时属性。"""

    visited: set[int] = set()
    pending = [model]
    while pending:
        current = pending.pop(0)
        if current is None or id(current) in visited:
            continue
        visited.add(id(current))

        warnings_issued = getattr(current, 'warnings_issued', None)
        if not isinstance(warnings_issued, dict):
            setattr(current, 'warnings_issued', {})

        for attr_name in ('base_model', 'model'):
            child = getattr(current, attr_name, None)
            if child is not None:
                pending.append(child)


def load_peft_vlm_model(
    base_model: str,
    adapter_dir: str,
    *,
    load_in_4bit: bool,
):
    import torch
    from peft import PeftModel
    from transformers import BitsAndBytesConfig

    model_class = resolve_vlm_model_class()
    torch_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    quantization_config = None
    if load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch_dtype,
        )

    model = model_class.from_pretrained(
        base_model,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        device_map='auto',
        quantization_config=quantization_config,
    )
    ensure_grpo_model_compatibility(model)
    model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)
    ensure_grpo_model_compatibility(model)
    model.config.use_cache = False
    return model


def build_prompt(processor, instruction: str) -> str:
    messages = [
        {
            'role': 'user',
            'content': [
                {'type': 'image'},
                {'type': 'text', 'text': instruction},
            ],
        }
    ]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def prepare_grpo_records(
    prepared_dir: str | Path,
    split: str,
    *,
    task_types: Iterable[str],
    processor,
) -> list[dict]:
    records = load_jsonl(Path(prepared_dir) / f'{split}.jsonl')
    filtered_records = [
        record
        for record in records
        if record.get('task_type') in set(task_types) and record.get('ground_truth', {}).get('boxes')
    ]
    prepared: list[dict] = []
    for record in filtered_records:
        prepared.append(
            {
                'id': record['id'],
                'task_type': record['task_type'],
                'scene_name': record['scene_name'],
                'prompt': build_prompt(processor, record['instruction']),
                'image': record['image'],
                'ground_truth': record['ground_truth'],
            }
        )
    return prepared


def build_grpo_dataset(records: list[dict]):
    from datasets import Dataset, Image as HFImage

    dataset = Dataset.from_list(records)
    return dataset.cast_column('image', HFImage())


def generate_predictions_with_adapter(
    *,
    base_model: str,
    adapter_dir: str,
    records: list[dict],
    output_file: str | Path,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    load_in_4bit: bool,
) -> list[dict]:
    import torch

    processor = load_processor(base_model=base_model, adapter_dir=adapter_dir)
    model = load_peft_vlm_model(base_model=base_model, adapter_dir=adapter_dir, load_in_4bit=load_in_4bit)
    model.eval()

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions: list[dict] = []
    with output_path.open('w', encoding='utf-8') as handle:
        for index, record in enumerate(records, start=1):
            prompt = build_prompt(processor, record['instruction'])
            image = Image.open(record['image']).convert('RGB')
            inputs = processor(text=[prompt], images=[image], return_tensors='pt')
            inputs = {key: value.to(model.device) if hasattr(value, 'to') else value for key, value in inputs.items()}
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=temperature > 0,
                )
            generated_tokens = outputs[:, inputs['input_ids'].shape[1] :]
            raw_output = processor.batch_decode(generated_tokens, skip_special_tokens=True)[0]
            prediction = {
                'id': record['id'],
                'task_type': record['task_type'],
                'scene_name': record['scene_name'],
                'raw_output': raw_output,
                'parsed_prediction': parse_prediction_payload(raw_output),
            }
            predictions.append(prediction)
            handle.write(json.dumps(prediction, ensure_ascii=False) + '\n')
            if index % 50 == 0 or index == len(records):
                print(f'  inference progress: {index}/{len(records)}', flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return predictions


def evaluate_saved_adapter(
    *,
    base_model: str,
    adapter_dir: str,
    test_jsonl: str | Path,
    output_dir: str | Path,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    load_in_4bit: bool,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = load_jsonl(test_jsonl)
    predictions = generate_predictions_with_adapter(
        base_model=base_model,
        adapter_dir=adapter_dir,
        records=records,
        output_file=output_dir / 'predictions.jsonl',
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        load_in_4bit=load_in_4bit,
    )
    summary = evaluate_predictions(records, predictions)
    (output_dir / 'evaluation_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    (output_dir / 'evaluation_report.md').write_text(
        render_markdown_report(summary),
        encoding='utf-8',
    )
    return summary
