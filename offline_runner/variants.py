from __future__ import annotations

import copy
import json
from pathlib import Path

try:
    from offline_runner.configs import VariantSpec
except ModuleNotFoundError:  # pragma: no cover - 兼容直接按文件加载
    from configs import VariantSpec


def load_jsonl(path: str | Path) -> list[dict]:
    """读取 JSONL 文件。"""

    records: list[dict] = []
    with Path(path).open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(records: list[dict], output_path: str | Path) -> None:
    """写出 JSONL 文件。"""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', encoding='utf-8') as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')


def repeat_focus_records(records: list[dict], focus_tasks: set[str], repeat_factor: int) -> list[dict]:
    """只对定位相关任务做重复采样。"""

    if repeat_factor <= 1:
        return list(records)

    augmented: list[dict] = []
    for record in records:
        augmented.append(record)
        if record.get('task_type') not in focus_tasks:
            continue
        for repeat_index in range(1, repeat_factor):
            repeated = copy.deepcopy(record)
            repeated['id'] = f"{record['id']}::repeat{repeat_index}"
            augmented.append(repeated)
    return augmented


def prepare_variant_records(variant: VariantSpec) -> dict[str, list[dict]]:
    """根据实验类型准备 train / val / test 记录。"""

    prepared_dir = Path(variant.prepared_dir)
    train_records = load_jsonl(prepared_dir / 'train.jsonl')
    val_records = load_jsonl(prepared_dir / 'val.jsonl')
    test_records = load_jsonl(prepared_dir / 'test.jsonl')

    if variant.strategy == 'repeat_localize':
        train_records = repeat_focus_records(
            train_records,
            focus_tasks=set(variant.focus_tasks),
            repeat_factor=variant.repeat_factor,
        )
    elif variant.strategy == 'grid_loss':
        train_records = [record for record in train_records if record.get('task_type') == 'coarse_localize']
        val_records = [record for record in val_records if record.get('task_type') == 'coarse_localize']
    elif variant.strategy == 'box_loss':
        train_records = [record for record in train_records if record.get('task_type') == 'localize']
        val_records = [record for record in val_records if record.get('task_type') == 'localize']

    return {
        'train': train_records,
        'val': val_records,
        'test': test_records,
    }
