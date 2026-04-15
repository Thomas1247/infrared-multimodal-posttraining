from __future__ import annotations

import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from infrared_vl_eval_platform.dataset import IMAGE_EXTENSIONS

UNIFIED_CLASS_NAMES = ('car', 'PK', 'SUV', 'model1', 'model2', 'model3')
SOURCE_CLASS_ID_BY_NAME = {
    'car': 0,
    'pk': 1,
    'suv': 2,
    'model1': 3,
    'model2': 4,
    'model3': 5,
}


@dataclass(frozen=True)
class SamplePair:
    source_name: str
    scene_name: str
    stem: str
    image_path: Path
    label_path: Path
    scene_dir: Path


def collect_sample_pairs(source_dirs: Iterable[str | Path]) -> dict[str, list[SamplePair]]:
    grouped_pairs: dict[str, list[SamplePair]] = {}
    for source_dir in source_dirs:
        source_path = Path(source_dir)
        if not source_path.exists():
            raise FileNotFoundError(f'Source directory not found: {source_path}')

        for scene_dir in sorted(path for path in source_path.iterdir() if path.is_dir()):
            images_dir = scene_dir / 'images'
            labels_dir = scene_dir / 'labels'
            if not images_dir.exists() or not labels_dir.exists():
                continue

            group_key = f'{source_path.name}/{scene_dir.name}'
            pairs: list[SamplePair] = []
            for image_path in sorted(images_dir.iterdir()):
                if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                label_path = labels_dir / f'{image_path.stem}.txt'
                if not label_path.exists():
                    continue
                pairs.append(
                    SamplePair(
                        source_name=source_path.name,
                        scene_name=scene_dir.name,
                        stem=image_path.stem,
                        image_path=image_path,
                        label_path=label_path,
                        scene_dir=scene_dir,
                    )
                )

            if pairs:
                grouped_pairs[group_key] = pairs
    return grouped_pairs


def _selected_count(total: int, ratio: float, min_per_group: int) -> int:
    if total <= 0:
        return 0
    return min(total, max(min_per_group, math.ceil(total * ratio)))


def _resolve_source_class_id(source_name: str) -> int:
    normalized_name = source_name.strip().lower()
    if normalized_name not in SOURCE_CLASS_ID_BY_NAME:
        raise ValueError(f'Unsupported source name for class remap: {source_name}')
    return SOURCE_CLASS_ID_BY_NAME[normalized_name]


def _rewrite_label_content(label_path: Path, class_id: int) -> str:
    rewritten_lines: list[str] = []
    for raw_line in label_path.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) == 1:
            rewritten_lines.append(str(class_id))
            continue
        rewritten_lines.append(f'{class_id} {parts[1]}')
    if not rewritten_lines:
        return ''
    return '\n'.join(rewritten_lines) + '\n'


def _write_unified_classes(destination_scene_dir: Path, destination_labels_dir: Path) -> None:
    classes_text = '\n'.join(UNIFIED_CLASS_NAMES) + '\n'
    (destination_scene_dir / 'classes.txt').write_text(classes_text, encoding='utf-8')
    (destination_labels_dir / 'classes.txt').write_text(classes_text, encoding='utf-8')


def _select_pairs_for_group(
    pairs: list[SamplePair],
    ratio: float,
    randomizer: random.Random,
    min_per_group: int,
    stride: int | None,
) -> list[SamplePair]:
    if stride is not None:
        return pairs[::stride]

    shuffled_pairs = list(pairs)
    randomizer.shuffle(shuffled_pairs)
    count = _selected_count(len(shuffled_pairs), ratio, min_per_group)
    return shuffled_pairs[:count]


def plan_subset_copy(
    source_dirs: Iterable[str | Path],
    ratio: float = 0.1,
    seed: int = 42,
    min_per_group: int = 1,
    stride: int | None = None,
) -> dict:
    if min_per_group < 0:
        raise ValueError('min_per_group must be >= 0')
    if stride is not None and stride <= 0:
        raise ValueError('stride must be >= 1')
    if stride is None and (ratio <= 0 or ratio > 1):
        raise ValueError('ratio must satisfy 0 < ratio <= 1')

    grouped_pairs = collect_sample_pairs(source_dirs)
    randomizer = random.Random(seed)
    selected_pairs: list[SamplePair] = []
    groups_summary: dict[str, dict[str, int]] = {}

    for group_key in sorted(grouped_pairs):
        pairs = list(grouped_pairs[group_key])
        chosen = _select_pairs_for_group(
            pairs,
            ratio=ratio,
            randomizer=randomizer,
            min_per_group=min_per_group,
            stride=stride,
        )
        selected_pairs.extend(chosen)
        groups_summary[group_key] = {
            'total': len(pairs),
            'selected': len(chosen),
        }

    return {
        'pairs': selected_pairs,
        'summary': {
            'selection_mode': 'stride' if stride is not None else 'ratio',
            'ratio': None if stride is not None else ratio,
            'seed': None if stride is not None else seed,
            'stride': stride,
            'min_per_group': min_per_group,
            'groups': groups_summary,
        },
    }


def sample_and_copy_dataset(
    source_dirs: Iterable[str | Path],
    output_dir: str | Path,
    ratio: float = 0.1,
    seed: int = 42,
    min_per_group: int = 1,
    stride: int | None = None,
) -> dict:
    plan = plan_subset_copy(
        source_dirs,
        ratio=ratio,
        seed=seed,
        min_per_group=min_per_group,
        stride=stride,
    )
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    copied_pairs = 0
    copied_group_counts: dict[str, int] = {}

    for pair in plan['pairs']:
        destination_scene_dir = output_root / pair.source_name / pair.scene_name
        destination_images_dir = destination_scene_dir / 'images'
        destination_labels_dir = destination_scene_dir / 'labels'
        destination_images_dir.mkdir(parents=True, exist_ok=True)
        destination_labels_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(pair.image_path, destination_images_dir / pair.image_path.name)

        class_id = _resolve_source_class_id(pair.source_name)
        rewritten_label = _rewrite_label_content(pair.label_path, class_id)
        (destination_labels_dir / pair.label_path.name).write_text(rewritten_label, encoding='utf-8')
        _write_unified_classes(destination_scene_dir, destination_labels_dir)

        copied_pairs += 1
        copied_group_counts[f'{pair.source_name}/{pair.scene_name}'] = copied_group_counts.get(
            f'{pair.source_name}/{pair.scene_name}',
            0,
        ) + 1

    summary = {
        'overall': {
            'selected_pairs': copied_pairs,
            'group_count': len(plan['summary']['groups']),
            'output_dir': str(output_root.resolve()),
        },
        'groups': plan['summary']['groups'],
        'copied_groups': copied_group_counts,
        'selection_mode': plan['summary']['selection_mode'],
        'ratio': plan['summary']['ratio'],
        'seed': plan['summary']['seed'],
        'stride': plan['summary']['stride'],
        'min_per_group': min_per_group,
        'class_names': list(UNIFIED_CLASS_NAMES),
    }
    return summary
