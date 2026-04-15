from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}
SCENE_LABELS = {
    'normal': '无遮挡',
    'zd1': '部分遮挡-场景1',
    'zd2': '部分遮挡-场景2',
}
CLASS_NAME_ALIASES = {
    'pickup': 'PK',
    'pk': 'PK',
    'suv': 'SUV',
    'car': 'car',
}


def normalize_class_name(name: str) -> str:
    stripped = name.strip()
    return CLASS_NAME_ALIASES.get(stripped, CLASS_NAME_ALIASES.get(stripped.lower(), stripped))


@dataclass(frozen=True)
class Annotation:
    class_id: int
    class_name: str
    bbox_xyxy: tuple[int, int, int, int]
    bbox_normalized: tuple[float, float, float, float]


@dataclass(frozen=True)
class AnnotationSample:
    sample_id: str
    source_name: str
    scene_name: str
    scene_label: str
    image_path: str
    image_width: int
    image_height: int
    annotations: tuple[Annotation, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def load_class_names(source_dir: str | Path) -> list[str]:
    source_path = Path(source_dir)
    candidates = sorted(source_path.rglob('classes.txt'))
    if not candidates:
        raise FileNotFoundError(f'No classes.txt found under {source_path}')

    class_name_sets: set[tuple[str, ...]] = set()
    for candidate in candidates:
        lines = tuple(
            normalize_class_name(line)
            for line in candidate.read_text(encoding='utf-8').splitlines()
            if line.strip()
        )
        if lines:
            class_name_sets.add(lines)

    if not class_name_sets:
        raise ValueError(f'Found classes.txt files under {source_path}, but all are empty.')

    if len(class_name_sets) > 1:
        raise ValueError(f'Inconsistent class definitions found under {source_path}')

    return list(class_name_sets.pop())


def yolo_to_xyxy(
    bbox_normalized: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    center_x, center_y, width, height = bbox_normalized
    x1 = round((center_x - width / 2) * image_width)
    y1 = round((center_y - height / 2) * image_height)
    x2 = round((center_x + width / 2) * image_width)
    y2 = round((center_y + height / 2) * image_height)

    x1 = max(0, min(x1, image_width))
    y1 = max(0, min(y1, image_height))
    x2 = max(0, min(x2, image_width))
    y2 = max(0, min(y2, image_height))
    return x1, y1, x2, y2


def parse_label_file(
    label_path: str | Path,
    class_names: list[str],
    image_width: int,
    image_height: int,
) -> tuple[Annotation, ...]:
    label_file = Path(label_path)
    annotations: list[Annotation] = []
    for raw_line in label_file.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line:
            continue
        class_id_str, cx_str, cy_str, w_str, h_str = line.split()
        class_id = int(class_id_str)
        if class_id < 0 or class_id >= len(class_names):
            continue
        bbox_normalized = (
            float(cx_str),
            float(cy_str),
            float(w_str),
            float(h_str),
        )
        annotations.append(
            Annotation(
                class_id=class_id,
                class_name=class_names[class_id],
                bbox_xyxy=yolo_to_xyxy(bbox_normalized, image_width, image_height),
                bbox_normalized=bbox_normalized,
            )
        )
    return tuple(annotations)


def load_samples_from_source(source_dir: str | Path) -> list[AnnotationSample]:
    source_path = Path(source_dir)
    class_names = load_class_names(source_path)
    samples: list[AnnotationSample] = []

    for scene_dir in sorted(path for path in source_path.iterdir() if path.is_dir()):
        images_dir = scene_dir / 'images'
        labels_dir = scene_dir / 'labels'
        if not images_dir.exists() or not labels_dir.exists():
            continue

        scene_name = scene_dir.name
        scene_label = SCENE_LABELS.get(scene_name, scene_name)
        for image_path in sorted(images_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            label_path = labels_dir / f'{image_path.stem}.txt'
            if not label_path.exists():
                continue

            with Image.open(image_path) as image:
                image_width, image_height = image.size

            annotations = parse_label_file(label_path, class_names, image_width, image_height)
            sample_id = f'{source_path.name}/{scene_name}/{image_path.stem}'
            samples.append(
                AnnotationSample(
                    sample_id=sample_id,
                    source_name=source_path.name,
                    scene_name=scene_name,
                    scene_label=scene_label,
                    image_path=str(image_path.resolve()),
                    image_width=image_width,
                    image_height=image_height,
                    annotations=annotations,
                )
            )

    return samples


def load_samples_from_sources(source_dirs: Iterable[str | Path]) -> list[AnnotationSample]:
    samples: list[AnnotationSample] = []
    for source_dir in source_dirs:
        samples.extend(load_samples_from_source(source_dir))
    return sorted(samples, key=lambda item: item.sample_id)


def _allocate_split_counts(total: int, train_ratio: float, val_ratio: float) -> dict[str, int]:
    if total <= 0:
        return {'train': 0, 'val': 0, 'test': 0}
    if total == 1:
        return {'train': 1, 'val': 0, 'test': 0}
    if total == 2:
        return {'train': 1, 'val': 0, 'test': 1}

    test_ratio = 1.0 - train_ratio - val_ratio
    ratios = {
        'train': train_ratio,
        'val': val_ratio,
        'test': test_ratio,
    }
    raw_counts = {name: total * ratio for name, ratio in ratios.items()}
    counts = {name: int(raw_counts[name]) for name in ratios}

    remainder = total - sum(counts.values())
    remainder_order = sorted(
        ratios,
        key=lambda name: (raw_counts[name] - counts[name], ratios[name], name == 'test'),
        reverse=True,
    )
    for split_name in remainder_order[:remainder]:
        counts[split_name] += 1

    minimum_counts = {
        'train': 1,
        'val': 1 if val_ratio > 0 else 0,
        'test': 1,
    }
    for target_name in ('val', 'test', 'train'):
        while counts[target_name] < minimum_counts[target_name]:
            donor_name = max(
                (name for name in counts if counts[name] > minimum_counts[name]),
                key=lambda name: (counts[name] - minimum_counts[name], ratios[name]),
                default=None,
            )
            if donor_name is None:
                break
            counts[donor_name] -= 1
            counts[target_name] += 1

    return counts


def split_samples(
    samples: list[AnnotationSample],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[AnnotationSample]]:
    if train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1:
        raise ValueError('train_ratio and val_ratio must satisfy 0 < train_ratio and train_ratio + val_ratio < 1')

    randomizer = random.Random(seed)
    grouped: dict[tuple[str, str], list[AnnotationSample]] = defaultdict(list)
    for sample in samples:
        grouped[(sample.source_name, sample.scene_name)].append(sample)

    split_result = {'train': [], 'val': [], 'test': []}
    for bucket in grouped.values():
        bucket = list(bucket)
        randomizer.shuffle(bucket)
        counts = _allocate_split_counts(len(bucket), train_ratio=train_ratio, val_ratio=val_ratio)
        train_end = counts['train']
        val_end = train_end + counts['val']
        split_result['train'].extend(bucket[:train_end])
        split_result['val'].extend(bucket[train_end:val_end])
        split_result['test'].extend(bucket[val_end:])

    for split_name in split_result:
        split_result[split_name] = sorted(split_result[split_name], key=lambda item: item.sample_id)

    return split_result


def summarize_samples(samples: Iterable[AnnotationSample]) -> dict:
    samples = list(samples)
    scene_counter = Counter(sample.scene_name for sample in samples)
    source_counter = Counter(sample.source_name for sample in samples)
    class_counter = Counter()
    for sample in samples:
        for annotation in sample.annotations:
            class_counter[annotation.class_name] += 1

    return {
        'sample_count': len(samples),
        'source_distribution': dict(sorted(source_counter.items())),
        'scene_distribution': dict(sorted(scene_counter.items())),
        'annotation_distribution': dict(sorted(class_counter.items())),
    }


def write_jsonl(records: Iterable[dict], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
