from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image

from infrared_vl_eval_platform.dataset import (
    load_samples_from_sources,
    split_samples,
    summarize_samples,
)
from infrared_vl_eval_platform.prompts import build_task_records


CLASS_ID_BY_SOURCE = {
    'car': 0,
    'pk': 1,
    'SUV': 2,
}

DEFAULT_CLASSES = ['car', 'PK', 'SUV']


def _write_sample(
    base_dir: Path,
    source_name: str,
    scene_name: str,
    stem: str,
    label_line: str,
    class_names: list[str] | None = None,
) -> None:
    image_dir = base_dir / source_name / scene_name / 'images'
    label_dir = base_dir / source_name / scene_name / 'labels'
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    Image.new('RGB', (100, 80), color='black').save(image_dir / f'{stem}.jpg')
    (label_dir / 'classes.txt').write_text('\n'.join(class_names or DEFAULT_CLASSES) + '\n', encoding='utf-8')
    (label_dir / f'{stem}.txt').write_text(label_line + '\n', encoding='utf-8')


def _make_case_root(case_name: str) -> Path:
    case_root = Path(__file__).resolve().parents[1] / '.tmp_tests' / case_name
    shutil.rmtree(case_root, ignore_errors=True)
    case_root.mkdir(parents=True, exist_ok=True)
    return case_root


def test_load_samples_from_multiple_sources_and_generate_tasks() -> None:
    temp_root = _make_case_root('multi_source')
    try:
        _write_sample(temp_root, 'car', 'normal', 'car_0001', '0 0.5 0.5 0.2 0.4')
        _write_sample(temp_root, 'pk', 'zd1', 'pk_0001', '1 0.4 0.5 0.3 0.2')
        _write_sample(temp_root, 'SUV', 'zd2', 'suv_0001', '2 0.6 0.5 0.2 0.3')

        samples = load_samples_from_sources(
            [
                temp_root / 'car',
                temp_root / 'pk',
                temp_root / 'SUV',
            ]
        )

        assert len(samples) == 3
        assert {sample.scene_name for sample in samples} == {'normal', 'zd1', 'zd2'}

        car_sample = next(sample for sample in samples if sample.source_name == 'car')
        assert car_sample.annotations[0].bbox_xyxy == (40, 24, 60, 56)

        records = build_task_records(car_sample)
        assert {record['task_type'] for record in records} == {
            'describe',
            'classify_occlusion',
            'localize',
            'coarse_localize',
        }
        assert all(record['image'].endswith('.jpg') for record in records)
        assert all('messages' in record for record in records)
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def test_build_task_records_include_coarse_localize_and_support_six_classes() -> None:
    temp_root = _make_case_root('coarse_localize_six_classes')
    try:
        six_classes = ['car', 'PK', 'SUV', 'truck', 'bus', 'van']
        _write_sample(
            temp_root,
            'fleet',
            'zd2',
            'fleet_0001',
            '5 0.82 0.18 0.20 0.20',
            class_names=six_classes,
        )

        sample = load_samples_from_sources([temp_root / 'fleet'])[0]
        records = build_task_records(sample)
        coarse_record = next(record for record in records if record['task_type'] == 'coarse_localize')

        assert coarse_record['ground_truth']['class_name'] == 'van'
        assert coarse_record['ground_truth']['horizontal_position'] == '右侧'
        assert coarse_record['ground_truth']['vertical_position'] == '上方'
        assert coarse_record['ground_truth']['coarse_region'] == '图像上方右侧'
        assert coarse_record['ground_truth']['grid_position'] == [1, 3]
        assert coarse_record['ground_truth']['grid_size'] == [3, 3]
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def test_split_samples_and_summary() -> None:
    temp_root = _make_case_root('split_summary')
    try:
        for index in range(10):
            _write_sample(temp_root, 'pk', 'normal', f'pk_{index:04d}', '1 0.5 0.5 0.2 0.2')

        samples = load_samples_from_sources([temp_root / 'pk'])
        split_result = split_samples(samples, train_ratio=0.6, val_ratio=0.2, seed=123)
        summary = summarize_samples(samples)

        assert len(split_result['train']) == 6
        assert len(split_result['val']) == 2
        assert len(split_result['test']) == 2
        assert summary['sample_count'] == 10
        assert summary['annotation_distribution'] == {'PK': 10}
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def test_split_samples_preserves_bucket_coverage_when_bucket_is_large_enough() -> None:
    temp_root = _make_case_root('split_bucket_coverage')
    try:
        sources = ['car', 'pk', 'SUV']
        scenes = ['normal', 'zd1', 'zd2']
        for source_name in sources:
            class_id = CLASS_ID_BY_SOURCE[source_name]
            for scene_name in scenes:
                for index in range(6):
                    _write_sample(
                        temp_root,
                        source_name,
                        scene_name,
                        f'{source_name}_{scene_name}_{index:04d}',
                        f'{class_id} 0.5 0.5 0.2 0.2',
                    )

        samples = load_samples_from_sources([temp_root / source for source in sources])
        split_result = split_samples(samples, train_ratio=0.7, val_ratio=0.15, seed=42)
        expected_buckets = {(source_name, scene_name) for source_name in sources for scene_name in scenes}

        for split_name in ('train', 'val', 'test'):
            observed_buckets = {(sample.source_name, sample.scene_name) for sample in split_result[split_name]}
            assert observed_buckets == expected_buckets, split_name
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def test_invalid_class_id_is_skipped() -> None:
    temp_root = _make_case_root('invalid_class_id')
    try:
        _write_sample(temp_root, 'car', 'normal', 'car_bad', '3 0.5 0.5 0.2 0.2')
        samples = load_samples_from_sources([temp_root / 'car'])
        assert len(samples) == 1
        assert samples[0].annotations == ()
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def test_empty_annotation_sample_generates_no_records() -> None:
    temp_root = _make_case_root('empty_annotations')
    try:
        _write_sample(temp_root, 'car', 'normal', 'car_bad_only', '3 0.5 0.5 0.2 0.2')
        sample = load_samples_from_sources([temp_root / 'car'])[0]
        assert sample.annotations == ()
        assert build_task_records(sample) == []
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)
