from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image

from infrared_vl_eval_platform.subset import plan_subset_copy, sample_and_copy_dataset


def _make_case_root(case_name: str) -> Path:
    case_root = Path(__file__).resolve().parents[1] / '.tmp_tests' / case_name
    shutil.rmtree(case_root, ignore_errors=True)
    case_root.mkdir(parents=True, exist_ok=True)
    return case_root


def _write_group_sample(
    base_dir: Path,
    source_name: str,
    scene_name: str,
    stem: str,
    label_line: str = '1 0.5 0.5 0.5 0.5',
    classes_text: str = 'car\nPK\nSUV\n',
    write_scene_classes: bool = True,
    write_label_classes: bool = True,
) -> None:
    scene_dir = base_dir / source_name / scene_name
    image_dir = scene_dir / 'images'
    label_dir = scene_dir / 'labels'
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    Image.new('RGB', (32, 32), color='black').save(image_dir / f'{stem}.jpg')
    (label_dir / f'{stem}.txt').write_text(label_line + '\n', encoding='utf-8')
    if write_label_classes:
        (label_dir / 'classes.txt').write_text(classes_text, encoding='utf-8')
    if write_scene_classes:
        (scene_dir / 'classes.txt').write_text(classes_text, encoding='utf-8')
    (scene_dir / f'{source_name}_{scene_name}.srt').write_text('ignore me', encoding='utf-8')


def test_plan_subset_copy_uses_group_ratio() -> None:
    temp_root = _make_case_root('subset_plan')
    try:
        for index in range(10):
            _write_group_sample(temp_root, 'car', 'normal', f'car_n_{index:03d}')
        for index in range(20):
            _write_group_sample(temp_root, 'pk', 'zd1', f'pk_z_{index:03d}')

        plan = plan_subset_copy(
            [temp_root / 'car', temp_root / 'pk'],
            ratio=0.1,
            seed=7,
        )

        assert plan['summary']['groups']['car/normal']['selected'] == 1
        assert plan['summary']['groups']['pk/zd1']['selected'] == 2
        assert len(plan['pairs']) == 3
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def test_sample_and_copy_dataset_preserves_structure() -> None:
    temp_root = _make_case_root('subset_copy')
    output_root = temp_root / 'upload_subset'
    try:
        for index in range(10):
            _write_group_sample(temp_root, 'SUV', 'zd2', f'suv_z2_{index:03d}')

        summary = sample_and_copy_dataset(
            [temp_root / 'SUV'],
            output_root,
            ratio=0.1,
            seed=11,
        )

        copied_images = sorted((output_root / 'SUV' / 'zd2' / 'images').glob('*.jpg'))
        copied_labels = sorted((output_root / 'SUV' / 'zd2' / 'labels').glob('*.txt'))

        assert summary['overall']['selected_pairs'] == 1
        assert len(copied_images) == 1
        assert len([path for path in copied_labels if path.name != 'classes.txt']) == 1
        assert (output_root / 'SUV' / 'zd2' / 'labels' / 'classes.txt').exists()
        assert (output_root / 'SUV' / 'zd2' / 'classes.txt').exists()
        assert not any(output_root.rglob('*.srt'))
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def test_plan_subset_copy_uses_fixed_stride() -> None:
    temp_root = _make_case_root('subset_plan_stride')
    try:
        for index in range(31):
            _write_group_sample(temp_root, 'car', 'normal', f'car_n_{index:03d}')

        plan = plan_subset_copy(
            [temp_root / 'car'],
            stride=15,
        )

        assert plan['summary']['stride'] == 15
        assert plan['summary']['groups']['car/normal']['selected'] == 3
        assert [pair.stem for pair in plan['pairs']] == ['car_n_000', 'car_n_015', 'car_n_030']
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def test_sample_and_copy_dataset_rewrites_labels_and_unifies_classes() -> None:
    temp_root = _make_case_root('subset_rewrite_labels')
    output_root = temp_root / 'upload_subset_stride'
    try:
        for index in range(4):
            _write_group_sample(
                temp_root,
                'model2',
                'normal',
                f'model2_n_{index:03d}',
                label_line='0 0.5 0.5 0.5 0.5',
                classes_text='wrong\nclasses\n',
                write_scene_classes=False,
                write_label_classes=False,
            )

        summary = sample_and_copy_dataset(
            [temp_root / 'model2'],
            output_root,
            stride=2,
        )

        expected_classes = 'car\nPK\nSUV\nmodel1\nmodel2\nmodel3\n'
        output_scene_dir = output_root / 'model2' / 'normal'
        copied_labels = sorted((output_scene_dir / 'labels').glob('*.txt'))
        data_labels = [path for path in copied_labels if path.name != 'classes.txt']

        assert summary['overall']['selected_pairs'] == 2
        assert [path.stem for path in data_labels] == ['model2_n_000', 'model2_n_002']
        assert all(path.read_text(encoding='utf-8').startswith('4 ') for path in data_labels)
        assert (output_scene_dir / 'labels' / 'classes.txt').read_text(encoding='utf-8') == expected_classes
        assert (output_scene_dir / 'classes.txt').read_text(encoding='utf-8') == expected_classes
        assert not any(output_root.rglob('*.srt'))
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)
