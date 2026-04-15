from __future__ import annotations

import importlib
import shutil
import sys
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CONFIGS = importlib.import_module('offline_runner.configs')
VARIANTS = importlib.import_module('offline_runner.variants')
DOCS = importlib.import_module('offline_runner.generate_docs')


def _make_case_root(case_name: str) -> Path:
    case_root = PROJECT_ROOT / '.tmp_tests' / case_name
    shutil.rmtree(case_root, ignore_errors=True)
    case_root.mkdir(parents=True, exist_ok=True)
    return case_root


def test_build_variant_specs_contains_stage_one_two_experiments() -> None:
    variants = CONFIGS.build_variant_specs('/root/autodl-tmp/infrared_vl_eval_platform/artifacts/prepared_full')

    assert [variant.name for variant in variants] == [
        'baseline',
        'repeat-localize',
    ]


def test_repeat_focus_records_only_duplicates_focus_tasks() -> None:
    records = [
        {'id': 'a', 'task_type': 'describe'},
        {'id': 'b', 'task_type': 'localize'},
        {'id': 'c', 'task_type': 'coarse_localize'},
    ]

    augmented = VARIANTS.repeat_focus_records(records, {'localize', 'coarse_localize'}, repeat_factor=3)

    assert [record['id'] for record in augmented] == [
        'a',
        'b', 'b::repeat1', 'b::repeat2',
        'c', 'c::repeat1', 'c::repeat2',
    ]


def test_build_docx_bytes_creates_minimal_valid_ooxml_package() -> None:
    doc_bytes = DOCS.build_docx_bytes(
        title='离线训练项目说明',
        sections=[
            ('项目简介', ['这是一个测试文档。']),
            ('运行步骤', ['第一步：准备数据', '第二步：运行训练']),
        ],
    )

    case_root = _make_case_root('offline_runner_docx')
    try:
        docx_path = case_root / 'sample.docx'
        docx_path.write_bytes(doc_bytes)
        with zipfile.ZipFile(docx_path) as archive:
            names = set(archive.namelist())
        assert '[Content_Types].xml' in names
        assert '_rels/.rels' in names
        assert 'word/document.xml' in names
        assert 'word/styles.xml' in names
    finally:
        shutil.rmtree(case_root, ignore_errors=True)


def test_generate_delivery_docs_writes_two_docx_files() -> None:
    case_root = _make_case_root('offline_runner_delivery_docs')
    try:
        preset = CONFIGS.resolve_train_preset('smoke')
        variants = CONFIGS.build_variant_specs('/root/autodl-tmp/infrared_vl_eval_platform/artifacts/prepared_full')
        paths = DOCS.generate_delivery_docs(
            project_root=PROJECT_ROOT,
            output_dir=case_root,
            preset=preset,
            variant_specs=variants,
        )
        assert len(paths) == 2
        assert all(path.exists() for path in paths)
        assert all(path.suffix == '.docx' for path in paths)
    finally:
        shutil.rmtree(case_root, ignore_errors=True)
