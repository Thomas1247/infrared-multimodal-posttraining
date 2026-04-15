from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / 'scripts' / 'train_lora.py'
SPEC = importlib.util.spec_from_file_location('train_lora_script', SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _make_case_root(case_name: str) -> Path:
    case_root = Path(__file__).resolve().parents[1] / '.tmp_tests' / case_name
    shutil.rmtree(case_root, ignore_errors=True)
    case_root.mkdir(parents=True, exist_ok=True)
    return case_root


def test_parse_args_uses_logging_steps_2_by_default(monkeypatch) -> None:
    monkeypatch.setattr(
        'sys.argv',
        [
            'train_lora.py',
            '--train-file', 'train.jsonl',
            '--model-name', 'model',
            '--output-dir', 'out',
        ],
    )
    args = MODULE.parse_args()
    assert args.logging_steps == 2


def test_format_train_log_message_contains_progress() -> None:
    message = MODULE.format_train_log_message(
        state_like={'global_step': 4, 'max_steps': 20, 'epoch': 0.5},
        logs={'loss': 1.2345, 'learning_rate': 2e-4},
    )
    assert 'step 4/20' in message
    assert '20.0%' in message
    assert 'loss=1.2345' in message
    assert 'lr=0.000200' in message


def test_build_training_example_embeds_image_object() -> None:
    from PIL import Image

    temp_root = _make_case_root('build_training_example')
    try:
        image_path = temp_root / 'sample.jpg'
        Image.new('RGB', (16, 16), color='black').save(image_path)

        record = {
            'image': str(image_path),
            'messages': [
                {
                    'role': 'user',
                    'content': [
                        {'type': 'image'},
                        {'type': 'text', 'text': 'describe this image'},
                    ],
                },
                {
                    'role': 'assistant',
                    'content': [{'type': 'text', 'text': '{}'}],
                },
            ],
        }

        training_example = MODULE.build_training_example(record)

        assert training_example['messages'][0]['content'][0]['type'] == 'image'
        assert 'image' in training_example['messages'][0]['content'][0]
        assert training_example['messages'][0]['content'][0]['image'].size == (16, 16)
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def test_lazy_vision_dataset_builds_examples_on_demand() -> None:
    from PIL import Image

    temp_root = _make_case_root('lazy_vision_dataset')
    try:
        image_path = temp_root / 'sample.jpg'
        Image.new('RGB', (20, 12), color='black').save(image_path)
        record = {
            'image': str(image_path),
            'messages': [
                {
                    'role': 'user',
                    'content': [
                        {'type': 'image'},
                        {'type': 'text', 'text': 'find the target'},
                    ],
                },
                {
                    'role': 'assistant',
                    'content': [{'type': 'text', 'text': '{"class_name": "car"}'}],
                },
            ],
        }
        dataset = MODULE.LazyVisionDataset([record, record])

        assert len(dataset) == 2
        example = dataset[0]
        assert example['messages'][0]['content'][0]['image'].size == (20, 12)
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)
