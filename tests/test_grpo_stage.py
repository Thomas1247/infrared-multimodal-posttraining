from __future__ import annotations

import importlib
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REWARDS = importlib.import_module('grpo_stage.rewards')
COMMON = importlib.import_module('grpo_stage.common')
TRAIN_GRPO = importlib.import_module('grpo_stage.train_grpo')


def test_score_single_completion_rewards_valid_localization_output() -> None:
    score = REWARDS.score_single_completion(
        completion_text='{"class_name":"PK","boxes":[[10, 10, 30, 30]]}',
        ground_truth={
            'class_name': 'PK',
            'boxes': [[10, 10, 30, 30]],
        },
    )

    assert score == 1.5


def test_score_single_completion_penalizes_invalid_output() -> None:
    score = REWARDS.score_single_completion(
        completion_text='抱歉，我不知道。',
        ground_truth={
            'class_name': 'PK',
            'boxes': [[10, 10, 30, 30]],
        },
    )

    assert score == -1.0


def test_ensure_grpo_model_compatibility_adds_warnings_dicts() -> None:
    class InnerModel:
        pass

    class BaseModel:
        def __init__(self) -> None:
            self.model = InnerModel()

    class WrapperModel:
        def __init__(self) -> None:
            self.base_model = BaseModel()

    wrapper = WrapperModel()

    COMMON.ensure_grpo_model_compatibility(wrapper)

    assert wrapper.warnings_issued == {}
    assert wrapper.base_model.warnings_issued == {}
    assert wrapper.base_model.model.warnings_issued == {}


def test_normalize_max_prompt_length_disables_truncation_by_default() -> None:
    assert TRAIN_GRPO.normalize_max_prompt_length(None) is None
    assert TRAIN_GRPO.normalize_max_prompt_length(0) is None
    assert TRAIN_GRPO.normalize_max_prompt_length(-1) is None
    assert TRAIN_GRPO.normalize_max_prompt_length(4096) == 4096


def test_validate_grpo_base_model_rejects_bnb_4bit_paths() -> None:
    try:
        TRAIN_GRPO.validate_grpo_base_model_choice(
            base_model='/root/autodl-tmp/Qwen2.5-VL-7B-Instruct-bnb-4bit',
            load_in_4bit=False,
        )
    except ValueError as exc:
        assert 'bnb-4bit' in str(exc)
    else:
        raise AssertionError('Expected ValueError for bnb-4bit base model path')


def test_validate_grpo_base_model_rejects_explicit_4bit_flag() -> None:
    try:
        TRAIN_GRPO.validate_grpo_base_model_choice(
            base_model='/root/autodl-tmp/Qwen2.5-VL-7B-Instruct',
            load_in_4bit=True,
        )
    except ValueError as exc:
        assert '4bit' in str(exc)
    else:
        raise AssertionError('Expected ValueError for explicit 4bit GRPO training')
