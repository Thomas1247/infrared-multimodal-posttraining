from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

from infrared_vl_eval_platform.evaluation import average_best_iou, normalize_boxes, parse_prediction_payload


@dataclass(frozen=True)
class RewardConfig:
    """阶段二 GRPO 奖励配置。"""

    format_reward: float = 0.2
    iou_weight: float = 0.8
    classification_reward: float = 0.5
    invalid_penalty: float = -1.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def extract_completion_text(completion: Any) -> str:
    """兼容 TRL 常见 completion 结构，尽量抽取出最终文本。"""

    if completion is None:
        return ''
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        content = completion.get('content', '')
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return ''.join(
                item.get('text', '')
                for item in content
                if isinstance(item, dict) and item.get('type') in {None, 'text'}
            )
        return ''
    if isinstance(completion, list):
        return ''.join(extract_completion_text(item) for item in completion)
    return str(completion)


def _is_valid_prediction_payload(payload: dict | None) -> bool:
    if payload is None:
        return False
    if not payload.get('class_name'):
        return False
    return bool(normalize_boxes(payload.get('boxes')))


def _classification_bonus(parsed_prediction: dict, ground_truth: dict, classification_reward: float) -> float:
    class_name = ground_truth.get('class_name')
    occlusion = ground_truth.get('occlusion')

    if occlusion is None:
        return classification_reward if parsed_prediction.get('class_name') == class_name else 0.0

    half_reward = classification_reward / 2.0
    reward = 0.0
    if parsed_prediction.get('class_name') == class_name:
        reward += half_reward
    if parsed_prediction.get('occlusion') == occlusion:
        reward += half_reward
    return reward


def score_single_completion(
    completion_text: str,
    ground_truth: dict,
    reward_config: RewardConfig | None = None,
) -> float:
    """计算单条 completion 的总奖励。"""

    reward_config = reward_config or RewardConfig()
    parsed_prediction = parse_prediction_payload(completion_text)
    if not _is_valid_prediction_payload(parsed_prediction):
        return reward_config.invalid_penalty

    reference_boxes = normalize_boxes(ground_truth.get('boxes', []))
    predicted_boxes = normalize_boxes(parsed_prediction.get('boxes', []))
    iou_reward = reward_config.iou_weight * average_best_iou(reference_boxes, predicted_boxes)
    class_reward = _classification_bonus(parsed_prediction, ground_truth, reward_config.classification_reward)
    total_reward = reward_config.format_reward + iou_reward + class_reward
    return round(float(total_reward), 6)


def build_reward_functions(reward_config: RewardConfig | None = None) -> list[Callable[..., list[float]]]:
    """为 TRL 的 GRPOTrainer 构造多维奖励函数列表。"""

    reward_config = reward_config or RewardConfig()

    def format_reward(completions, ground_truth, **kwargs):
        scores: list[float] = []
        for completion, gt in zip(completions, ground_truth):
            parsed_prediction = parse_prediction_payload(extract_completion_text(completion))
            scores.append(reward_config.format_reward if _is_valid_prediction_payload(parsed_prediction) else 0.0)
        return scores

    def localization_reward(completions, ground_truth, **kwargs):
        scores: list[float] = []
        for completion, gt in zip(completions, ground_truth):
            parsed_prediction = parse_prediction_payload(extract_completion_text(completion))
            if not _is_valid_prediction_payload(parsed_prediction):
                scores.append(0.0)
                continue
            scores.append(
                reward_config.iou_weight
                * average_best_iou(
                    normalize_boxes(gt.get('boxes', [])),
                    normalize_boxes(parsed_prediction.get('boxes', [])),
                )
            )
        return scores

    def classification_reward(completions, ground_truth, **kwargs):
        scores: list[float] = []
        for completion, gt in zip(completions, ground_truth):
            parsed_prediction = parse_prediction_payload(extract_completion_text(completion))
            if not _is_valid_prediction_payload(parsed_prediction):
                scores.append(0.0)
                continue
            scores.append(_classification_bonus(parsed_prediction, gt, reward_config.classification_reward))
        return scores

    def invalid_penalty(completions, ground_truth, **kwargs):
        scores: list[float] = []
        for completion in completions:
            parsed_prediction = parse_prediction_payload(extract_completion_text(completion))
            scores.append(reward_config.invalid_penalty if not _is_valid_prediction_payload(parsed_prediction) else 0.0)
        return scores

    format_reward.__name__ = 'format_reward'
    localization_reward.__name__ = 'localization_reward'
    classification_reward.__name__ = 'classification_reward'
    invalid_penalty.__name__ = 'invalid_penalty'
    return [format_reward, localization_reward, classification_reward, invalid_penalty]
