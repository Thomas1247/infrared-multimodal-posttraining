from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class BoxTarget:
    class_name: str
    image_size: tuple[int, int]
    primary_box_xyxy: tuple[int, int, int, int]
    normalized_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class GridTarget:
    class_name: str
    grid_position: tuple[int, int]
    grid_size: tuple[int, int]
    grid_index: int


def _box_area(box: Sequence[int | float]) -> float:
    x1, y1, x2, y2 = [float(value) for value in box]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def primary_box_from_boxes(boxes: Sequence[Sequence[int | float]]) -> tuple[int, int, int, int]:
    if not boxes:
        raise ValueError('boxes must not be empty')
    primary = max(boxes, key=_box_area)
    return tuple(int(round(value)) for value in primary)


def normalize_xyxy_box(
    box: Sequence[int | float],
    image_size: Sequence[int | float],
) -> tuple[float, float, float, float]:
    if len(image_size) != 2:
        raise ValueError('image_size must contain width and height')
    image_width = max(float(image_size[0]), 1.0)
    image_height = max(float(image_size[1]), 1.0)
    x1, y1, x2, y2 = [float(value) for value in box]
    return (
        x1 / image_width,
        y1 / image_height,
        x2 / image_width,
        y2 / image_height,
    )


def build_box_target(record: dict[str, Any]) -> BoxTarget:
    ground_truth = record.get('ground_truth') or {}
    boxes = ground_truth.get('boxes') or []
    image_size = ground_truth.get('image_size')
    class_name = ground_truth.get('class_name', 'unknown')
    if not boxes:
        raise ValueError('record does not contain ground_truth boxes')
    if not image_size or len(image_size) != 2:
        raise ValueError('record does not contain a valid image_size')

    primary_box = primary_box_from_boxes(boxes)
    return BoxTarget(
        class_name=class_name,
        image_size=(int(image_size[0]), int(image_size[1])),
        primary_box_xyxy=primary_box,
        normalized_xyxy=normalize_xyxy_box(primary_box, image_size=image_size),
    )


def grid_position_to_index(
    grid_position: Sequence[int | float],
    grid_size: Sequence[int | float],
) -> int:
    if len(grid_position) != 2 or len(grid_size) != 2:
        raise ValueError('grid_position and grid_size must have two elements each')
    row = int(grid_position[0])
    col = int(grid_position[1])
    rows = int(grid_size[0])
    cols = int(grid_size[1])
    if rows <= 0 or cols <= 0:
        raise ValueError('grid_size must be positive')
    if row < 1 or row > rows or col < 1 or col > cols:
        raise ValueError('grid_position is outside grid_size')
    return (row - 1) * cols + (col - 1)


def build_grid_target(record: dict[str, Any]) -> GridTarget:
    ground_truth = record.get('ground_truth') or {}
    grid_position = ground_truth.get('grid_position')
    grid_size = ground_truth.get('grid_size')
    class_name = ground_truth.get('class_name', 'unknown')
    if not grid_position or not grid_size:
        raise ValueError('record does not contain coarse grid information')

    grid_position_tuple = (int(grid_position[0]), int(grid_position[1]))
    grid_size_tuple = (int(grid_size[0]), int(grid_size[1]))
    return GridTarget(
        class_name=class_name,
        grid_position=grid_position_tuple,
        grid_size=grid_size_tuple,
        grid_index=grid_position_to_index(grid_position_tuple, grid_size_tuple),
    )


def canonicalize_boxes(boxes: Tensor) -> Tensor:
    x1 = torch.minimum(boxes[..., 0], boxes[..., 2])
    y1 = torch.minimum(boxes[..., 1], boxes[..., 3])
    x2 = torch.maximum(boxes[..., 0], boxes[..., 2])
    y2 = torch.maximum(boxes[..., 1], boxes[..., 3])
    return torch.stack((x1, y1, x2, y2), dim=-1).clamp(0.0, 1.0)


def box_iou(predicted_boxes: Tensor, target_boxes: Tensor, eps: float = 1e-6) -> Tensor:
    predicted_boxes = canonicalize_boxes(predicted_boxes)
    target_boxes = canonicalize_boxes(target_boxes)

    inter_x1 = torch.maximum(predicted_boxes[..., 0], target_boxes[..., 0])
    inter_y1 = torch.maximum(predicted_boxes[..., 1], target_boxes[..., 1])
    inter_x2 = torch.minimum(predicted_boxes[..., 2], target_boxes[..., 2])
    inter_y2 = torch.minimum(predicted_boxes[..., 3], target_boxes[..., 3])

    inter_w = (inter_x2 - inter_x1).clamp(min=0.0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0.0)
    intersection = inter_w * inter_h

    pred_area = (predicted_boxes[..., 2] - predicted_boxes[..., 0]).clamp(min=0.0) * (
        predicted_boxes[..., 3] - predicted_boxes[..., 1]
    ).clamp(min=0.0)
    target_area = (target_boxes[..., 2] - target_boxes[..., 0]).clamp(min=0.0) * (
        target_boxes[..., 3] - target_boxes[..., 1]
    ).clamp(min=0.0)
    union = pred_area + target_area - intersection
    return intersection / torch.clamp(union, min=eps)


def box_regression_loss(
    predicted_boxes: Tensor,
    target_boxes: Tensor,
    l1_weight: float = 1.0,
    iou_weight: float = 1.0,
) -> Tensor:
    predicted_boxes = canonicalize_boxes(predicted_boxes)
    target_boxes = canonicalize_boxes(target_boxes)
    l1 = F.smooth_l1_loss(predicted_boxes, target_boxes)
    iou = box_iou(predicted_boxes, target_boxes)
    iou_loss = 1.0 - iou.mean()
    return l1_weight * l1 + iou_weight * iou_loss


def grid_classification_loss(logits: Tensor, target_indices: Tensor) -> Tensor:
    return F.cross_entropy(logits, target_indices)


class BoxRegressionHead(nn.Module):
    def __init__(self, hidden_size: int, hidden_dim: int = 512) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden_size, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, pooled_hidden_state: Tensor) -> Tensor:
        raw = self.layers(pooled_hidden_state)
        first_corner = torch.sigmoid(raw[..., :2])
        second_corner = torch.sigmoid(raw[..., 2:])
        min_corner = torch.minimum(first_corner, second_corner)
        max_corner = torch.maximum(first_corner, second_corner)
        return torch.cat((min_corner, max_corner), dim=-1)


class GridClassificationHead(nn.Module):
    def __init__(self, hidden_size: int, num_cells: int, hidden_dim: int = 512) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden_size, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_cells),
        )

    def forward(self, pooled_hidden_state: Tensor) -> Tensor:
        return self.layers(pooled_hidden_state)


def infer_hidden_size(model: Any) -> int:
    candidate_paths = [
        ('config', 'hidden_size'),
        ('language_model', 'config', 'hidden_size'),
        ('model', 'config', 'hidden_size'),
        ('model', 'language_model', 'config', 'hidden_size'),
        ('base_model', 'model', 'model', 'language_model', 'config', 'hidden_size'),
    ]

    for path in candidate_paths:
        current = model
        for attribute in path:
            if not hasattr(current, attribute):
                current = None
                break
            current = getattr(current, attribute)
        if isinstance(current, int):
            return current

    raise AttributeError('Unable to infer hidden_size from model')


def extract_last_hidden_state(outputs: Any) -> Tensor:
    hidden_states = getattr(outputs, 'hidden_states', None)
    if not hidden_states:
        raise ValueError('Model outputs do not contain hidden_states. Ensure output_hidden_states=True.')
    return hidden_states[-1][:, -1, :]
