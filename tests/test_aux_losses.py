from __future__ import annotations

import math

import pytest

from infrared_vl_eval_platform.aux_losses import (
    box_regression_loss,
    build_box_target,
    build_grid_target,
    grid_position_to_index,
    normalize_xyxy_box,
    primary_box_from_boxes,
)


def test_primary_box_from_boxes_uses_largest_area() -> None:
    boxes = [
        [10, 10, 30, 30],
        [0, 0, 20, 20],
        [5, 5, 15, 60],
    ]

    assert primary_box_from_boxes(boxes) == (5, 5, 15, 60)


def test_normalize_xyxy_box_scales_by_image_size() -> None:
    normalized = normalize_xyxy_box((10, 20, 60, 80), image_size=(100, 200))

    assert normalized == pytest.approx((0.1, 0.1, 0.6, 0.4))


def test_build_box_target_reads_localize_record() -> None:
    record = {
        'task_type': 'localize',
        'ground_truth': {
            'class_name': 'PK',
            'boxes': [[10, 20, 60, 80], [15, 25, 30, 40]],
            'image_size': [100, 200],
        },
    }

    target = build_box_target(record)

    assert target.class_name == 'PK'
    assert target.image_size == (100, 200)
    assert target.primary_box_xyxy == (10, 20, 60, 80)
    assert target.normalized_xyxy == pytest.approx((0.1, 0.1, 0.6, 0.4))


def test_grid_position_to_index_is_row_major_zero_based() -> None:
    assert grid_position_to_index((1, 1), grid_size=(3, 3)) == 0
    assert grid_position_to_index((1, 3), grid_size=(3, 3)) == 2
    assert grid_position_to_index((2, 2), grid_size=(3, 3)) == 4
    assert grid_position_to_index((3, 3), grid_size=(3, 3)) == 8


def test_build_grid_target_reads_coarse_localize_record() -> None:
    record = {
        'task_type': 'coarse_localize',
        'ground_truth': {
            'class_name': 'SUV',
            'grid_position': [1, 3],
            'grid_size': [3, 3],
            'horizontal_position': '右侧',
            'vertical_position': '上方',
        },
    }

    target = build_grid_target(record)

    assert target.class_name == 'SUV'
    assert target.grid_position == (1, 3)
    assert target.grid_size == (3, 3)
    assert target.grid_index == 2


def test_box_regression_loss_is_zero_for_identical_boxes() -> None:
    torch = pytest.importorskip('torch')

    predicted = torch.tensor([[0.1, 0.1, 0.6, 0.4]], dtype=torch.float32)
    target = torch.tensor([[0.1, 0.1, 0.6, 0.4]], dtype=torch.float32)

    loss = box_regression_loss(predicted, target, l1_weight=1.0, iou_weight=1.0)

    assert math.isclose(loss.item(), 0.0, abs_tol=1e-8)
