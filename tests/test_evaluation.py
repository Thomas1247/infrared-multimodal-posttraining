from __future__ import annotations

import shutil
from pathlib import Path

from infrared_vl_eval_platform.evaluation import (
    build_score_summary,
    compute_iou,
    evaluate_predictions,
    load_jsonl,
    parse_prediction_payload,
    render_markdown_report,
)


def _make_case_root(case_name: str) -> Path:
    case_root = Path(__file__).resolve().parents[1] / '.tmp_tests' / case_name
    shutil.rmtree(case_root, ignore_errors=True)
    case_root.mkdir(parents=True, exist_ok=True)
    return case_root


def test_parse_prediction_payload_from_code_block() -> None:
    payload = parse_prediction_payload("```json\n{\"class_name\":\"PK\",\"boxes\":[[0,0,10,10]]}\n```")
    assert payload == {'class_name': 'PK', 'boxes': [[0, 0, 10, 10]]}


def test_load_jsonl_supports_concatenated_json_objects() -> None:
    case_root = _make_case_root('evaluation_concat_json')
    try:
        prediction_file = case_root / 'predictions.jsonl'
        prediction_file.write_text(
            '{"id":"sample::describe","task_type":"describe"}'
            '{"id":"sample::localize","task_type":"localize"}\n'
            '{"id":"sample::coarse_localize","task_type":"coarse_localize"}',
            encoding='utf-8',
        )

        records = load_jsonl(prediction_file)

        assert [record['id'] for record in records] == [
            'sample::describe',
            'sample::localize',
            'sample::coarse_localize',
        ]
    finally:
        shutil.rmtree(case_root, ignore_errors=True)


def test_compute_iou() -> None:
    assert compute_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert round(compute_iou([0, 0, 10, 10], [5, 5, 15, 15]), 4) == 0.1429


def test_evaluate_predictions_accepts_flat_predicted_box_list() -> None:
    ground_truth = [
        {
            'id': 'sample::localize',
            'task_type': 'localize',
            'scene_name': 'normal',
            'ground_truth': {
                'class_name': 'PK',
                'boxes': [[10, 10, 30, 30]],
                'image_size': [100, 100],
            },
        },
    ]
    predictions = [
        {
            'id': 'sample::localize',
            'parsed_prediction': {
                'class_name': 'PK',
                'boxes': [10, 10, 30, 30],
                'image_size': [100, 100],
            },
        },
    ]

    summary = evaluate_predictions(ground_truth, predictions)

    assert summary['task_summary']['localize']['class_accuracy'] == 1.0
    assert summary['task_summary']['localize']['mean_iou'] == 1.0


def test_evaluate_predictions_summary() -> None:
    ground_truth = [
        {
            'id': 'sample::describe',
            'task_type': 'describe',
            'scene_name': 'normal',
            'ground_truth': {
                'class_name': 'PK',
                'occlusion': '无遮挡',
                'boxes': [[10, 10, 30, 30]],
            },
        },
        {
            'id': 'sample::classify_occlusion',
            'task_type': 'classify_occlusion',
            'scene_name': 'zd1',
            'ground_truth': {
                'class_name': 'PK',
                'occlusion': '部分遮挡-场景1',
            },
        },
        {
            'id': 'sample::localize',
            'task_type': 'localize',
            'scene_name': 'normal',
            'ground_truth': {
                'class_name': 'PK',
                'boxes': [[10, 10, 30, 30]],
                'image_size': [100, 100],
            },
        },
        {
            'id': 'sample::coarse_localize',
            'task_type': 'coarse_localize',
            'scene_name': 'zd2',
            'ground_truth': {
                'class_name': 'SUV',
                'horizontal_position': '右侧',
                'vertical_position': '上方',
                'coarse_region': '图像上方右侧',
                'grid_position': [1, 3],
                'grid_size': [3, 3],
            },
        },
    ]
    predictions = [
        {
            'id': 'sample::describe',
            'parsed_prediction': {
                'class_name': 'PK',
                'occlusion': '无遮挡',
                'boxes': [[10, 10, 30, 30]],
            },
        },
        {
            'id': 'sample::classify_occlusion',
            'raw_output': '{"class_name":"PK","occlusion":"部分遮挡-场景1"}',
        },
        {
            'id': 'sample::localize',
            'parsed_prediction': {
                'class_name': 'PK',
                'boxes': [[10, 10, 30, 30]],
                'image_size': [100, 100],
            },
        },
        {
            'id': 'sample::coarse_localize',
            'parsed_prediction': {
                'class_name': 'SUV',
                'horizontal_position': '右侧',
                'vertical_position': '上方',
                'coarse_region': '图像上方右侧',
                'grid_position': [1, 3],
                'grid_size': [3, 3],
            },
        },
    ]

    summary = evaluate_predictions(ground_truth, predictions)

    assert summary['task_summary']['describe']['class_accuracy'] == 1.0
    assert summary['task_summary']['describe']['occlusion_accuracy'] == 1.0
    assert summary['task_summary']['describe']['mean_iou'] == 1.0
    assert summary['task_summary']['classify_occlusion']['occlusion_accuracy'] == 1.0
    assert summary['task_summary']['coarse_localize']['horizontal_accuracy'] == 1.0
    assert summary['task_summary']['coarse_localize']['vertical_accuracy'] == 1.0
    assert summary['task_summary']['coarse_localize']['coarse_region_accuracy'] == 1.0
    assert summary['task_summary']['coarse_localize']['grid_accuracy'] == 1.0
    assert summary['scene_summary']['normal']['mean_iou'] == 1.0
    assert summary['score_summary']['total_score'] == 100.0
    assert summary['score_summary']['grade'] == 'A+'


def test_build_score_summary_and_markdown_report_are_chinese_and_direct() -> None:
    summary = {
        'task_summary': {
            'describe': {
                'json_parse_rate': 1.0,
                'class_accuracy': 0.7431,
                'occlusion_accuracy': 0.7431,
                'mean_iou': 0.0264,
            },
            'classify_occlusion': {
                'json_parse_rate': 1.0,
                'class_accuracy': 0.7202,
                'occlusion_accuracy': 0.7569,
            },
            'localize': {
                'json_parse_rate': 1.0,
                'class_accuracy': 0.7431,
                'mean_iou': 0.0326,
            },
            'coarse_localize': {
                'json_parse_rate': 1.0,
                'class_accuracy': 0.7615,
                'horizontal_accuracy': 0.9633,
                'vertical_accuracy': 0.9771,
                'coarse_region_accuracy': 0.9450,
                'grid_accuracy': 0.9450,
            },
        },
        'scene_summary': {
            'normal': {
                'json_parse_rate': 1.0,
                'class_accuracy': 0.8039,
                'occlusion_accuracy': 0.9706,
                'mean_iou': 0.0046,
                'horizontal_accuracy': 0.9902,
                'vertical_accuracy': 1.0,
                'coarse_region_accuracy': 0.9902,
                'grid_accuracy': 0.9902,
            },
            'zd1': {
                'json_parse_rate': 1.0,
                'class_accuracy': 0.7009,
                'occlusion_accuracy': 0.1964,
                'mean_iou': 0.0599,
                'horizontal_accuracy': 0.9464,
                'vertical_accuracy': 1.0,
                'coarse_region_accuracy': 0.9464,
                'grid_accuracy': 0.9464,
            },
            'zd2': {
                'json_parse_rate': 1.0,
                'class_accuracy': 0.6750,
                'occlusion_accuracy': 0.8917,
                'mean_iou': 0.0434,
                'horizontal_accuracy': 0.9333,
                'vertical_accuracy': 0.9167,
                'coarse_region_accuracy': 0.8667,
                'grid_accuracy': 0.8667,
            },
        },
        'prediction_count': 872,
        'ground_truth_count': 872,
    }

    score_summary = build_score_summary(summary)
    report = render_markdown_report(summary)

    assert score_summary['parse_score'] == 100.0
    assert score_summary['classification_score'] == 76.15
    assert score_summary['occlusion_score'] == 75.69
    assert score_summary['coarse_localization_score'] == 95.76
    assert score_summary['iou_score'] == 3.26
    assert score_summary['total_score'] == 74.37
    assert score_summary['best_scene'] == 'normal'
    assert score_summary['weakest_scene'] == 'zd1'
    assert '综合得分' in report
    assert '粗定位得分' in report
    assert '最优场景' in report
    assert 'normal' in report


