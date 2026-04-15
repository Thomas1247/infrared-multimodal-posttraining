from __future__ import annotations

from infrared_vl_eval_platform.error_analysis import (
    build_error_records,
    render_deepseek_review_markdown,
    summarize_error_records,
)


def test_build_error_records_detects_parse_and_prediction_failures() -> None:
    ground_truth = [
        {
            'id': 'sample::describe',
            'task_type': 'describe',
            'scene_name': 'normal',
            'scene_label': '无遮挡',
            'image': '/tmp/sample.jpg',
            'instruction': 'describe the infrared image',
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
            'scene_label': '部分遮挡-场景1',
            'image': '/tmp/sample2.jpg',
            'instruction': 'classify occlusion',
            'ground_truth': {
                'class_name': 'SUV',
                'occlusion': '部分遮挡-场景1',
            },
        },
        {
            'id': 'sample::coarse_localize',
            'task_type': 'coarse_localize',
            'scene_name': 'zd2',
            'scene_label': '部分遮挡-场景2',
            'image': '/tmp/sample3.jpg',
            'instruction': 'coarse localize',
            'ground_truth': {
                'class_name': 'bus',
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
                'class_name': 'car',
                'occlusion': '无遮挡',
                'boxes': [[40, 40, 60, 60]],
            },
        },
        {
            'id': 'sample::classify_occlusion',
            'raw_output': 'not a json payload',
        },
        {
            'id': 'sample::coarse_localize',
            'parsed_prediction': {
                'class_name': 'bus',
                'horizontal_position': '右侧',
                'vertical_position': '下方',
                'coarse_region': '图像下方右侧',
                'grid_position': [3, 3],
                'grid_size': [3, 3],
            },
        },
    ]

    errors = build_error_records(ground_truth, predictions, iou_threshold=0.5)

    assert len(errors) == 3

    describe_error = next(error for error in errors if error['id'] == 'sample::describe')
    assert set(describe_error['failure_types']) == {'class_mismatch', 'low_iou'}
    assert describe_error['metrics']['class_accuracy'] == 0.0
    assert describe_error['metrics']['mean_iou'] == 0.0

    parse_error = next(error for error in errors if error['id'] == 'sample::classify_occlusion')
    assert parse_error['failure_types'] == ['json_parse_failure']
    assert parse_error['metrics']['json_parse_rate'] == 0.0

    coarse_error = next(error for error in errors if error['id'] == 'sample::coarse_localize')
    assert set(coarse_error['failure_types']) == {
        'vertical_mismatch',
        'coarse_region_mismatch',
        'grid_mismatch',
    }
    assert coarse_error['metrics']['horizontal_accuracy'] == 1.0
    assert coarse_error['metrics']['vertical_accuracy'] == 0.0
    assert coarse_error['metrics']['grid_accuracy'] == 0.0


def test_summarize_error_records() -> None:
    error_records = [
        {
            'scene_name': 'normal',
            'task_type': 'describe',
            'failure_types': ['class_mismatch', 'low_iou'],
        },
        {
            'scene_name': 'zd1',
            'task_type': 'classify_occlusion',
            'failure_types': ['json_parse_failure'],
        },
        {
            'scene_name': 'zd1',
            'task_type': 'coarse_localize',
            'failure_types': ['grid_mismatch'],
        },
    ]

    summary = summarize_error_records(error_records)

    assert summary['error_count'] == 3
    assert summary['failure_type_counts']['low_iou'] == 1
    assert summary['failure_type_counts']['grid_mismatch'] == 1
    assert summary['task_type_counts']['coarse_localize'] == 1
    assert summary['scene_name_counts']['zd1'] == 2


def test_render_deepseek_review_markdown_outputs_chinese_summary() -> None:
    error_summary = {
        'error_count': 12,
        'failure_type_counts': {
            'class_mismatch': 5,
            'low_iou': 4,
            'json_parse_failure': 3,
        },
        'task_type_counts': {
            'describe': 6,
            'localize': 4,
            'coarse_localize': 2,
        },
        'scene_name_counts': {
            'normal': 2,
            'zd1': 4,
            'zd2': 6,
        },
    }
    parsed_review = {
        'global_diagnosis': '当前模型主要问题集中在类别混淆、定位框偏移和输出格式不稳定。',
        'common_failure_patterns': [
            '遮挡场景下容易把 PK 误判为 SUV。',
            {'title': '定位偏移', 'detail': '车辆靠近边缘时框偏小。'},
        ],
        'data_actions': ['补充 zd2 遮挡样本并复查框标注质量。'],
        'prompt_actions': ['强化必须输出合法 JSON 的约束。'],
        'training_actions': ['增加遮挡样本权重并加入定位任务复训。'],
        'priority_list': [
            '先修复 JSON 输出稳定性，再补遮挡场景数据。',
            '针对 PK 与 SUV 做难例回灌。',
        ],
    }

    markdown = render_deepseek_review_markdown(
        error_summary=error_summary,
        parsed_review=parsed_review,
        raw_text='原始回复示例',
        selected_case_count=20,
    )

    assert '# DeepSeek 难例分析报告' in markdown
    assert '## 执行摘要' in markdown
    assert '本次共分析 12 条难例' in markdown
    assert '类别混淆' in markdown
    assert '## 改进建议' in markdown
    assert '数据层' in markdown
    assert '提示词层' in markdown
    assert '训练层' in markdown
    assert '## 优先级行动清单' in markdown
    assert '## 附录：原始结构化结果' in markdown
