from __future__ import annotations

import json
from collections import Counter
from typing import Iterable

from infrared_vl_eval_platform.evaluation import average_best_iou, parse_prediction_payload


EXACT_MATCH_FAILURES = [
    ('class_name', 'class_accuracy', 'class_mismatch'),
    ('occlusion', 'occlusion_accuracy', 'occlusion_mismatch'),
    ('horizontal_position', 'horizontal_accuracy', 'horizontal_mismatch'),
    ('vertical_position', 'vertical_accuracy', 'vertical_mismatch'),
    ('coarse_region', 'coarse_region_accuracy', 'coarse_region_mismatch'),
    ('grid_position', 'grid_accuracy', 'grid_mismatch'),
]
FAILURE_LABELS = {
    'class_mismatch': '类别判断错误',
    'occlusion_mismatch': '遮挡判断错误',
    'horizontal_mismatch': '水平位置错误',
    'vertical_mismatch': '垂直位置错误',
    'coarse_region_mismatch': '粗粒度区域错误',
    'grid_mismatch': '网格位置错误',
    'low_iou': '定位框偏差较大',
    'json_parse_failure': '输出 JSON 解析失败',
}
TASK_LABELS = {
    'describe': '目标描述',
    'classify_occlusion': '遮挡识别',
    'localize': '精确定位',
    'coarse_localize': '粗定位',
}
SCENE_LABELS = {
    'normal': '无遮挡',
    'zd1': '部分遮挡-场景1',
    'zd2': '部分遮挡-场景2',
}


def _append_failure(failure_types: list[str], failure_type: str) -> None:
    if failure_type not in failure_types:
        failure_types.append(failure_type)



def build_error_records(
    ground_truth_records: Iterable[dict],
    prediction_records: Iterable[dict],
    iou_threshold: float = 0.5,
) -> list[dict]:
    reference_by_id = {record['id']: record for record in ground_truth_records}
    error_records: list[dict] = []

    for prediction_record in prediction_records:
        record_id = prediction_record.get('id')
        if record_id not in reference_by_id:
            continue

        reference = reference_by_id[record_id]
        ground_truth = reference.get('ground_truth', {})
        parsed_prediction = prediction_record.get('parsed_prediction')
        if parsed_prediction is None:
            parsed_prediction = parse_prediction_payload(prediction_record.get('raw_output'))

        metrics = {'json_parse_rate': 1.0 if parsed_prediction is not None else 0.0}
        failure_types: list[str] = []

        if parsed_prediction is None:
            _append_failure(failure_types, 'json_parse_failure')
        else:
            for field_name, metric_name, failure_name in EXACT_MATCH_FAILURES:
                if field_name not in ground_truth:
                    continue
                accuracy = 1.0 if parsed_prediction.get(field_name) == ground_truth.get(field_name) else 0.0
                metrics[metric_name] = accuracy
                if accuracy == 0.0:
                    _append_failure(failure_types, failure_name)

            if 'boxes' in ground_truth:
                mean_iou = average_best_iou(ground_truth.get('boxes', []), parsed_prediction.get('boxes', []))
                metrics['mean_iou'] = round(mean_iou, 4)
                if mean_iou < iou_threshold:
                    _append_failure(failure_types, 'low_iou')

        if failure_types:
            error_records.append(
                {
                    'id': record_id,
                    'task_type': reference.get('task_type'),
                    'scene_name': reference.get('scene_name'),
                    'scene_label': reference.get('scene_label'),
                    'image': reference.get('image'),
                    'instruction': reference.get('instruction'),
                    'ground_truth': ground_truth,
                    'raw_output': prediction_record.get('raw_output', ''),
                    'parsed_prediction': parsed_prediction,
                    'metrics': metrics,
                    'failure_types': failure_types,
                }
            )

    return error_records



def summarize_error_records(error_records: Iterable[dict]) -> dict:
    error_records = list(error_records)
    failure_type_counter = Counter()
    task_type_counter = Counter()
    scene_name_counter = Counter()

    for record in error_records:
        task_type_counter[record.get('task_type')] += 1
        scene_name_counter[record.get('scene_name')] += 1
        for failure_type in record.get('failure_types', []):
            failure_type_counter[failure_type] += 1

    return {
        'error_count': len(error_records),
        'failure_type_counts': dict(sorted(failure_type_counter.items())),
        'task_type_counts': dict(sorted(task_type_counter.items())),
        'scene_name_counts': dict(sorted(scene_name_counter.items())),
    }



def _format_ranked_counts(counts: dict[str, int], label_map: dict[str, str]) -> str:
    if not counts:
        return '暂无明显集中项'
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return '；'.join(f"{label_map.get(name, name)} {count} 次" for name, count in ranked)



def _stringify_value(value: object) -> str:
    if value is None:
        return '未提供'
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        return '，'.join(_stringify_value(item) for item in value) if value else '未提供'
    if isinstance(value, dict):
        return '；'.join(f"{key}: {_stringify_value(item)}" for key, item in value.items())
    return str(value)



def _render_list_section(title: str, value: object) -> list[str]:
    lines = [title]
    if not value:
        lines.append('- 暂无')
        lines.append('')
        return lines

    if isinstance(value, str):
        lines.append(value)
        lines.append('')
        return lines

    if isinstance(value, dict):
        for key, item in value.items():
            lines.append(f'- {key}: {_stringify_value(item)}')
        lines.append('')
        return lines

    if isinstance(value, list):
        for item in value:
            if isinstance(item, str):
                lines.append(f'- {item}')
            elif isinstance(item, dict):
                preferred_title = item.get('title') or item.get('name') or item.get('pattern') or item.get('action')
                if preferred_title:
                    detail = {key: val for key, val in item.items() if key not in {'title', 'name', 'pattern', 'action'}}
                    detail_text = _stringify_value(detail) if detail else ''
                    line = f'- {preferred_title}'
                    if detail_text:
                        line += f'：{detail_text}'
                    lines.append(line)
                else:
                    lines.append(f'- {_stringify_value(item)}')
            else:
                lines.append(f'- {_stringify_value(item)}')
        lines.append('')
        return lines

    lines.append(f'- {_stringify_value(value)}')
    lines.append('')
    return lines



def render_deepseek_review_markdown(
    error_summary: dict,
    parsed_review: dict | None,
    raw_text: str = '',
    selected_case_count: int | None = None,
) -> str:
    error_count = error_summary.get('error_count', 0)
    failure_summary = _format_ranked_counts(error_summary.get('failure_type_counts', {}), FAILURE_LABELS)
    task_summary = _format_ranked_counts(error_summary.get('task_type_counts', {}), TASK_LABELS)
    scene_summary = _format_ranked_counts(error_summary.get('scene_name_counts', {}), SCENE_LABELS)

    lines = [
        '# DeepSeek 难例分析报告',
        '',
        '## 执行摘要',
        f'本次共分析 {error_count} 条难例，送审 {selected_case_count if selected_case_count is not None else "未知"} 条。',
        f'主要失败类型：{failure_summary}。',
        f'问题任务分布：{task_summary}。',
        f'问题场景分布：{scene_summary}。',
        '',
    ]

    if parsed_review is None:
        lines.extend(
            [
                '## 整体诊断',
                '结构化解析失败，当前只能展示原始回复，请先检查 DeepSeek 返回是否为合法 JSON。',
                '',
                '## 附录：原始回复',
                raw_text or '无原始回复内容',
                '',
            ]
        )
        return '\n'.join(lines).strip() + '\n'

    lines.extend(
        [
            '## 整体诊断',
            _stringify_value(parsed_review.get('global_diagnosis')),
            '',
        ]
    )
    lines.extend(_render_list_section('## 常见失败模式', parsed_review.get('common_failure_patterns')))
    lines.append('## 改进建议')
    lines.append('')
    lines.extend(_render_list_section('### 数据层', parsed_review.get('data_actions')))
    lines.extend(_render_list_section('### 提示词层', parsed_review.get('prompt_actions')))
    lines.extend(_render_list_section('### 训练层', parsed_review.get('training_actions')))
    lines.extend(_render_list_section('## 优先级行动清单', parsed_review.get('priority_list')))
    lines.extend(
        [
            '## 附录：原始结构化结果',
            '```json',
            json.dumps(parsed_review, ensure_ascii=False, indent=2),
            '```',
            '',
        ]
    )
    if raw_text:
        lines.extend(
            [
                '## 附录：原始文本回复',
                raw_text,
                '',
            ]
        )
    return '\n'.join(lines).strip() + '\n'
