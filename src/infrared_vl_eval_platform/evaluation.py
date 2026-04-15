from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable


EXACT_MATCH_METRICS = [
    ('class_name', 'class_accuracy'),
    ('occlusion', 'occlusion_accuracy'),
    ('horizontal_position', 'horizontal_accuracy'),
    ('vertical_position', 'vertical_accuracy'),
    ('coarse_region', 'coarse_region_accuracy'),
    ('grid_position', 'grid_accuracy'),
]

TASK_LABELS_ZH = {
    'describe': '图像描述任务',
    'classify_occlusion': '遮挡判断任务',
    'localize': '定位任务',
    'coarse_localize': '粗定位任务',
}

SCENE_LABELS_ZH = {
    'normal': '无遮挡',
    'zd1': '部分遮挡-场景1',
    'zd2': '部分遮挡-场景2',
}

METRIC_LABELS_ZH = {
    'json_parse_rate': 'JSON解析正确率',
    'class_accuracy': '分类正确率',
    'occlusion_accuracy': '遮挡判断正确率',
    'mean_iou': 'IoU平均得分',
    'horizontal_accuracy': '水平粗定位正确率',
    'vertical_accuracy': '垂直粗定位正确率',
    'coarse_region_accuracy': '粗区域判断正确率',
    'grid_accuracy': '网格定位正确率',
}

SCORE_WEIGHTS = {
    'parse_score': 0.10,
    'classification_score': 0.20,
    'occlusion_score': 0.20,
    'coarse_localization_score': 0.35,
    'iou_score': 0.15,
}


def load_jsonl(path: str | Path) -> list[dict]:
    text = Path(path).read_text(encoding='utf-8')
    decoder = json.JSONDecoder()
    records: list[dict] = []
    index = 0
    text_length = len(text)

    while index < text_length:
        while index < text_length and text[index].isspace():
            index += 1
        if index >= text_length:
            break
        record, next_index = decoder.raw_decode(text, index)
        records.append(record)
        index = next_index
    return records


def parse_prediction_payload(raw_value: object) -> dict | None:
    if raw_value is None:
        return None
    if isinstance(raw_value, dict):
        return raw_value
    if not isinstance(raw_value, str):
        return None

    text = raw_value.strip()
    if not text:
        return None

    if text.startswith('```'):
        text = text.strip('`')
        if text.startswith('json'):
            text = text[4:].strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find('{')
        end = text.rfind('}')
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None


def normalize_boxes(raw_boxes: object) -> list[list[int]]:
    if raw_boxes is None:
        return []
    if isinstance(raw_boxes, (list, tuple)):
        if len(raw_boxes) == 4 and all(isinstance(value, (int, float)) for value in raw_boxes):
            return [[int(round(float(value))) for value in raw_boxes]]

        normalized: list[list[int]] = []
        for box in raw_boxes:
            if isinstance(box, (list, tuple)) and len(box) == 4 and all(isinstance(value, (int, float)) for value in box):
                normalized.append([int(round(float(value))) for value in box])
        return normalized
    return []


def compute_iou(box_a: list[int] | tuple[int, int, int, int], box_b: list[int] | tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    if union == 0:
        return 0.0
    return intersection / union


def average_best_iou(reference_boxes: list[list[int]], predicted_boxes: list[list[int]]) -> float:
    reference_boxes = normalize_boxes(reference_boxes)
    predicted_boxes = normalize_boxes(predicted_boxes)
    if not reference_boxes or not predicted_boxes:
        return 0.0

    scores: list[float] = []
    for reference_box in reference_boxes:
        best_score = max(compute_iou(reference_box, predicted_box) for predicted_box in predicted_boxes)
        scores.append(best_score)
    return sum(scores) / len(scores)


def _safe_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _task_metric(task_summary: dict, task_name: str, metric_name: str) -> float | None:
    metric_value = task_summary.get(task_name, {}).get(metric_name)
    if metric_value is None:
        return None
    return float(metric_value)


def _average_available(values: Iterable[float | None]) -> float:
    collected = [value for value in values if value is not None]
    return sum(collected) / len(collected) if collected else 0.0


def _coarse_localization_score(metrics: dict) -> float:
    return _average_available(
        [
            metrics.get('horizontal_accuracy'),
            metrics.get('vertical_accuracy'),
            metrics.get('coarse_region_accuracy'),
            metrics.get('grid_accuracy'),
        ]
    ) * 100.0


def _grade_from_score(score: float) -> str:
    if score >= 95:
        return 'A+'
    if score >= 90:
        return 'A'
    if score >= 85:
        return 'A-'
    if score >= 80:
        return 'B+'
    if score >= 70:
        return 'B'
    if score >= 60:
        return 'C'
    return 'D'


def _weighted_total(parse_score: float, classification_score: float, occlusion_score: float, coarse_localization_score: float, iou_score: float) -> float:
    return (
        SCORE_WEIGHTS['parse_score'] * parse_score
        + SCORE_WEIGHTS['classification_score'] * classification_score
        + SCORE_WEIGHTS['occlusion_score'] * occlusion_score
        + SCORE_WEIGHTS['coarse_localization_score'] * coarse_localization_score
        + SCORE_WEIGHTS['iou_score'] * iou_score
    )


def build_score_summary(summary: dict) -> dict:
    task_summary = summary.get('task_summary', {})
    scene_summary = summary.get('scene_summary', {})

    parse_score = round(_average_available(task.get('json_parse_rate') for task in task_summary.values()) * 100.0, 2)

    classification_source = _task_metric(task_summary, 'coarse_localize', 'class_accuracy')
    if classification_source is None:
        classification_source = _average_available(task.get('class_accuracy') for task in task_summary.values())
    classification_score = round(classification_source * 100.0, 2)

    occlusion_source = _task_metric(task_summary, 'classify_occlusion', 'occlusion_accuracy')
    if occlusion_source is None:
        occlusion_source = _average_available(task.get('occlusion_accuracy') for task in task_summary.values())
    occlusion_score = round(occlusion_source * 100.0, 2)

    coarse_localization_score = round(_coarse_localization_score(task_summary.get('coarse_localize', {})), 2)

    iou_source = _task_metric(task_summary, 'localize', 'mean_iou')
    if iou_source is None:
        iou_source = _average_available(task.get('mean_iou') for task in task_summary.values())
    iou_score = round(iou_source * 100.0, 2)

    total_score = round(
        _weighted_total(
            parse_score=parse_score,
            classification_score=classification_score,
            occlusion_score=occlusion_score,
            coarse_localization_score=coarse_localization_score,
            iou_score=iou_score,
        ),
        2,
    )

    scene_scores = {}
    for scene_name, metrics in scene_summary.items():
        scene_parse = float(metrics.get('json_parse_rate', 0.0)) * 100.0
        scene_class = float(metrics.get('class_accuracy', 0.0)) * 100.0
        scene_occlusion = float(metrics.get('occlusion_accuracy', 0.0)) * 100.0
        scene_coarse = _coarse_localization_score(metrics)
        scene_iou = float(metrics.get('mean_iou', 0.0)) * 100.0
        scene_scores[scene_name] = round(
            _weighted_total(
                parse_score=scene_parse,
                classification_score=scene_class,
                occlusion_score=scene_occlusion,
                coarse_localization_score=scene_coarse,
                iou_score=scene_iou,
            ),
            2,
        )

    best_scene = max(scene_scores, key=scene_scores.get) if scene_scores else ''
    weakest_scene = min(scene_scores, key=scene_scores.get) if scene_scores else ''

    strengths: list[str] = []
    weaknesses: list[str] = []
    if coarse_localization_score >= 85:
        strengths.append('粗定位表现突出')
    if parse_score >= 95:
        strengths.append('输出格式稳定')
    if iou_score < 20:
        weaknesses.append('精定位 IoU 偏低')
    if occlusion_score < 70:
        weaknesses.append('遮挡判断仍需加强')
    if not strengths:
        strengths.append('基础识别能力可用')
    if not weaknesses:
        weaknesses.append('当前主要指标较均衡')

    summary_text_zh = (
        f"模型当前综合得分为 {total_score:.2f} / 100，评级 {_grade_from_score(total_score)}。"
        f"优势在于{'、'.join(strengths)}；"
        f"短板主要是{'、'.join(weaknesses)}。"
        f"最佳场景为 {SCENE_LABELS_ZH.get(best_scene, best_scene)}，"
        f"最弱场景为 {SCENE_LABELS_ZH.get(weakest_scene, weakest_scene)}。"
    )

    return {
        'parse_score': parse_score,
        'classification_score': classification_score,
        'occlusion_score': occlusion_score,
        'coarse_localization_score': coarse_localization_score,
        'iou_score': iou_score,
        'total_score': total_score,
        'grade': _grade_from_score(total_score),
        'best_scene': best_scene,
        'weakest_scene': weakest_scene,
        'scene_scores': scene_scores,
        'summary_text_zh': summary_text_zh,
        'weights': dict(SCORE_WEIGHTS),
    }


def _format_metric_score(metric_name: str, value: float) -> str:
    if metric_name in {'json_parse_rate', 'class_accuracy', 'occlusion_accuracy', 'mean_iou', 'horizontal_accuracy', 'vertical_accuracy', 'coarse_region_accuracy', 'grid_accuracy'}:
        return f'{value * 100:.2f} / 100'
    return f'{value:.4f}'


def evaluate_predictions(ground_truth_records: Iterable[dict], prediction_records: Iterable[dict]) -> dict:
    prediction_records = list(prediction_records)
    reference_by_id = {record['id']: record for record in ground_truth_records}
    metrics: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    scene_metrics: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for prediction_record in prediction_records:
        record_id = prediction_record['id']
        if record_id not in reference_by_id:
            continue

        reference = reference_by_id[record_id]
        parsed_prediction = prediction_record.get('parsed_prediction')
        if parsed_prediction is None:
            parsed_prediction = parse_prediction_payload(prediction_record.get('raw_output'))

        task_type = reference['task_type']
        scene_name = reference['scene_name']
        ground_truth = reference['ground_truth']

        parsed_ok = 1.0 if parsed_prediction is not None else 0.0
        metrics[task_type]['json_parse_rate'].append(parsed_ok)
        scene_metrics[scene_name]['json_parse_rate'].append(parsed_ok)

        if parsed_prediction is None:
            continue

        for field_name, metric_name in EXACT_MATCH_METRICS:
            if field_name not in ground_truth:
                continue
            match = 1.0 if parsed_prediction.get(field_name) == ground_truth.get(field_name) else 0.0
            metrics[task_type][metric_name].append(match)
            scene_metrics[scene_name][metric_name].append(match)

        if 'boxes' in ground_truth:
            iou = average_best_iou(
                normalize_boxes(ground_truth.get('boxes', [])),
                normalize_boxes(parsed_prediction.get('boxes', [])),
            )
            metrics[task_type]['mean_iou'].append(iou)
            scene_metrics[scene_name]['mean_iou'].append(iou)

    task_summary = {
        task_name: {metric_name: round(_safe_mean(values), 4) for metric_name, values in metric_values.items()}
        for task_name, metric_values in metrics.items()
    }
    scene_summary = {
        scene_name: {metric_name: round(_safe_mean(values), 4) for metric_name, values in metric_values.items()}
        for scene_name, metric_values in scene_metrics.items()
    }

    summary = {
        'task_summary': task_summary,
        'scene_summary': scene_summary,
        'prediction_count': len(prediction_records),
        'ground_truth_count': len(reference_by_id),
    }
    summary['score_summary'] = build_score_summary(summary)
    return summary


def render_markdown_report(summary: dict) -> str:
    score_summary = summary.get('score_summary') or build_score_summary(summary)
    lines = [
        '# 自动评测报告',
        '',
        f"- 样本标注条目数: {summary['ground_truth_count']}",
        f"- 预测条目数: {summary['prediction_count']}",
        '',
        '## 综合评分卡',
        f"- 综合得分: {score_summary['total_score']:.2f} / 100",
        f"- 评级: {score_summary['grade']}",
        f"- JSON解析得分: {score_summary['parse_score']:.2f} / 100",
        f"- 分类得分: {score_summary['classification_score']:.2f} / 100",
        f"- 遮挡判断得分: {score_summary['occlusion_score']:.2f} / 100",
        f"- 粗定位得分: {score_summary['coarse_localization_score']:.2f} / 100",
        f"- IoU得分: {score_summary['iou_score']:.2f} / 100",
        f"- 最优场景: {SCENE_LABELS_ZH.get(score_summary['best_scene'], score_summary['best_scene'])}",
        f"- 最弱场景: {SCENE_LABELS_ZH.get(score_summary['weakest_scene'], score_summary['weakest_scene'])}",
        '',
        '## 一句话结论',
        score_summary['summary_text_zh'],
        '',
        '## 按任务汇总',
    ]

    for task_name, metrics in sorted(summary['task_summary'].items()):
        lines.append(f"### {TASK_LABELS_ZH.get(task_name, task_name)} ({task_name})")
        for metric_name, value in sorted(metrics.items()):
            lines.append(f"- {METRIC_LABELS_ZH.get(metric_name, metric_name)}: {_format_metric_score(metric_name, value)}")
        lines.append('')

    lines.append('## 按场景汇总')
    for scene_name, metrics in sorted(summary['scene_summary'].items()):
        scene_score = score_summary['scene_scores'].get(scene_name)
        scene_title = SCENE_LABELS_ZH.get(scene_name, scene_name)
        lines.append(f"### {scene_title} ({scene_name})")
        if scene_score is not None:
            lines.append(f"- 场景综合分: {scene_score:.2f} / 100")
        for metric_name, value in sorted(metrics.items()):
            lines.append(f"- {METRIC_LABELS_ZH.get(metric_name, metric_name)}: {_format_metric_score(metric_name, value)}")
        lines.append('')

    return '\n'.join(lines).strip() + '\n'
