from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from infrared_vl_eval_platform.evaluation import build_score_summary


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_path: str
    slug: str


def slugify_name(name: str) -> str:
    normalized = re.sub(r'[^a-zA-Z0-9]+', '-', name.strip().lower())
    normalized = normalized.strip('-')
    return normalized or 'model'


def parse_model_spec(raw_spec: str) -> ModelSpec:
    if '=' not in raw_spec:
        raise ValueError('Model spec must use the format name=/path/to/model')
    name, model_path = raw_spec.split('=', 1)
    name = name.strip()
    model_path = model_path.strip()
    if not name or not model_path:
        raise ValueError('Model spec must contain both name and model path')
    return ModelSpec(name=name, model_path=model_path, slug=slugify_name(name))


def extract_primary_score(summary: dict, primary_task: str, primary_metric: str) -> float:
    task_summary = summary.get('task_summary', {})
    metric_value = task_summary.get(primary_task, {}).get(primary_metric, 0.0)
    return float(metric_value)


def build_leaderboard_rows(
    run_results: Iterable[dict],
    primary_task: str,
    primary_metric: str,
) -> list[dict]:
    rows = []
    for result in run_results:
        summary = result['summary']
        score_summary = summary.get('score_summary') or build_score_summary(summary)
        rows.append(
            {
                'name': result['name'],
                'slug': slugify_name(result['name']),
                'primary_task': primary_task,
                'primary_metric': primary_metric,
                'primary_score': round(extract_primary_score(summary, primary_task, primary_metric), 4),
                'total_score': round(float(score_summary.get('total_score', 0.0)), 2),
                'grade': score_summary.get('grade', ''),
                'classification_score': round(float(score_summary.get('classification_score', 0.0)), 2),
                'occlusion_score': round(float(score_summary.get('occlusion_score', 0.0)), 2),
                'coarse_localization_score': round(float(score_summary.get('coarse_localization_score', 0.0)), 2),
                'iou_score': round(float(score_summary.get('iou_score', 0.0)), 2),
                'prediction_count': summary.get('prediction_count', 0),
                'ground_truth_count': summary.get('ground_truth_count', 0),
            }
        )
    rows.sort(key=lambda item: (-item['total_score'], -item['primary_score'], item['name']))
    return rows


def render_leaderboard_markdown(rows: Iterable[dict]) -> str:
    rows = list(rows)
    lines = [
        '# 多模型评测总榜',
        '',
        '| 排名 | 模型 | 综合得分 | 评级 | 主指标 | 主指标分数 | 分类得分 | 遮挡得分 | 粗定位得分 | IoU得分 | 预测数 | 标注数 |',
        '| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for index, row in enumerate(rows, start=1):
        lines.append(
            f"| {index} | {row.get('name', '')} | {row.get('total_score', 0.0):.2f} | {row.get('grade', '')} | {row.get('primary_task', '')}.{row.get('primary_metric', '')} | {row.get('primary_score', 0.0):.4f} | {row.get('classification_score', 0.0):.2f} | {row.get('occlusion_score', 0.0):.2f} | {row.get('coarse_localization_score', 0.0):.2f} | {row.get('iou_score', 0.0):.2f} | {row.get('prediction_count', 0)} | {row.get('ground_truth_count', 0)} |"
        )
    return '\n'.join(lines) + '\n'


def ensure_output_dir(path: str | Path) -> Path:
    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir
