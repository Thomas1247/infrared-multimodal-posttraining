from __future__ import annotations

from infrared_vl_eval_platform.benchmark import (
    build_leaderboard_rows,
    parse_model_spec,
    render_leaderboard_markdown,
    slugify_name,
)


def test_parse_model_spec_supports_name_equals_path() -> None:
    spec = parse_model_spec('baseline=/root/models/baseline')

    assert spec.name == 'baseline'
    assert spec.model_path == '/root/models/baseline'
    assert spec.slug == 'baseline'


def test_slugify_name_normalizes_spaces_and_symbols() -> None:
    assert slugify_name('Grid Loss v1') == 'grid-loss-v1'
    assert slugify_name('box/loss@exp') == 'box-loss-exp'


def test_build_leaderboard_rows_prefers_total_score_then_primary_metric() -> None:
    rows = build_leaderboard_rows(
        [
            {
                'name': 'baseline',
                'summary': {
                    'score_summary': {'total_score': 74.2},
                    'task_summary': {'coarse_localize': {'grid_accuracy': 0.71}},
                },
            },
            {
                'name': 'grid-loss',
                'summary': {
                    'score_summary': {'total_score': 82.7},
                    'task_summary': {'coarse_localize': {'grid_accuracy': 0.83}},
                },
            },
            {
                'name': 'box-loss',
                'summary': {
                    'score_summary': {'total_score': 81.1},
                    'task_summary': {'coarse_localize': {'grid_accuracy': 0.79}},
                },
            },
        ],
        primary_task='coarse_localize',
        primary_metric='grid_accuracy',
    )

    assert [row['name'] for row in rows] == ['grid-loss', 'box-loss', 'baseline']
    assert rows[0]['total_score'] == 82.7
    assert rows[0]['primary_score'] == 0.83


def test_render_leaderboard_markdown_contains_chinese_columns() -> None:
    markdown = render_leaderboard_markdown(
        [
            {
                'name': 'grid-loss',
                'primary_task': 'coarse_localize',
                'primary_metric': 'grid_accuracy',
                'primary_score': 0.83,
                'total_score': 82.7,
                'prediction_count': 100,
                'ground_truth_count': 100,
            }
        ]
    )

    assert '综合得分' in markdown
    assert '主指标' in markdown
    assert '82.70' in markdown
