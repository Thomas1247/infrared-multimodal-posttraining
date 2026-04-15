from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainPreset:
    """定义一档训练预算。"""

    name: str
    max_steps: int
    description: str


@dataclass(frozen=True)
class VariantSpec:
    """定义阶段一实验的关键配置。"""

    name: str
    label_zh: str
    strategy: str
    prepared_dir: str
    train_output_name: str
    focus_tasks: tuple[str, ...] = ()
    repeat_factor: int = 1
    description: str = ''


DEFAULT_PRESETS = {
    'smoke': TrainPreset(name='smoke', max_steps=30, description='快速冒烟验证，确认链路可跑通。'),
    'formal': TrainPreset(name='formal', max_steps=600, description='正式阶段一对比实验，统一训练预算。'),
    'extended': TrainPreset(name='extended', max_steps=900, description='增强实验，通常只给表现更好的方案继续加训。'),
}


def resolve_train_preset(mode: str) -> TrainPreset:
    """根据模式名称返回训练预算。"""

    if mode not in DEFAULT_PRESETS:
        raise ValueError(f'Unsupported mode: {mode}. Expected one of: {", ".join(DEFAULT_PRESETS)}')
    return DEFAULT_PRESETS[mode]


def build_variant_specs(prepared_dir: str | Path) -> list[VariantSpec]:
    """构建阶段一保留的两组实验定义。"""

    prepared_dir = str(Path(prepared_dir))
    return [
        VariantSpec(
            name='baseline',
            label_zh='基线组',
            strategy='baseline',
            prepared_dir=prepared_dir,
            train_output_name='baseline',
            description='标准 SFT 微调，不增加任何额外策略。',
        ),
        VariantSpec(
            name='repeat-localize',
            label_zh='重复粗定位样本组',
            strategy='repeat_localize',
            prepared_dir=prepared_dir,
            train_output_name='repeat_localize',
            focus_tasks=('localize', 'coarse_localize'),
            repeat_factor=2,
            description='通过重复定位相关样本，增强粗定位能力。',
        ),
    ]


def default_project_paths(project_root: str | Path) -> dict[str, str]:
    """提供阶段一离线运行与阶段二 GRPO 的默认路径。"""

    project_root = Path(project_root)
    return {
        'project_root': str(project_root),
        'prepared_dir': str(project_root / 'artifacts' / 'prepared_full'),
        'output_root': str(project_root / 'artifacts' / 'offline_runs'),
        'suite_eval_root': str(project_root / 'artifacts' / 'offline_suite_eval'),
        'docs_output_root': str(project_root / 'offline_runner' / 'docs_output'),
        'grpo_output_root': str(project_root / 'artifacts' / 'grpo_runs'),
        'base_model': '/root/autodl-tmp/Qwen2.5-VL-7B-Instruct-bnb-4bit',
    }
