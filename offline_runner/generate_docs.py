from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Iterable
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

try:
    from offline_runner.configs import TrainPreset, VariantSpec
except ModuleNotFoundError:  # pragma: no cover
    from configs import TrainPreset, VariantSpec


def _paragraph_xml(text: str, style: str | None = None) -> str:
    """生成一个最小可用的段落 XML。"""

    text = escape(text)
    style_xml = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ''
    return (
        '<w:p>'
        f'{style_xml}'
        f'<w:r><w:t xml:space="preserve">{text}</w:t></w:r>'
        '</w:p>'
    )


def build_docx_bytes(title: str, sections: list[tuple[str, list[str]]]) -> bytes:
    """使用最小 OOXML 结构生成 Word 文档。"""

    body_parts = [_paragraph_xml(title, style='Title')]
    for heading, paragraphs in sections:
        body_parts.append(_paragraph_xml(heading, style='Heading1'))
        for paragraph in paragraphs:
            body_parts.append(_paragraph_xml(paragraph, style='Normal'))
    body_parts.append(
        '<w:sectPr>'
        '<w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="708" w:footer="708" w:gutter="0"/>'
        '</w:sectPr>'
    )

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:wpc="http://schemas.microsoft.com/office/word/2010/wordprocessingCanvas" '
        'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
        'xmlns:o="urn:schemas-microsoft-com:office:office" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
        'xmlns:v="urn:schemas-microsoft-com:vml" '
        'xmlns:wp14="http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
        'xmlns:w10="urn:schemas-microsoft-com:office:word" '
        'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml" '
        'xmlns:wpg="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup" '
        'xmlns:wpi="http://schemas.microsoft.com/office/word/2010/wordprocessingInk" '
        'xmlns:wne="http://schemas.microsoft.com/office/word/2006/wordml" '
        'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
        'mc:Ignorable="w14 wp14">'
        '<w:body>'
        f'{"".join(body_parts)}'
        '</w:body>'
        '</w:document>'
    )

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal">'
        '<w:name w:val="Normal"/>'
        '</w:style>'
        '<w:style w:type="paragraph" w:styleId="Title">'
        '<w:name w:val="Title"/>'
        '<w:qFormat/>'
        '<w:rPr><w:b/><w:sz w:val="36"/></w:rPr>'
        '</w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading1">'
        '<w:name w:val="heading 1"/>'
        '<w:basedOn w:val="Normal"/>'
        '<w:qFormat/>'
        '<w:rPr><w:b/><w:sz w:val="28"/></w:rPr>'
        '</w:style>'
        '</w:styles>'
    )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
        '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
        '</Types>'
    )

    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
        '</Relationships>'
    )

    document_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        '</Relationships>'
    )

    app_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
        'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
        '<Application>Codex Offline Runner</Application>'
        '</Properties>'
    )

    created_at = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    core_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:dcmitype="http://purl.org/dc/dcmitype/" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        f'<dc:title>{escape(title)}</dc:title>'
        '<dc:creator>Codex</dc:creator>'
        f'<dcterms:created xsi:type="dcterms:W3CDTF">{created_at}</dcterms:created>'
        '</cp:coreProperties>'
    )

    output = BytesIO()
    with ZipFile(output, 'w', compression=ZIP_DEFLATED) as archive:
        archive.writestr('[Content_Types].xml', content_types_xml)
        archive.writestr('_rels/.rels', root_rels_xml)
        archive.writestr('docProps/app.xml', app_xml)
        archive.writestr('docProps/core.xml', core_xml)
        archive.writestr('word/document.xml', document_xml)
        archive.writestr('word/_rels/document.xml.rels', document_rels_xml)
        archive.writestr('word/styles.xml', styles_xml)
    return output.getvalue()


def save_docx(path: str | Path, title: str, sections: list[tuple[str, list[str]]]) -> Path:
    """保存 Word 文档。"""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build_docx_bytes(title=title, sections=sections))
    return path


def build_project_overview_sections(variant_specs: Iterable[VariantSpec]) -> list[tuple[str, list[str]]]:
    """生成项目整体介绍文档的章节内容。"""

    variant_specs = list(variant_specs)
    variant_lines = [
        f"{index}. {variant.label_zh}（{variant.name}）：{variant.description}"
        for index, variant in enumerate(variant_specs, start=1)
    ]
    return [
        (
            '项目定位',
            [
                '这是一个面向红外多模态目标理解的完整项目，当前分为两个阶段：阶段一负责监督微调与对比实验，阶段二负责基于 GRPO 的强化学习精修。',
                '阶段一目前固定保留两组实验：baseline 与 repeat-localize，用来稳定产出一个可比较的监督微调起点。',
                '阶段二会在阶段一训练好的 LoRA Adapter 基础上继续训练，通过奖励函数强化输出格式稳定性、类别判断和边界框定位精度。',
            ],
        ),
        (
            '核心目录说明',
            [
                'offline_runner/: 阶段一离线顺序训练入口，只负责 baseline 与 repeat-localize 两组实验。',
                'grpo_stage/: 阶段二强化学习入口，包含奖励函数、GRPO 训练脚本、适配器评测脚本和使用说明。',
                'src/infrared_vl_eval_platform/: 底层公共模块，负责数据解析、Prompt 构造、评测和总榜生成。',
                'scripts/: 通用命令行脚本，主要负责 prepared 数据准备、单模型评测与多模型总榜。',
                'artifacts/: prepared 数据、阶段一模型、阶段二模型、预测结果、评测报告和总榜文件。',
            ],
        ),
        (
            '阶段一文件说明',
            [
                'offline_runner/configs.py: 定义阶段一两组实验、训练预算模式和默认路径。',
                'offline_runner/variants.py: 根据实验类型准备 train / val / test 数据，并处理 repeat-localize 的重复采样。',
                'offline_runner/pipeline.py: 封装阶段一训练、保存、推理、评测和显存清理流程。',
                'offline_runner/run_all.py: 阶段一主入口，按顺序跑完两组实验并生成总榜。',
                'offline_runner/generate_docs.py: 生成项目说明与运行手册 Word 文档。',
            ],
        ),
        (
            '阶段二文件说明',
            [
                'grpo_stage/rewards.py: 定义格式奖励、IoU 奖励、分类奖励和非法输出惩罚。',
                'grpo_stage/common.py: 负责加载阶段一 Adapter、构造 GRPO 数据集以及适配器推理。',
                'grpo_stage/train_grpo.py: 阶段二主训练脚本，基于 TRL 的 GRPOTrainer 继续强化训练。',
                'grpo_stage/evaluate_adapter.py: 对任意 base model + adapter 组合执行推理与评测。',
                'grpo_stage/README.md: 说明阶段二训练与评测命令。',
            ],
        ),
        (
            '公共模块说明',
            [
                'src/infrared_vl_eval_platform/dataset.py: 解析 YOLO 标注，完成样本读取与 train/val/test 划分。',
                'src/infrared_vl_eval_platform/prompts.py: 把红外样本转换成多任务视觉语言指令数据。',
                'src/infrared_vl_eval_platform/evaluation.py: 负责中文评分卡、场景打分、IoU 计算和 Markdown 报告。',
                'src/infrared_vl_eval_platform/benchmark.py: 负责多模型总榜排序与总榜 Markdown 渲染。',
                'scripts/evaluate_model_suite.py: 对多个已训练 adapter 做统一评测和总榜生成。',
            ],
        ),
        ('阶段一实验设计', variant_lines),
        (
            '项目亮点',
            [
                '先用监督微调稳定学会格式、类别和粗定位，再用强化学习进一步精修边界框精度，项目故事线更完整。',
                '评测输出不再只是原始字典，而是自动生成中文评分卡、综合得分、场景分析和总榜。',
                '阶段一与阶段二入口分离，既方便脱机跑训练，也方便在简历和面试中分别讲清楚监督微调与 GRPO 的作用。',
            ],
        ),
    ]


def build_runbook_sections(project_root: str | Path, preset: TrainPreset, variant_specs: Iterable[VariantSpec]) -> list[tuple[str, list[str]]]:
    """生成逐步运行说明文档的章节内容。"""

    project_root = Path(project_root)
    variant_specs = list(variant_specs)
    variant_steps = [
        f"{index}. 训练 {variant.label_zh}（{variant.name}），输出目录在 artifacts/offline_runs/{variant.train_output_name}/。"
        for index, variant in enumerate(variant_specs, start=1)
    ]
    return [
        (
            '运行前准备',
            [
                f'项目根目录：{project_root}',
                '确认 prepared_full/train.jsonl、val.jsonl、test.jsonl 已经存在。',
                '确认基础模型路径正确，GPU 环境已安装 unsloth、trl、transformers、peft、datasets 等依赖。',
            ],
        ),
        (
            '阶段一训练模式',
            [
                f'当前推荐模式：{preset.name}',
                f'当前模式训练步数：{preset.max_steps}',
                f'模式说明：{preset.description}',
            ],
        ),
        ('阶段一顺序训练步骤', variant_steps),
        (
            '阶段一评测步骤',
            [
                '两组阶段一实验训练完成后，系统会自动对每个模型做推理并生成单模型评测报告。',
                '随后会自动汇总生成多模型总榜 leaderboard.md 和 suite_summary.md。',
                '如果只想重新评测现有 adapter，可以单独运行 scripts/evaluate_model_suite.py。',
            ],
        ),
        (
            '阶段二衔接步骤',
            [
                '从阶段一结果中选择一个 adapter，通常优先选择 baseline 或 repeat-localize 中分数更高的方案。',
                '进入 grpo_stage/ 后运行 train_grpo.py，基于阶段一 adapter 继续做 GRPO 强化学习。',
                '阶段二训练完成后，使用 grpo_stage/evaluate_adapter.py 评测 GRPO 结果，再与阶段一结果做横向比较。',
            ],
        ),
        (
            '如何查看结果',
            [
                '阶段一单模型报告：artifacts/offline_runs/<variant>/reports/evaluation_report.md',
                '阶段一总榜：artifacts/offline_suite_eval/leaderboard.md',
                '阶段一总总结：artifacts/offline_suite_eval/suite_summary.md',
                '阶段二模型输出：artifacts/grpo_runs/',
                '说明文档与项目介绍：offline_runner/docs_output/',
            ],
        ),
    ]


def generate_delivery_docs(
    project_root: str | Path,
    output_dir: str | Path,
    preset: TrainPreset,
    variant_specs: Iterable[VariantSpec],
) -> list[Path]:
    """生成两份交付 Word 文档。"""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    variant_specs = list(variant_specs)

    project_overview = save_docx(
        output_dir / '项目整体介绍.docx',
        title='红外多模态项目整体介绍',
        sections=build_project_overview_sections(variant_specs),
    )
    runbook = save_docx(
        output_dir / '运行说明与每一步解释.docx',
        title='红外多模态离线运行说明',
        sections=build_runbook_sections(project_root=project_root, preset=preset, variant_specs=variant_specs),
    )
    return [project_overview, runbook]
