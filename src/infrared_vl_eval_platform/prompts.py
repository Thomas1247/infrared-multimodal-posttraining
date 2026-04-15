from __future__ import annotations

import json
from collections import Counter

from infrared_vl_eval_platform.dataset import AnnotationSample


LEFT = '左侧'
RIGHT = '右侧'
CENTER = '中部'
TOP = '上方'
BOTTOM = '下方'
IMAGE_CENTER = '图像中央'
UNKNOWN_REGION = '未知区域'
GRID_SIZE = [3, 3]

DESCRIBE_INSTRUCTION = (
    '请读取这张红外图像，并严格输出 JSON，'
    '字段必须包含 class_name、target_count、occlusion、boxes、description。'
)
OCCLUSION_INSTRUCTION = (
    '请判断这张红外图像属于哪一种遮挡场景，并严格输出 JSON，'
    '字段必须包含 occlusion、class_name、target_count、reason。'
)
LOCALIZE_INSTRUCTION = (
    '请定位红外图像中的目标，并严格输出 JSON，'
    '字段必须包含 class_name、boxes、image_size。'
)
COARSE_LOCALIZE_INSTRUCTION = (
    '请对红外图像中的主目标进行粗定位，并严格输出 JSON，'
    '字段必须包含 class_name、target_count、horizontal_position、vertical_position、coarse_region、grid_position、grid_size。'
)


def _boxes_as_lists(sample: AnnotationSample) -> list[list[int]]:
    return [list(annotation.bbox_xyxy) for annotation in sample.annotations]


def _primary_class_name(sample: AnnotationSample) -> str:
    counter = Counter(annotation.class_name for annotation in sample.annotations)
    return counter.most_common(1)[0][0]


def _box_area(box: list[int] | tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def _primary_box(sample: AnnotationSample) -> list[int]:
    boxes = _boxes_as_lists(sample)
    if not boxes:
        return []
    return max(boxes, key=_box_area)


def _region_name(box: list[int], image_width: int, image_height: int) -> str:
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    horizontal = LEFT if center_x < image_width / 3 else RIGHT if center_x > image_width * 2 / 3 else CENTER
    vertical = TOP if center_y < image_height / 3 else BOTTOM if center_y > image_height * 2 / 3 else CENTER

    if horizontal == CENTER and vertical == CENTER:
        return IMAGE_CENTER
    if horizontal == CENTER:
        return f'图像{vertical}'
    if vertical == CENTER:
        return f'图像{horizontal}'
    return f'图像{vertical}{horizontal}'


def _horizontal_position(box: list[int], image_width: int) -> str:
    center_x = (box[0] + box[2]) / 2
    if center_x < image_width / 3:
        return LEFT
    if center_x > image_width * 2 / 3:
        return RIGHT
    return CENTER


def _vertical_position(box: list[int], image_height: int) -> str:
    center_y = (box[1] + box[3]) / 2
    if center_y < image_height / 3:
        return TOP
    if center_y > image_height * 2 / 3:
        return BOTTOM
    return CENTER


def _grid_position(box: list[int], image_width: int, image_height: int, grid_rows: int = 3, grid_cols: int = 3) -> list[int]:
    center_x = (box[0] + box[2]) / 2
    center_y = (box[1] + box[3]) / 2

    normalized_x = min(max(center_x / max(image_width, 1), 0.0), 0.999999)
    normalized_y = min(max(center_y / max(image_height, 1), 0.0), 0.999999)
    row = int(normalized_y * grid_rows) + 1
    col = int(normalized_x * grid_cols) + 1
    return [row, col]


def build_task_records(sample: AnnotationSample) -> list[dict]:
    if not sample.annotations:
        return []

    boxes = _boxes_as_lists(sample)
    primary_class = _primary_class_name(sample)
    primary_box = _primary_box(sample)
    region = _region_name(primary_box, sample.image_width, sample.image_height) if primary_box else UNKNOWN_REGION

    describe_payload = {
        'class_name': primary_class,
        'target_count': len(sample.annotations),
        'occlusion': sample.scene_label,
        'boxes': boxes,
        'description': (
            f'图像中检测到 {len(sample.annotations)} 个主要目标，'
            f'主要类别为 {primary_class}，'
            f'遮挡场景为 {sample.scene_label}，'
            f'目标主要位于 {region}。'
        ),
    }
    occlusion_payload = {
        'occlusion': sample.scene_label,
        'class_name': primary_class,
        'target_count': len(sample.annotations),
        'reason': f'样本来自 {sample.scene_name} 场景目录，对应 {sample.scene_label}。',
    }
    localize_payload = {
        'class_name': primary_class,
        'boxes': boxes,
        'image_size': [sample.image_width, sample.image_height],
    }
    coarse_localize_payload = {
        'class_name': primary_class,
        'target_count': len(sample.annotations),
        'horizontal_position': _horizontal_position(primary_box, sample.image_width),
        'vertical_position': _vertical_position(primary_box, sample.image_height),
        'coarse_region': region,
        'grid_position': _grid_position(primary_box, sample.image_width, sample.image_height),
        'grid_size': GRID_SIZE,
    }

    task_specs = [
        ('describe', DESCRIBE_INSTRUCTION, describe_payload),
        ('classify_occlusion', OCCLUSION_INSTRUCTION, occlusion_payload),
        ('localize', LOCALIZE_INSTRUCTION, localize_payload),
        ('coarse_localize', COARSE_LOCALIZE_INSTRUCTION, coarse_localize_payload),
    ]

    records: list[dict] = []
    for task_type, instruction, payload in task_specs:
        response = json.dumps(payload, ensure_ascii=False)
        records.append(
            {
                'id': f'{sample.sample_id}::{task_type}',
                'task_type': task_type,
                'source_name': sample.source_name,
                'scene_name': sample.scene_name,
                'scene_label': sample.scene_label,
                'image': sample.image_path,
                'instruction': instruction,
                'response': response,
                'ground_truth': payload,
                'messages': [
                    {
                        'role': 'user',
                        'content': [
                            {'type': 'image'},
                            {'type': 'text', 'text': instruction},
                        ],
                    },
                    {
                        'role': 'assistant',
                        'content': [
                            {'type': 'text', 'text': response},
                        ],
                    },
                ],
            }
        )
    return records
