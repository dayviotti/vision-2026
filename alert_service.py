"""
Spatial alert logic: detect pets (dog/cat) on top of furniture (couch, bed).
"""
from __future__ import annotations

import numpy as np

_PET_CLASSES = {"cat", "dog"}
_FURNITURE_CLASSES = {"couch", "bed"}

_PET_LABELS: dict[str, str] = {
    "dog": "perro",
    "cat": "gato",
}

_FURNITURE_LABELS: dict[str, str] = {
    "couch": "sillón",
    "bed": "cama",
}

_HORIZ_OVERLAP_THRESHOLD = 0.40  # min fraction of pet width overlapping furniture horizontally
_VERTICAL_TOLERANCE = 0.15       # pet bottom can exceed furniture bottom by at most this fraction of furniture height


def check_pet_on_furniture(result) -> list[str]:
    """Return warning messages for each pet detected ON TOP of tracked furniture.

    'On top' conditions (all must be true):
    1. ≥40% horizontal overlap between pet and furniture bboxes
    2. Pet vertical center (cy) is within furniture's Y range
    3. Pet bottom edge doesn't exceed furniture bottom by more than 15% of furniture height
       (rules out pets standing *in front* of the furniture)
    """
    if result.boxes is None or len(result.boxes) == 0:
        return []

    names = result.names
    boxes: np.ndarray = result.boxes.xyxy.cpu().numpy()
    classes: np.ndarray = result.boxes.cls.cpu().numpy().astype(int)

    pets = [
        (boxes[i], names[cls_id])
        for i, cls_id in enumerate(classes)
        if names[cls_id] in _PET_CLASSES
    ]
    furniture = [
        (boxes[i], names[cls_id])
        for i, cls_id in enumerate(classes)
        if names[cls_id] in _FURNITURE_CLASSES
    ]

    if not pets or not furniture:
        return []

    alerts: list[str] = []
    for pet_box, pet_name in pets:
        for furn_box, furn_name in furniture:
            if _is_on_top(pet_box, furn_box):
                pet_label = _PET_LABELS.get(pet_name, pet_name)
                furn_label = _FURNITURE_LABELS.get(furn_name, furn_name)
                alerts.append(f"⚠️ {pet_label.capitalize()} detectado encima del {furn_label}")
                break  # one alert per pet

    return alerts


# Keep old name as alias so existing callers don't break before migration
check_pet_on_sofa = check_pet_on_furniture


def _is_on_top(pet: np.ndarray, sofa: np.ndarray) -> bool:
    px1, py1, px2, py2 = pet
    sx1, sy1, sx2, sy2 = sofa

    pet_w = px2 - px1
    sofa_h = sy2 - sy1
    if pet_w <= 0 or sofa_h <= 0:
        return False

    # 1. Horizontal overlap fraction relative to pet width
    horiz_inter = max(0.0, min(px2, sx2) - max(px1, sx1))
    if horiz_inter / pet_w < _HORIZ_OVERLAP_THRESHOLD:
        return False

    # 2. Pet vertical center must be inside sofa's Y range
    pet_cy = (py1 + py2) / 2.0
    if not (sy1 <= pet_cy <= sy2):
        return False

    # 3. Pet bottom must not extend far below sofa bottom (would indicate "in front")
    if py2 > sy2 + sofa_h * _VERTICAL_TOLERANCE:
        return False

    return True
