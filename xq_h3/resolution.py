"""Resolution presets, aspect ratios and canvas arithmetic.

The 16:9 rows come from the user's reference table (megapixels -> output,
multiple of 32).  Every preset is stored as its 16:9 pixel box; other aspect
ratios keep that pixel area and re-fit the ratio, rounded to the nearest
multiple of 32.  Checked against the reference table: the formula reproduces
all 14 rows exactly, and all 14 x 8 = 112 combinations are multiples of 32.
"""

from __future__ import annotations

import math

CANVAS_STEP = 32

# (megapixel label, 16:9 width, 16:9 height) -- exactly the reference table.
RESOLUTION_ROWS = (
    ("0.2", 608, 352),
    ("0.3", 736, 416),
    ("0.4", 864, 480),
    ("0.5", 960, 544),
    ("0.6", 1056, 608),
    ("0.7", 1152, 640),
    ("0.8", 1216, 672),
    ("0.9", 1280, 736),
    ("0.98", 1344, 768),
    ("1.0", 1376, 768),
    ("1.2", 1504, 832),
    ("1.5", 1664, 928),
    ("1.8", 1824, 1024),
    ("2.0", 1920, 1088),
)

RESOLUTION_CHOICES = [f"{mp} ｜ {w}×{h}" for mp, w, h in RESOLUTION_ROWS]
DEFAULT_RESOLUTION = "0.4 ｜ 864×480"

# (ratio label, Chinese name, ratio) -- exactly the reference aspect menu.
ASPECT_ROWS = (
    ("1:1", "方形", 1.0),
    ("2:3", "竖幅照片", 2.0 / 3.0),
    ("3:2", "照片", 1.5),
    ("3:4", "竖幅标准", 0.75),
    ("4:3", "标准", 4.0 / 3.0),
    ("9:16", "竖幅宽屏", 9.0 / 16.0),
    ("16:9", "宽屏", 16.0 / 9.0),
    ("21:9", "超宽屏", 21.0 / 9.0),
)

ASPECT_CHOICES = [f"{code} ｜ {name}" for code, name, _ in ASPECT_ROWS]
DEFAULT_ASPECT = "16:9 ｜ 宽屏"

# Output frame rates.  H3 itself is a native 24 fps model; other values are
# produced by resampling the finished 24 fps frames (duration is preserved).
FPS_CHOICES = [
    "24 ｜ 原生 24fps（推荐）",
    "25 ｜ 25fps",
    "30 ｜ 30fps",
    "60 ｜ 60fps",
]
DEFAULT_FPS = 24.0


def _head(value) -> str:
    text = str(value or "").strip()
    if "｜" in text:
        text = text.split("｜", 1)[0].strip()
    elif "|" in text:
        text = text.split("|", 1)[0].strip()
    return text


def parse_resolution(value) -> tuple[str, int, int]:
    """Return (mp_label, base_w, base_h) for a resolution choice or label."""
    head = _head(value)
    for mp, w, h in RESOLUTION_ROWS:
        if head == mp:
            return mp, w, h
    # tolerate plain numbers such as "0.4" or "1.0"
    try:
        num = float(head.split()[0]) if head else None
    except (TypeError, ValueError):
        num = None
    if num is not None:
        for mp, w, h in RESOLUTION_ROWS:
            if abs(float(mp) - num) < 1e-9:
                return mp, w, h
    mp, w, h = RESOLUTION_ROWS[2]  # 0.4 ｜ 864×480
    return mp, w, h


def parse_aspect(value) -> tuple[str, float]:
    """Return (ratio_label, ratio) for an aspect choice or label."""
    head = _head(value)
    for code, _name, ratio in ASPECT_ROWS:
        if head == code:
            return code, ratio
    if head:
        try:
            a, b = head.replace("：", ":").split(":")
            ratio = float(a) / float(b)
            if ratio > 0:
                return head, ratio
        except Exception:
            pass
    return "16:9", 16.0 / 9.0


def _step32(value: float) -> int:
    return max(CANVAS_STEP, int(round(float(value) / CANVAS_STEP)) * CANVAS_STEP)


def dims_for(resolution, aspect) -> tuple[int, int]:
    """Canvas size (width, height) for a resolution preset + aspect ratio."""
    _mp, base_w, base_h = parse_resolution(resolution)
    code, ratio = parse_aspect(aspect)
    if code == "16:9":
        return int(base_w), int(base_h)
    area = float(base_w) * float(base_h)
    w = _step32(math.sqrt(area * ratio))
    h = _step32(math.sqrt(area / ratio))
    return int(w), int(h)


def all_combos() -> list[tuple[str, str, int, int]]:
    """Every (resolution, aspect, width, height) combination."""
    out = []
    for r in RESOLUTION_CHOICES:
        for a in ASPECT_CHOICES:
            w, h = dims_for(r, a)
            out.append((r, a, w, h))
    return out
