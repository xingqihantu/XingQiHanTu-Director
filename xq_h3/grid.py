"""Frame-grid and canvas arithmetic used across the plug-in.

MiniMax H3 emits frames on a 17k+5 grid at its native 24 fps, and accepts
canvas sizes that are multiples of 32 pixels.  Nothing in here touches torch or
ComfyUI so it can be unit tested in isolation.
"""

from __future__ import annotations

CANVAS_STEP = 32
GRID_STEP = 17
GRID_REM = 5
AUDIO_LATENT_FPS = 40
DEFAULT_FPS = 24.0

# Anchor lengths the stock AddGuide node accepts for a clip image.
VALID_CLIP_LENGTHS = (5, 22, 39, 56)


def snap_dim(value: float) -> int:
    """Round a width/height to the nearest positive multiple of 32."""
    return max(CANVAS_STEP, int(round(float(value) / CANVAS_STEP)) * CANVAS_STEP)


def snap_frames(frames: float) -> int:
    """Snap a frame count UP to the next 17k+5 value (minimum 5)."""
    n = max(5, int(round(float(frames))))
    return n + (GRID_REM - (n % GRID_STEP)) % GRID_STEP


def frames_for_seconds(seconds: float, fps: float) -> int:
    """Seconds -> 17k+5 frame count at ``fps`` (the stock template formula)."""
    fps = float(fps) if fps and fps > 0 else DEFAULT_FPS
    return snap_frames(max(5.0, float(seconds) * fps))


def clip_lengths(up_to: int) -> list[int]:
    """Valid clip lengths (5, 22, 39, ...) that are <= ``up_to``."""
    out = [c for c in range(GRID_REM, int(up_to) + 1, GRID_STEP)]
    return out or [GRID_REM]


def nearest_clip_length(value: float) -> int:
    """Clamp an arbitrary number to the nearest valid clip length (5..56)."""
    best = min(VALID_CLIP_LENGTHS, key=lambda c: abs(c - float(value)))
    return int(best)


def anchor_frames(context: int, slack: float) -> int:
    """How many tail frames stay pinned to the previous segment.

    ``slack`` 0 keeps the full context window pinned; raising it shortens the
    pinned clip (down to a single frame at 1.0), which gives the model more
    freedom to redraw the seam.
    """
    context = nearest_clip_length(context)
    slack = min(1.0, max(0.0, float(slack or 0.0)))
    if slack <= 0.0:
        return context
    if slack >= 0.999:
        return 1
    target = context - slack * (context - GRID_REM)
    candidates = clip_lengths(context)
    fit = [c for c in candidates if c <= target]
    return int(fit[-1]) if fit else GRID_REM


def aligned_seconds(frames: int, fps: float) -> float:
    return float(frames) / float(fps)


def merge_sigmas(*parts):
    """Concatenate descending sigma lists, dropping duplicated joints."""
    out: list[float] = []
    for part in parts:
        for v in part:
            f = float(v)
            if out and abs(out[-1] - f) < 1e-9:
                continue
            out.append(f)
    return out
