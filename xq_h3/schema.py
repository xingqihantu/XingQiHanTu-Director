"""Weave plan schema (the JSON stored in the studio's ``plan`` widget).

A plan is deliberately a plain JSON document so it can be produced by hand, by
a script, or by the on-node studio UI.  ``normalize_plan`` is the single place
that validates it and fills defaults; every other module consumes its output.
"""

from __future__ import annotations

import json

from . import grid

PLAN_VERSION = 1

MODE_TEXT = "text_only"
MODE_FIRST = "first_frame"
MODE_FIRST_LAST = "first_last"
MODE_SUBJECT = "subject_ref"
MODE_CHARACTER_SWAP = "subject_video_rewrite"  # 角色替换（历史代码名保留，标签已改为「角色替换」）
MODE_REWRITE = MODE_CHARACTER_SWAP

# 1.4.0 起只保留 5 种模式：视频改写(video_rewrite) / 混合编排(mixed) 已移除。
MODES = (MODE_TEXT, MODE_FIRST, MODE_FIRST_LAST, MODE_SUBJECT, MODE_CHARACTER_SWAP)
PLAN_MODES = MODES
REMOVED_MODES = ("video_rewrite", "mixed")

SUBJECT_MODES = (MODE_SUBJECT, MODE_CHARACTER_SWAP)
REWRITE_MODES = (MODE_CHARACTER_SWAP,)
STILL_MODES = (MODE_FIRST, MODE_FIRST_LAST)
# 会使用「参考图 / 参考音频」的模式（图生视频支持 9 图 + 3 音频）
REF_MODES = (MODE_FIRST, MODE_SUBJECT, MODE_CHARACTER_SWAP)

MODE_TITLES = {
    MODE_TEXT: "文生视频",
    MODE_FIRST: "图生视频",
    MODE_FIRST_LAST: "首尾帧视频",
    MODE_SUBJECT: "多参视频",
    MODE_CHARACTER_SWAP: "角色替换",
}

MAX_IMAGES = 9
MAX_VIDEOS = 3
MAX_AUDIOS = 3
MAX_SEGMENT_SECONDS = 15.0
MIN_SEGMENT_SECONDS = 0.2
AUDIO_POLICIES = ("generate", "source", "mute")
REF_IMAGE_SIZES = ("match", "max")


def allocate_frames(seconds_list, fps: float = grid.DEFAULT_FPS) -> list[int]:
    """Split the total duration into per-shot frame counts that sum EXACTLY.

    Boundaries are rounded on the cumulative timeline, so the decoded film
    length always equals ``round(sum(seconds) * fps)`` frames (i.e. the sum of
    the shot durations), instead of drifting with per-shot grid alignment.
    """
    out: list[int] = []
    acc = 0.0
    prev = 0
    for sec in seconds_list:
        acc += float(sec)
        cur = int(round(acc * float(fps)))
        out.append(max(1, cur - prev))
        prev = cur
    return out


class PlanError(ValueError):
    """User-facing plan validation error (shown verbatim in the node report)."""


def empty_segment(mode: str = MODE_TEXT) -> dict:
    return {
        "mode": mode,
        "seconds": 5.0,
        "prompt": "",
        "first": "",
        "last": "",
        "refs": {"images": [], "videos": [], "video_audios": [], "audios": []},
        "source": {"file": "", "start": 0.0, "end": 0.0, "full": False, "audio": "generate"},
        "link": True,
        "slack": None,
        "seed": None,
        "note": "",
    }


def empty_plan() -> dict:
    return {
        "v": PLAN_VERSION,
        "title": "",
        "mode": MODE_TEXT,
        "shared": {
            "prompt": "",
            "ref_image_size": "match",
            "images": [],
            "videos": [],
            "video_audios": [],
            "audios": [],
        },
        "segments": [empty_segment()],
    }


def parse_plan_text(text) -> dict:
    """Parse the ``plan`` widget string; empty text yields an empty plan."""
    if text is None:
        return empty_plan()
    if isinstance(text, dict):
        return text
    s = str(text).strip()
    if not s:
        return empty_plan()
    try:
        data = json.loads(s)
    except Exception as exc:
        raise PlanError(f"计划 JSON 解析失败：{exc}") from exc
    if not isinstance(data, dict):
        raise PlanError("计划 JSON 顶层必须是对象")
    return data


def _name_of(item) -> str:
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        return str(item.get("name", "") or "").strip()
    return ""


def _names(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, dict)):
        value = [value]
    out = []
    for item in value:
        nm = _name_of(item)
        if nm:
            out.append(nm)
    return out


def _num(value, default=None):
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _int_or_none(value):
    if value is None or value == "":
        return None
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def _bool(value, default=True):
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(value)


def _norm_refs(raw) -> dict:
    raw = raw if isinstance(raw, dict) else {}
    return {
        "images": _names(raw.get("images")),
        "videos": _names(raw.get("videos")),
        "video_audios": _names(raw.get("video_audios")),
        "audios": _names(raw.get("audios")),
    }


def _norm_source(raw) -> dict:
    raw = raw if isinstance(raw, dict) else {}
    policy = str(raw.get("audio", "generate") or "generate").strip().lower()
    if policy not in AUDIO_POLICIES:
        policy = "generate"
    full = _bool(raw.get("full"), False)
    start = max(0.0, _num(raw.get("start"), 0.0) or 0.0)
    end = max(0.0, _num(raw.get("end"), 0.0) or 0.0)
    if full:
        # 「完整视频替换」勾选时，替换区间强制归 0（0 到 0 = 整段源视频）
        start = 0.0
        end = 0.0
    return {
        "file": _name_of(raw.get("file", raw.get("video", ""))),
        "start": start,
        "end": end,
        "full": full,
        "audio": policy,
    }


def _norm_shared(raw) -> dict:
    raw = raw if isinstance(raw, dict) else {}
    ref_size = str(raw.get("ref_image_size", "match") or "match").strip().lower()
    if ref_size not in REF_IMAGE_SIZES:
        ref_size = "match"
    return {
        "prompt": str(raw.get("prompt", "") or ""),
        "ref_image_size": ref_size,
        "images": _names(raw.get("images")),
        "videos": _names(raw.get("videos")),
        "video_audios": _names(raw.get("video_audios")),
        "audios": _names(raw.get("audios")),
    }


def normalize_plan(raw: dict, external_segments: list[dict] | None = None) -> dict:
    """Validate a plan and return a canonical copy with defaults filled in."""
    raw = raw if isinstance(raw, dict) else {}
    warnings: list[str] = []

    plan_mode = str(raw.get("mode", MODE_TEXT) or MODE_TEXT).strip().lower()
    if plan_mode in REMOVED_MODES:
        raise PlanError(
            f"模式 {plan_mode!r} 在 v1.4.0 已移除（视频改写 / 混合编排不再提供）。"
            "请改用 文生视频 / 图生视频 / 首尾帧视频 / 多参视频 / 角色替换。"
        )
    if plan_mode not in PLAN_MODES:
        raise PlanError(f"未知的编排模式：{plan_mode!r}（可选：{', '.join(PLAN_MODES)}）")

    shared = _norm_shared(raw.get("shared"))
    for key, cap, label in (("images", MAX_IMAGES, "参考图"), ("videos", MAX_VIDEOS, "参考视频"),
                            ("audios", MAX_AUDIOS, "参考音频")):
        if len(shared[key]) > cap:
            raise PlanError(f"公共参数里的{label}有 {len(shared[key])} 个，超过上限 {cap}")

    raw_segments = raw.get("segments")
    if external_segments is not None:
        # Shot cards / decks take over the timeline, so an empty plan list is fine.
        if not isinstance(raw_segments, list):
            raw_segments = []
    else:
        if raw_segments is None:
            raw_segments = [empty_segment()]
        if not isinstance(raw_segments, list) or not raw_segments:
            raise PlanError("计划里至少需要 1 个镜头（segments 为空）")

    segments: list[dict] = []
    for i, rseg in enumerate(raw_segments, start=1):
        if not isinstance(rseg, dict):
            raise PlanError(f"第 {i} 镜的数据不是对象")
        mode = plan_mode
        seconds = _num(rseg.get("seconds"), 5.0)
        if seconds is None:
            seconds = 5.0
        raw_seconds = float(seconds)
        seconds = max(MIN_SEGMENT_SECONDS, min(MAX_SEGMENT_SECONDS, raw_seconds))
        if raw_seconds > MAX_SEGMENT_SECONDS:
            warnings.append(f"第 {i} 镜秒数 {raw_seconds:g}s 超过 15s 上限，已自动压到 {MAX_SEGMENT_SECONDS}s")
        slack = rseg.get("slack")
        seg = {
            "index": i,
            "mode": mode,
            "seconds": float(seconds),
            "prompt": str(rseg.get("prompt", "") or ""),
            "first": _name_of(rseg.get("first", rseg.get("first_frame", ""))),
            "last": _name_of(rseg.get("last", rseg.get("last_frame", ""))),
            "refs": _norm_refs(rseg.get("refs")),
            "source": _norm_source(rseg.get("source")),
            "link": _bool(rseg.get("link"), True),
            "slack": None if slack is None or slack == "" else min(1.0, max(0.0, _num(slack, 0.0) or 0.0)),
            "seed": _int_or_none(rseg.get("seed")),
            "note": str(rseg.get("note", "") or ""),
            "assets": rseg.get("assets"),
        }
        segments.append(seg)

    if external_segments is not None:
        segments = []
        for i, item in enumerate(external_segments, start=1):
            seg = dict(item)
            seg["index"] = i
            segments.append(seg)

    for seg in segments:
        _validate_segment(seg, warnings, shared)

    return {
        "v": PLAN_VERSION,
        "title": str(raw.get("title", "") or ""),
        "mode": plan_mode,
        "shared": shared,
        "segments": segments,
        "warnings": warnings,
    }


def _validate_segment(seg: dict, warnings: list[str], shared: dict | None = None) -> None:
    i = seg.get("index", "?")
    mode = seg["mode"]
    if seg.get("assets"):
        # Assets handed over by external cards are already IMAGE/AUDIO tensors.
        return
    if mode == MODE_FIRST and not seg["first"]:
        raise PlanError(f"第 {i} 镜是「图生视频」：必须上传一张参考图（first）")
    if mode == MODE_FIRST_LAST and not (seg["first"] or seg["last"]):
        raise PlanError(f"第 {i} 镜是「首尾帧视频」：首帧图 first 和尾帧图 last 至少要有一个")
    if mode in REWRITE_MODES and not seg["source"]["file"]:
        raise PlanError(f"第 {i} 镜是「角色替换」：必须指定源视频 source.file")
    shared = shared or {}
    has_shared = any(shared.get(k) for k in ("images", "videos", "audios"))
    has_own = any(seg["refs"].get(k) for k in ("images", "videos", "audios"))
    if mode in (MODE_FIRST, MODE_FIRST_LAST, MODE_TEXT):
        if seg["refs"]["videos"] or shared.get("videos"):
            warnings.append(f"第 {i} 镜：当前模式不使用参考视频，已忽略 videos")
        if has_shared or has_own:
            warnings.append(f"第 {i} 镜：{MODE_TITLES[mode]}不使用参考素材（refs），已忽略")
    if mode == MODE_SUBJECT and not has_shared and not has_own:
        warnings.append(f"第 {i} 镜：多参视频模式没有挂任何参考素材（公共或镜头），将仅按提示词生成")
    if mode == MODE_CHARACTER_SWAP and not (has_shared or any(seg["refs"].get(k) for k in ("images", "audios"))):
        warnings.append(f"第 {i} 镜：角色替换建议至少上传 1 张角色参考图（<Picture 1> 指向被替换成的角色）")


def effective_prompt(shared: dict, seg: dict) -> str:
    """Shared prompt block is prepended to every segment prompt."""
    parts = [str(shared.get("prompt", "") or "").strip(), str(seg.get("prompt", "") or "").strip()]
    return "\n\n".join(p for p in parts if p)


def effective_seed(base_seed: int, seg: dict) -> int:
    if seg.get("seed") is not None and int(seg["seed"]) >= 0:
        return int(seg["seed"])
    return int(base_seed) + int(seg.get("index", 1)) - 1


def describe_seconds(frames: int, fps: float) -> str:
    return f"{grid.aligned_seconds(frames, fps):.2f}s"
