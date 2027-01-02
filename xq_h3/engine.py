"""Execution engine behind the XingQiHanTu-Director studio node.

The engine turns a validated plan into finished frames + audio by driving the
stock ComfyUI MiniMax H3 nodes (conditioning, sigma shift, sampling, AV decode)
segment by segment.  It owns caching, continuity between segments, optional
source-video rewriting and the report.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.sample
import nodes as comfy_nodes

from . import grid, media
from . import resolution as res_mod
from .cache import SegmentCache
from .schema import (
    MODE_CHARACTER_SWAP,
    MODE_FIRST,
    MODE_FIRST_LAST,
    MODE_SUBJECT,
    MODE_TEXT,
    MODE_TITLES,
    REF_MODES,
    PlanError,
    REWRITE_MODES,
    STILL_MODES,
    SUBJECT_MODES,
    allocate_frames,
    effective_prompt,
    effective_seed,
)

LOG = logging.getLogger("XingQi.H3")
SCHEMA_KEY = "xq-h3-director-v1"
AUDIO_SR = 32000
# 角色替换：单次替换的源视频区间上限（秒）。超过请用「X 秒到 Y 秒」分段替换。
MAX_SRC_WINDOW = 15.5


class WeaveError(RuntimeError):
    """Runtime failure with a message meant to be shown to the user."""


def _official():
    try:
        import comfy_extras.nodes_minimax_h3 as h3
        return h3
    except Exception as exc:  # pragma: no cover
        raise WeaveError(
            "当前 ComfyUI 缺少官方 MiniMax H3 节点（comfy_extras.nodes_minimax_h3）。"
            "请把 ComfyUI 升级到内置 MiniMax H3 支持的版本后重启。"
        ) from exc


def _audio_nodes():
    try:
        import comfy_extras.nodes_audio as na
        return na
    except Exception as exc:  # pragma: no cover
        raise WeaveError("当前 ComfyUI 缺少官方音频解码节点（comfy_extras.nodes_audio）") from exc


def release_vram(force: bool = False) -> None:
    """分段轮次之间的显存清理。

    v1.5.4：默认不再无条件卸载模型——剩余显存充足（> 8GB，足够容纳下一镜的
    UNET/CLIP/VAE 全套）时保留已加载的模型，ComfyUI 下一镜直接复用，消除镜间
    重新加载模型造成的长时间停顿；小显存显卡（模型加载后剩余不足 8GB）仍会卸载
    并归还显存，保持与旧版一致的安全性。force=True 时无条件卸载。
    """
    if not force:
        try:
            free = comfy.model_management.get_free_memory()
        except Exception:
            free = None
        if free is not None and free > (8 << 30):
            try:
                gc.collect()
            except Exception:
                pass
            return
    gc.collect()
    try:
        comfy.model_management.unload_all_models()
    except Exception:
        pass
    try:
        comfy.model_management.soft_empty_cache()
    except Exception:
        pass
    gc.collect()


def parse_run_list(text) -> tuple[int, ...]:
    """Parse '2,4' / '2-4' / '1 3' into a sorted tuple of 1-based indexes."""
    s = str(text or "").strip()
    if not s:
        return ()
    out: set[int] = set()
    for tok in re.split(r"[,，;；\s]+", s):
        if not tok:
            continue
        m = re.fullmatch(r"(\d+)\s*[-~–—]\s*(\d+)", tok)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if a > b:
                a, b = b, a
            out.update(range(a, b + 1))
            continue
        if tok.isdigit():
            out.add(int(tok))
            continue
        raise PlanError(f"运行列表无法识别：{tok!r}（示例：2 或 2,4 或 2-4）")
    return tuple(sorted(x for x in out if x > 0))


def _tsig(t) -> list | None:
    if not isinstance(t, torch.Tensor):
        return None
    flat = t.detach().float().reshape(-1)
    step = max(1, flat.numel() // 4096)
    sample = flat[::step][:4096]
    return [list(t.shape), round(float(sample.sum()), 3), round(float(sample.abs().max()), 5)]


@dataclass
class WeaveOptions:
    width: int = 864
    height: int = 480
    fps: float = 24.0            # output frame rate (24 = H3 native)
    resolution: str = res_mod.DEFAULT_RESOLUTION
    aspect: str = res_mod.DEFAULT_ASPECT
    seed: int = 0
    steps: int = 25
    cfg: float = 1.0
    sampler: str = "res_multistep"
    scheduler: str = "simple"
    shift_video: float = 12.0
    shift_audio: float = 3.0
    ref_edge: int = 1024
    continuity: str = "anchor"      # "anchor" (pinned seam) | "slack" (loosened seam) | "smooth" (pinned seam + crossfade stitch)
    context: int = 22
    slack: float = 0.0
    run_mode: str = "all"           # "all" = whole film in one run | "segment" = step-by-step
    run_list: str = ""
    cache_name: str = ""
    cache_on: bool = True
    sigmas: object = None           # list[float] | None
    node_id: str = "0"
    # integrated loaders + LoRA (v1.4.0)
    unet_name: str = ""
    clip_name: str = ""
    video_vae_name: str = ""
    audio_vae_name: str = ""
    loras: list = field(default_factory=list)   # [(name, strength), ...]


@dataclass
class WeaveResult:
    images: torch.Tensor
    audio: dict
    fps: float
    frame_count: int
    report: str


def _cap_ref_audio(audio: dict, limit: float = 15.0) -> dict:
    """参考音频每条最长 15 秒：超长时只取前 15 秒（与参考视频 15 秒上限一致）。"""
    sr = int(audio.get("sample_rate") or 0)
    wav = audio.get("waveform")
    if sr > 0 and wav is not None and int(wav.shape[-1]) > int(round(limit * sr)):
        return media.slice_audio(audio, 0.0, limit)
    return audio


class WeaveEngine:
    def __init__(self, model, video_vae, audio_vae, clip, opts: WeaveOptions, progress=None, preview=None):
        self.model = model
        self.video_vae = video_vae
        self.audio_vae = audio_vae
        self.clip = clip
        self.opts = opts
        self.preview = preview
        self.w = grid.snap_dim(opts.width)
        self.h = grid.snap_dim(opts.height)
        self.fps = float(opts.fps) if opts.fps and float(opts.fps) > 0 else 24.0
        self.native_fps = float(grid.DEFAULT_FPS)
        self._progress = progress
        self._shifted_models: dict[tuple[float, float], object] = {}
        self._cache = SegmentCache(opts.cache_name, opts.node_id) if opts.cache_on else None
        self._total = 1
        self._done = 0
        self._run_warns: list[str] = []
        self._family = self._detect_family()

    def _detect_family(self) -> str:
        """Best-effort UNET family from the file name: 'fl' (fl2va), 'ref' (ref2va),
        'hybrid' (both) or 'unknown'."""
        name = str(getattr(self.opts, "unet_name", "") or "").lower()
        has_ref = "ref2va" in name or "ref2v" in name
        has_fl = "fl2va" in name or "fl2v" in name
        if "hybrid" in name or (has_ref and has_fl):
            return "hybrid"
        if has_ref:
            return "ref"
        if has_fl:
            return "fl"
        return "unknown"

    @property
    def model_family(self) -> str:
        return self._family

    def uses_ref_pipeline(self, mode: str) -> bool:
        """图生视频（ref2va 模型时带参考图/音频）与多参/角色替换走参考条件管线。"""
        if mode in (MODE_SUBJECT, MODE_CHARACTER_SWAP):
            return True
        if mode == MODE_FIRST:
            return self._family in ("ref", "hybrid")
        return False

    # ------------------------------------------------------------------ utils
    def _tick(self, n: int = 1) -> None:
        self._done += n
        if self._progress is not None:
            try:
                self._progress(min(self._done, self._total), self._total)
            except Exception:
                pass

    def _warn(self, msg: str) -> None:
        """记录一条运行期警告（最终写进运行报告）。"""
        try:
            self._run_warns.append(str(msg))
        except Exception:
            pass

    def _model_sig(self) -> str:
        m = self.model
        inner = getattr(m, "model", m)
        cls = type(inner).__name__
        try:
            dtype = str(m.model_dtype())
        except Exception:
            dtype = ""
        name = getattr(m, "model_name", "") or getattr(inner, "model_name", "") or ""
        return f"{name}:{cls}:{dtype}"

    def _shifted(self, sv: float, sa: float):
        key = (round(float(sv), 4), round(float(sa), 4))
        if key not in self._shifted_models:
            h3 = _official()
            self._shifted_models[key] = h3.MiniMaxH3SigmaShift.execute(self.model, key[0], key[1])[0]
        return self._shifted_models[key]

    # ------------------------------------------------------------ plan -> spec
    def _source_window(self, seg: dict) -> dict:
        """解析「角色替换」的源视频替换窗口（v1.6.1）。

        规则与面板上的「X 秒 到 Y 秒」/「完整视频替换」一一对应：
          · full=True（勾选 完整视频替换）或 0 到 0 → 整段源视频 [0, 时长]；
          · 起点 0、终点 Y → 源视频前 Y 秒 [0, Y]；
          · 起点 X、终点 Y（Y > X）→ 只替换源视频第 X~Y 秒 [X, Y]；
          · 起点 X>0、终点 0 → 从第 X 秒到源视频结尾 [X, 时长]；
        替换窗口的长度 = 这一段成片的时长。窗口超过 MAX_SRC_WINDOW 秒时报错并提示分批替换。
        """
        i = seg.get("index", "?")
        src = seg.get("source") or {}
        file = str(src.get("file") or "").strip()
        if not file:
            raise PlanError(f"第 {i} 镜是「角色替换」：必须上传源视频")
        dur = float(media.probe_video(file) or 0.0)
        full = bool(src.get("full"))
        st = max(0.0, float(src.get("start") or 0.0))
        en = max(0.0, float(src.get("end") or 0.0))
        whole = False
        if full or (st <= 1e-6 and en <= 1e-6):
            if dur <= 0.0:
                raise WeaveError(
                    f"第 {i} 镜：读取不到源视频「{file}」的时长，无法按「完整视频替换」处理；"
                    "请改用「X 秒到 Y 秒」填写具体替换区间。"
                )
            start, end, whole = 0.0, dur, True
        elif en > st + 1e-6:
            start, end = st, en
        elif en <= 1e-6:
            if dur <= 0.0:
                raise WeaveError(
                    f"第 {i} 镜：读取不到源视频「{file}」的时长；请把「Y 秒」填成具体秒数（如 0 到 5）。"
                )
            start, end = st, dur
        else:
            raise PlanError(
                f"第 {i} 镜：替换区间「{st:g} 秒 到 {en:g} 秒」无效——结束秒必须大于开始秒；"
                "想从第 X 秒一直替换到源视频结尾请把结束秒填 0；填 0 到 0（或勾选「完整视频替换」）= 整段源视频全部替换。"
            )
        if dur > 0.0 and end > dur + 1e-3:
            end = dur
        span = float(end - start)
        if span <= 0.05:
            raise PlanError(
                f"第 {i} 镜：替换区间「{start:g} 秒 到 {end:g} 秒」在源视频里为空（源视频时长 {dur:.2f}s）。"
            )
        if span > MAX_SRC_WINDOW + 1e-6:
            if whole:
                raise WeaveError(
                    f"第 {i} 镜：完整源视频 {dur:.2f}s 超过单次替换上限 {MAX_SRC_WINDOW:g}s。"
                    "请取消「完整视频替换」，改用「X 秒到 Y 秒」分段替换（例如 0 到 10、10 到 20，每段 ≤ 15.5s）。"
                )
            raise WeaveError(
                f"第 {i} 镜：替换区间 {start:g} 到 {end:g} 秒（{span:.2f}s）超过单次替换上限 {MAX_SRC_WINDOW:g}s，"
                "请缩短区间后分批替换。"
            )
        return {"start": float(start), "end": float(end), "span": span, "whole": whole, "dur": dur}

    def _spec_for(self, seg: dict, shared: dict, ctx: int, exact_frames: int | None = None) -> dict:
        o = self.opts
        mode = seg["mode"]
        secs = float(seg["seconds"])
        # v1.4.0: the decoded shots are trimmed to EXACTLY round(seconds*fps) frames,
        # so the sum of shot durations is the exact duration of the exported film.
        desired = int(exact_frames) if exact_frames is not None else max(1, int(round(secs * self.native_fps)))
        spec = {
            "index": seg["index"],
            "seg": seg,
            "shared": shared,
            "mode": mode,
            "seconds": secs,
            "desired": desired,
            "ctx": 0,
            "anchor": 0,
            "slack": 0.0,
            "sample": grid.snap_frames(max(5, desired)),
            "linked": False,
            "prompt": effective_prompt(shared, seg),
            "win": seg.get("_win"),
        }
        assets = seg.get("assets") or {}
        has_still = bool(seg.get("first") or seg.get("last")
                         or assets.get("first") is not None or assets.get("last") is not None)
        want_link = bool(seg.get("link", True)) and seg["index"] > 1
        if want_link and mode in STILL_MODES and has_still:
            raise PlanError(
                f"第 {seg['index']} 镜：自带首/尾帧的镜头不能再接续上一镜，"
                "请关闭该镜的「接续」或清空首/尾帧"
            )
        if want_link and mode == MODE_FIRST and seg.get("first"):
            raise PlanError(
                f"第 {seg['index']} 镜：图生视频上传了参考图的镜头不能再接续上一镜，"
                "请关闭该镜的「接续」或清空参考图"
            )
        if want_link:
            slack = seg.get("slack")
            if slack is None:
                slack = o.slack
            slack = 0.0 if o.continuity in ("anchor", "smooth") else float(slack)
            spec["linked"] = True
            spec["slack"] = slack
            spec["ctx"] = ctx
            spec["anchor"] = grid.anchor_frames(ctx, slack)
            spec["sample"] = grid.snap_frames(desired + ctx)
        return spec

    def _asset_stamps(self, spec: dict) -> dict:
        seg = spec["seg"]
        shared = spec["shared"]
        assets = seg.get("assets") or {}
        mode = spec["mode"]
        if assets:
            return {
                "a_first": _tsig(assets.get("first")),
                "a_last": _tsig(assets.get("last")),
                "a_img": [_tsig(t) for t in (assets.get("images") or [])],
                "a_vid": [_tsig(t) for t in (assets.get("videos") or [])],
                "a_va": [_tsig(a["waveform"]) if a else None for a in (assets.get("video_audios") or [])],
                "a_aud": [_tsig(a["waveform"]) if a else None for a in (assets.get("audios") or [])],
            }
        out = {
            "first": media.file_stamp(seg.get("first", "")) if mode in STILL_MODES else "",
            "last": media.file_stamp(seg.get("last", "")) if mode in STILL_MODES else "",
        }
        if mode in REF_MODES and mode != MODE_FIRST:
            imgs = list(shared["images"]) + list(seg["refs"]["images"])
            auds = list(shared["audios"]) + list(seg["refs"]["audios"])
            out["imgs"] = [media.file_stamp(n) for n in imgs]
            out["auds"] = [media.file_stamp(n) for n in auds]
        if mode in SUBJECT_MODES:
            vids = list(shared["videos"]) + list(seg["refs"]["videos"])
            va = list(shared["video_audios"]) + list(seg["refs"]["video_audios"])
            out["vids"] = [media.file_stamp(n) for n in vids]
            out["vaud"] = [media.file_stamp(n) if n else "" for n in va[: len(vids)]]
        if mode in REF_MODES and mode != MODE_FIRST:
            out["refsize"] = shared["ref_image_size"]
        if mode in REWRITE_MODES:
            s = seg["source"]
            win = spec.get("win")
            if win:
                out["src"] = [media.file_stamp(s["file"]), round(win["start"], 3), round(win["end"], 3),
                              bool(win.get("whole")), s["audio"]]
            else:
                out["src"] = [media.file_stamp(s["file"]), round(s["start"], 3), round(s["end"], 3),
                              bool(s.get("full")), s["audio"]]
        return out

    def _key_for(self, spec: dict, prev_key: str) -> str:
        o = self.opts
        payload = {
            "k": "xq-h3-director-v2",
            "mode": spec["mode"],
            "w": self.w,
            "h": self.h,
            "fps": round(self.native_fps, 4),
            "seed": int(spec["seed"]),
            "steps": int(o.steps),
            "cfg": round(float(o.cfg), 4),
            "sampler": o.sampler,
            "scheduler": o.scheduler,
            "sv": round(float(o.shift_video), 4),
            "sa": round(float(o.shift_audio), 4),
            "desired": spec["desired"],
            "sample": spec["sample"],
            "ctx": spec["ctx"],
            "anchor": spec["anchor"],
            "linked": spec["linked"],
            "prompt": spec["prompt"],
            "sigmas": [round(float(v), 5) for v in o.sigmas] if o.sigmas is not None else None,
            "model": self._model_sig(),
            "unet": str(getattr(o, "unet_name", "") or ""),
            "clip": str(getattr(o, "clip_name", "") or ""),
            "vvae": str(getattr(o, "video_vae_name", "") or ""),
            "avae": str(getattr(o, "audio_vae_name", "") or ""),
            "loras": [[str(n), round(float(s), 4)] for n, s in (getattr(o, "loras", None) or [])],
            "ref_edge": int(o.ref_edge),
            "assets": self._asset_stamps(spec),
            "prev": prev_key if spec["linked"] else "",
        }
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        return hashlib.sha1(blob).hexdigest()[:24]

    # -------------------------------------------------------------- assets io
    def _still(self, seg: dict, assets: dict, key: str):
        if assets.get(key) is not None:
            return assets[key]
        name = seg.get(key)
        if not name:
            return None
        return media.load_image(name, edge=0)

    def _collect_refs(self, spec: dict) -> dict:
        seg = spec["seg"]
        shared = spec["shared"]
        mode = spec["mode"]
        o = self.opts
        assets = seg.get("assets") or {}
        idx = spec["index"]
        images: list = []
        videos: list = []
        vaud: list = []
        auds: list = []

        if assets:
            images = list(assets.get("images") or [])
            videos = list(assets.get("videos") or [])
            vaud = list(assets.get("video_audios") or [])
            auds = list(assets.get("audios") or [])
        else:
            if mode == MODE_FIRST:
                # 图生视频：只支持单张参考图（存在 seg["first"]），忽略 refs 里的参考素材
                if seg.get("first"):
                    images.append(media.load_image(seg["first"], edge=o.ref_edge))
            else:
                for nm in list(shared["images"]) + list(seg["refs"]["images"]):
                    images.append(media.load_image(nm, edge=o.ref_edge))
                if mode in SUBJECT_MODES:
                    for nm in list(shared["videos"]) + list(seg["refs"]["videos"]):
                        videos.append(media.load_ref_video(nm, fps=self.native_fps, edge=o.ref_edge))
                    for nm in list(shared["video_audios"]) + list(seg["refs"]["video_audios"]):
                        vaud.append(_cap_ref_audio(media.load_ref_audio(nm)) if nm else None)
                for nm in list(shared["audios"]) + list(seg["refs"]["audios"]):
                    auds.append(_cap_ref_audio(media.load_ref_audio(nm)))

        if mode in REWRITE_MODES:
            src = seg["source"]
            if not src["file"]:
                raise WeaveError(f"第 {idx} 镜：改写模式需要源视频文件")
            win = spec.get("win")
            if win is None:
                win = self._source_window(seg)
                spec["win"] = win
            frames = spec.get("_src_frames")
            if frames is None:
                frames = media.load_video_frames(src["file"], fps=self.native_fps, start=win["start"],
                                                 end=win["end"], edge=o.ref_edge)
                spec["_src_frames"] = frames
            # 与「角色替换（可控视频时长）进阶版」工作流一致：源视频自带的音轨作为
            # <Video 1> 的配套参考音轨（ref_video_audio_1）一起喂给 ReferenceToVideo
            # （原工作流：加载视频.audio → 参考生视频.ref_video_audio）。源视频没有音轨时静默跳过。
            src_aud = spec.get("_src_audio", "__unset__")
            if src_aud == "__unset__":
                try:
                    wav = media.decode_audio(src["file"], sr=media.AUDIO_SR, start=win["start"], duration=win["span"])
                    src_aud = _cap_ref_audio(media.audio_payload(wav, media.AUDIO_SR))
                except Exception as exc:
                    LOG.info("[XingQi] 第 %s 镜源视频没有可用音轨（跳过参考音轨）：%s", idx, exc)
                    src_aud = None
                spec["_src_audio"] = src_aud
            videos = [frames] + videos
            vaud = [src_aud] + vaud

        if len(images) > 9:
            raise WeaveError(f"第 {idx} 镜：参考图共 {len(images)} 张，超过上限 9 张（公共 + 镜头）")
        if len(videos) > 3:
            raise WeaveError(f"第 {idx} 镜：参考视频共 {len(videos)} 段，超过上限 3 段（改写模式的源视频占第 1 段）")
        if len(auds) > 3:
            raise WeaveError(f"第 {idx} 镜：参考音频共 {len(auds)} 条，超过上限 3 条")
        while len(vaud) < len(videos):
            vaud.append(None)

        ref_images = {f"ref_image_{j}": t for j, t in enumerate(images, start=1)}
        ref_videos = {f"ref_video_{j}": t for j, t in enumerate(videos, start=1)}
        ref_va = {}
        for j, a in enumerate(vaud[: len(videos)], start=1):
            if a:
                ref_va[f"ref_video_audio_{j}"] = a
        ref_auds = {f"ref_audio_{j}": a for j, a in enumerate(auds, start=1)}
        return {
            "ref_image_size": shared["ref_image_size"] if mode in SUBJECT_MODES else "match",
            "images": ref_images,
            "videos": ref_videos,
            "video_audios": ref_va,
            "audios": ref_auds,
            "counts": (len(images), len(videos), len(auds)),
        }

    # --------------------------------------------------------------- execution
    def _generate(self, spec: dict, prev_tail: dict | None, shots_total: int = 1):
        h3 = _official()
        o = self.opts
        seg = spec["seg"]
        mode = spec["mode"]
        assets = seg.get("assets") or {}
        W, H, fps = self.w, self.h, self.native_fps
        idx = spec["index"]
        prompt = spec["prompt"]
        if not prompt.strip():
            raise WeaveError(f"第 {idx} 镜提示词为空：请在计划里为该镜填写 prompt（或填写公共提示词）")
        sample_frames = int(spec["sample"])

        # 文生视频 / 首尾帧视频：fl2va（MiniMaxH3ImageToVideo 关键帧条件）
        # 图生视频：选了 ref2va 模型时走参考条件管线（单张参考图作为 ref_image_1 / <Picture 1>，
        #          并用 AddGuide 钉在第 0 帧）；选了 fl2va 时走关键帧管线（首帧即 <Picture 1>）。
        # 多参视频 / 角色替换：ref2va（MiniMaxH3ReferenceToVideo 参考条件）。
        if mode in (MODE_TEXT, MODE_FIRST_LAST) or (mode == MODE_FIRST and not self.uses_ref_pipeline(mode)):
            first = self._still(seg, assets, "first")
            # 图生视频只有一张参考图，不使用尾帧（避免从其它模式切过来时残留的 last 生效）
            last = None if mode == MODE_FIRST else self._still(seg, assets, "last")
            if first is not None and first.shape[0] > 1:
                first = first[:1]
            if last is not None and last.shape[0] > 1:
                last = last[:1]
            out = h3.MiniMaxH3ImageToVideo.execute(self.clip, self.video_vae, prompt, W, H, sample_frames, first, last)
            cond, latent = out[0], out[1]
        elif mode == MODE_FIRST:
            refs = self._collect_refs(spec)
            out = h3.MiniMaxH3ReferenceToVideo.execute(
                clip=self.clip,
                prompt=prompt,
                width=W,
                height=H,
                length=sample_frames,
                ref_image_size="match",
                vae=self.video_vae,
                audio_vae=self.audio_vae,
                ref_images=refs["images"],
                ref_videos={},
                ref_video_audios={},
                ref_audios=refs["audios"],
            )
            cond, latent = out[0], out[1]
            first = self._still(seg, assets, "first")
            if first is None:
                raise WeaveError(f"第 {idx} 镜是「图生视频」：必须上传一张参考图")
            first = media.stretch_frames(first[:1].to(torch.float32), W, H)
            cond = h3.MiniMaxH3AddGuide.execute(
                positive=cond, latent=latent, frame_idx=0, vae=self.video_vae, image=first,
            )[0]
        else:
            refs = self._collect_refs(spec)
            out = h3.MiniMaxH3ReferenceToVideo.execute(
                clip=self.clip,
                prompt=prompt,
                width=W,
                height=H,
                length=sample_frames,
                ref_image_size=refs["ref_image_size"],
                vae=self.video_vae,
                audio_vae=self.audio_vae,
                ref_images=refs["images"],
                ref_videos=refs["videos"],
                ref_video_audios=refs["video_audios"],
                ref_audios=refs["audios"],
            )
            cond, latent = out[0], out[1]

        if spec["linked"] and spec["anchor"] > 0:
            if prev_tail is None:
                raise WeaveError(f"第 {idx} 镜需要接续上一镜，但上一镜没有可用结果")
            a = int(spec["anchor"])
            tail_frames = prev_tail["frames"][-a:].to(torch.float32)
            kwargs = {
                "positive": cond,
                "latent": latent,
                "frame_idx": 0,
                "vae": self.video_vae,
                "audio_vae": self.audio_vae,
                "image": tail_frames,
            }
            if a >= 5:
                kwargs["audio"] = self._tail_audio(prev_tail["audio"], a)
            cond = h3.MiniMaxH3AddGuide.execute(**kwargs)[0]

        model = self._shifted(o.shift_video, o.shift_audio)
        if abs(float(o.cfg) - 1.0) > 1e-6:
            neg = comfy_nodes.ConditioningZeroOut().zero_out(cond)[0]
        else:
            neg = cond

        seed = int(spec["seed"]) % (2 ** 63 - 1)
        noise = comfy.sample.prepare_noise(latent["samples"], seed)
        sig_t = None
        if o.sigmas is not None:
            sig_t = torch.tensor([float(v) for v in o.sigmas], dtype=torch.float32)

        pv = self.preview
        shot_steps = max(1, (len(o.sigmas) - 1) if o.sigmas is not None else int(o.steps))
        if pv is not None:
            pv.shot_start(idx, shots_total, float(spec["seconds"]), MODE_TITLES[mode], prompt, steps=shot_steps)

        def _cb(step, x0, x, total_steps=None):
            self._tick(1)
            if pv is not None:
                sig = None
                if sig_t is not None and 0 <= int(step) < int(sig_t.shape[0]):
                    sig = float(sig_t[int(step)])
                try:
                    pv.step(idx, shots_total, int(step) + 1, int(total_steps or shot_steps), sig, x0)
                except Exception as exc:  # 预览失败绝不影响采样
                    LOG.debug("[XingQi] preview step failed: %s", exc)

        samples = comfy.sample.sample(
            model,
            noise,
            int(o.steps),
            float(o.cfg),
            o.sampler,
            o.scheduler,
            cond,
            neg,
            latent_image=latent["samples"],
            denoise=1.0,
            callback=_cb,
            disable_pbar=True,
            seed=seed,
            sigmas=sig_t,
        )
        lat = {"samples": samples}

        # 内置 VAE 解码：视频 VAE 解码成帧序列，音频 VAE 解码成 32kHz 立体声
        images = comfy_nodes.VAEDecode().decode(self.video_vae, lat)[0]
        aud = _audio_nodes().VAEDecodeAudio.execute(self.audio_vae, lat)[0]
        wav = aud["waveform"].detach().float().cpu()
        sr = int(aud.get("sample_rate", AUDIO_SR))
        images = images.detach().float().cpu().clamp(0.0, 1.0)
        wav = wav.reshape(1, -1, wav.shape[-1]) if wav.ndim == 2 else wav

        images, wav = self._trim(spec, images, wav, sr)

        if mode in REWRITE_MODES:
            policy = seg["source"]["audio"]
            if policy == "source":
                src = seg["source"]
                win = spec.get("win") or {"start": src["start"], "span": float(seg["seconds"])}
                need = int(round(images.shape[0] / fps * sr))
                try:
                    src_wav = media.decode_audio(src["file"], sr=sr, start=win["start"],
                                                 duration=images.shape[0] / fps)
                    wav = media.fit_audio_length(src_wav, need)
                except Exception as exc:
                    # 源视频没有音轨（或音轨无法解码）时不再中断出片：自动回退为模型生成的音轨，
                    # 并把原因写进日志与运行报告，方便用户确认。
                    warn = (
                        f"第 {spec['index']} 镜：源视频「{src['file']}」没有可用音轨（{exc}），"
                        "声音策略「保留源视频原声」已自动回退为「模型生成声音」，成片使用模型生成的音轨。"
                    )
                    self._warn(warn)
                    LOG.warning("[XingQiHanTu-Director] %s", warn)
            elif policy == "mute":
                wav = torch.zeros_like(wav)

        if pv is not None:
            try:
                pv.shot_done(idx, shots_total, images, int(images.shape[0]), float(images.shape[0]) / fps)
            except Exception as exc:
                LOG.debug("[XingQi] preview shot_done failed: %s", exc)

        return images, wav, sr

    def _tail_audio(self, prev_audio: dict, frames: int) -> dict:
        wav = prev_audio["waveform"]
        sr = int(prev_audio["sample_rate"])
        n = int(round(frames / self.native_fps * sr))
        cut = wav[..., max(0, wav.shape[-1] - n):]
        return {"waveform": cut.contiguous(), "sample_rate": sr}

    def _trim(self, spec: dict, images: torch.Tensor, wav: torch.Tensor, sr: int):
        fps = self.native_fps
        if spec["linked"] and spec["ctx"] > 0:
            cut = int(spec["ctx"])
            images = images[cut:]
            wav = wav[..., int(round(cut / fps * sr)):]
        # v1.4.0: always trim the decoded shot to EXACTLY the allocated frame count,
        # so 成片总时长 = 各镜设定时长相加（逐帧精确）。
        desired = int(spec["desired"])
        if images.shape[0] > desired:
            images = images[:desired]
            wav = wav[..., : int(round(desired / fps * sr))]
        wav = media.fit_audio_length(wav, int(round(images.shape[0] / fps * sr)))
        return images.contiguous(), wav.contiguous()

    # --------------------------------------------------------------------- run
    def _prev_missing_message(self, spec: dict) -> str:
        i = spec["index"]
        prev = i - 1
        if self.opts.run_mode == "segment":
            return (
                f"第 {i} 镜勾选了「接续上一镜」，但第 {prev} 镜还没有生成。"
                "节点会自动补齐未缓存镜头；若仍出现本提示，请确认第 {prev} 镜的提示词/参数未在上次生成后改动，"
                "或临时关闭第 {i} 镜的「接续上一镜」。"
            ).format(prev=prev, i=i)
        return (
            f"第 {i} 镜要接续第 {prev} 镜，但第 {prev} 镜既没运行也没有可用缓存。"
            "请先完整运行一次，或关闭第 {i} 镜的「接续上一镜」。"
        )

    def run(self, plan: dict, job: dict | None = None) -> WeaveResult:
        t0 = time.time()
        o = self.opts
        fps = self.fps
        native = self.native_fps
        shared = plan["shared"]
        segs = plan["segments"]
        warns = list(plan.get("warnings") or [])
        self._run_warns = []
        # v1.6.1：角色替换——按「完整视频替换 / X 秒到 Y 秒」解析源视频替换窗口，
        # 成片时长 = 替换窗口长度（0 到 0 或勾选完整视频替换 = 整段源视频）。
        for s in segs:
            if s["mode"] in REWRITE_MODES and not s.get("assets"):
                win = self._source_window(s)
                s["_win"] = win
                s["seconds"] = float(win["span"])
                LOG.info("[XingQi] 第 %s 镜 角色替换窗口：源视频 %s 的 %.2fs → %.2fs（%s）· 成片 %.2fs",
                         s["index"], s["source"]["file"], win["start"], win["end"],
                         "整段" if win["whole"] else "区间", win["span"])
        ctx = grid.nearest_clip_length(o.context)
        # v1.5.0：分段任务（由前端逐镜排队调用）
        #   job = {"shot": i}          → 只生成第 i 镜（写入分段缓存），输出该镜
        #   job = {"shot": i, "final": True} → 生成第 i 镜后拼接全部镜头输出成片
        #   job = {"skip": True}       → 本次提交不重新生成（该节点已跑完 / 非分段节点），只用缓存拼接
        job = job if isinstance(job, dict) else {}
        job_skip = bool(job.get("skip"))
        job_shot = None
        try:
            j = int(job.get("shot") or 0)
            job_shot = j if j > 0 else None
        except (TypeError, ValueError):
            job_shot = None
        if job_skip:
            job_shot = None
        job_final = bool(job.get("final"))
        # v1.4.8: 「镜头列表」控件已删除，不再按手工编号挑镜头；
        # 一次性整片 = 全部镜头重新生成；分段生成 = 自动补齐未缓存镜头并复用已缓存镜头。
        run_set: tuple[int, ...] = ()
        segment_mode = (o.run_mode == "segment")

        # v1.4.0: 逐镜精确分配帧数（按累计秒数对齐到 24fps 原生帧），
        # 保证所有镜头拼接后的总帧数 = round(各镜设定时长之和 × 24fps)。
        alloc = allocate_frames([float(s["seconds"]) for s in segs], fps=native)
        specs: list[dict] = []
        prev_key = ""
        for seg, exact_frames in zip(segs, alloc):
            spec = self._spec_for(seg, shared, ctx, exact_frames=exact_frames)
            spec["seed"] = effective_seed(o.seed, seg)
            spec["key"] = self._key_for(spec, prev_key)
            prev_key = spec["key"]
            specs.append(spec)

        # v1.4.8: 分段模式自动补齐所有「尚未缓存」的镜头，已缓存镜头直接复用，
        # 全部就绪后自动拼接。新增镜头并勾选「接续上一镜」后直接点运行即可。
        cache_hits: dict[int, dict] = {}
        if self._cache is not None:
            for s in specs:
                hit = self._cache.load(s["key"])
                if hit is not None:
                    cache_hits[s["index"]] = hit
        auto_run_set = {s["index"] for s in specs if s["index"] not in cache_hits}
        if job_shot is not None:
            if job_shot > len(specs):
                raise WeaveError(f"分段任务指定的第 {job_shot} 镜不存在（当前计划共 {len(specs)} 镜）。")
            auto_run_set = {job_shot}
        if job_skip:
            auto_run_set = set()
        n_shots = len(specs)

        def _selected(index: int) -> bool:
            if job_skip:
                return False
            if job_shot is not None:
                return index == job_shot
            if segment_mode:
                return index in auto_run_set
            return True

        active = [s for s in specs if _selected(s["index"])]
        # 实际采样步数：给了自定义 sigma 表时 = 表长 - 1（steps/scheduler/shift 被忽略）
        n_steps = max(1, len(o.sigmas) - 1) if o.sigmas is not None else max(1, int(o.steps))
        self._total = max(1, sum(n_steps for s in active))
        self._done = 0
        if self.preview is not None:
            try:
                self.preview.reset(n_shots, shot=(job_shot or 0), final=job_final,
                                   mode_title=MODE_TITLES.get(plan.get("mode"), ""),
                                   run_mode=("segment" if segment_mode else "all"))
            except Exception:
                pass

        lines: list[str] = []
        lines.append("XingQiHanTu-Director 运行报告")
        res_label = o.resolution or res_mod.DEFAULT_RESOLUTION
        asp_label = o.aspect or res_mod.DEFAULT_ASPECT
        fps_note = "" if abs(fps - native) < 1e-6 else "（由 24fps 原生帧重采样）"
        steps_note = f"{n_steps} 步（自定义 sigma 表 {len(o.sigmas)} 段，steps/scheduler 已忽略）" if o.sigmas is not None else f"{n_steps} 步"
        lines.append(
            f"画布 {self.w}×{self.h}（分辨率 {res_label} · 比例 {asp_label}）· 输出 {fps:g} fps{fps_note} · "
            f"{steps_note} · {o.sampler}/{o.scheduler} · "
            f"cfg {o.cfg:g} · shift 视频 {o.shift_video:g}/音频 {o.shift_audio:g}"
        )
        total_secs = sum(float(s["seconds"]) for s in specs)
        lines.append(
            "总时长 = 各镜设定时长相加：%s = %g s（逐帧精确对齐：每镜解码后裁到分配帧数，合计 %d 帧 @%g fps）"
            % (" + ".join("%g" % float(s["seconds"]) for s in specs), total_secs,
               int(round(total_secs * native)), native)
        )
        cont_title = {"anchor": "锚定续拍", "slack": "松锚重织", "smooth": "自然过渡（锚定续拍 + 交叉淡化拼接）"}.get(o.continuity, o.continuity)
        lines.append(
            f"基础种子 {o.seed} · 接续方式 {cont_title} · "
            f"上下文 {ctx} 帧 · 接缝松弛 {o.slack:g}"
        )
        if o.unet_name or o.clip_name or o.video_vae_name or o.audio_vae_name:
            lines.append(
                "内置模型加载：UNET %s（%s 家族） · CLIP %s · 视频 VAE %s · 音频 VAE %s"
                % (o.unet_name or "-", self._family, o.clip_name or "-", o.video_vae_name or "-", o.audio_vae_name or "-")
            )
        if o.loras:
            lines.append("LoRA：" + "、".join(f"{n} × {float(w):g}" for n, w in o.loras))
        else:
            lines.append("LoRA：未启用")
        if job_skip:
            run_label = "分段生成 · 本次轮到其他节点，本节点不重新生成（只用已缓存镜头拼接）"
        elif job_shot is not None:
            if job_final:
                run_label = (
                    "分段生成 · 本次只生成第 %d 镜（单独排队、独立进度条、镜间释放显存），"
                    "随后自动拼接全部 %d 镜并输出成片" % (job_shot, len(specs))
                )
            else:
                run_label = (
                    "分段生成 · 本次只生成第 %d 镜（单独排队、独立进度条；结果写入分段缓存，"
                    "由最后一镜统一拼接输出）" % job_shot
                )
        elif segment_mode:
            effective_set = tuple(sorted(auto_run_set))
            run_label = (
                "分段生成 · 本次自动补齐第 %s 镜（已缓存镜头直接复用，全部就绪后自动拼接）" % ",".join(map(str, effective_set))
                if effective_set
                else "分段生成 · 全部镜头均已缓存，只拼接输出"
            )
        else:
            run_label = "一次性生成整片（全部镜头，逐镜接续）"
        lines.append(f"生成方式 {run_label} · 缓存目录 {self._cache.dir if self._cache else '关闭'}")
        for w in warns:
            lines.append(f"  ⚠ {w}")
        lines.append("—— 镜头明细 ——")

        def _pv_cached(spec_: dict, hit_: dict) -> None:
            """命中缓存的分段：预览面板也给出该镜成片回放。"""
            if self.preview is None:
                return
            try:
                self.preview.shot_start(spec_["index"], n_shots, float(spec_["seconds"]),
                                        MODE_TITLES[spec_["mode"]], spec_["prompt"])
                imgs_ = hit_["images"]
                self.preview.shot_done(spec_["index"], n_shots, imgs_, int(imgs_.shape[0]),
                                       float(imgs_.shape[0]) / native, elapsed=0.0, cached=True)
            except Exception:
                pass

        results: list[dict | None] = []
        prev_tail = None
        for spec in specs:
            i = spec["index"]
            selected = _selected(i)
            t_seg = time.time()
            images = wav = None
            sr = 0
            status = ""
            if selected:
                # 分段任务（指定了第 i 镜）时强制重新生成该镜；只有「自动补齐」的段模式才复用缓存
                hit = cache_hits.get(i) if (segment_mode and job_shot is None) else None
                if hit is not None:
                    images, wav, sr = hit["images"], hit["wav"], hit["sr"]
                    status = "用缓存（已生成过，不重复占用显存）"
                    _pv_cached(spec, hit)
                else:
                    if spec["linked"] and prev_tail is None:
                        raise WeaveError(self._prev_missing_message(spec))
                    images, wav, sr = self._generate(spec, prev_tail, n_shots)
                    if self._cache is not None:
                        try:
                            self._cache.save(spec["key"], images, wav, sr, meta={"index": i, "mode": spec["mode"]})
                        except Exception as exc:
                            LOG.warning("cache save failed: %s", exc)
                    status = "新生成"
            else:
                hit = cache_hits.get(i) if segment_mode else (self._cache.load(spec["key"]) if self._cache is not None else None)
                if hit is not None:
                    images, wav, sr = hit["images"], hit["wav"], hit["sr"]
                    status = "用缓存"
                    _pv_cached(spec, hit)
                else:
                    status = "未生成（无缓存）"

            if images is None:
                lines.append(f"  · 第 {i} 镜 [{MODE_TITLES[spec['mode']]}] 设定 {spec['seconds']:.2f}s · {status}")
                results.append(None)
                prev_tail = None
                continue

            results.append({"images": images, "wav": wav, "sr": sr})
            prev_tail = {"frames": images, "audio": media.audio_payload(wav, sr)}
            dur = images.shape[0] / native
            link_note = ""
            if spec["linked"]:
                link_note = f" · 接续：上下文 {spec['ctx']} 帧 / 实际锚定 {spec['anchor']} 帧"
            lines.append(
                f"  · 第 {i} 镜 [{MODE_TITLES[spec['mode']]}] 设定 {spec['seconds']:.2f}s · {spec['desired']}→{images.shape[0]} 帧 {dur:.2f}s"
                f"{link_note} · seed {spec['seed']} · {status} · {time.time() - t_seg:.1f}s"
            )

        # v1.5.0：分段任务（非最后一镜）只输出本镜，不拼接；本镜结果已写入分段缓存。
        if job_shot is not None and not job_final:
            r = results[job_shot - 1] if 0 <= job_shot - 1 < len(results) else None
            if r is None:
                if self.preview is not None:
                    self.preview.error(f"第 {job_shot} 镜没有生成出画面")
                raise WeaveError(f"第 {job_shot} 镜没有生成出画面，请检查提示词与参数。")
            imgs = r["images"]
            lines.append("—— 汇总 ——")
            lines.append(
                "分段任务：第 %d 镜已写入分段缓存（%d 帧 / %.2fs）；全部镜头跑完后由最后一镜自动拼接输出成片"
                % (job_shot, int(imgs.shape[0]), imgs.shape[0] / native)
            )
            lines.append(f"总耗时 {time.time() - t0:.1f}s")
            return WeaveResult(
                images=imgs,
                audio=media.audio_payload(r["wav"], r["sr"]),
                fps=float(fps),
                frame_count=int(imgs.shape[0]),
                report="\n".join(lines),
            )

        alive = [r for r in results if r is not None]
        missing_now = [s["index"] for s, r in zip(specs, results) if r is None]
        if job_final and missing_now:
            if self.preview is not None:
                self.preview.error("缺少第 %s 镜，无法拼接" % "、".join(map(str, missing_now)))
            raise WeaveError(
                "分段生成还未完成：缺少第 %s 镜的生成结果，无法拼接输出成片。请重新点击运行补齐缺失镜头。"
                % "、".join(map(str, missing_now))
            )
        if not alive:
            if job_skip:
                raise WeaveError(
                    "本次分段提交中该节点被跳过（轮到其他节点生成），但本地找不到它已生成的镜头缓存，无法拼接。"
                    "请把「生成方式」改回「分段生成」后重新运行一次。"
                )
            if segment_mode:
                raise WeaveError(
                    "分段生成模式下没有任何镜头生成成功或命中缓存，没有可输出的内容。"
                    "请检查镜头提示词与设置后再次点击运行。"
                )
            raise WeaveError("没有任何镜头被运行或命中缓存，没有可输出的内容。")

        sr = int(alive[0]["sr"])
        # v1.5.4：先把每镜音频对齐到本镜帧数，再按接续方式拼接。
        segs = []
        for r in alive:
            need = int(round(r["images"].shape[0] / native * sr))
            segs.append({"img": r["images"], "wav": media.fit_audio_length(r["wav"], need)})
        fade_note = ""
        if o.continuity == "smooth" and len(segs) > 1:
            # 自然过渡：相邻镜头交叉淡化 0.5 秒（默认 12 帧 @24fps）——上一镜末段与
            # 下一镜首段按线性权重混合（视频帧 alpha 混合 + 音频同步交叉淡化），
            # 成片总时长 = 各镜时长之和 − 过渡处数 × 0.5s。参考 ffmpeg xfade/xfade
            # 音频 acrossfade 的通用做法，在帧级张量上直接实现，不依赖 ffmpeg。
            fade = max(1, int(round(0.5 * native)))
            parts_img: list = []
            parts_wav: list = []
            prev = segs[0]
            for nxt in segs[1:]:
                ov = min(fade, prev["img"].shape[0] - 1, nxt["img"].shape[0] - 1)
                if ov <= 0:
                    parts_img.append(prev["img"])
                    parts_wav.append(prev["wav"])
                    prev = nxt
                    continue
                wgt = torch.linspace(0.0, 1.0, ov, device=prev["img"].device, dtype=torch.float32)
                wgt = wgt.view(-1, 1, 1, 1)
                blended = prev["img"][-ov:].float() * (1.0 - wgt) + nxt["img"][:ov].float() * wgt
                blended = blended.to(prev["img"].dtype)
                parts_img.append(prev["img"][:-ov])
                parts_img.append(blended)
                ov_n = max(1, int(round(ov / native * sr)))
                wa, wb = prev["wav"], nxt["wav"]
                aw = torch.linspace(0.0, 1.0, ov_n, device=wa.device, dtype=torch.float32)
                aw = aw.view(*([1] * (wa.dim() - 1)), -1)
                mixed = wa[..., -ov_n:].float() * (1.0 - aw) + wb[..., :ov_n].float() * aw
                mixed = mixed.to(wa.dtype)
                parts_wav.append(wa[..., :-ov_n])
                parts_wav.append(mixed)
                prev = {"img": nxt["img"][ov:], "wav": wb[..., ov_n:]}
            parts_img.append(prev["img"])
            parts_wav.append(prev["wav"])
            fade_note = f" · 自然过渡 {len(segs) - 1} 处 × 0.5s 交叉淡化"
        else:
            parts_img = [s["img"] for s in segs]
            parts_wav = [s["wav"] for s in segs]
        images_cat = torch.cat(parts_img, dim=0).contiguous()
        wav_cat = torch.cat(parts_wav, dim=-1).contiguous()
        native_frames = int(images_cat.shape[0])
        resampled = abs(fps - native) > 1e-6
        if resampled:
            out_n = max(1, int(round(native_frames * fps / native)))
            images_cat = media.resample_frames(images_cat, out_n)
            need_w = int(round(images_cat.shape[0] / fps * sr))
            wav_cat = media.fit_audio_length(wav_cat, need_w)
        total_frames = int(images_cat.shape[0])

        missing = [s["index"] for s, r in zip(specs, results) if r is None]
        lines.append("—— 汇总 ——")
        for w in self._run_warns:
            lines.append(f"  ⚠ {w}")
        if missing:
            lines.append(
                "分段进度：已就绪 %d/%d 镜（还缺第 %s 镜）· 当前输出是已生成部分的自动拼接；补齐缺失镜头后再运行，会自动拼接成完整长视频"
                % (len(alive), len(specs), "、".join(map(str, missing)))
            )
        else:
            lines.append("全部 %d 镜已就绪 · 已自动按镜头顺序拼接为完整长视频" % len(specs))
        dur_s = total_frames / fps
        resample_note = f"（{native_frames} 帧@24fps 原生帧重采样）" if resampled else ""
        lines.append(
            f"成片 {total_frames} 帧 · {dur_s:.2f}s @ {fps:g} fps{resample_note}{fade_note} · 音频 {wav_cat.shape[-1] / sr:.2f}s / {sr} Hz"
        )
        lines.append(f"总耗时 {time.time() - t0:.1f}s")
        report = "\n".join(lines)
        if self.preview is not None:
            try:
                self.preview.finished(len(specs), total_frames, dur_s, time.time() - t0)
            except Exception:
                pass
        return WeaveResult(
            images=images_cat,
            audio=media.audio_payload(wav_cat, sr),
            fps=float(fps),
            frame_count=total_frames,
            report=report,
        )
