"""Asset loading helpers (images, audio, video) for the XingQi H3 studio.

Everything is resolved relative to ComfyUI's ``input`` directory.  Only the
dependencies that ship with ComfyUI are used: Pillow, numpy, torch and PyAV.
"""

from __future__ import annotations

import os

import av
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

import folder_paths

AUDIO_SR = 32000
MAX_REF_VIDEO_SECONDS = 15.0


class MediaError(RuntimeError):
    """Raised when an asset is missing, unreadable or outside the input dir."""


class NoAudioTrack(MediaError):
    """Raised when an audio file / video file has no audio stream at all."""


def input_root() -> str:
    return os.path.realpath(folder_paths.get_input_directory())


def clean_name(name: str) -> str:
    """Normalise a user supplied asset name; returns '' for empty values."""
    if name is None:
        return ""
    s = str(name).strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s.strip()


def asset_path(name: str) -> str:
    """Resolve ``name`` inside the input directory, refusing path escapes."""
    rel = clean_name(name)
    if not rel:
        raise MediaError("素材文件名为空")
    if rel.startswith("input/"):
        rel = rel[len("input/"):]
    if os.path.isabs(rel) or rel.startswith("/") or ":" in rel.split("/")[0]:
        raise MediaError(f"素材路径必须是 input 目录内的相对路径：{name}")
    parts = [p for p in rel.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise MediaError(f"素材路径不允许包含 '..'：{name}")
    root = input_root()
    full = os.path.realpath(os.path.join(root, *parts))
    if not (full == root or full.startswith(root + os.sep)):
        raise MediaError(f"素材路径越出了 input 目录：{name}")
    if not os.path.isfile(full):
        raise MediaError(f"找不到素材文件（应位于 ComfyUI/input 下）：{rel}")
    return full


def file_stamp(name: str) -> str:
    """Small string that changes when the asset file changes (for cache keys)."""
    if not clean_name(name):
        return ""
    try:
        full = asset_path(name)
        st = os.stat(full)
        return f"{clean_name(name)}:{st.st_size}:{int(st.st_mtime)}"
    except MediaError:
        return f"{clean_name(name)}:missing"


def fit_edge(image: torch.Tensor, edge: int) -> torch.Tensor:
    """Downscale an IMAGE batch so its longest side is <= ``edge`` (0 = off)."""
    if not edge or edge <= 0:
        return image
    h, w = int(image.shape[1]), int(image.shape[2])
    longest = max(h, w)
    if longest <= edge:
        return image
    scale = float(edge) / float(longest)
    nw = max(32, int(round(w * scale / 32)) * 32)
    nh = max(32, int(round(h * scale / 32)) * 32)
    x = image[..., :3].permute(0, 3, 1, 2)
    x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
    return x.permute(0, 2, 3, 1).clamp(0.0, 1.0)


def load_image(name: str, edge: int = 0) -> torch.Tensor:
    """Load an image file as a float IMAGE tensor ``[1, H, W, 3]`` in 0..1."""
    path = asset_path(name)
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            arr = np.asarray(im, dtype=np.uint8).astype(np.float32) / 255.0
    except MediaError:
        raise
    except Exception as exc:  # pragma: no cover - depends on Pillow codecs
        raise MediaError(f"无法读取图片 {name}：{exc}") from exc
    t = torch.from_numpy(np.ascontiguousarray(arr))[None, ...]
    return fit_edge(t, edge)


def _audio_from_container(path: str, sr: int, start: float, duration: float | None) -> torch.Tensor:
    chunks: list[np.ndarray] = []
    with av.open(path) as container:
        if not container.streams.audio:
            raise NoAudioTrack("文件中没有音轨")
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=int(sr))

        def _collect(frames):
            for rf in frames or []:
                arr = rf.to_ndarray()
                if arr.ndim == 2 and arr.shape[0] == 1:
                    arr = np.repeat(arr, 2, axis=0)
                chunks.append(np.asarray(arr, dtype=np.float32))

        for frame in container.decode(stream):
            _collect(resampler.resample(frame))
        _collect(resampler.resample(None))

    if not chunks:
        raise MediaError("音轨解码结果为空")
    wav = np.concatenate(chunks, axis=1)
    lo = max(0, int(round(start * sr)))
    hi = wav.shape[1] if duration is None else min(wav.shape[1], lo + int(round(duration * sr)))
    wav = wav[:, lo:hi]
    if wav.shape[1] == 0:
        raise MediaError("音频时间窗口为空")
    return torch.from_numpy(np.ascontiguousarray(wav))[None, :, :]


def decode_audio(name_or_path: str, sr: int = AUDIO_SR, start: float = 0.0,
                 duration: float | None = None, *, is_path: bool = False) -> torch.Tensor:
    """Decode an audio file (or the audio track of a video) to ``[1, 2, L]`` float32."""
    path = name_or_path if is_path else asset_path(name_or_path)
    try:
        return _audio_from_container(path, sr, start, duration)
    except MediaError:
        raise
    except Exception as exc:  # pragma: no cover
        raise MediaError(f"无法解码音频 {name_or_path}：{exc}") from exc


def audio_payload(waveform: torch.Tensor, sr: int = AUDIO_SR) -> dict:
    """Build the AUDIO dict ComfyUI nodes expect."""
    wav = waveform.detach().float().cpu()
    if wav.ndim == 2:
        wav = wav.unsqueeze(0)
    return {"waveform": wav.contiguous(), "sample_rate": int(sr)}


def load_ref_audio(name: str, sr: int = AUDIO_SR) -> dict:
    return audio_payload(decode_audio(name, sr=sr), sr)


def slice_audio(audio: dict, start_sec: float = 0.0, dur_sec: float | None = None) -> dict:
    """Cut a window out of an AUDIO dict (used for seam anchoring)."""
    wav = audio["waveform"]
    sr = int(audio["sample_rate"])
    lo = max(0, int(round(start_sec * sr)))
    hi = wav.shape[-1] if dur_sec is None else min(wav.shape[-1], lo + int(round(dur_sec * sr)))
    return {"waveform": wav[..., lo:hi].contiguous(), "sample_rate": sr}


def fit_audio_length(waveform: torch.Tensor, samples: int) -> torch.Tensor:
    """Pad with silence / trim so the waveform has exactly ``samples`` samples."""
    cur = waveform.shape[-1]
    if cur == samples:
        return waveform
    if cur > samples:
        return waveform[..., :samples].contiguous()
    pad = torch.zeros(*waveform.shape[:-1], samples - cur, dtype=waveform.dtype)
    return torch.cat([waveform, pad], dim=-1)


def _frame_time(frame, stream) -> float:
    t = getattr(frame, "time", None)
    if t is not None:
        return float(t)
    return float(frame.pts * stream.time_base)


def probe_video(name: str) -> float:
    """Best-effort duration in seconds of a video file (0.0 when unknown)."""
    path = asset_path(name)
    try:
        with av.open(path) as container:
            if container.duration:
                return float(container.duration) / 1_000_000.0
            stream = container.streams.video[0]
            if stream.duration and stream.time_base:
                return float(stream.duration * stream.time_base)
    except Exception:
        pass
    return 0.0


def load_video_frames(name: str, fps: float = 24.0, start: float = 0.0, end: float | None = None,
                      edge: int = 0) -> torch.Tensor:
    """Decode a time window of a video as ``[T, H, W, 3]`` frames resampled to ``fps``.

    Frames are streamed (only two decoded frames are held at a time) and the
    nearest source frame is chosen for every output slot, so variable frame
    rate sources are handled without buffering the whole clip.
    """
    path = asset_path(name)
    fps = float(fps) or 24.0
    start = max(0.0, float(start))
    if end is None or end <= start:
        total = probe_video(name) or 0.0
        end = start + (total - start if total > start else 0.0)
    span = max(1.0 / fps, float(end) - start)
    count = max(1, int(round(span * fps)))
    targets = start + (np.arange(count, dtype=np.float64) + 0.5) / fps

    picked: list[np.ndarray] = []
    out_hw: tuple[int, int] | None = None
    try:
        with av.open(path) as container:
            if not container.streams.video:
                raise MediaError("文件中没有视频轨")
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            if start > 0.5:
                try:
                    offset = int(max(0.0, start - 0.5) / float(stream.time_base))
                    container.seek(offset, stream=stream, backward=True, any_frame=False)
                except Exception:
                    pass
            next_i = 0
            prev_arr = None
            prev_t = None
            for frame in container.decode(stream):
                t = _frame_time(frame, stream)
                if t < start - 1.0:
                    continue
                if t > end + 1.0:
                    break
                arr = frame.to_ndarray(format="rgb24")
                if out_hw is None:
                    h0, w0 = arr.shape[0], arr.shape[1]
                    if edge and edge > 0 and max(h0, w0) > edge:
                        s = float(edge) / float(max(h0, w0))
                        out_hw = (max(32, int(round(h0 * s / 32)) * 32), max(32, int(round(w0 * s / 32)) * 32))
                    else:
                        out_hw = (h0, w0)
                if out_hw != (arr.shape[0], arr.shape[1]):
                    im = Image.fromarray(arr).resize((out_hw[1], out_hw[0]), Image.LANCZOS)
                    arr = np.asarray(im, dtype=np.uint8)
                while next_i < count and prev_t is not None and abs(targets[next_i] - prev_t) <= abs(targets[next_i] - t):
                    picked.append(prev_arr)
                    next_i += 1
                prev_arr, prev_t = arr, t
                if next_i >= count:
                    break
            while next_i < count and prev_arr is not None:
                picked.append(prev_arr)
                next_i += 1
    except MediaError:
        raise
    except Exception as exc:  # pragma: no cover
        raise MediaError(f"无法解码视频 {name}：{exc}") from exc

    if not picked:
        raise MediaError(f"视频 {name} 在 {start:.2f}s–{end:.2f}s 区间内没有可解码画面")
    arr = np.stack(picked, axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(arr))


def load_ref_video(name: str, fps: float = 24.0, edge: int = 0) -> torch.Tensor:
    """Load a reference video for r2v, capped to the first 15 seconds."""
    dur = probe_video(name)
    end = min(dur, MAX_REF_VIDEO_SECONDS) if dur and dur > 0 else MAX_REF_VIDEO_SECONDS
    return load_video_frames(name, fps=fps, start=0.0, end=end, edge=edge)


def stretch_frames(frames: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Resize a frame batch to exactly (height, width)."""
    if int(frames.shape[1]) == height and int(frames.shape[2]) == width:
        return frames
    x = frames[..., :3].permute(0, 3, 1, 2)
    x = F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False, antialias=True)
    return x.permute(0, 2, 3, 1).clamp(0.0, 1.0)


def resample_batch(frames: torch.Tensor, count: int) -> torch.Tensor:
    """Repeat the last frame / trim so the batch has exactly ``count`` frames."""
    n = int(frames.shape[0])
    if count <= 0:
        return frames[:0]
    if n >= count:
        return frames[:count]
    tail = frames[-1:].expand(count - n, -1, -1, -1)
    return torch.cat([frames, tail], dim=0)

def resample_frames(frames: torch.Tensor, count: int) -> torch.Tensor:
    """Nearest-neighbour resample a frame batch to exactly ``count`` frames.

    Used for output frame-rate conversion: 24 -> 30 fps repeats frames evenly
    and keeps the clip duration unchanged.
    """
    n = int(frames.shape[0])
    count = int(count)
    if count <= 0 or n <= 0:
        return frames[:0]
    if count == n:
        return frames
    idx = (torch.arange(count, device=frames.device) * n) // count
    idx = idx.clamp_(0, n - 1).long()
    return frames.index_select(0, idx).contiguous()
