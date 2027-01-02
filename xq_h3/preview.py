"""星启瀚途 · 实时预览（原创实现）。

思路（不依赖、不复用任何第三方预览节点的代码或协议）：
  1. 采样回调 ``callback(step, x0, x, total)`` 里的 ``x0`` 就是模型对「干净视频潜变量」的
     当前预测。本模块只取其中少量时间 token，用轻量解码器解成低分辨率 RGB 帧：
       - 首选 ``models/vae_approx`` 里的 ``taeh3_full`` 轻量视频解码器（约 128MB 显存）；
       - 找不到或解码失败时，退回「模型自带 latent_rgb_factors 的线性投影」，也能看出
         构图与色彩变化。
  2. 帧压成 JPEG(base64)，经 ComfyUI 的 PromptServer 推给前端（事件名 ``xq_h3_preview``）。
  3. v1.5.1：预览面板只负责「显示生成过程」——每镜采样结束即停止画面（不再回放成片、
     不再循环播放）；最终成片只通过节点 images/audio 输出到下游「合并为视频」。

解码就在采样线程里同步做，单步开销约 0.2s（每步只解 9 个时间 token、发 3 帧），
不额外开线程、不常驻显存；分段任务结束时调用 ``release()`` 把轻量解码器移回 CPU。
"""

from __future__ import annotations

import base64
import io
import logging
import threading
import time

import torch
from PIL import Image

LOG = logging.getLogger("XingQi.H3")

EVENT = "xq_h3_preview"

PREVIEW_MAX_SIDE = 448      # 采样预览帧最长边（像素）
JPEG_QUALITY = 82
MAX_TOKENS = 9              # 每步最多取几个时间 token 去解码
FRAMES_PER_STEP = 3         # 每步最多发几帧


# --------------------------------------------------------------------------- io
def _send(payload: dict) -> None:
    try:
        from server import PromptServer
        inst = getattr(PromptServer, "instance", None)
        if inst is None:
            return
        # 广播给所有已连接的前端页面；前端按 payload["node_id"] 找对应节点，多标签页也能同步看到
        inst.send_sync(EVENT, payload, None)
    except Exception as exc:  # 预览失败绝不影响生成
        LOG.debug("[XingQi] preview send failed: %s", exc)


def _b64_jpeg(img: Image.Image, quality: int = JPEG_QUALITY) -> str:
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _fit(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_side or max_side <= 0:
        return img
    scale = max_side / float(max(w, h))
    return img.resize((max(2, int(round(w * scale))), max(2, int(round(h * scale)))), Image.BILINEAR)


def _pick_indices(total: int, k: int) -> list[int]:
    if total <= 0:
        return []
    if total <= k:
        return list(range(total))
    step = (total - 1) / float(k - 1) if k > 1 else 0.0
    return sorted({int(round(i * step)) for i in range(k)})


# ---------------------------------------------------------------- tiny decoder
class _TinyVaeDecoder:
    """可选：models/vae_approx 里的 taeh3_full 轻量解码器（仅 24 通道视频流）。"""

    def __init__(self, vae):
        self.vae = vae
        self.fsm = vae.first_stage_model
        self.device = None
        self.dtype = torch.float16
        self.name = "taeh3"
        self._lock = threading.Lock()

    def _ensure_device(self):
        if self.device is None:
            import comfy.model_management
            dev = comfy.model_management.get_torch_device()
            try:
                self.fsm = self.fsm.to(device=dev, dtype=self.dtype).eval()
            except Exception:
                self.dtype = torch.float32
                self.fsm = self.fsm.to(device=dev, dtype=self.dtype).eval()
            self.device = dev

    def decode_video(self, vid: torch.Tensor) -> torch.Tensor | None:
        """[1,24,T,h,w] -> [F,H,W,3] float tensor（0..1，CPU）。失败返回 None。"""
        with self._lock:
            try:
                self._ensure_device()
                with torch.no_grad():
                    inp = vid.to(device=self.device, dtype=self.dtype).contiguous()
                    out = self.fsm.decode(inp)
                if out is None:
                    return None
                if out.ndim == 5 and out.shape[1] in (1, 3):
                    out = out[0].permute(1, 2, 3, 0)      # [C,F,H,W] -> [F,H,W,3]
                elif out.ndim == 5:
                    out = out[0]                          # [F,C,H,W] -> 取首帧少见的排布
                if out.ndim != 4 or out.shape[-1] != 3:
                    return None
                return out.clamp_(0.0, 1.0).float().cpu()
            except Exception as exc:
                LOG.warning("[XingQi] tiny preview decoder failed, falling back: %s", exc)
                return None

    def release(self):
        with self._lock:
            if self.device is not None:
                try:
                    self.fsm = self.fsm.to(device="cpu")
                except Exception:
                    pass
                self.device = None


_TINY_SINGLETON: dict = {"tried": False, "decoder": None}


def _get_tiny_decoder() -> _TinyVaeDecoder | None:
    if _TINY_SINGLETON["tried"]:
        return _TINY_SINGLETON["decoder"]
    _TINY_SINGLETON["tried"] = True
    dec = None
    try:
        import folder_paths
        import comfy.sd
        import comfy.utils
        names = [str(n) for n in (folder_paths.get_filename_list("vae_approx") or [])]
        low = [n.lower() for n in names]
        order = [n for n, l in zip(names, low) if "taeh3_full" in l]
        order += [n for n, l in zip(names, low) if "taeh3" in l and "full" not in l]
        for name in order:
            try:
                path = folder_paths.get_full_path("vae_approx", name)
                if not path:
                    continue
                sd = comfy.utils.load_torch_file(path, safe_load=True)
                vae = comfy.sd.VAE(sd)
                fsm = getattr(vae, "first_stage_model", None)
                if fsm is None or int(getattr(vae, "latent_channels", 0) or 0) != 24:
                    continue
                dec = _TinyVaeDecoder(vae)
                dec.name = name
                LOG.info("[XingQi] preview decoder: %s", name)
                break
            except Exception as exc:
                LOG.debug("[XingQi] preview decoder %s unavailable: %s", name, exc)
    except Exception as exc:
        LOG.debug("[XingQi] preview decoder lookup failed: %s", exc)
    _TINY_SINGLETON["decoder"] = dec
    return dec


def _release_tiny():
    dec = _TINY_SINGLETON.get("decoder")
    if dec is not None:
        try:
            dec.release()
        except Exception:
            pass


# ------------------------------------------------------------ latent -> frames
def _video_latent(x0) -> torch.Tensor | None:
    """把采样回调里的 x0 规整成 [1,24,T,h,w] 的视频潜变量。"""
    try:
        if getattr(x0, "is_nested", False):
            parts = getattr(x0, "tensors", None)
            x0 = parts[0] if parts else None
        if not torch.is_tensor(x0):
            return None
        v = x0
        if v.ndim == 5:
            # 期望 [B,C,T,h,w]；若通道在 dim=2 则换过来
            if v.shape[1] not in (24, 32) and v.shape[2] in (24, 32):
                v = v.movedim(2, 1)
            v = v[:, :24]
        elif v.ndim == 4 and v.shape[1] in (24, 32):
            v = v[:, :24].unsqueeze(2)
        else:
            return None
        return v.detach()
    except Exception:
        return None


class _LatentProjector:
    """兜底：用模型自带的 latent_rgb_factors 把潜变量线性投影成 RGB（块状但能看构图/色彩）。"""

    def __init__(self, latent_format):
        self.factors = None
        self.bias = None
        try:
            rf = getattr(latent_format, "latent_rgb_factors", None)
            rb = getattr(latent_format, "latent_rgb_factors_bias", None)
            if rf is not None:
                self.factors = torch.tensor(rf, dtype=torch.float32)      # [C,3]
                if rb is not None:
                    self.bias = torch.tensor(rb, dtype=torch.float32)     # [3]
        except Exception:
            self.factors = None

    def frames(self, vid: torch.Tensor, k: int) -> list[Image.Image]:
        if self.factors is None:
            return []
        try:
            x = vid[0].float()                       # [C,T,h,w]
            c = min(x.shape[0], self.factors.shape[0])
            f = self.factors[:c].to(device=x.device)
            rgb = torch.einsum("cthw,cr->thwr", x[:c], f)   # [T,h,w,3]
            if self.bias is not None:
                rgb = rgb + self.bias.to(device=x.device)
            rgb = (rgb * 0.5 + 0.5).clamp_(0.0, 1.0)
            arr = (rgb.mul(255.0).to(torch.uint8).cpu().numpy())
            idx = _pick_indices(arr.shape[0], k)
            out = []
            for i in idx:
                im = Image.fromarray(arr[i], "RGB")
                # 潜变量空间很小（如 54×30），放大到 ~448 宽再发
                if im.width < 360:
                    sc = max(1, int(round(PREVIEW_MAX_SIDE / max(1, im.width))))
                    im = im.resize((im.width * sc, im.height * sc), Image.BICUBIC)
                out.append(_fit(im, PREVIEW_MAX_SIDE))
            return out
        except Exception as exc:
            LOG.debug("[XingQi] latent projector failed: %s", exc)
            return []


# ------------------------------------------------------------------- emitter
class PreviewEmitter:
    """把采样过程推给节点底部的「实时预览」面板。"""

    def __init__(self, node_id, model=None):
        self.node_id = str(node_id or "")
        self.enabled = bool(self.node_id)
        self._shots = 0
        self._shot_t0 = time.time()
        self._run_t0 = time.time()
        self._projector = None
        if model is not None:
            try:
                self._projector = _LatentProjector(model.model.latent_format)
            except Exception:
                self._projector = None
        self._decoder_name = ""

    def set_model(self, model):
        try:
            self._projector = _LatentProjector(model.model.latent_format)
        except Exception:
            self._projector = None

    # -- helpers ----------------------------------------------------------
    def _send(self, payload: dict):
        if not self.enabled:
            return
        payload = dict(payload)
        payload["node_id"] = self.node_id
        _send(payload)

    def _decode(self, vid: torch.Tensor, k: int) -> tuple[list[str], int, int, str]:
        """返回 (jpeg_b64 列表, 宽, 高, 解码器名)。"""
        imgs: list[Image.Image] = []
        dec_name = ""
        dec = _get_tiny_decoder()
        if dec is not None:
            try:
                t = vid.shape[2]
                idx = _pick_indices(int(t), MAX_TOKENS)
                sub = vid[:, :, idx].contiguous()
                frames = dec.decode_video(sub)         # [F,H,W,3]
                if frames is not None and frames.shape[0] > 0:
                    pick = _pick_indices(int(frames.shape[0]), k)
                    for i in pick:
                        im = Image.fromarray((frames[i].mul(255.0).to(torch.uint8).numpy()), "RGB")
                        imgs.append(_fit(im, PREVIEW_MAX_SIDE))
                    dec_name = dec.name
            except Exception as exc:
                LOG.debug("[XingQi] tiny decode skipped: %s", exc)
                imgs = []
        if not imgs and self._projector is not None:
            try:
                t = vid.shape[2]
                idx = _pick_indices(int(t), MAX_TOKENS)
                sub = vid[:, :, idx].contiguous()
                imgs = self._projector.frames(sub, k)
                dec_name = "latent-rgb"
            except Exception:
                imgs = []
        if not imgs:
            return [], 0, 0, ""
        w, h = imgs[0].size
        return [_b64_jpeg(im) for im in imgs], w, h, dec_name

    # -- events -----------------------------------------------------------
    def arm(self):
        """节点开始执行（加载模型 / 编码素材阶段）时发一次，让面板与节点红色计数立刻进入工作态。"""
        self._run_t0 = time.time()
        self._send({"kind": "arm"})

    def reset(self, shots: int, shot: int = 0, final: bool = False, mode_title: str = "", run_mode: str = ""):
        self._shots = int(shots or 0)
        self._run_t0 = time.time()
        self._send({
            "kind": "reset", "shots": self._shots, "shot": int(shot or 0),
            "final": bool(final), "mode_title": mode_title or "", "run_mode": run_mode or "",
        })

    def shot_start(self, shot: int, shots: int, seconds: float, mode_title: str = "", prompt: str = "",
                   steps: int = 0):
        self._shots = int(shots or self._shots)
        self._shot_t0 = time.time()
        self._send({
            "kind": "shot_start", "shot": int(shot), "shots": self._shots,
            "seconds": float(seconds), "mode_title": mode_title or "",
            "prompt": (prompt or "")[:120], "steps": int(steps or 0),
        })

    def step(self, shot: int, shots: int, step: int, total: int, sigma, x0, cached: bool = False):
        if not self.enabled:
            return
        vid = _video_latent(x0)
        if vid is None:
            return
        frames, w, h, dec = self._decode(vid, FRAMES_PER_STEP)
        if not frames:
            return
        if dec:
            self._decoder_name = dec
        payload = {
            "kind": "step", "shot": int(shot), "shots": int(shots or self._shots),
            "step": int(step), "total": int(total),
            "sigma": (round(float(sigma), 4) if sigma is not None else None),
            "frames": frames, "w": int(w), "h": int(h), "decoder": dec or self._decoder_name,
            "elapsed": round(time.time() - self._shot_t0, 2),
            "cached": bool(cached),
        }
        self._send(payload)

    def shot_done(self, shot: int, shots: int, images: torch.Tensor | None = None,
                  frame_count: int = 0, seconds: float = 0.0, elapsed: float | None = None, cached: bool = False):
        """v1.5.1：只通知「本镜采样结束」（不发成片帧、不回放）；预览面板就此停在最后一帧。"""
        if not self.enabled:
            return
        self._send({
            "kind": "shot_done", "shot": int(shot), "shots": int(shots or self._shots),
            "frame_count": int(frame_count), "seconds": round(float(seconds), 2),
            "elapsed": round(float(elapsed if elapsed is not None else time.time() - self._shot_t0), 2),
            "cached": bool(cached),
        })

    def finished(self, shots: int, frames: int, seconds: float, elapsed: float | None = None):
        # 注意：本事件的帧数字段叫 frame_count（step / shot_done 里的 frames 是 JPEG 列表，避免重名混淆）
        self._send({
            "kind": "finished", "shots": int(shots), "frame_count": int(frames),
            "seconds": round(float(seconds), 2),
            "elapsed": round(float(elapsed if elapsed is not None else time.time() - self._run_t0), 2),
        })

    def error(self, message: str):
        self._send({"kind": "error", "message": str(message or "")[:300]})

    def release(self):
        _release_tiny()
