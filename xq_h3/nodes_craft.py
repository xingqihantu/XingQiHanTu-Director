"""Supporting nodes for XingQiHanTu-Director.

* XingQiSecondPass   - polish / enlarge pass on finished frames (own sampling stage)
* XingQiConditionBake - bake H3 conditioning (text / stills / references) for custom graphs
* XingQiStillCard    - a shot card carrying a prompt + optional first/last frame
* XingQiSubjectCard  - a shot card carrying a prompt + reference media
* XingQiDeck         - concatenate shot cards into one deck
"""

from __future__ import annotations

import comfy.model_management
import comfy.nested_tensor
import comfy.sample
import comfy.samplers
import nodes as comfy_nodes
import torch
import torch.nn.functional as F

from . import grid, media
from .engine import WeaveError, _official, release_vram

SEP = "｜"

STAGE_CHOICES = [
    "polish ｜ 精修二采（保持尺寸）",
    "enlarge ｜ 放大后二采",
    "latent_only ｜ 仅放大（不采样）",
]
METHOD_CHOICES = [
    "latent_bicubic ｜ 潜空间双三次插值",
    "h3_latent_model ｜ H3 潜空间放大模型",
]


def _code(value: str) -> str:
    text = str(value or "")
    if SEP in text:
        return text.split(SEP)[0].strip()
    return text.strip().split(" ")[0] if text.strip() else ""


def _resize_video_latent(z: torch.Tensor, tw: int, th: int) -> torch.Tensor:
    b, c, t, h, w = z.shape
    if (h, w) == (th, tw):
        return z
    flat = z.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    flat = F.interpolate(flat, size=(th, tw), mode="bicubic", align_corners=False)
    return flat.reshape(b, t, c, th, tw).permute(0, 2, 1, 3, 4).contiguous()


class XingQiSecondPass:
    CATEGORY = "XingQi/MiniMax H3"
    FUNCTION = "refine"
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("frames", "frames_before", "info")
    OUTPUT_TOOLTIPS = (
        "二采/放大后的帧序列。",
        "输入节点时的原始帧（方便对比或直接保存一采）。",
        "本次二采的参数与尺寸摘要。",
    )
    DESCRIPTION = (
        "对成片做二采精修或放大：把帧编码回 H3 潜空间，按强度加噪重采样，再解码。"
        "放大方式可选潜空间双三次或 H3 潜空间放大模型（MiniMax H3 Latent Upscale With Model）。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "用于二采的 H3 UNET（可与一采同一个，也可换更干净的模型）。"}),
                "video_vae": ("VAE", {"tooltip": "H3 视频 VAE（负责帧→潜空间→帧）。"}),
                "clip": ("CLIP", {"tooltip": "CLIPLoader(minimax)，用于把 prompt 编成文本条件。"}),
                "frames": ("IMAGE", {"tooltip": "一采成片帧序列（接导演台的 frames 输出）。"}),
                "stage": (STAGE_CHOICES, {"default": STAGE_CHOICES[0]}),
                "method": (METHOD_CHOICES, {"default": METHOD_CHOICES[0], "tooltip": "放大方式；「精修二采（保持尺寸）」不使用它。"}),
                "scale": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 4.0, "step": 0.05, "tooltip": "放大倍率（out_width/out_height 为 0 时生效），结果自动对齐 32 的倍数。"}),
                "out_width": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 32, "tooltip": "目标宽；0 = 按 scale 自动算。宽高都非 0 时优先用它们（如 1344×768）。"}),
                "out_height": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 32, "tooltip": "目标高；0 = 按 scale 自动算。"}),
                "strength": ("FLOAT", {"default": 0.35, "min": 0.02, "max": 1.0, "step": 0.01, "tooltip": "二采强度：保留原帧的程度。0.2–0.45 常用；越大改得越多。"}),
                "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "二采提示词。建议填与一采相同的提示词以保持内容一致。"}),
                "steps": ("INT", {"default": 25, "min": 1, "max": 200}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1}),
                "sampler": (list(comfy.samplers.KSampler.SAMPLERS), {"default": "res_multistep"}),
                "scheduler": (list(comfy.samplers.KSampler.SCHEDULERS), {"default": "simple"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "shift_video": ("FLOAT", {"default": 12.0, "min": 0.01, "max": 100.0, "step": 0.01}),
                "shift_audio": ("FLOAT", {"default": 3.0, "min": 0.01, "max": 100.0, "step": 0.01}),
            },
            "optional": {
                "upscale_model": ("LATENT_UPSCALE_MODEL", {"tooltip": "H3 潜空间放大模型（Latent Upscale Model Loader），method 选 h3_latent_model 时必接。"}),
                "sigmas": ("SIGMAS", {"tooltip": "自定义噪声表，接了则替代 steps/scheduler/strength。"}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 1.0, "tooltip": "输入帧的帧率。导演台 fps 输出接过来即可；24=原生。25/30/60 帧率的成片会先还原为 24fps 原生帧网格再二采，处理完再还原为输入帧数。"}),
            },
        }

    def refine(self, model, video_vae, clip, frames, stage, method, scale, out_width, out_height, strength,
               prompt, steps, cfg, sampler, scheduler, seed, shift_video, shift_audio,
               upscale_model=None, sigmas=None, fps=24.0):
        stage_code = _code(stage)
        method_code = _code(method)
        try:
            h3 = _official()
            imgs = frames[..., :3].detach().float().clamp(0.0, 1.0)
            n_in, h0, w0 = int(imgs.shape[0]), int(imgs.shape[1]), int(imgs.shape[2])
            if n_in < 5:
                raise WeaveError(f"帧数 {n_in} 太少，H3 至少需要 5 帧")
            try:
                in_fps = float(fps)
            except (TypeError, ValueError):
                in_fps = 24.0
            if in_fps <= 0:
                in_fps = 24.0
            if abs(in_fps - 24.0) > 1e-6:
                n = grid.snap_frames(int(round(n_in / in_fps * 24.0)))
                work = media.resample_frames(imgs, n)
            else:
                n = n_in
                work = imgs
            if stage_code == "polish":
                w, h = w0, h0
            elif out_width and out_height:
                w, h = grid.snap_dim(out_width), grid.snap_dim(out_height)
            else:
                w, h = grid.snap_dim(w0 * float(scale)), grid.snap_dim(h0 * float(scale))
            notes = [f"输入 {n_in} 帧 {w0}×{h0} → 目标 {w}×{h}"]
            if n != n_in:
                notes.append(f"输入 {in_fps:g}fps → 按 24fps 原生网格取 {n} 帧处理，输出还原为 {n_in} 帧")

            z = video_vae.encode(work)
            if isinstance(z, dict):
                z = z["samples"]
            z = z.detach().float()
            if z.ndim == 4:
                z = z.unsqueeze(2)
            notes.append(f"编码潜空间 {tuple(z.shape)}")
            audio_t = max(1, int(round(n / 24.0 * grid.AUDIO_LATENT_FPS)))
            device = comfy.model_management.intermediate_device()
            zero_audio = torch.zeros([1, 32, 2, audio_t], device=device)
            av = {"samples": comfy.nested_tensor.NestedTensor((z, zero_audio))}

            def _enlarge(av_in):
                if w == w0 and h == h0:
                    notes.append("目标尺寸与输入一致，未放大潜空间")
                    return av_in
                if method_code == "h3_latent_model":
                    if upscale_model is None:
                        raise WeaveError("method 选了 H3 潜空间放大模型，但 upscale_model 没有接线（需要 Latent Upscale Model Loader）")
                    out = h3.MiniMaxH3LatentUpscaleWithModel.execute(upscale_model, av_in, w, h)[0]
                    notes.append("H3 潜空间放大模型")
                    return out
                zz = _resize_video_latent(z, w // 16, h // 16)
                notes.append("潜空间双三次插值")
                return {"samples": comfy.nested_tensor.NestedTensor((zz, av_in["samples"].tensors[1]))}

            if stage_code == "latent_only":
                av_out = _enlarge(av)
                out = comfy_nodes.VAEDecode().decode(video_vae, av_out)[0].detach().float().cpu().clamp(0.0, 1.0)
                if out.shape[0] != n_in:
                    out = media.resample_frames(out, n_in)
                return (out, imgs, "；".join(notes + ["仅放大，未采样"]))
            if stage_code == "enlarge":
                av = _enlarge(av)

            cond = h3.MiniMaxH3ImageToVideo.execute(clip, video_vae, str(prompt or ""), w, h, n, None, None)[0]
            model_s = h3.MiniMaxH3SigmaShift.execute(model, float(shift_video), float(shift_audio))[0]
            if abs(float(cfg) - 1.0) > 1e-6:
                neg = comfy_nodes.ConditioningZeroOut().zero_out(cond)[0]
            else:
                neg = cond
            seed_i = int(seed) % (2 ** 63 - 1)
            noise = comfy.sample.prepare_noise(av["samples"], seed_i)
            sig_t = torch.tensor([float(v) for v in sigmas], dtype=torch.float32) if sigmas is not None else None
            samples = comfy.sample.sample(
                model_s, noise, int(steps), float(cfg), str(sampler), str(scheduler), cond, neg,
                latent_image=av["samples"], denoise=float(strength), disable_pbar=True, seed=seed_i, sigmas=sig_t,
            )
            out = comfy_nodes.VAEDecode().decode(video_vae, {"samples": samples})[0].detach().float().cpu().clamp(0.0, 1.0)
            if out.shape[0] != n_in:
                out = media.resample_frames(out, n_in)
            notes.append(f"二采强度 {float(strength):g}，{int(steps)} 步 {sampler}/{scheduler}，seed {seed_i}")
            release_vram()
            return (out, imgs, "；".join(notes))
        except (WeaveError, media.MediaError) as exc:
            raise RuntimeError(f"[XingQiSecondPass] {exc}") from None


class XingQiConditionBake:
    CATEGORY = "XingQi/MiniMax H3"
    FUNCTION = "bake"
    RETURN_TYPES = ("CONDITIONING", "LATENT", "STRING")
    RETURN_NAMES = ("positive", "latent", "detail")
    DESCRIPTION = "把提示词（+可选首尾帧或参考图）烘焙成 H3 条件与空白 AV 潜空间，供自定义采样图使用。"

    @classmethod
    def INPUT_TYPES(cls):
        optional = {
            "audio_vae": ("VAE", {"tooltip": "音频 VAE；传参考图时用于音频流形状匹配。"}),
            "first_frame": ("IMAGE", {}),
            "last_frame": ("IMAGE", {}),
        }
        for j in range(1, 10):
            optional[f"ref_image_{j}"] = ("IMAGE", {"tooltip": f"参考图 {j}（提示词里用 <Picture {j}> 引用）"})
        return {
            "required": {
                "clip": ("CLIP", {}),
                "video_vae": ("VAE", {}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "width": ("INT", {"default": 864, "min": 32, "max": 8192, "step": 32}),
                "height": ("INT", {"default": 480, "min": 32, "max": 8192, "step": 32}),
                "frames": ("INT", {"default": 124, "min": 5, "max": 3600, "step": 17}),
                "ref_image_size": (["match", "max"], {"default": "match"}),
            },
            "optional": optional,
        }

    def bake(self, clip, video_vae, prompt, width, height, frames, ref_image_size="match", audio_vae=None,
             first_frame=None, last_frame=None, **kwargs):
        try:
            h3 = _official()
            w, h, n = grid.snap_dim(width), grid.snap_dim(height), int(frames)
            refs = {f"ref_image_{j}": kwargs.get(f"ref_image_{j}") for j in range(1, 10)}
            refs = {k: v for k, v in refs.items() if v is not None}
            if refs:
                out = h3.MiniMaxH3ReferenceToVideo.execute(
                    clip=clip, prompt=str(prompt or ""), width=w, height=h, length=n, ref_image_size=str(ref_image_size),
                    vae=video_vae, audio_vae=audio_vae, ref_images=refs,
                )
                detail = f"参考条件：{len(refs)} 张参考图，{w}×{h}，{n} 帧（网格对齐由官方节点完成）"
            else:
                out = h3.MiniMaxH3ImageToVideo.execute(clip, video_vae, str(prompt or ""), w, h, n, first_frame, last_frame)
                detail = f"{'首尾帧' if (first_frame is not None or last_frame is not None) else '纯文本'}条件：{w}×{h}，{n} 帧"
            return (out[0], out[1], detail)
        except WeaveError as exc:
            raise RuntimeError(f"[XingQiConditionBake] {exc}") from None


# ------------------------------------------------------------------ shot cards
def _first(t):
    if t is None:
        return None
    return t[:1].detach().float() if t.shape[0] > 1 else t.detach().float()


def _card_seg(mode: str, prompt: str, seconds: float) -> dict:
    return {
        "mode": mode,
        "seconds": float(max(0.2, min(15.0, float(seconds)))),
        "prompt": str(prompt or ""),
        "first": "",
        "last": "",
        "refs": {"images": [], "videos": [], "video_audios": [], "audios": []},
        "source": {"file": "", "start": 0.0, "end": 0.0, "audio": "generate"},
        "link": True,
        "slack": None,
        "seed": None,
        "note": "",
        "assets": {"first": None, "last": None, "images": [], "videos": [], "video_audios": [], "audios": []},
    }


class XingQiStillCard:
    CATEGORY = "XingQi/MiniMax H3/Cards"
    FUNCTION = "make"
    RETURN_TYPES = ("XQ_CARD_DECK",)
    RETURN_NAMES = ("still_card",)
    DESCRIPTION = "定帧镜头卡：一段提示词 + 时长 + 可选首帧/尾帧图片。接到导演台的 still_cards 口。"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "seconds": ("FLOAT", {"default": 5.0, "min": 0.2, "max": 15.0, "step": 0.1}),
            },
            "optional": {
                "first_frame": ("IMAGE", {"tooltip": "首帧（不接则为首帧缺失）"}),
                "last_frame": ("IMAGE", {"tooltip": "尾帧"}),
            },
        }

    def make(self, prompt, seconds, first_frame=None, last_frame=None):
        first, last = _first(first_frame), _first(last_frame)
        if first is None and last is None:
            mode = "text_only"
        elif first is not None and last is None:
            mode = "first_frame"
        else:
            mode = "first_last"
        seg = _card_seg(mode, prompt, seconds)
        seg["assets"]["first"] = first
        seg["assets"]["last"] = last
        return ([seg],)


class XingQiSubjectCard:
    CATEGORY = "XingQi/MiniMax H3/Cards"
    FUNCTION = "make"
    RETURN_TYPES = ("XQ_CARD_DECK",)
    RETURN_NAMES = ("subject_card",)
    DESCRIPTION = "主体镜头卡：一段提示词 + 参考图 1–9 / 参考视频 1–3 / 参考音频 1–3。接到导演台的 subject_cards 口。"

    @classmethod
    def INPUT_TYPES(cls):
        optional = {}
        for j in range(1, 10):
            optional[f"ref_image_{j}"] = ("IMAGE", {"tooltip": f"参考图 {j}（<Picture {j}>）"})
        for j in range(1, 4):
            optional[f"ref_video_{j}"] = ("IMAGE", {"tooltip": f"参考视频 {j} 的帧序列（<Video {j}>）"})
            optional[f"ref_video_audio_{j}"] = ("AUDIO", {"tooltip": f"参考视频 {j} 的原声"})
            optional[f"ref_audio_{j}"] = ("AUDIO", {"tooltip": f"独立参考音频 {j}（<Audio {j}>）"})
        return {
            "required": {
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "seconds": ("FLOAT", {"default": 5.0, "min": 0.2, "max": 15.0, "step": 0.1}),
            },
            "optional": optional,
        }

    def make(self, prompt, seconds, **kwargs):
        images = []
        for j in range(1, 10):
            t = kwargs.get(f"ref_image_{j}")
            if t is not None:
                images.append(_first(t))
        videos = []
        vaud = []
        auds = []
        for j in range(1, 4):
            v = kwargs.get(f"ref_video_{j}")
            a = kwargs.get(f"ref_video_audio_{j}")
            if v is not None:
                videos.append(v.detach().float())
                vaud.append(a)
            elif a is not None:
                auds.append(a)
        for j in range(1, 4):
            a = kwargs.get(f"ref_audio_{j}")
            if a is not None:
                auds.append(a)
        seg = _card_seg("subject_ref", prompt, seconds)
        seg["assets"]["images"] = images
        seg["assets"]["videos"] = videos
        seg["assets"]["video_audios"] = vaud
        seg["assets"]["audios"] = auds
        return ([seg],)


class XingQiDeck:
    CATEGORY = "XingQi/MiniMax H3/Cards"
    FUNCTION = "merge"
    RETURN_TYPES = ("XQ_CARD_DECK",)
    RETURN_NAMES = ("deck",)
    DESCRIPTION = "把多张镜头卡（或其它镜头叠）按 deck_1 → deck_8 的顺序拼成一条镜头叠。"

    @classmethod
    def INPUT_TYPES(cls):
        return {"optional": {f"deck_{j}": ("XQ_CARD_DECK", {}) for j in range(1, 9)}}

    def merge(self, **kwargs):
        out: list = []
        for j in range(1, 9):
            d = kwargs.get(f"deck_{j}")
            if d:
                out.extend(list(d))
        return (out,)
