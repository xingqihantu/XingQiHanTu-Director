"""The main studio node: XingQiHanTu-Director (v1.4.0, all-in-one)."""

from __future__ import annotations

import glob
import importlib.util
import logging
import os
import re
import types

import comfy.lora
import comfy.lora_convert
import comfy.samplers
import comfy.sd
import comfy.utils
import folder_paths
import nodes as comfy_nodes

from . import media
from . import resolution as res_mod
from .engine import WeaveEngine, WeaveError, WeaveOptions, release_vram
from .preview import PreviewEmitter
from .schema import PlanError, normalize_plan, parse_plan_text

LOG = logging.getLogger("XingQi.H3")

SEP = "｜"
NONE_LORA = "none"

MODE_CHOICES = [
    "text_only ｜ 文生视频",
    "first_frame ｜ 图生视频",
    "first_last ｜ 首尾帧视频",
    "subject_ref ｜ 多参视频",
    "subject_video_rewrite ｜ 角色替换",
]

CONTINUITY_CHOICES = [
    "anchor ｜ 锚定续拍（接缝硬锁定）",
    "slack ｜ 松锚重织（按松弛度放开接缝）",
    "smooth ｜ 自然过渡（镜头交叉淡化拼接）",
]

RUN_MODE_CHOICES = [
    "all ｜ 一次性生成整片（全部镜头）",
    "segment ｜ 分段生成（逐段/分批，最后自动拼接）",
]

PERF_CHOICES_SPARSE = ["关闭", "sol-attn", "spark-attn", "sla", "vsa"]
PERF_CHOICES_BACKEND = ["comfy kitchen attention", "pytorch attention"]
PERF_CHOICES_SINK = ["exact_kv_and_rows", "exact_kv", "text_and_audio", "off"]


def _int_or(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _load_kj_minimax_module():
    """Locate and load KJNodes' minimax_nodes.py (optional dependency, no guessing paths)."""
    cached = globals().get("_KJ_MINIMAX_MOD")
    if cached is not None:
        return cached if cached is not False else None
    try:
        roots = folder_paths.get_folder_paths("custom_nodes")
    except Exception:
        roots = []
    for root in roots:
        for hit in glob.glob(os.path.join(root, "ComfyUI-KJNodes*", "nodes", "minimax_nodes.py")):
            try:
                spec = importlib.util.spec_from_file_location("xq_kj_minimax_nodes", hit)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                globals()["_KJ_MINIMAX_MOD"] = mod
                return mod
            except Exception as exc:
                LOG.warning("[XingQi] KJNodes minimax_nodes load failed: %s", exc)
    globals()["_KJ_MINIMAX_MOD"] = False
    return None


def _code(value: str, choices: list[str]) -> str:
    text = str(value or "")
    for item in choices:
        if text == item:
            return item.split(SEP)[0].strip()
    if SEP in text:
        return text.split(SEP)[0].strip()
    return text.strip().split(" ")[0] if text.strip() else ""


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value or "").strip().lower()
    return text in ("1", "true", "yes", "on", "开", "开启")


def _lora_choices() -> list[str]:
    try:
        names = [str(n) for n in folder_paths.get_filename_list("loras") if n]
    except Exception:
        names = []
    return [NONE_LORA] + names


def _model_choices(kind: str) -> list[str]:
    try:
        return [str(n) for n in folder_paths.get_filename_list(kind) if n]
    except Exception:
        return []


def _parse_sigmas(text) -> list[float] | None:
    """把 custom_sigmas 文本解析成递减 sigma 表；留空返回 None（按 steps/scheduler 自动生成）。

    接受逗号 / 空格 / 换行 / 分号分隔的一串数字。最后一位若不是 0 会自动补 0（收敛点）。
    """
    s = str(text or "").strip()
    if not s:
        return None
    vals: list[float] = []
    for tok in re.split(r"[,，;；\s]+", s):
        if not tok:
            continue
        try:
            vals.append(float(tok))
        except ValueError:
            raise PlanError(
                f"自定义 sigmas 无法识别的数值：{tok!r}（请用逗号 / 空格 / 换行分隔一串递减数字，最后一位为 0）"
            ) from None
    if len(vals) < 2:
        raise PlanError("自定义 sigmas 至少需要 2 个数值（噪声表长度 = 步数 + 1）")
    if vals[-1] != 0.0:
        vals.append(0.0)
    for a, b in zip(vals, vals[1:]):
        if b > a:
            raise PlanError(f"自定义 sigmas 必须是递减序列：{a:g} 后面出现了 {b:g}")
    return vals


# 官方快模板同款「pika H3-Flex 6 步」默认 sigma 表（工作流里默认填的就是它）。
DEFAULT_SIGMAS = (1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0)
_PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"


def _is_default_sigmas(vals) -> bool:
    try:
        if vals is None or len(vals) != len(DEFAULT_SIGMAS):
            return False
        return all(abs(float(a) - float(b)) <= 2e-4 for a, b in zip(vals, DEFAULT_SIGMAS))
    except Exception:
        return False


def _resolve_sigmas(steps, custom_sigmas):
    """v1.5.1: 决定最终使用的 sigma 表。

    规则（让「步数」与「自定义sigmas值」不再互相打架）：
      * 自定义 sigmas 留空                      -> None：按 步数 / 调度器 自动生成（步数控件生效）。
      * 自定义 sigmas == 默认的 pika 6 步表，
        但用户把「步数」改成了别的值（≠6）      -> None：以「步数」为准自动生成，预览步数 = 步数。
      * 自定义 sigmas == 默认表 且 步数=6       -> 用这张表（默认 6 步快模板）。
      * 自定义 sigmas 是用户自己填的其它表       -> 用这张表（表长 - 1 = 实际步数，覆盖步数）。
    """
    vals = _parse_sigmas(custom_sigmas)
    if vals is None:
        return None, ""
    step_n = len(vals) - 1
    try:
        want = int(steps)
    except (TypeError, ValueError):
        want = 0
    if _is_default_sigmas(vals) and want != step_n:
        note = (f"自定义sigmas值 仍是默认的 pika {step_n} 步表，但「步数」设为 {want}："
                f"已按「步数」={want} 自动生成 sigma（预览与采样均为 {want} 步；"
                f"想用固定 pika 表请把「步数」改回 {step_n} 或把自定义sigmas值清空/替换）")
        return None, note
    return vals, ""


def _lora_base_family(meta: dict, filename: str = "") -> str:
    """Read the base-model family of a LoRA (filename hint first, then metadata).

    v1.6.0: some official LoRAs carry a stale metadata tag (e.g. the official
    ref2v turbo LoRA's metadata says fl2va), so an explicit family in the file
    name (ref2v / fl2v) wins over the metadata to avoid false mismatch warnings.
    """
    fn = str(filename or "").lower()
    if "hybrid" in fn:
        return "hybrid"
    if "ref2v" in fn:
        return "ref"
    if "fl2v" in fn:
        return "fl"
    if not isinstance(meta, dict):
        return ""
    for key in ("ss_base_model_version", "base_model", "modelspec.architecture"):
        val = str(meta.get(key, "") or "").lower()
        if not val:
            continue
        if "hybrid" in val:
            return "hybrid"
        if "ref2va" in val or "ref2v" in val:
            return "ref"
        if "fl2va" in val or "fl2v" in val:
            return "fl"
    return ""


class _Bar:
    """Thin adapter so the engine can report progress into ComfyUI's bar."""

    def __init__(self):
        self._pb = None
        try:
            self._pb = comfy.utils.ProgressBar(1)
        except Exception:
            self._pb = None

    def __call__(self, value: int, total: int) -> None:
        if self._pb is None:
            return
        try:
            self._pb.update_absolute(int(value), int(total))
        except Exception:
            pass


class XingQiSegmentSink:
    """内部过渡节点（v1.5.1）：分段生成时由前端自动加入，只在中间镜头阶段吸收输出。

    作用：分段任务（非最后一镜）提交时，前端会把 prompt 精简为「只到 Director 为止」
    并接上本节点，这样中间镜头不会提前触发下游「合并为视频」（不会生成半成品视频文件、
    不会占用磁盘与时间）；只有把所有镜头都凑齐的「最后一镜」才接回原工作流，把拼接好的
    完整成片交给「合并为视频」。本节点本身不保存、不显示任何内容，正常使用无需手动添加。
    """

    CATEGORY = "XingQi/MiniMax H3/内部"
    FUNCTION = "collect"
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    DESCRIPTION = "内部节点：分段生成的中间镜头输出在这里被静默吸收，成片只在最后一镜输出到下游。"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("*",), "audio": ("*",)}}

    def collect(self, images=None, audio=None):
        return {}


class XingQiH3Studio:
    """XingQiHanTu-Director: all-in-one plan-driven multi-shot studio for MiniMax H3."""

    CATEGORY = "XingQi/MiniMax H3"
    FUNCTION = "weave"
    RETURN_TYPES = ("IMAGE", "AUDIO", "INT", "STRING")
    RETURN_NAMES = ("images", "audio", "frame_total", "report")
    OUTPUT_TOOLTIPS = (
        "成片帧序列（已内置 VAE 解码，24fps 原生帧），直接接「合并为视频」（VHS_VideoCombine）的 images。",
        "与画面同步的原生立体声音轨（已内置音频 VAE 解码，32kHz），接「合并为视频」的 audio。",
        "成片总帧数（= 各镜时长之和 × 24fps，逐帧精确）。",
        "运行报告：模型 / LoRA / 参数摘要、逐镜明细、警告与耗时。",
    )
    DESCRIPTION = (
        "XingQiHanTu-Director：把 MiniMax H3 的单段生成组织成一条可编排的时间线。"
        "节点已内置 UNET / CLIP / 视频 VAE / 音频 VAE 加载、3 个 LoRA 槽位（可调权重）、"
        "视频与音频 VAE 解码；支持文生视频 / 图生视频 / 首尾帧视频 / 多参视频 / 角色替换五种模式，"
        "总时长逐帧精确等于各镜设定时长相加。images / audio 输出直接接「合并为视频」（VHS_VideoCombine），"
        "帧率在该节点 frame_rate 中设置（原生 24fps）。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        samplers = list(comfy.samplers.KSampler.SAMPLERS)
        schedulers = list(comfy.samplers.KSampler.SCHEDULERS)
        loras = _lora_choices()
        unets = _model_choices("diffusion_models")
        clips = _model_choices("text_encoders")
        vaes = _model_choices("vae")

        def _default(options, preferred):
            for opt in options:
                if preferred in opt:
                    return opt
            return options[0] if options else ""

        def _pick(preferred_options, *fallbacks):
            have = set(samplers)
            for name in list(preferred_options) + list(fallbacks):
                if name in have:
                    return name
            return samplers[0] if samplers else "euler"

        def _res_default(mp):
            for opt in res_mod.RESOLUTION_CHOICES:
                if str(opt).strip().startswith(str(mp)):
                    return opt
            return res_mod.DEFAULT_RESOLUTION

        lora_tip = "选择 models/loras 下的 LoRA 模型；是否加载由上方 lora_on_N 开关独立控制（关闭=不加载，不影响其它槽位）。lora_w_N 为该 LoRA 的权重（负值可反向，0=不生效）。"
        return {
            "required": {
                "unet_name": (unets, {"default": _default(unets, "fl2va_pruned_int8_convrot"),
                                      "tooltip": "内置 UNET 加载（diffusion_models）。文生视频/首尾帧视频用 fl2va；多参视频/角色替换用 ref2va；图生视频（单张参考图）用 ref2va 或 fl2va 都可以。"}),
                "clip_name": (clips, {"default": _default(clips, "qwen3vl_32b_minimax_h3_nvfp4_awq"),
                                      "tooltip": "内置 CLIP 加载（text_encoders，自动以 minimax 类型加载 Qwen3-VL）。"}),
                "video_vae_name": (vaes, {"default": _default(vaes, "minimax_h3_video_vae_int8_convrot"),
                                          "tooltip": "内置视频 VAE 加载（文件名带 video_vae）。节点内部已用它做 VAE 解码。"}),
                "audio_vae_name": (vaes, {"default": _default(vaes, "minimax_h3_audio_vae_fp32"),
                                          "tooltip": "内置音频 VAE 加载（文件名带 audio_vae）。节点内部已用它做音频 VAE 解码。"}),
                "plan": ("STRING", {"default": "{}", "multiline": False, "tooltip": "织影计划 JSON。由节点内规划面板自动维护，一般不需要手改。"}),
                "resolution": (res_mod.RESOLUTION_CHOICES, {"default": _res_default(0.8), "tooltip": "视频分辨率：0.2–2.0 档（每档括号里是 16:9 下的像素尺寸）。面板顶部也能直接选。"}),
                "aspect": (res_mod.ASPECT_CHOICES, {"default": res_mod.DEFAULT_ASPECT, "tooltip": "视频比例。面板顶部也能直接选。"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True, "tooltip": "基础种子。第 N 镜默认用 seed + N - 1，可在单镜里覆盖。"}),
                "steps": ("INT", {"default": 6, "min": 1, "max": 200, "tooltip": "采样步数。默认 6 = 官方 pika 6 步快模板（配合自定义 sigmas）；角色替换默认 8 步。"}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "官方默认 1.0（不做无分类器引导）。大于 1 时节点内部用零条件做反面提示。"}),
                "sampler": (samplers, {"default": _pick(["euler"], "euler", "res_multistep"), "tooltip": "默认 euler（5 套官方工作流同款；图生/首尾/多参用 lcm）。"}),
                "scheduler": (schedulers, {"default": "simple", "tooltip": "官方模板默认 simple。"}),
                "custom_sigmas": ("STRING", {"default": _PIKA_SIGMAS, "multiline": True,
                                             "tooltip": "内嵌自定义 sigma 噪声表（选填）：粘贴一串递减数字（逗号 / 空格 / 换行分隔，最后一位为 0），如 turbo 8 步 LoRA 配套的官方 sigma 表。填了它就按这张表采样（步数 = 表长 - 1），steps / scheduler / shift 自动忽略；留空 = 按 steps / scheduler 自动生成。"}),
                "attention_backend": (PERF_CHOICES_BACKEND, {"default": "comfy kitchen attention",
                                                             "tooltip": "稠密注意力后端（官方快模板同款）。comfy kitchen attention = INT8 量化注意力（NVIDIA/AMD 可用，长序列提速明显）；不可用时自动回退 pytorch attention。"}),
                "sparse_attention": (PERF_CHOICES_SPARSE, {"default": "sol-attn",
                                                           "tooltip": "块稀疏注意力（官方快模板同款，长序列提速、短序列自动保持稠密）。sol-attn=训练无关自适应阈值（推荐）；spark-attn=按比例保留关键块；sla/vsa 需配套训练权重。"}),
                "sparse_tau": ("FLOAT", {"default": 1.3, "min": 0.0, "max": 4.0, "step": 0.05,
                                         "tooltip": "sol-attn 稀疏阈值（sigma 数）：越大越稀疏。1.0≈保留 16% 精确块，1.3≈9%，官方快模板默认 1.3。"}),
                "sparse_keep": ("FLOAT", {"default": 20.0, "min": 0.5, "max": 95.0, "step": 0.5,
                                          "tooltip": "spark-attn / sla / vsa 的保留百分比（每个查询块精确保留的关键块占比），越高越接近稠密。仅在这三种方法下生效。"}),
                "sparse_start": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01,
                                           "tooltip": "稀疏注意力起始位置（采样进度百分比），之前保持稠密。官方 8G 显存模板默认 0.2；长视频模板用 0。"}),
                "sparse_end": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                         "tooltip": "稀疏注意力结束位置（采样进度百分比），之后恢复稠密。"}),
                "sparse_dense_blocks": ("STRING", {"default": "", "multiline": False,
                                                   "tooltip": "始终保持稠密的 Transformer 块编号（如 0, 1, 47-49），留空=无。"}),
                "sparse_min_tokens": ("INT", {"default": 12288, "min": 0, "max": 1048576, "step": 512,
                                              "tooltip": "序列长度低于该值时保持稠密（官方默认 12288）：分辨率低、时长短的镜头自动不启用稀疏。"}),
                "sparse_extra_tokens": ("INT", {"default": 256, "min": 0, "max": 256, "step": 64,
                                                "tooltip": "每个查询块额外精确注意的高分 token 数（官方推荐 256，0=关闭）。仅 sol-attn / sla 生效。"}),
                "sparse_sink": (PERF_CHOICES_SINK, {"default": "exact_kv_and_rows",
                                                    "tooltip": "MiniMax-H3 专用条件保护：exact_kv_and_rows=文本/音频/参考行全部精确注意并保住生成音轨（官方默认）；text_and_audio=参考图/视频也参与稀疏（参考素材很大时更快）；off=全部稀疏（不推荐）。"}),
                "sparse_verbose": ("BOOLEAN", {"default": True, "label_on": "记录稀疏日志", "label_off": "不记录稀疏日志",
                                               "tooltip": "在控制台记录每个注意力形状是否启用了稀疏（排查用）。官方 4 套基础工作流（BlockSparseAttention）为开启；角色替换进阶版为关闭。"}),
                "lowvram_heads": ("INT", {"default": 8, "min": 1, "max": 56, "step": 1,
                                          "tooltip": "低显存注意力：注意力按头分组的块数（官方模板用 8）；1=关闭。输出与不补丁完全一致，只降峰值显存。需要安装 KJNodes 插件。行尾开关可一键启用/关闭。"}),
                "lowvram_on": ("BOOLEAN", {"default": False, "label_on": "已启用", "label_off": "已关闭",
                                           "tooltip": "注意力头分组开关（内置在「注意力头分组」行尾）：关闭时不应用低显存注意力补丁。"}),
                "ff_chunks": ("INT", {"default": 8, "min": 1, "max": 64, "step": 1,
                                      "tooltip": "FFN 分块：SwiGLU 前向按 token 分块数（官方模板用 8）；1=关闭。输出与不补丁一致，只降峰值显存。需要安装 KJNodes 插件。行尾开关可一键启用/关闭。"}),
                "ff_chunks_on": ("BOOLEAN", {"default": False, "label_on": "已启用", "label_off": "已关闭",
                                             "tooltip": "FFN 分块数开关（内置在「FFN 分块数」行尾）：关闭时不应用 FFN 分块补丁。"}),
                "ff_seq_threshold": ("INT", {"default": 1024, "min": 256, "max": 262144, "step": 256,
                                             "tooltip": "FFN 分块只在序列长度超过该阈值时启用（官方模板用 1024）。行尾开关可一键启用/关闭阈值过滤。"}),
                "ff_seq_on": ("BOOLEAN", {"default": False, "label_on": "已启用", "label_off": "已关闭",
                                          "tooltip": "FFN 序列阈值开关（内置在「FFN 序列阈值」行尾）：关闭时忽略阈值，满足分块条件时全序列分块。官方 5 套工作流里 MiniMax H3 Chunk FeedForward 均为未启用（或不存在），默认关闭。"}),
                "shift_video": ("FLOAT", {"default": 12.0, "min": 0.01, "max": 100.0, "step": 0.01, "tooltip": "视频流 shift（MiniMaxH3SigmaShift 默认 12）。"}),
                "shift_audio": ("FLOAT", {"default": 3.0, "min": 0.01, "max": 100.0, "step": 0.01, "tooltip": "音频流 shift（MiniMaxH3SigmaShift 默认 3）。"}),
                "ref_edge": ("INT", {"default": 1024, "min": 0, "max": 4096, "step": 32, "tooltip": "参考素材最长边上限（0=不限）。参考图/参考视频/源视频会先缩到这个边长以内再喂给模型。"}),
                "continuity": (CONTINUITY_CHOICES, {"default": CONTINUITY_CHOICES[0], "tooltip": "镜头接续方式。锚定续拍=把上一镜末段钉进本镜；松锚重织=按松弛度减少钉住的帧；自然过渡=镜头照常生成，拼接时相邻镜头交叉淡化 0.5 秒（视频与音频同步过渡），成片总时长 = 各镜之和 − 过渡时长。"}),
                "context_frames": (["22", "39", "5", "56"], {"default": "22", "tooltip": "接续上下文帧数（上一镜末尾拿多少帧做锚）。22 帧≈0.92s 是推荐值。"}),
                "seam_slack": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "接缝松弛度：0=钉住全部上下文帧；越大钉得越少；仅在「松锚重织」下生效。"}),
                "run_mode": (RUN_MODE_CHOICES, {"default": RUN_MODE_CHOICES[0], "tooltip": "生成方式（在下方镜头面板「接续上一镜」后方选择）。一次性生成整片 = 一次运行把全部镜头生成完并拼接；分段生成 = 自动补齐未缓存镜头、复用已缓存镜头，全部就绪后自动拼接。"}),
                "cache_name": ("STRING", {"default": "", "multiline": False, "tooltip": "缓存目录标签：缓存落在 output/xingqi_h3_cache/<标签>_<节点id>/。留空只用节点 id。"}),
                "lora_on_1": ("BOOLEAN", {"default": True, "label_on": "LoRA 1 已开启", "label_off": "LoRA 1 已关闭", "tooltip": "LoRA 槽位 1 的独立开关：关闭时槽位 1 不加载、不影响其它槽位。"}),
                "lora_1": (loras, {"default": _default(loras, "pika_h3_flex_fl2va_v1_bf16"), "tooltip": lora_tip}),
                "lora_w_1": ("FLOAT", {"default": 0.75, "min": -100.0, "max": 100.0, "step": 0.01, "tooltip": "LoRA 槽位 1 的权重（0=不生效；负值可反向）。仅在开关开启时生效。"}),
                "lora_on_2": ("BOOLEAN", {"default": True, "label_on": "LoRA 2 已开启", "label_off": "LoRA 2 已关闭", "tooltip": "LoRA 槽位 2 的独立开关：关闭时槽位 2 不加载、不影响其它槽位。"}),
                "lora_2": (loras, {"default": _default(loras, "MysticXXX"), "tooltip": lora_tip}),
                "lora_w_2": ("FLOAT", {"default": 0.75, "min": -100.0, "max": 100.0, "step": 0.01, "tooltip": "LoRA 槽位 2 的权重（0=不生效；负值可反向）。仅在开关开启时生效。"}),
                "lora_on_3": ("BOOLEAN", {"default": False, "label_on": "LoRA 3 已开启", "label_off": "LoRA 3 已关闭", "tooltip": "LoRA 槽位 3 的独立开关：关闭时槽位 3 不加载、不影响其它槽位。"}),
                "lora_3": (loras, {"default": NONE_LORA, "tooltip": lora_tip}),
                "lora_w_3": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01, "tooltip": "LoRA 槽位 3 的权重（0=不生效；负值可反向）。仅在开关开启时生效。"}),
                "mode": (MODE_CHOICES, {"default": MODE_CHOICES[0], "tooltip": "编排模式（放在 3 个 LoRA 选项下方）：文生视频 / 图生视频 / 首尾帧视频 / 多参视频 / 角色替换。模式统一作用于所有镜头。"}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    # ------------------------------------------------------------- LoRA / load
    @staticmethod
    def _apply_perf_patches(model, perf: dict):
        """Apply the model patches used by the official fast templates, in chain order:

        attention backend -> block sparse attention -> low-VRAM attention -> chunk feed-forward.
        Returns (model, notes, warnings). Missing optional deps degrade to warnings, never errors.
        """
        notes: list[str] = []
        warnings: list[str] = []
        try:
            m = model.clone()
        except Exception:
            return model, notes, warnings

        # 1) dense attention backend (core ModelAttentionBackend)
        backend = str(perf.get("attention_backend") or "").strip()
        if backend and backend != "pytorch attention":
            try:
                import comfy.ldm.modules.attention as attn_mod
                fn = attn_mod.get_attention_function("comfy_kitchen_int8", None)
                if fn is None:
                    fn = attn_mod.get_attention_function("pytorch")
                    warnings.append("attention backend「comfy kitchen attention」不可用，已回退 pytorch attention。")
                else:
                    notes.append(f"注意力后端：{backend}（INT8）")
                m.set_model_optimized_attention(fn)
            except Exception as exc:
                warnings.append(f"attention backend 应用失败（已跳过）：{exc}")

        # 2) block sparse attention (core BlockSparseAttention)
        mode = str(perf.get("sparse_attention") or "关闭").strip()
        if mode and mode != "关闭":
            try:
                from comfy_extras.nodes_sparse_attention import apply_block_sparse_attention, parse_block_list
                try:
                    tau = float(perf.get("sparse_tau", 1.3))
                except (TypeError, ValueError):
                    tau = 1.3
                try:
                    keep = float(perf.get("sparse_keep", 20.0))
                except (TypeError, ValueError):
                    keep = 20.0
                try:
                    start = float(perf.get("sparse_start", 0.2))
                except (TypeError, ValueError):
                    start = 0.2
                try:
                    end = float(perf.get("sparse_end", 1.0))
                except (TypeError, ValueError):
                    end = 1.0
                try:
                    min_tokens = int(perf.get("sparse_min_tokens", 12288))
                except (TypeError, ValueError):
                    min_tokens = 12288
                try:
                    extra_tokens = int(perf.get("sparse_extra_tokens", 256))
                except (TypeError, ValueError):
                    extra_tokens = 256
                sink = str(perf.get("sparse_sink") or "exact_kv_and_rows").strip()
                m = apply_block_sparse_attention(
                    m,
                    tau=tau,
                    topk_ratio=0.0 if mode == "sol-attn" else keep / 100.0,
                    vsa=mode == "vsa",
                    spark_attn=mode == "spark-attn",
                    start_percent=start,
                    end_percent=end,
                    min_tokens=min_tokens,
                    dense_blocks=parse_block_list(str(perf.get("sparse_dense_blocks") or "")),
                    sink_conditioning=sink,
                    extra_tokens=extra_tokens,
                    verbose=bool(perf.get("sparse_verbose", False)),
                )
                detail = f"tau {tau:g}" if mode == "sol-attn" else f"keep {keep:g}%"
                notes.append(f"稀疏注意力：{mode}（{detail} · {start:g}–{end:g} · min_tokens {min_tokens} · sink {sink}）")
            except Exception as exc:
                warnings.append(f"稀疏注意力应用失败（已跳过）：{exc}")

        # 3+4) KJNodes low-VRAM attention / chunk feed-forward (optional dependency)
        # v1.4.8: 三个行尾开关分别控制这三个参数是否生效
        lowvram_on = bool(perf.get("lowvram_on", False))
        ff_chunks_on = bool(perf.get("ff_chunks_on", False))
        ff_seq_on = bool(perf.get("ff_seq_on", False))
        kj = _load_kj_minimax_module()
        if kj is None:
            lowvram = _int_or(perf.get("lowvram_heads"), 8) if lowvram_on else 1
            ff_chunks = _int_or(perf.get("ff_chunks"), 8) if ff_chunks_on else 1
            if (lowvram > 1) or (ff_chunks > 1):
                warnings.append("未找到 KJNodes 插件，低显存注意力 / FFN 分块补丁未应用（不影响出片，只影响显存占用）。")
        else:
            try:
                heads = _int_or(perf.get("lowvram_heads"), 8) if lowvram_on else 1
                diffusion_model = m.get_model_object("diffusion_model")
                blocks = getattr(diffusion_model, "blocks", None)
                if heads > 1 and blocks and hasattr(blocks[0], "attn") and hasattr(blocks[0].attn, "qkv_proj"):
                    m.model_options.setdefault("transformer_options", {})
                    m.model_options["transformer_options"]["minimax_head_chunks"] = heads
                    m.model_options["transformer_options"]["sol_take_forward"] = kj.minimax_attn_lowmem_forward
                    for idx, block in enumerate(blocks):
                        m.add_object_patch(f"diffusion_model.blocks.{idx}.forward",
                                           types.MethodType(kj.minimax_block_lowmem_forward, block))
                        attn_key = f"diffusion_model.blocks.{idx}.attn.forward"
                        if attn_key not in m.object_patches:
                            m.add_object_patch(attn_key, types.MethodType(kj.minimax_attn_lowmem_forward, block.attn))
                    notes.append(f"低显存注意力：head_chunks={heads}")
                elif heads > 1:
                    warnings.append("低显存注意力未应用：模型结构与 MiniMax H3 不匹配。")
            except Exception as exc:
                warnings.append(f"低显存注意力应用失败（已跳过）：{exc}")
            try:
                chunks = _int_or(perf.get("ff_chunks"), 8) if ff_chunks_on else 1
                thresh = _int_or(perf.get("ff_seq_threshold"), 1024) if ff_seq_on else 0
                diffusion_model = m.get_model_object("diffusion_model")
                blocks = getattr(diffusion_model, "blocks", None)
                if chunks > 1 and blocks and hasattr(blocks[0], "mlp") and hasattr(blocks[0].mlp, "fc1"):
                    for idx, block in enumerate(blocks):
                        patched = kj.MiniMaxFFNChunkPatch(chunks, thresh).__get__(block.mlp, block.mlp.__class__)
                        m.add_object_patch(f"diffusion_model.blocks.{idx}.mlp.forward", patched)
                    notes.append(f"FFN 分块：chunks={chunks}（阈值 {thresh}）")
                elif chunks > 1:
                    warnings.append("FFN 分块未应用：模型结构与 MiniMax H3 不匹配。")
            except Exception as exc:
                warnings.append(f"FFN 分块应用失败（已跳过）：{exc}")

        return m, notes, warnings

    @staticmethod
    def _apply_loras(model, loras: list[tuple[str, float]], unet_name: str):
        """Apply selected LoRAs to the UNET one by one; returns (model, details, warnings)."""
        details: list[str] = []
        warnings: list[str] = []
        unet_low = str(unet_name or "").lower()
        unet_family = "hybrid" if "hybrid" in unet_low else ("ref" if ("ref2va" in unet_low or "ref2v" in unet_low) else ("fl" if ("fl2va" in unet_low or "fl2v" in unet_low) else ""))
        for name, weight in loras:
            weight = float(weight)
            if not name or name == NONE_LORA or weight == 0.0:
                continue
            try:
                path = folder_paths.get_full_path_or_raise("loras", name)
            except Exception as exc:
                raise WeaveError(f"找不到 LoRA 文件：{name}（{exc}）") from None
            try:
                lora, meta = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
            except Exception as exc:
                raise WeaveError(f"LoRA 读取失败：{name}：{exc}") from None
            key_map = comfy.lora.model_lora_keys_unet(model.model, {})
            loaded = comfy.lora.load_lora(comfy.lora_convert.convert_lora(lora), key_map)
            if not loaded:
                raise WeaveError(
                    f"LoRA「{name}」没有任何权重键能匹配当前 UNET「{unet_name}」。"
                    "请确认 LoRA 与底模家族一致（如角色替换 LoRA 需配 ref2va 底模）。"
                )
            new_model = model.clone()
            applied = new_model.add_patches(loaded, weight)
            applied_n = len(applied) if applied is not None else 0
            if applied_n <= 0:
                raise WeaveError(f"LoRA「{name}」未能应用到当前 UNET「{unet_name}」（0 个键命中）。")
            model = new_model
            details.append(f"{name} × {weight:g}（命中 {applied_n}/{len(loaded)} 个键）")
            base_family = _lora_base_family(meta, name)
            if base_family and unet_family and base_family != unet_family:
                warnings.append(
                    f"LoRA「{name}」的元数据底模家族是 {base_family}，当前 UNET 是 {unet_family} 家族（{unet_name}），请确认二者匹配。"
                )
        return model, details, warnings

    def weave(self, unet_name, clip_name, video_vae_name, audio_vae_name, plan, resolution, aspect,
              seed, steps, cfg, sampler, scheduler, custom_sigmas,
              attention_backend, sparse_attention, sparse_tau, sparse_keep, sparse_start, sparse_end,
              sparse_dense_blocks, sparse_min_tokens, sparse_extra_tokens, sparse_sink, sparse_verbose,
              lowvram_heads, lowvram_on, ff_chunks, ff_chunks_on, ff_seq_threshold, ff_seq_on,
              shift_video, shift_audio, ref_edge,
              continuity, context_frames, seam_slack, run_mode, cache_name,
              lora_on_1, lora_1, lora_w_1, lora_on_2, lora_2, lora_w_2, lora_on_3, lora_3, lora_w_3, mode,
              unique_id=None, prompt=None, extra_pnginfo=None):
        mode_code = _code(mode, MODE_CHOICES)
        cont_code = _code(continuity, CONTINUITY_CHOICES)
        preview = PreviewEmitter(unique_id)
        try:
            preview.arm()   # v1.5.1: 一进节点就点亮预览面板与节点左上角红色实时计数（加载模型阶段即可见）
        except Exception:
            pass
        seg_job = False
        try:
            # v1.4.7: 节点不再暴露 fps 控件，帧率由下游「合并为视频」(VHS_VideoCombine)
            # 的 frame_rate 决定；本节点固定按 H3 原生 24fps 输出帧序列。
            fps_value = 24.0
            run_mode_code = _code(run_mode, RUN_MODE_CHOICES) or "all"
            if run_mode_code not in ("all", "segment"):
                run_mode_code = "all"
            canvas_w, canvas_h = res_mod.dims_for(resolution, aspect)
            try:
                ctx = int(float(context_frames))
            except (TypeError, ValueError):
                ctx = 22

            # 1) validate the plan first (fail fast before loading weights)
            raw = dict(parse_plan_text(plan))
            # v1.5.0: 分段任务标记（由前端分段编排注入到 API 提示词的 plan 副本里，不改工作流本身）
            job = raw.pop("_job", None)
            job = job if isinstance(job, dict) else {}
            seg_job = bool(job)
            raw["mode"] = mode_code
            nplan = normalize_plan(raw)

            # 2) built-in loaders
            unet_name = str(unet_name or "").strip()
            clip_name = str(clip_name or "").strip()
            video_vae_name = str(video_vae_name or "").strip()
            audio_vae_name = str(audio_vae_name or "").strip()
            if not unet_name or not clip_name or not video_vae_name or not audio_vae_name:
                raise PlanError("内置模型不能为空：请选择 UNET / CLIP / 视频 VAE / 音频 VAE")
            LOG.info("[XingQi] loading UNET=%s CLIP=%s videoVAE=%s audioVAE=%s", unet_name, clip_name, video_vae_name, audio_vae_name)
            model = comfy_nodes.UNETLoader().load_unet(unet_name, "default")[0]
            clip = comfy_nodes.CLIPLoader().load_clip(clip_name, "minimax", "default")[0]
            video_vae = comfy_nodes.VAELoader().load_vae(video_vae_name)[0]
            audio_vae = comfy_nodes.VAELoader().load_vae(audio_vae_name)[0]
            preview.set_model(model)

            # 3) LoRA (3 independent slots: each slot has its own on/off switch + weight)
            slots = [
                (lora_on_1, lora_1, lora_w_1),
                (lora_on_2, lora_2, lora_w_2),
                (lora_on_3, lora_3, lora_w_3),
            ]
            active_loras: list[tuple[str, float]] = []
            slot_notes: list[str] = []
            for idx, (on, nm, w) in enumerate(slots, 1):
                nm = str(nm or "").strip()
                if not _as_bool(on):
                    slot_notes.append(f"槽位{idx} 关闭" + (f"（已选 {nm}，不加载）" if nm and nm != NONE_LORA else ""))
                    continue
                if not nm or nm == NONE_LORA:
                    slot_notes.append(f"槽位{idx} 开启但未选择模型（不加载）")
                    continue
                try:
                    wv = float(w)
                except (TypeError, ValueError):
                    wv = 1.0
                if wv == 0.0:
                    slot_notes.append(f"槽位{idx} 开启但权重为 0（{nm}，不生效）")
                    continue
                active_loras.append((nm, wv))
                slot_notes.append(f"槽位{idx} 开启（{nm} × {wv:g}）")
            model, lora_details, lora_warnings = self._apply_loras(model, active_loras, unet_name)
            if active_loras:
                LOG.info("[XingQi] LoRA slots: %s", "；".join(slot_notes))
                LOG.info("[XingQi] LoRA applied: %s", lora_details)
            else:
                LOG.info("[XingQi] LoRA slots: %s（未加载任何 LoRA）", "；".join(slot_notes))

            # 3.5) performance patches (official fast-template model chain)
            perf = {
                "attention_backend": attention_backend,
                "sparse_attention": sparse_attention,
                "sparse_tau": sparse_tau,
                "sparse_keep": sparse_keep,
                "sparse_start": sparse_start,
                "sparse_end": sparse_end,
                "sparse_dense_blocks": sparse_dense_blocks,
                "sparse_min_tokens": sparse_min_tokens,
                "sparse_extra_tokens": sparse_extra_tokens,
                "sparse_sink": sparse_sink,
                "sparse_verbose": _as_bool(sparse_verbose),
                "lowvram_heads": lowvram_heads,
                "lowvram_on": _as_bool(lowvram_on),
                "ff_chunks": ff_chunks,
                "ff_chunks_on": _as_bool(ff_chunks_on),
                "ff_seq_threshold": ff_seq_threshold,
                "ff_seq_on": _as_bool(ff_seq_on),
            }
            model, patch_notes, patch_warnings = self._apply_perf_patches(model, perf)
            for note in patch_notes:
                LOG.info("[XingQi] perf patch: %s", note)

            sigma_list, sigma_note = _resolve_sigmas(steps, custom_sigmas)
            if sigma_note:
                LOG.info("[XingQi] %s", sigma_note)
            if sigma_list is not None:
                LOG.info("[XingQi] custom sigmas: %d steps (len=%d)", len(sigma_list) - 1, len(sigma_list))

            opts = WeaveOptions(
                width=int(canvas_w),
                height=int(canvas_h),
                fps=float(fps_value),
                resolution=str(resolution),
                aspect=str(aspect),
                seed=int(seed),
                steps=int(steps),
                cfg=float(cfg),
                sampler=str(sampler),
                scheduler=str(scheduler),
                sigmas=sigma_list,
                shift_video=float(shift_video),
                shift_audio=float(shift_audio),
                ref_edge=int(ref_edge),
                continuity=cont_code,
                context=ctx,
                slack=float(seam_slack),
                run_mode=run_mode_code,
                cache_name=str(cache_name),
                cache_on=True,
                node_id=str(unique_id or "0"),
                unet_name=unet_name,
                clip_name=clip_name,
                video_vae_name=video_vae_name,
                audio_vae_name=audio_vae_name,
                loras=list(active_loras),
            )
            engine = WeaveEngine(model, video_vae, audio_vae, clip, opts, progress=_Bar(), preview=preview)
            res = engine.run(nplan, job)
            report = res.report
            extra_lines = []
            extra_lines.append("LoRA 槽位状态：" + "；".join(slot_notes))
            if lora_details:
                extra_lines.append("LoRA 应用明细：" + "；".join(lora_details))
            else:
                extra_lines.append("LoRA 应用明细：未加载任何 LoRA（所有槽位关闭 / 未选模型 / 权重为 0）")
            for w in lora_warnings:
                extra_lines.append(f"  ⚠ {w}")
            if patch_notes:
                extra_lines.append("性能补丁：" + "；".join(patch_notes))
            else:
                extra_lines.append("性能补丁：未启用（注意力后端=pytorch、稀疏注意力=关闭、低显存/FFN 分块=关闭）")
            for w in patch_warnings:
                extra_lines.append(f"  ⚠ {w}")
            if sigma_note:
                extra_lines.insert(0, "步数说明：" + sigma_note)
            rep_lines = report.split("\n")
            if rep_lines:
                rep_lines[1:1] = extra_lines
                report = "\n".join(rep_lines)
            return (res.images, res.audio, res.frame_count, report)
        except (PlanError, WeaveError, media.MediaError) as exc:
            msg = str(exc)
            # v1.6.1：异常既写进 ComfyUI 日志（logging.error），也直接打到控制台 stdout，
            # 保证在启动器 / 日志面板里一定能看到「XingQiHanTu-Director 运行失败」及原因。
            LOG.error("[XingQiHanTu-Director] 运行失败：%s", msg)
            try:
                import sys
                sys.stdout.write(f"\n[XingQiHanTu-Director] 运行失败：{msg}\n")
                sys.stdout.flush()
            except Exception:
                pass
            try:
                preview.error(msg)
            except Exception:
                pass
            raise RuntimeError(f"[XingQiHanTu-Director] {msg}") from None
        except Exception as exc:
            LOG.error("[XingQiHanTu-Director] 运行异常：%s: %s", type(exc).__name__, exc, exc_info=True)
            try:
                import sys
                sys.stdout.write(f"\n[XingQiHanTu-Director] 运行异常：{type(exc).__name__}: {exc}\n")
                sys.stdout.flush()
            except Exception:
                pass
            try:
                preview.error(f"{type(exc).__name__}: {exc}")
            except Exception:
                pass
            raise
        finally:
            # v1.5.0：预览用轻量解码器不长期占用显存，运行结束一律移回 CPU。
            try:
                preview.release()
            except Exception:
                pass
            # v1.5.4：分段生成（逐镜排队）每镜跑完后智能清理显存——剩余显存充足时保留
            # 已加载的模型，下一镜直接复用、镜间几乎无停顿；剩余不足 8GB（小显存显卡）
            # 仍卸载归还显存，避免爆显存。一次性整片模式保持 ComfyUI 原生显存策略。
            if seg_job:
                try:
                    release_vram()
                except Exception:
                    pass
