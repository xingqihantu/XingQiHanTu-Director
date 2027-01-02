import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

/*
 * XingQiHanTu-Director - on-node shot planning studio (v1.6.0).
 * The DOM panel edits the JSON stored in the hidden `plan` widget; the Python
 * node does all the real work.  Everything here is plain DOM + delegated events.
 *
 * v1.5.0:
 *   - every DOM widget (planning studio, custom_sigmas textarea, preview panel)
 *     follows the node while zooming / panning (hideOnZoom disabled);
 *   - the real-time preview panel lives at the bottom of the node and renders
 *     frames streamed from the Python side (event "xq_h3_preview");
 *   - 「分段生成」 now really queues one prompt per shot (one progress bar per
 *     shot, VRAM released between shots) and the last shot concatenates.
 *
 * v1.5.1:
 *   - preview panel only mirrors the generation process: it freezes on the last
 *     sampled frame when a shot / the run finishes (no film replay at all);
 *   - red live step counter drawn at the node's top-left above the title;
 *   - intermediate segment rounds no longer reach downstream output nodes: the
 *     prompt is pruned to [Director + upstream] and drained by a silent sink,
 *     so 「合并为视频」 only ever receives the final concatenated video.
 *
 * v1.5.2:
 *   - removed the v1.5.1 self-drawn red counter (it was based on a wrong
 *     assumption); native per-node exec-time badges do not exist in the
 *     1.62.x canvas frontend, so per-node elapsed-time badges are restored
 *     through the native LGraphBadge channel (progress_state driven);
 *   - wheel events over the node DOM panels are forwarded to the canvas so
 *     hovering the node no longer blocks canvas zooming;
 *   - after a run the preview panel shows the real stitched video file name
 *     produced by 「合并为视频」 (read from the VHS executed event), proving
 *     the final video really reaches that node.
 */

const NODE_TYPE = "XingQiHanTu-Director";
const LOGO_URL = new URL("./xingqi_logo.jpg", import.meta.url).href;
const logoImg = new Image();
logoImg.src = LOGO_URL;
logoImg.onload = () => {
  try { app.graph.setDirtyCanvas(true, true); } catch (e) { /* ignore */ }
};

// Mirrors xq_h3/resolution.py (same table + same nearest-32 arithmetic).
const RES_ROWS = [
  ["0.2", 608, 352], ["0.3", 736, 416], ["0.4", 864, 480], ["0.5", 960, 544],
  ["0.6", 1056, 608], ["0.7", 1152, 640], ["0.8", 1216, 672], ["0.9", 1280, 736],
  ["0.98", 1344, 768], ["1.0", 1376, 768], ["1.2", 1504, 832], ["1.5", 1664, 928],
  ["1.8", 1824, 1024], ["2.0", 1920, 1088],
];
const ASPECT_ROWS = [
  ["1:1", "方形", 1], ["2:3", "竖幅照片", 2 / 3], ["3:2", "照片", 1.5], ["3:4", "竖幅标准", 0.75],
  ["4:3", "标准", 4 / 3], ["9:16", "竖幅宽屏", 9 / 16], ["16:9", "宽屏", 16 / 9], ["21:9", "超宽屏", 21 / 9],
];
const RES_OPTIONS = RES_ROWS.map((r) => `${r[0]} ｜ ${r[1]}×${r[2]}`);
const ASPECT_OPTIONS = ASPECT_ROWS.map((r) => `${r[0]} ｜ ${r[1]}`);

const MODES = ["text_only", "first_frame", "first_last", "subject_ref", "subject_video_rewrite"];
const MODE_LABEL = {
  text_only: "文生视频",
  first_frame: "图生视频",
  first_last: "首尾帧视频",
  subject_ref: "多参视频",
  subject_video_rewrite: "角色替换",
};
const MODE_WIDGET_LABEL = {
  text_only: "text_only ｜ 文生视频",
  first_frame: "first_frame ｜ 图生视频",
  first_last: "first_last ｜ 首尾帧视频",
  subject_ref: "subject_ref ｜ 多参视频",
  subject_video_rewrite: "subject_video_rewrite ｜ 角色替换",
};
// 参考素材网格（9 图 / 3 视频 / 3 音频）：仅 多参视频 与 角色替换
const REF_MODES = ["subject_ref", "subject_video_rewrite"];
// 提示词 @ 引用可用模式：图生视频(单张参考图) / 首尾帧视频(首帧图+尾帧图) / 多参视频 / 角色替换
const MENTION_MODES = ["first_frame", "first_last", "subject_ref", "subject_video_rewrite"];
const STILL_MODES = ["first_frame", "first_last"];

// ====================================================== v1.6.0 模式默认参数
// 与 5 套官方工作流逐一对照（模型 / LoRA 与强度 / 采样器 / 调度器 / 步数 / 自定义 Sigmas /
// 稀疏注意力 / 偏移 / 分辨率与比例 / 默认时长）。用户切换模式（mode）时整节点参数自动
// 重置成对应工作流的默认值；导入旧工作流时若参数仍是旧默认值也自动套用；用户手动改过
// 的参数不会被覆盖。
const PIKA_FLEX_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0";
const MODE_PRESETS = {
  // 文生视频工作流：fl2va_pruned_int8_convrot + 去油腻V4 ×0.75 + pika_fl2va ×0.75；
  // euler + pika 6 步固定 Sigmas；稀疏 sol-attn start 0.2；16:9 · 0.8MP · 10s
  text_only: {
    seconds: 10,
    unet: ["minimax_h3_fl2va_pruned_int8_convrot.safetensors", "fl2va_pruned_int8_convrot"],
    clip: ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "nvfp4_awq"],
    video_vae: ["minimax_h3_video_vae_int8_convrot.safetensors", "video_vae_int8_convrot"],
    audio_vae: ["minimax_h3_audio_vae_fp32.safetensors", "audio_vae_fp32"],
    loras: [
      ["pika_h3_flex_fl2va_v1_bf16.safetensors", "pika_h3_flex_fl2va", 0.75],
      ["minimaxh3-MysticXXX_去油腻-V4.safetensors", "MysticXXX", 0.75],
    ],
    steps: 6, cfg: 1.0, sampler: "euler", scheduler: "simple", sigmas: PIKA_FLEX_SIGMAS,
    control_after_generate: "randomize",
    attention_backend: "comfy kitchen attention", sparse_attention: "sol-attn", sparse_tau: 1.3,
    sparse_keep: 20.0, sparse_start: 0.2, sparse_end: 1.0, sparse_dense_blocks: "",
    sparse_min_tokens: 12288, sparse_extra_tokens: 256, sparse_sink: "exact_kv_and_rows",
    sparse_verbose: true,
    lowvram_heads: 8, lowvram_on: false, ff_chunks: 8, ff_chunks_on: false,
    ff_seq_threshold: 1024, ff_seq_on: false,
    shift: [12.0, 3.0],
    aspect: "16:9", resolution: "0.8",
  },
  // 图生视频工作流：fl2va + pika_fl2va ×1.0 + 电影质感 ×0.75；lcm + pika 6 步 Sigmas；
  // 16:9 · 0.4MP · 5s（另配 QwenTE 扩写：如需要请手动填写扩展后的提示词）
  first_frame: {
    seconds: 5,
    unet: ["minimax_h3_fl2va_pruned_int8_convrot.safetensors", "fl2va_pruned_int8_convrot"],
    clip: ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "nvfp4_awq"],
    video_vae: ["minimax_h3_video_vae_int8_convrot.safetensors", "video_vae_int8_convrot"],
    audio_vae: ["minimax_h3_audio_vae_fp32.safetensors", "audio_vae_fp32"],
    loras: [
      ["pika_h3_flex_fl2va_v1_bf16.safetensors", "pika_h3_flex_fl2va", 1.0],
      ["minimax20H3电影质感.K7KT.safetensors", "电影质感", 0.75],
    ],
    steps: 6, cfg: 1.0, sampler: "lcm", scheduler: "simple", sigmas: PIKA_FLEX_SIGMAS,
    control_after_generate: "randomize",
    attention_backend: "comfy kitchen attention", sparse_attention: "sol-attn", sparse_tau: 1.3,
    sparse_keep: 20.0, sparse_start: 0.2, sparse_end: 1.0, sparse_dense_blocks: "",
    sparse_min_tokens: 12288, sparse_extra_tokens: 256, sparse_sink: "exact_kv_and_rows",
    sparse_verbose: true,
    lowvram_heads: 8, lowvram_on: false, ff_chunks: 8, ff_chunks_on: false,
    ff_seq_threshold: 1024, ff_seq_on: false,
    shift: [12.0, 3.0],
    aspect: "16:9", resolution: "0.4",
  },
  // 首尾帧视频工作流：同图生视频，但 pika_fl2va 权重 0.75；16:9 · 0.4MP · 5s
  first_last: {
    seconds: 5,
    unet: ["minimax_h3_fl2va_pruned_int8_convrot.safetensors", "fl2va_pruned_int8_convrot"],
    clip: ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "nvfp4_awq"],
    video_vae: ["minimax_h3_video_vae_int8_convrot.safetensors", "video_vae_int8_convrot"],
    audio_vae: ["minimax_h3_audio_vae_fp32.safetensors", "audio_vae_fp32"],
    loras: [
      ["pika_h3_flex_fl2va_v1_bf16.safetensors", "pika_h3_flex_fl2va", 0.75],
      ["minimax20H3电影质感.K7KT.safetensors", "电影质感", 0.75],
    ],
    steps: 6, cfg: 1.0, sampler: "lcm", scheduler: "simple", sigmas: PIKA_FLEX_SIGMAS,
    control_after_generate: "randomize",
    attention_backend: "comfy kitchen attention", sparse_attention: "sol-attn", sparse_tau: 1.3,
    sparse_keep: 20.0, sparse_start: 0.2, sparse_end: 1.0, sparse_dense_blocks: "",
    sparse_min_tokens: 12288, sparse_extra_tokens: 256, sparse_sink: "exact_kv_and_rows",
    sparse_verbose: true,
    lowvram_heads: 8, lowvram_on: false, ff_chunks: 8, ff_chunks_on: false,
    ff_seq_threshold: 1024, ff_seq_on: false,
    shift: [12.0, 3.0],
    aspect: "16:9", resolution: "0.4",
  },
  // 多参视频工作流：ref2va_pruned_int8_convrot + pika_ref2va ×1.0 + 动态修复 ×0.2；
  // lcm + pika 6 步 Sigmas；9:16 · 0.4MP · 5s
  subject_ref: {
    seconds: 5,
    unet: ["minimax_h3_ref2va_pruned_int8_convrot.safetensors", "ref2va_pruned_int8_convrot"],
    clip: ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "nvfp4_awq"],
    video_vae: ["minimax_h3_video_vae_int8_convrot.safetensors", "video_vae_int8_convrot"],
    audio_vae: ["minimax_h3_audio_vae_fp32.safetensors", "audio_vae_fp32"],
    loras: [
      ["pika_h3_flex_ref2va_v1_bf16.safetensors", "pika_h3_flex_ref2va", 1.0],
      ["minimax_h3Motion_Repair动态修复.safetensors", "Motion_Repair", 0.2],
    ],
    steps: 6, cfg: 1.0, sampler: "lcm", scheduler: "simple", sigmas: PIKA_FLEX_SIGMAS,
    control_after_generate: "randomize",
    attention_backend: "comfy kitchen attention", sparse_attention: "sol-attn", sparse_tau: 1.3,
    sparse_keep: 20.0, sparse_start: 0.2, sparse_end: 1.0, sparse_dense_blocks: "",
    sparse_min_tokens: 12288, sparse_extra_tokens: 256, sparse_sink: "exact_kv_and_rows",
    sparse_verbose: true,
    lowvram_heads: 8, lowvram_on: false, ff_chunks: 8, ff_chunks_on: false,
    ff_seq_threshold: 1024, ff_seq_on: false,
    shift: [12.0, 3.0],
    aspect: "9:16", resolution: "0.4",
  },
  // 角色替换（可控视频时长）进阶版：ref2va_viggle_pruned_int8_convrot +
  // turbo_8step ×0.91 + character_swap_v1.5(角色替换) ×1.0；euler + beta 8 步（无自定义
  // Sigmas）+ MiniMaxH3SigmaShift 3/3；稀疏 sol-attn start 0；9:16 · 0.8MP · 5s
  subject_video_rewrite: {
    seconds: 5,
    unet: ["minimax_h3_ref2va_viggle_pruned_int8_convrot.safetensors", "ref2va_viggle_pruned_int8_convrot"],
    clip: ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "nvfp4_awq"],
    video_vae: ["minimax_h3_video_vae_int8_convrot.safetensors", "video_vae_int8_convrot"],
    audio_vae: ["minimax_h3_audio_vae_fp32.safetensors", "audio_vae_fp32"],
    loras: [
      ["minimax_h3_character_swap_v1.5(角色替换).safetensors", "character_swap_v1.5", 1.0],
      ["minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors", "ref2v_turbo_8step", 0.91],
    ],
    steps: 8, cfg: 1.0, sampler: "euler", scheduler: "beta", sigmas: "",
    control_after_generate: "randomize",
    attention_backend: "comfy kitchen attention", sparse_attention: "sol-attn", sparse_tau: 1.3,
    sparse_keep: 20.0, sparse_start: 0.0, sparse_end: 1.0, sparse_dense_blocks: "",
    sparse_min_tokens: 12288, sparse_extra_tokens: 256, sparse_sink: "exact_kv_and_rows",
    sparse_verbose: false,
    lowvram_heads: 8, lowvram_on: false, ff_chunks: 8, ff_chunks_on: false,
    ff_seq_threshold: 1024, ff_seq_on: false,
    shift: [3.0, 3.0],
    aspect: "9:16", resolution: "0.8",
  },
};
const AUDIO_POLICY_LABEL = { generate: "模型生成声音", source: "保留源视频原声", mute: "静音" };
// 与 xq_h3/nodes_studio.py 的 RUN_MODE_CHOICES 逐字一致（v1.4.8 起内嵌在「接续上一镜」后方）
const RUN_MODE_ALL = "all ｜ 一次性生成整片（全部镜头）";
const RUN_MODE_SEGMENT = "segment ｜ 分段生成（逐段/分批，最后自动拼接）";
const RUN_MODE_OPTIONS = [RUN_MODE_ALL, RUN_MODE_SEGMENT];
const MAX_IMG = 9;
const MAX_VID = 3;
const MAX_AUD = 3;

// Defaults used only when migrating very old workflows (v1.3.x) to v1.4.0.
const LOADER_DEFAULTS = {
  unet_name: "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
  clip_name: "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
  video_vae_name: "minimax_h3_video_vae_fp16.safetensors",
  audio_vae_name: "minimax_h3_audio_vae_fp32.safetensors",
};
// v1.4.3–v1.4.6 saved layout (49 widgets, includes the removed fps widget):
// used to migrate older workflows in place without shifting positions.
const NEW_WIDGET_NAMES_V146 = [
  "unet_name", "clip_name", "video_vae_name", "audio_vae_name",
  "plan", "resolution", "aspect", "fps", "seed", "control_after_generate",
  "steps", "cfg", "sampler", "scheduler", "custom_sigmas",
  "attention_backend", "sparse_attention", "sparse_tau", "sparse_keep",
  "sparse_start", "sparse_end", "sparse_dense_blocks", "sparse_min_tokens",
  "sparse_extra_tokens", "sparse_sink", "sparse_verbose",
  "lowvram_heads", "ff_chunks", "ff_seq_threshold",
  "shift_video", "shift_audio",
  "ref_edge", "continuity", "context_frames", "seam_slack",
  "run_mode", "run_list", "cache_name",
  "lora_on_1", "lora_1", "lora_w_1", "lora_on_2", "lora_2", "lora_w_2",
  "lora_on_3", "lora_3", "lora_w_3",
  "mode", "studio",
];
// v1.4.7 layout (48 widgets): fps widget removed, frame rate is set on VHS_VideoCombine.
const NEW_WIDGET_NAMES_V147 = [
  "unet_name", "clip_name", "video_vae_name", "audio_vae_name",
  "plan", "resolution", "aspect", "seed", "control_after_generate",
  "steps", "cfg", "sampler", "scheduler", "custom_sigmas",
  "attention_backend", "sparse_attention", "sparse_tau", "sparse_keep",
  "sparse_start", "sparse_end", "sparse_dense_blocks", "sparse_min_tokens",
  "sparse_extra_tokens", "sparse_sink", "sparse_verbose",
  "lowvram_heads", "ff_chunks", "ff_seq_threshold",
  "shift_video", "shift_audio",
  "ref_edge", "continuity", "context_frames", "seam_slack",
  "run_mode", "run_list", "cache_name",
  "lora_on_1", "lora_1", "lora_w_1", "lora_on_2", "lora_2", "lora_w_2",
  "lora_on_3", "lora_3", "lora_w_3",
  "mode", "studio",
];
// v1.4.8 layout (50 widgets): run_list removed; run_mode stays as hidden data carrier,
// edited via the dropdown embedded right after 「接续上一镜」 in the shot toolbar;
// 3 perf switches (lowvram_on / ff_chunks_on / ff_seq_on) drawn inline at the end of
// their numeric rows, and the 3 lora_on_N switches drawn inline at the end of lora_N rows.
const NEW_WIDGET_NAMES = [
  "unet_name", "clip_name", "video_vae_name", "audio_vae_name",
  "plan", "resolution", "aspect", "seed", "control_after_generate",
  "steps", "cfg", "sampler", "scheduler", "custom_sigmas",
  "attention_backend", "sparse_attention", "sparse_tau", "sparse_keep",
  "sparse_start", "sparse_end", "sparse_dense_blocks", "sparse_min_tokens",
  "sparse_extra_tokens", "sparse_sink", "sparse_verbose",
  "lowvram_heads", "lowvram_on", "ff_chunks", "ff_chunks_on", "ff_seq_threshold", "ff_seq_on",
  "shift_video", "shift_audio",
  "ref_edge", "continuity", "context_frames", "seam_slack",
  "run_mode", "cache_name",
  "lora_on_1", "lora_1", "lora_w_1", "lora_on_2", "lora_2", "lora_w_2",
  "lora_on_3", "lora_3", "lora_w_3",
  "mode", "studio",
];
// v1.6.1：5 套官方工作流的 Chunk FeedForward / LowVRAMAttention 均未启用（不存在或被 bypass），
// 旧工作流迁移时的开关默认值改为关闭。
const PERF_SWITCH_DEFAULTS = { lowvram_on: false, ff_chunks_on: false, ff_seq_on: false };
// Performance-patch widgets added in v1.4.3 (official fast-template model chain);
// older layouts get these defaults when migrated.
const PERF_WIDGET_DEFAULTS = {
  attention_backend: "comfy kitchen attention",
  sparse_attention: "sol-attn",
  sparse_tau: 1.3,
  sparse_keep: 20.0,
  sparse_start: 0.2,
  sparse_end: 1.0,
  sparse_dense_blocks: "",
  sparse_min_tokens: 12288,
  sparse_extra_tokens: 256,
  sparse_sink: "exact_kv_and_rows",
  sparse_verbose: true,
  lowvram_heads: 8,
  ff_chunks: 8,
  ff_seq_threshold: 1024,
};
// v1.4.3 draft layout (35 widgets, custom_sigmas but no perf widgets).
const NEW_WIDGET_NAMES_V143 = [
  "unet_name", "clip_name", "video_vae_name", "audio_vae_name",
  "plan", "resolution", "aspect", "fps", "seed", "control_after_generate",
  "steps", "cfg", "sampler", "scheduler", "custom_sigmas", "shift_video", "shift_audio",
  "ref_edge", "continuity", "context_frames", "seam_slack",
  "run_mode", "run_list", "cache_name",
  "lora_on_1", "lora_1", "lora_w_1", "lora_on_2", "lora_2", "lora_w_2",
  "lora_on_3", "lora_3", "lora_w_3",
  "mode", "studio",
];
// v1.4.2 layout (34 widgets, no custom_sigmas): used to upgrade saved workflows in place.
const NEW_WIDGET_NAMES_V142 = [
  "unet_name", "clip_name", "video_vae_name", "audio_vae_name",
  "plan", "resolution", "aspect", "fps", "seed", "control_after_generate",
  "steps", "cfg", "sampler", "scheduler", "shift_video", "shift_audio",
  "ref_edge", "continuity", "context_frames", "seam_slack",
  "run_mode", "run_list", "cache_name",
  "lora_on_1", "lora_1", "lora_w_1", "lora_on_2", "lora_2", "lora_w_2",
  "lora_on_3", "lora_3", "lora_w_3",
  "mode", "studio",
];
// v1.4.0 pre-switch layout (31 widgets, no lora_on_N): used to upgrade saved workflows.
const NEW_WIDGET_NAMES_NO_SWITCH = [
  "unet_name", "clip_name", "video_vae_name", "audio_vae_name",
  "plan", "resolution", "aspect", "fps", "seed", "control_after_generate",
  "steps", "cfg", "sampler", "scheduler", "shift_video", "shift_audio",
  "ref_edge", "continuity", "context_frames", "seam_slack",
  "run_mode", "run_list", "cache_name",
  "lora_1", "lora_w_1", "lora_2", "lora_w_2", "lora_3", "lora_w_3",
  "mode", "studio",
];

function headOf(v) {
  const t = String(v == null ? "" : v).trim();
  return t.includes("｜") ? t.split("｜")[0].trim() : t.split(/\s+/)[0] || "";
}

function dimsFor(resVal, aspVal) {
  const rh = headOf(resVal);
  let base = RES_ROWS[2];
  for (const row of RES_ROWS) if (row[0] === rh) { base = row; break; }
  const ah = headOf(aspVal);
  let asp = ASPECT_ROWS[6];
  for (const row of ASPECT_ROWS) if (row[0] === ah) { asp = row; break; }
  if (asp[0] === "16:9") return [base[1], base[2]];
  const area = base[1] * base[2];
  const step = (x) => Math.max(32, Math.round(x / 32) * 32);
  return [step(Math.sqrt(area * asp[2])), step(Math.sqrt(area / asp[2]))];
}

function installTitleLogo(node) {
  node.onDrawTitleText = function (ctx, titleHeight, size, scale, fontStyle, emphasized) {
    const pad = 5;
    const icon = Math.max(14, titleHeight - 8);
    const y = -titleHeight + (titleHeight - icon) / 2;
    if (logoImg.complete && logoImg.naturalWidth) {
      ctx.save();
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(pad, y, icon, icon, 4);
      else ctx.rect(pad, y, icon, icon);
      ctx.clip();
      ctx.drawImage(logoImg, pad, y, icon, icon);
      ctx.restore();
      ctx.save();
      ctx.lineWidth = 1;
      ctx.strokeStyle = "rgba(0,0,0,0.28)";
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(pad + 0.5, y + 0.5, icon - 1, icon - 1, 4);
      else ctx.rect(pad + 0.5, y + 0.5, icon - 1, icon - 1);
      ctx.stroke();
      ctx.restore();
    }
    const title = String((this.getTitle && this.getTitle()) || this.title || "");
    ctx.font = fontStyle;
    ctx.textAlign = "left";
    ctx.fillStyle = emphasized ? "#ffffff" : (this.constructor.title_text_color || "#ffffff");
    const x = pad + icon + 6;
    const maxW = size[0] - x - 10;
    let text = title;
    if (maxW > 10 && ctx.measureText(text).width > maxW) {
      while (text.length > 1 && ctx.measureText(text + "…").width > maxW) text = text.slice(0, -1);
      text += "…";
    }
    ctx.fillText(text, x, 20 - titleHeight);
  };
}

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function basename(name) {
  const s = String(name || "").replace(/\\/g, "/");
  const i = s.lastIndexOf("/");
  return i >= 0 ? s.slice(i + 1) : s;
}

function codeOf(v) {
  const t = String(v || "");
  if (t.includes("｜")) return t.split("｜")[0].trim();
  return t.trim().split(/\s+/)[0] || "";
}

function validModeCode(v) {
  const c = codeOf(v);
  return MODES.includes(c) ? c : "text_only";
}

function defaultSegment(mode) {
  const m = MODES.includes(mode) ? mode : "text_only";
  const preset = (typeof MODE_PRESETS !== "undefined" && MODE_PRESETS[m]) || null;
  return {
    mode: m,
    seconds: preset && preset.seconds ? preset.seconds : 5.0,
    prompt: "",
    first: "",
    last: "",
    refs: { images: [], videos: [], video_audios: [], audios: [] },
    source: { file: "", start: 0.0, end: 0.0, full: false, audio: "generate" },
    link: true,
    slack: null,
    seed: null,
    note: "",
  };
}

function defaultPlan() {
  return {
    v: 1,
    title: "",
    mode: "text_only",
    shared: { prompt: "", ref_image_size: "match", images: [], videos: [], video_audios: [], audios: [] },
    segments: [defaultSegment("text_only")],
  };
}

function normalizeForUi(raw) {
  const p = defaultPlan();
  if (!raw || typeof raw !== "object") return p;
  const shared = raw.shared && typeof raw.shared === "object" ? raw.shared : {};
  p.title = raw.title || "";
  p.mode = MODES.includes(raw.mode) ? raw.mode : "text_only";
  for (const k of ["images", "videos", "audios"]) {
    if (Array.isArray(shared[k])) p.shared[k] = shared[k].filter((x) => typeof x === "string" && x);
  }
  if (Array.isArray(shared.video_audios)) {
    p.shared.video_audios = shared.video_audios.slice(0, p.shared.videos.length).map((x) => (typeof x === "string" ? x : ""));
    while (p.shared.video_audios.length < p.shared.videos.length) p.shared.video_audios.push("");
  }
  p.shared.prompt = shared.prompt || "";
  p.shared.ref_image_size = shared.ref_image_size === "max" ? "max" : "match";
  const segs = Array.isArray(raw.segments) ? raw.segments : [];
  if (segs.length) {
    p.segments = segs.map((s) => {
      const d = defaultSegment(p.mode);
      const rawSec = Number(s.seconds);
      // 时长超过 15 秒自动变为 15 秒
      d.seconds = Number.isFinite(rawSec) ? Math.max(0.2, Math.min(15, rawSec)) : 5.0;
      d.prompt = s.prompt || "";
      d.first = s.first || "";
      d.last = s.last || "";
      d.link = s.link !== false;
      d.slack = s.slack === null || s.slack === undefined || s.slack === "" ? null : Math.max(0, Math.min(1, Number(s.slack)));
      d.seed = s.seed === null || s.seed === undefined || s.seed === "" ? null : Math.trunc(Number(s.seed));
      d.note = s.note || "";
      const refs = s.refs || {};
      for (const k of ["images", "videos", "audios"]) {
        d.refs[k] = Array.isArray(refs[k]) ? refs[k].filter((x) => typeof x === "string" && x) : [];
      }
      if (Array.isArray(refs.video_audios)) {
        d.refs.video_audios = refs.video_audios.slice(0, d.refs.videos.length).map((x) => (typeof x === "string" ? x : ""));
      }
      while (d.refs.video_audios.length < d.refs.videos.length) d.refs.video_audios.push("");
      const src = s.source || {};
      d.source.file = src.file || "";
      // v1.6.1：角色替换「完整视频替换」勾选态；勾选时替换区间强制归 0（0 到 0 = 整段源视频）
      const full = src.full === true || src.full === 1 || src.full === "true" || src.full === "1";
      d.source.full = full;
      d.source.start = full ? 0.0 : (Number.isFinite(Number(src.start)) ? Math.max(0, Number(src.start)) : 0.0);
      d.source.end = full ? 0.0 : (Number.isFinite(Number(src.end)) ? Math.max(0, Number(src.end)) : 0.0);
      d.source.audio = ["generate", "source", "mute"].includes(src.audio) ? src.audio : "generate";
      return d;
    });
  }
  return p;
}

function assetUrl(name) {
  if (!name) return "";
  let clean = String(name).replace(/\\/g, "/").replace(/^\/+/, "");
  if (clean.startsWith("input/")) clean = clean.slice(6);
  const idx = clean.lastIndexOf("/");
  const sub = idx >= 0 ? clean.slice(0, idx) : "";
  const base = idx >= 0 ? clean.slice(idx + 1) : clean;
  const q = new URLSearchParams({ filename: base, type: "input" });
  if (sub) q.set("subfolder", sub);
  return "/view?" + q.toString();
}

function assetKind(name) {
  const e = String(name || "").toLowerCase().split(".").pop();
  if (["mp4", "mov", "webm", "mkv", "avi", "m4v"].includes(e)) return "video";
  if (["mp3", "wav", "flac", "ogg", "m4a", "aac", "opus"].includes(e)) return "audio";
  return "image";
}

function acceptFor(kind) {
  if (kind === "video") return "video/*,.mp4,.mov,.webm,.mkv,.avi";
  if (kind === "audio") return "audio/*,.mp3,.wav,.flac,.ogg,.m4a";
  return "image/*,.png,.jpg,.jpeg,.webp,.bmp";
}

function mediaFileDuration(file, kind) {
  return new Promise((resolve) => {
    try {
      const el = document.createElement(kind === "video" ? "video" : "audio");
      const url = URL.createObjectURL(file);
      let done = false;
      const finish = (v) => {
        if (done) return;
        done = true;
        try { URL.revokeObjectURL(url); } catch (e) { /* ignore */ }
        resolve(Number.isFinite(v) && v > 0 ? v : 0);
      };
      el.preload = "metadata";
      el.onloadedmetadata = () => finish(Number(el.duration));
      el.onerror = () => finish(0);
      setTimeout(() => finish(Number(el.duration)), 6000);
      el.src = url;
    } catch (e) {
      resolve(0);
    }
  });
}

// v1.6.0：上传文件的核心逻辑（点击选择文件 / 拖拽文件都走这里）。
async function uploadFileToServer(f, kind, limit15 = false) {
  if (!f) return null;
  if (limit15 && (kind === "video" || kind === "audio")) {
    const dur = await mediaFileDuration(f, kind);
    if (dur > 15.05) {
      alert(`每条参考${kind === "video" ? "视频" : "音频"}不能超过 15 秒（当前 ${dur.toFixed(1)} 秒），请先裁剪到 15 秒以内再上传。`);
      return null;
    }
  }
  try {
    const fd = new FormData();
    fd.append("file", f, f.name);
    const res = await api.fetchApi("/xingqi_h3/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (data && data.ok) return data.name;
    alert("上传失败：" + ((data && data.error) || "未知错误"));
    return null;
  } catch (err) {
    alert("上传失败：" + err);
    return null;
  }
}

async function uploadAsset(kind, limit15 = false) {
  const input = document.createElement("input");
  input.type = "file";
  input.className = "xq-upload-input";
  input.accept = acceptFor(kind);
  input.style.display = "none";
  document.body.appendChild(input);
  return new Promise((resolve) => {
    input.addEventListener("change", async () => {
      const f = input.files && input.files[0];
      if (input.parentNode) input.parentNode.removeChild(input);
      if (!f) return resolve(null);
      resolve(await uploadFileToServer(f, kind, limit15));
    });
    input.click();
  });
}

const CSS = `
.xq-studio{font:12px/1.45 "Microsoft YaHei","PingFang SC",system-ui,sans-serif;color:#e8e8ee;background:#17171d;border:1px solid #2c2c38;border-radius:8px;padding:10px;display:flex;flex-direction:column;gap:8px;height:100%;box-sizing:border-box;overflow:hidden;user-select:none}
.xq-row{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.xq-title{font-weight:700;font-size:13px;letter-spacing:.3px;color:#ffd479;margin-right:auto}
.xq-btn{border:1px solid #3a3a4a;background:#24242f;color:#dcdce6;border-radius:5px;padding:3px 8px;cursor:pointer;font-size:12px;line-height:1.4}
.xq-btn:hover{background:#30303f;border-color:#55556a}
.xq-btn.primary{background:#2f5fd0;border-color:#2f5fd0;color:#fff}
.xq-btn.danger:hover{background:#5a2430;border-color:#a33}
.xq-btn.small{padding:1px 6px;font-size:11px}
.xq-strip{display:flex;gap:6px;overflow-x:auto;padding-bottom:4px;min-height:96px;flex:0 0 auto}
.xq-card{flex:0 0 auto;width:136px;border:1px solid #33334a;background:#1e1e28;border-radius:6px;padding:5px;cursor:pointer;position:relative}
.xq-card.active{border-color:#ffd479;box-shadow:0 0 0 1px #ffd479 inset;background:#242432}
.xq-card .idx{position:absolute;left:5px;top:5px;background:#000a;border-radius:4px;padding:0 5px;font-weight:700;color:#ffd479}
.xq-card .thumb{height:50px;border-radius:4px;background:linear-gradient(135deg,#2a2a3a,#1b1b25);display:flex;align-items:center;justify-content:center;overflow:hidden;font-size:10px;color:#777}
.xq-card .thumb img{width:100%;height:100%;object-fit:cover}
.xq-card .meta{display:flex;justify-content:space-between;margin-top:4px;font-size:11px;color:#b9b9c9;gap:4px}
.xq-card .prompt{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:#8f8fa3;font-size:11px;margin-top:2px}
.xq-chip{border-radius:10px;padding:0 6px;font-size:10px;background:#2c3a5e;color:#bcd0ff}
.xq-chip.link{background:#2f4a32;color:#b7e3bd}
.xq-chip.cut{background:#4a3a2f;color:#e3c7b7}
.xq-panel{flex:1 1 auto;overflow-y:auto;border-top:1px solid #2c2c38;padding:10px 6px 10px 2px;min-height:0;box-sizing:border-box}
.xq-label{color:#9a9ab0;font-size:11px;margin-right:2px}
.xq-input,.xq-select,.xq-area{background:#101018;border:1px solid #3a3a4a;color:#e6e6f0;border-radius:5px;padding:3px 6px;font:inherit;outline:none}
.xq-input:focus,.xq-select:focus,.xq-area:focus{border-color:#ffd479}
.xq-input.num{width:68px}
.xq-input.num.sm{width:56px}
.xq-input:disabled{opacity:.45;cursor:not-allowed}
.xq-check{display:inline-flex;align-items:center;gap:3px;cursor:pointer;color:#ffd479;user-select:none}
.xq-ctl{display:inline-flex;align-items:center;gap:5px;white-space:nowrap}
.xq-select.compact{padding:1px 4px;font-size:11px;height:22px;max-width:160px;line-height:1.2}
.xq-area{width:100%;min-height:148px;resize:vertical;box-sizing:border-box;user-select:text;line-height:1.55}
.xq-grid{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:4px}
.xq-slot{position:relative;width:96px;height:96px;flex:0 0 auto;border-radius:8px;border:1px dashed #4a4a62;background:#14141c;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:2px;cursor:pointer;overflow:hidden;font-size:12px;color:#9a9ab0;text-align:center;line-height:1.25;box-sizing:border-box}
.xq-slot:hover{border-color:#ffd479}
.xq-slot.xq-drop{border-color:#7fd47f;border-style:solid;background:#1c2a1c;box-shadow:0 0 0 2px #7fd47f inset}
.xq-slot.xq-drop[data-drop-act]::after{content:"松开替换";position:absolute;left:0;right:0;top:50%;transform:translateY(-50%);z-index:5;background:rgba(24,58,24,.88);color:#bff5bf;font-size:12px;line-height:1.6;padding:2px 0;pointer-events:none}
.xq-slot img,.xq-slot video{position:absolute;left:0;top:0;width:100%;height:100%;object-fit:cover;display:block;background:#000}
.xq-slot .tag{position:absolute;left:3px;top:3px;z-index:2;background:rgba(0,0,0,.72);border-radius:3px;padding:0 4px;font-size:10px;color:#ffd479;pointer-events:none}
.xq-slot .del{position:absolute;right:2px;top:2px;z-index:3;background:rgba(0,0,0,.72);border-radius:3px;padding:0 4px;font-size:11px;color:#ff9a9a;display:none}
.xq-slot:hover .del{display:block}
.xq-slot .fname{position:absolute;left:0;right:0;bottom:0;z-index:2;background:rgba(0,0,0,.68);padding:1px 4px;font-size:10px;color:#e6e6f0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;pointer-events:none}
.xq-slot .xq-ico{font-size:36px;line-height:1;color:#ffd479;text-shadow:0 0 8px rgba(255,212,121,.35)}
.xq-slot .sub{font-size:10px;color:#7f7f96}
.xq-slot.big{width:184px;height:184px;border-radius:10px;font-size:14px;gap:4px}
.xq-slot.big .tag{font-size:11px;padding:1px 6px}
.xq-slot.big .del{font-size:13px;padding:1px 6px}
.xq-shared{border:1px solid #2c2c38;border-radius:6px;padding:8px;background:#1a1a22;margin-top:8px}
.xq-shared summary{cursor:pointer;color:#ffd479;font-weight:600}
.xq-hint{color:#7f7f96;font-size:11px}
.xq-sep{width:1px;height:16px;background:#33334a;margin:0 2px}
.xq-badge{font-size:10px;border-radius:4px;padding:0 5px;background:#33334a;color:#c9c9dc}
.xq-mention{position:fixed;z-index:10000;background:#14141f;border:1px solid #4a4a62;border-radius:6px;box-shadow:0 6px 20px #000a;max-width:560px;max-height:260px;overflow-y:auto;font:12px/1.45 "Microsoft YaHei","PingFang SC",system-ui,sans-serif;color:#e8e8ee;padding:4px;display:none}
.xq-mention-item{display:flex;gap:8px;align-items:center;padding:4px 8px;border-radius:4px;cursor:pointer;white-space:nowrap}
.xq-mention-item.active,.xq-mention-item:hover{background:#2f3f66}
.xq-mention-tag{color:#ffd479;font-family:Consolas,monospace;flex:0 0 auto}
.xq-mention-empty{padding:6px 8px;color:#8f8fa3}
/* v1.4.9: 「自定义sigmas值」多行输入框外层容器 —— 固定高度 + 输入框上方显示名称 */
.xq-sigmas-wrap{display:flex !important;flex-direction:column;gap:2px}
.xq-sigmas-label{flex:0 0 16px;height:16px;line-height:16px;padding-left:5px;font:12px/16px "Microsoft YaHei","PingFang SC",system-ui,sans-serif;color:#c7cad4;white-space:nowrap;overflow:hidden;user-select:none;pointer-events:none}
.xq-sigmas-wrap>textarea{flex:1 1 auto !important;height:auto !important;min-height:0 !important;width:100% !important;resize:none !important;box-sizing:border-box}
/* v1.5.0: 节点底部「实时预览」面板（大尺寸播放舞台 + 进度条 + 分镜胶片条） */
.xq-pv{font:12px/1.4 "Microsoft YaHei","PingFang SC",system-ui,sans-serif;color:#e8e8ee;background:#14141b;border:1px solid #2c2c38;border-radius:8px;padding:8px 10px;display:flex;flex-direction:column;gap:6px;height:100%;box-sizing:border-box;overflow:hidden;user-select:none}
.xq-pv-head{display:flex;align-items:center;gap:8px;flex:0 0 24px;height:24px}
.xq-pv-title{font-weight:700;font-size:13px;color:#ffd479;letter-spacing:.3px}
.xq-pv-state{flex:1 1 auto;font-size:12px;color:#c9c9dc;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.xq-pv-state.run{color:#8fd0ff}
.xq-pv-state.done{color:#9be29b}
.xq-pv-state.err{color:#ff9a9a}
.xq-pv-dec{font-size:11px;color:#7f7f96;flex:0 0 auto}
.xq-pv-stage{position:relative;flex:1 1 auto;min-height:0;background:#000;border:1px solid #2c2c38;border-radius:6px;overflow:hidden;display:flex;align-items:center;justify-content:center}
.xq-pv-img{display:none;width:100%;height:100%;object-fit:contain;background:#000}
.xq-pv-img.on{display:block}
.xq-pv-empty{font-size:13px;color:#6f6f88;text-align:center;padding:0 20px}
.xq-pv-badge{position:absolute;left:8px;top:8px;background:rgba(0,0,0,.66);border:1px solid #3a3a52;border-radius:4px;padding:1px 7px;font-size:12px;color:#ffd479;pointer-events:none;display:none}
.xq-pv-badge.on{display:block}
.xq-pv-clock{position:absolute;right:8px;top:8px;background:rgba(0,0,0,.66);border:1px solid #3a3a52;border-radius:4px;padding:1px 7px;font-size:12px;color:#c9c9dc;pointer-events:none;display:none;font-variant-numeric:tabular-nums}
.xq-pv-clock.on{display:block}
.xq-pv-bar{flex:0 0 10px;height:10px;border-radius:5px;background:#23232f;overflow:hidden;position:relative}
.xq-pv-fill{position:absolute;left:0;top:0;bottom:0;width:0%;background:linear-gradient(90deg,#2f5fd0,#7fc4ff);border-radius:5px;transition:width .12s linear}
.xq-pv-fill.indet{width:35%;animation:xq-pv-slide 1.1s linear infinite}
@keyframes xq-pv-slide{0%{left:-35%}100%{left:100%}}
.xq-pv-foot{display:flex;align-items:center;gap:10px;flex:0 0 18px;height:18px;font-size:11px;color:#9a9ab0;font-variant-numeric:tabular-nums}
.xq-pv-foot .xq-pv-grow{flex:1 1 auto;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.xq-pv-strip{flex:0 0 96px;height:96px;display:flex;gap:6px;overflow-x:auto;overflow-y:hidden;padding-bottom:2px}
.xq-pv-slot{flex:0 0 auto;width:152px;height:84px;border:1px solid #33334a;border-radius:6px;background:#1b1b25;position:relative;overflow:hidden;cursor:pointer}
.xq-pv-slot .ph{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:#6f6f88;font-size:11px}
.xq-pv-slot img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;display:none;background:#000}
.xq-pv-slot.has img{display:block}
.xq-pv-slot .cap{position:absolute;left:0;right:0;bottom:0;background:rgba(0,0,0,.68);padding:1px 5px;font-size:10px;color:#dcdce6;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.xq-pv-slot.active{border-color:#ffd479;box-shadow:0 0 0 1px #ffd479 inset}
.xq-pv-slot.busy .cap{color:#8fd0ff}
`;

// v1.5.2：把面板 DOM 上的滚轮事件转发给画布 —— ComfyUI 的滚轮缩放监听绑在 canvas
// 元素上，节点上的 DOM 面板（参数区/预览面板）会挡住 wheel 事件，导致鼠标悬停节点时
// 无法用滚轮缩放画布。转发后行为与其他节点一致；textarea 内容可滚动时仍优先滚动文本。
function xqForwardWheel(el) {
  if (!el || el.__xqWheelBound) return;
  el.__xqWheelBound = true;
  el.addEventListener("wheel", (e) => {
    try {
      const t = e.target;
      const scrollable = t && t.closest ? t.closest("textarea,select") : null;
      if (scrollable && scrollable.scrollHeight > scrollable.clientHeight + 2 && !e.ctrlKey) return;
      const cv = (typeof app !== "undefined" && app && app.canvas && app.canvas.canvas) ||
                 document.querySelector("canvas.graph-canvas");
      if (!cv) return;
      e.preventDefault();
      e.stopImmediatePropagation();
      const fwd = new WheelEvent("wheel", {
        bubbles: true, cancelable: true, composed: true,
        deltaX: e.deltaX, deltaY: e.deltaY, deltaZ: e.deltaZ, deltaMode: e.deltaMode,
        clientX: e.clientX, clientY: e.clientY, screenX: e.screenX, screenY: e.screenY,
      });
      cv.dispatchEvent(fwd);
    } catch (err) { /* ignore */ }
  }, { passive: false, capture: true });
}

function injectCss() {
  if (document.getElementById("xq-studio-css")) return;
  const st = document.createElement("style");  st.id = "xq-studio-css";
  st.textContent = CSS;
  document.head.appendChild(st);
}

function setupStudio(node) {
  injectCss();
  const state = {
    plan: defaultPlan(),
    sel: 0,
    sharedOpen: false,
    ready: false,
  };

  const root = document.createElement("div");
  root.className = "xq-studio";
  xqForwardWheel(root);

  const widget = node.addDOMWidget("studio", "xq_studio", root, {
    getValue: () => JSON.stringify(state.plan),
    setValue: () => {},
    serialize: false,
    hideOnZoom: false,
  });
  // v1.4.0: 宽度不变、高度大幅拉长，让镜头编排 + 素材上传区尽量一屏完整显示
  widget.computeSize = () => [root.offsetWidth || 960, 1280];

  // 参数控件显示名称 = ComfyUI 原版节点的官方中文名（词库：ComfyUI-Chinese-Translation zh-CN/Nodes/internal.json，逐条核实）。
  // 对应关系：随机种/步数/CFG/采样器/调度器 ← K采样器(KSampler)；UNET名称 ← UNET加载器；CLIP名称 ← CLIP加载器；
  // 视频/音频vae名称 ← VAE加载器(vae名称)；LoRA名称/模型强度 ← LoRA加载器(仅模型)；Sigmas ← 手动Sigmas；
  // 视频偏移/音频偏移 ← MiniMax H3 Sigma Shift；稀疏组 ← 模型稀疏注意力(BlockSparseAttention)；注意力后端 ← 模型注意力后端；
  // 注意力头分组 ← KJNodes MiniMax H3 Low VRAM Attention(head_chunks)；FFN 分块/阈值 ← KJNodes MiniMax H3 Chunk FeedForward(chunks/seq_threshold)。
  // 其余为本节点自有参数（中文名即其作用）。仅改显示名，底层参数键不变，不影响 API / 旧工作流。
  const WIDGET_LABELS = {
    unet_name: "UNET名称",
    clip_name: "CLIP名称",
    video_vae_name: "视频vae名称",
    audio_vae_name: "音频vae名称",
    seed: "随机种",
    control_after_generate: "运行后操作",
    steps: "步数",
    cfg: "CFG",
    sampler: "采样器",
    scheduler: "调度器",
    custom_sigmas: "Sigmas（手动Sigmas）",
    attention_backend: "注意力后端",
    sparse_attention: "稀疏注意力方法",
    sparse_tau: "稀疏阈值 tau",
    sparse_keep: "稀疏保留百分比",
    sparse_start: "稀疏起始位置",
    sparse_end: "稀疏结束位置",
    sparse_dense_blocks: "稠密块编号",
    sparse_min_tokens: "最小序列长度",
    sparse_extra_tokens: "额外精确token数",
    sparse_sink: "条件保护 sink",
    sparse_verbose: "稀疏日志",
    lowvram_heads: "注意力头分组",
    lowvram_on: "注意力头分组开关",
    ff_chunks: "FFN 分块数",
    ff_chunks_on: "FFN 分块数开关",
    ff_seq_threshold: "FFN 序列阈值",
    ff_seq_on: "FFN 序列阈值开关",
    shift_video: "视频偏移",
    shift_audio: "音频偏移",
    ref_edge: "参考素材最长边",
    continuity: "镜头接续方式",
    context_frames: "上下文帧数",
    seam_slack: "接缝松弛度",
    run_mode: "生成方式",
    cache_name: "缓存目录标签",
    lora_on_1: "LoRA开关 1", lora_1: "LoRA名称 1", lora_w_1: "模型强度 1",
    lora_on_2: "LoRA开关 2", lora_2: "LoRA名称 2", lora_w_2: "模型强度 2",
    lora_on_3: "LoRA开关 3", lora_3: "LoRA名称 3", lora_w_3: "模型强度 3",
    mode: "模式",
  };
  for (const w of node.widgets || []) {
    if (WIDGET_LABELS[w.name]) w.label = WIDGET_LABELS[w.name];
  }
  const planWidget = node.widgets.find((w) => w.name === "plan");
  const modeWidget = node.widgets.find((w) => w.name === "mode");
  const resWidget = node.widgets.find((w) => w.name === "resolution");
  const aspWidget = node.widgets.find((w) => w.name === "aspect");
  const runModeWidget = node.widgets.find((w) => w.name === "run_mode");
  if (planWidget) {
    planWidget.computeSize = () => [0, -4];
    planWidget.draw = () => {};
    planWidget.hidden = true;
  }
  // 比例 / 分辨率移入面板标题栏；生成方式移入下方镜头工具栏「接续上一镜」后方
  // （原生控件只做数据载体，不再绘制）
  for (const w of [resWidget, aspWidget, runModeWidget]) {
    if (!w) continue;
    w.computeSize = () => [0, -4];
    w.draw = () => {};
    w.hidden = true;
  }
  // v1.4.9: 行尾内置开关 —— 与 ComfyUI 原生布尔控件（如「稀疏日志」）同样式：
  // 圆点 + 开启/关闭文字，画在对应参数控件行的末尾，不另起一行。
  // 行尾先为开关预留 SW_RESERVE 宽度的空白：绘制宿主参数控件时临时把它的宽度收窄
  // （胶囊整体向左收），开关画在收窄后空出的位置上，不再覆盖参数控件的内容。
  // 命中测试仍按整行（宿主 width 仅在绘制瞬间收窄），点开关只切换开关、不动参数值。
  const SW_RESERVE = 64;                              // 行尾为开关预留的宽度
  const SW_RIGHT_MARGIN = 15;                         // 与原生 widget 外边距一致
  const SW_DOT_R = 7;
  const SW_DOT_CX = SW_RIGHT_MARGIN + SW_DOT_R;       // 圆点中心距行右端
  const SW_TEXT_RIGHT = SW_DOT_CX + SW_DOT_R + 5;     // 文字右边界距行右端
  const SW_HIT_LEFT = SW_RIGHT_MARGIN + SW_RESERVE - 1;
  const SW_HIT_RIGHT = 6;
  const rowW = (nd) => (nd.renderingSize && nd.renderingSize[0]) || (nd.size && nd.size[0]) || 980;
  // 原生 BOOLEAN 控件只做数据载体（隐藏不占行）
  if (!node.__xqInlineSwitches) {
    node.__xqInlineSwitches = [];
    const origDrawWidgets = node.drawWidgets;
    node.drawWidgets = function (ctx, opts) {
      const W = rowW(this);
      const narrow = Math.max(120, W - SW_RESERVE);
      const prev = [];
      for (const sw of node.__xqInlineSwitches) {
        prev.push(sw.host.width);
        sw.host.width = narrow; // 只在本帧收窄宿主控件，腾出行尾空间
      }
      let r;
      try {
        r = origDrawWidgets ? origDrawWidgets.call(this, ctx, opts) : undefined;
      } finally {
        for (let i = 0; i < node.__xqInlineSwitches.length; i++) {
          const h = node.__xqInlineSwitches[i].host;
          if (prev[i] === undefined) delete h.width; else h.width = prev[i];
        }
      }
      // 原生 widget 绘制完成后再画行尾开关，保证层级在纯色背景之上
      for (const sw of node.__xqInlineSwitches) sw.draw(ctx, this, W);
      return r;
    };
  }
  function attachInlineSwitch(hostName, toggleName, onText, offText) {
    const host = node.widgets.find((w) => w.name === hostName);
    const toggle = node.widgets.find((w) => w.name === toggleName);
    if (!host || !toggle) return;
    toggle.computeSize = () => [0, -4];
    toggle.draw = () => {};
    toggle.hidden = true;
    const sw = {
      host,
      draw(ctx, nd, W) {
        const y = host.last_y;
        if (y === undefined || y === null) return;
        const cy = y + 12;
        const on = !!toggle.value;
        ctx.save();
        ctx.beginPath();
        ctx.arc(W - SW_DOT_CX, cy, SW_DOT_R, 0, Math.PI * 2);
        ctx.fillStyle = on ? "#89A" : "#333";
        ctx.fill();
        ctx.strokeStyle = on ? "#aaccee" : "#5b6373";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = on ? "#dfe9ff" : "#8b919e";
        ctx.font = "11px sans-serif";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(on ? onText : offText, W - SW_TEXT_RIGHT, cy + 0.5);
        ctx.restore();
      },
      hit(px, py, nd, W) {
        const y = host.last_y;
        if (y === undefined || y === null) return false;
        return px >= W - SW_HIT_LEFT && px <= W - SW_HIT_RIGHT &&
               py >= y && py <= y + 24;
      },
    };
    node.__xqInlineSwitches.push(sw);
    host.onPointerDown = function (pointer, nd, canvas) {
      const e = pointer && pointer.eDown;
      if (!e || e.button !== 0) return false;
      const px = e.canvasX - nd.pos[0];
      const py = e.canvasY - nd.pos[1];
      if (!sw.hit(px, py, nd, rowW(nd))) return false;
      const old = toggle.value;
      toggle.value = !old;
      if (typeof toggle.callback === "function") {
        toggle.callback.call(toggle, toggle.value, canvas, nd);
      }
      try {
        nd.onWidgetChanged?.(toggle.name, toggle.value, old, toggle);
        nd.graph?.incrementVersion?.();
        canvas.setDirty(true, true);
      } catch (err) { /* ignore */ }
      return true;
    };
  }
  attachInlineSwitch("lowvram_heads", "lowvram_on", "已启用", "已关闭");
  attachInlineSwitch("ff_chunks", "ff_chunks_on", "已启用", "已关闭");
  attachInlineSwitch("ff_seq_threshold", "ff_seq_on", "已启用", "已关闭");
  for (let i = 1; i <= 3; i++) {
    attachInlineSwitch("lora_" + i, "lora_on_" + i, "启用", "关闭");
  }

  // v1.4.9: 「自定义sigmas值」多行输入框 ——
  //  1) 固定行高（约原来的一半），不再作为 growable 行吃掉节点剩余高度；
  //  2) 输入框上方显示名称「自定义sigmas值」（ComfyUI 旧版 DOM 文本框自身不带标题）。
  const SIGMAS_ROW_HEIGHT = 88; // 标签 16 + 输入框 50 + 上下外边距 20 + 间隙 2
  const SIGMAS_LABEL_TEXT = "自定义sigmas值";
  const sigmasWidget = node.widgets.find((w) => w.name === "custom_sigmas");
  if (sigmasWidget) {
    sigmasWidget.computeSize = (width) => [width || 960, SIGMAS_ROW_HEIGHT];
    sigmasWidget.computeLayoutSize = undefined; // 取消 growable，行高固定
    const ensureSigmasDom = () => {
      const el = sigmasWidget.element;
      const wrap = el && el.parentElement;
      if (!wrap || !wrap.classList) return;
      if (!wrap.classList.contains("xq-sigmas-wrap")) {
        wrap.classList.add("xq-sigmas-wrap");
        const lab = document.createElement("div");
        lab.className = "xq-sigmas-label";
        lab.textContent = SIGMAS_LABEL_TEXT;
        wrap.insertBefore(lab, wrap.firstChild);
      }
    };
    ensureSigmasDom();
    const sigTimer = setInterval(() => {
      if (!node.graph) { clearInterval(sigTimer); return; }
      ensureSigmasDom();
    }, 700);
  }

  // v1.5.0: 缩放脱离修复 —— ComfyUI 前端对「多行文本」等 DOM 控件默认 hideOnZoom=true：
  // 缩到低清阈值以下（scale < 0.5）时 DOM 控件会停止跟随节点位置更新，输入框就会「脱离」节点。
  // 这里把所有控件的 hideOnZoom 一律关掉，让每个 DOM 控件（含自定义 sigmas 输入框、
  // 镜头编排面板、底部实时预览面板）都随节点统一缩放 / 平移，永不脱离。
  function keepDomWidgetsAttached() {
    for (const w of node.widgets || []) {
      try {
        if (w && w.options && typeof w.options === "object") w.options.hideOnZoom = false;
      } catch (e) { /* ignore */ }
    }
  }
  keepDomWidgetsAttached();

  const runModeChoice = () => (codeOf(runModeWidget ? runModeWidget.value : "") === "segment" ? RUN_MODE_SEGMENT : RUN_MODE_ALL);
  function syncSpecChoices() {
    if (resWidget && !RES_OPTIONS.includes(resWidget.value)) {
      const h = headOf(resWidget.value);
      resWidget.value = RES_OPTIONS.find((o) => headOf(o) === h) || RES_OPTIONS[2];
    }
    if (aspWidget && !ASPECT_OPTIONS.includes(aspWidget.value)) {
      const h = headOf(aspWidget.value);
      aspWidget.value = ASPECT_OPTIONS.find((o) => headOf(o) === h) || ASPECT_OPTIONS[6];
    }
  }

  const planCode = () => validModeCode(modeWidget ? modeWidget.value : "text_only");
  const segs = () => state.plan.segments;
  const cur = () => state.plan.segments[Math.min(state.sel, state.plan.segments.length - 1)];
  const effMode = () => planCode();
  const refMode = (mode) => REF_MODES.includes(mode);

  // ====================================================== v1.6.1 角色替换：替换区间（秒 到 秒）
  // 只在「角色替换」模式出现：勾选「完整视频替换」或填 0 秒到 0 秒 = 整段源视频全部替换；
  // 填 X 秒到 Y 秒 = 只替换源视频第 X~Y 秒（0 到 5 = 前 5 秒；6 到 10 = 第 6~10 秒）；成片时长 = 区间长度。
  const ROLE_MAX_WINDOW = 15.5;
  const durCache = new Map();
  function assetDuration(name) {
    return new Promise((resolve) => {
      if (!name) { resolve(0); return; }
      if (durCache.has(name)) { resolve(durCache.get(name)); return; }
      try {
        const v = document.createElement("video");
        let done = false;
        const fin = (d) => {
          if (done) return;
          done = true;
          const val = Number.isFinite(d) && d > 0 ? Number(d) : 0;
          if (val > 0) durCache.set(name, val);
          resolve(val);
        };
        v.preload = "metadata";
        v.muted = true;
        v.onloadedmetadata = () => fin(v.duration);
        v.onerror = () => fin(0);
        setTimeout(() => fin(v.duration), 6000);
        v.src = assetUrl(name);
      } catch (e) { resolve(0); }
    });
  }
  // 与后端 engine._source_window 完全一致的窗口规则：
  //   full / 0 到 0 → 整段源视频；起点 0 终点 Y → 前 Y 秒；X 到 Y（Y>X）→ [X,Y]；
  //   起点 X>0 终点 0 → [X, 片尾]。
  function roleWindow(src, dur) {
    const st = Math.max(0, Number(src.start) || 0);
    const en = Math.max(0, Number(src.end) || 0);
    const D = Number(dur) || 0;
    if (src.full || (st <= 1e-6 && en <= 1e-6)) {
      return { ok: D > 0, whole: true, start: 0, end: D, span: D, dur: D, needDur: D <= 0, reason: "" };
    }
    if (en > st + 1e-6) {
      const end = D > 0 ? Math.min(en, D) : en;
      const span = end - st;
      if (span <= 0.05) return { ok: false, whole: false, start: st, end, span: 0, dur: D, reason: `替换区间在源视频（${D.toFixed(1)}s）里为空` };
      return { ok: true, whole: false, start: st, end, span, dur: D, clamped: D > 0 && en > D + 1e-3, reason: "" };
    }
    if (en <= 1e-6) {
      if (D <= 0) return { ok: false, whole: false, start: st, end: 0, span: 0, dur: D, needDur: true, reason: "" };
      const span = D - st;
      if (span <= 0.05) return { ok: false, whole: false, start: st, end: D, span: 0, dur: D, reason: "起点已超出源视频时长" };
      return { ok: true, whole: false, start: st, end: D, span, dur: D, reason: "" };
    }
    return { ok: false, whole: false, start: st, end: en, span: 0, dur: D, reason: "结束秒必须大于开始秒（或把结束秒填 0 表示到片尾）" };
  }
  function roleRangeInfo(seg) {
    const src = seg.source || {};
    if (!src.file) return "先上传源视频：0 秒到 0 秒（或勾选「完整视频替换」）= 整段源视频全部替换；例如 0 到 5 = 只替换前 5 秒。";
    const dur = durCache.get(src.file) || 0;
    const w = roleWindow(src, dur);
    if (w.needDur) return "正在读取源视频时长…（读取完成后自动算出替换片段与成片时长）";
    if (!w.ok) return `⚠ ${w.reason || "替换区间无效"}`;
    if (w.span > ROLE_MAX_WINDOW + 1e-6) {
      return `⚠ ${w.whole ? `整段源视频 ${w.dur.toFixed(1)}s` : `替换区间 ${w.start}–${w.end}s（${w.span.toFixed(1)}s）`} 超过单次上限 ${ROLE_MAX_WINDOW}s：请取消「完整视频替换」，用「X 秒到 Y 秒」分段替换（例如 0 到 10、10 到 20）。`;
    }
    const what = w.whole
      ? `完整视频替换：整段源视频 0–${w.end.toFixed(1)}s`
      : `只替换源视频第 ${w.start}–${w.end.toFixed(1)} 秒`;
    const tip = w.clamped ? "（结束秒超过源视频时长，已按片尾计）" : "";
    return `${what}${tip} · 本镜成片时长 ${w.span.toFixed(2)}s（${Math.round(w.span * 24)} 帧）`;
  }
  function refreshSpecText() {
    const el = root.querySelector('[data-role="spec"]');
    if (el) el.textContent = specText();
  }
  function setCardSeconds(seg, v) {
    const i = state.plan.segments.indexOf(seg);
    const el = root.querySelector(`.xq-card[data-idx="${i}"] .meta span:nth-child(2)`);
    if (el) el.textContent = `${v}s`;
  }
  function refreshRoleInfo(seg) {
    const el = root.querySelector('[data-role="range-info"]');
    if (el) {
      el.textContent = roleRangeInfo(seg);
      el.style.color = /^⚠/.test(el.textContent) ? "#ff9a9a" : "#b9c7e6";
    }
    refreshSpecText();
  }
  async function syncRoleWindow(seg) {
    if (!seg || !seg.source) return;
    if (!seg.source.file) { refreshRoleInfo(seg); return; }
    const dur = await assetDuration(seg.source.file);
    const w = roleWindow(seg.source, dur);
    if (w.ok && w.span <= ROLE_MAX_WINDOW + 1e-6) {
      const v = Math.round(Math.max(0.2, Math.min(15.5, w.span)) * 100) / 100;
      seg.seconds = v;
      setCardSeconds(seg, v);
    }
    refreshRoleInfo(seg);
    syncWidget();
  }
  function syncAllRoleWindows() {
    if (planCode() !== "subject_video_rewrite") return;
    for (const sg of state.plan.segments) { try { syncRoleWindow(sg); } catch (e) { /* ignore */ } }
  }

  function syncPlanMode() {
    const m = planCode();
    state.plan.mode = m;
    for (const s of state.plan.segments) s.mode = m;
  }

  function syncWidget() {
    syncPlanMode();
    if (!planWidget) return;
    planWidget.value = JSON.stringify(state.plan);
    try {
      app.graph.setDirtyCanvas(true, true);
    } catch (e) { /* ignore */ }
  }

  function loadFromWidget() {
    let raw = null;
    if (planWidget) {
      const v = planWidget.value;
      if (v && typeof v === "object") raw = v;
      else if (typeof v === "string" && v.trim()) {
        try { raw = JSON.parse(v); } catch (e) { raw = null; }
      }
    }
    state.plan = normalizeForUi(raw);
    // 节点 mode 控件优先；旧工作流里已移除的 mode 自动回落到文生视频
    const m = planCode();
    if (modeWidget && codeOf(modeWidget.value) !== m) modeWidget.value = MODE_WIDGET_LABEL[m];
    state.plan.mode = m;
    for (const s of state.plan.segments) s.mode = m;
    state.sel = Math.min(state.sel, state.plan.segments.length - 1);
    syncSpecChoices();
    state.ready = true;
    // v1.6.0：导入的工作流若参数仍是一份"未手改过"的默认值（任一模式的预设，或旧版节点
    // 初始默认值），就自动套用当前模式对应官方工作流的完整参数；手改过的参数原样保留。
    try {
      const m = planCode();
      const preset = MODE_PRESETS[m];
      if (preset && looksPristine()) {
        applyModePreset(m, { seconds: false });
        if (preset.seconds !== 5 && state.plan.segments.every((s) => Math.abs(Number(s.seconds) - 5) < 1e-6)) {
          for (const s of state.plan.segments) s.seconds = Number(preset.seconds);
        }
      }
    } catch (e) { /* ignore */ }
    syncWidget();
    render();
    if (m === "subject_video_rewrite") {
      try { syncAllRoleWindows(); } catch (e) { /* ignore */ }
    }
  }

  // ====================================================== v1.6.0 模式默认参数应用
  // 用户切换模式（或在旧工作流中加载）时，把整个节点的 模型 / LoRA 与强度 / 采样器 /
  // 调度器 / 步数 / 自定义 Sigmas / 稀疏 / 偏移 / 分辨率比例 / 默认时长 重置成该模式对应
  // 官方工作流的默认值（MODE_PRESETS，逐项对照 5 套工作流）。
  function presetWidget(name) {
    return (node.widgets || []).find((w) => w && w.name === name);
  }
  function presetChoices(w) {
    const v = w && w.options && w.options.values;
    if (Array.isArray(v)) return v.map((x) => String(x));
    if (typeof v === "function") {
      try { return v().map((x) => String(x)); } catch (e) { return null; }
    }
    return null;
  }
  function presetCombo(name, full, sub) {
    const w = presetWidget(name);
    if (!w) return null;
    const opts = presetChoices(w);
    if (!opts || !opts.length) return full;
    if (opts.includes(full)) return full;
    const low = opts.map((o) => o.toLowerCase());
    let hit = opts.find((o, i) => low[i] === String(full).toLowerCase());
    if (hit) return hit;
    const s = String(sub || "").toLowerCase();
    if (s) {
      hit = opts.find((o, i) => low[i].includes(s));
      if (hit) return hit;
    }
    return null;
  }
  function presetHeadCombo(name, head) {
    const w = presetWidget(name);
    if (!w) return null;
    const opts = presetChoices(w);
    if (!opts || !opts.length) return null;
    const want = String(head).trim();
    return opts.find((o) => headOf(o) === want) || null;
  }
  function presetPut(name, value) {
    const w = presetWidget(name);
    if (!w) return false;
    if (w.value !== value) w.value = value;
    if (name === "custom_sigmas" && w.element) {
      try { w.element.value = value; } catch (e) { /* ignore */ }
    }
    return true;
  }
  function applyModePreset(mode, opts) {
    const preset = MODE_PRESETS[mode];
    if (!preset) return false;
    opts = opts || {};
    const prev = node.__xqApplyingPreset;
    node.__xqApplyingPreset = true;
    try {
      const setModel = (name, pair) => {
        const chosen = presetCombo(name, pair[0], pair[1]);
        if (chosen !== null) presetPut(name, chosen);
      };
      setModel("unet_name", preset.unet);
      setModel("clip_name", preset.clip);
      setModel("video_vae_name", preset.video_vae);
      setModel("audio_vae_name", preset.audio_vae);
      for (let n = 1; n <= 3; n++) {
        const item = preset.loras[n - 1];
        if (item) {
          const chosen = presetCombo("lora_" + n, item[0], item[1]);
          if (chosen !== null) {
            presetPut("lora_" + n, chosen);
            presetPut("lora_w_" + n, Number(item[2]));
            presetPut("lora_on_" + n, true);
          } else {
            presetPut("lora_on_" + n, false);
          }
        } else {
          presetPut("lora_on_" + n, false);
          const none = presetCombo("lora_" + n, "none", "");
          if (none !== null) presetPut("lora_" + n, none);
          presetPut("lora_w_" + n, 1.0);
        }
      }
      presetPut("steps", Number(preset.steps));
      presetPut("cfg", Number(preset.cfg));
      const smp = presetCombo("sampler", preset.sampler, "");
      if (smp !== null) presetPut("sampler", smp);
      const sch = presetCombo("scheduler", preset.scheduler, "");
      if (sch !== null) presetPut("scheduler", sch);
      presetPut("custom_sigmas", String(preset.sigmas || ""));
      // v1.6.1：下面这些控件全部按 5 套官方工作流逐项设定（生成后控制 / 注意力后端 /
      // 稀疏注意力全参数 / 低显存与 FFN 分块参数及行尾开关），切换模式一次到位。
      presetPut("control_after_generate", String(preset.control_after_generate || "randomize"));
      const attn = presetCombo("attention_backend", preset.attention_backend, "");
      if (attn !== null) presetPut("attention_backend", attn);
      const spa = presetCombo("sparse_attention", preset.sparse_attention, "");
      if (spa !== null) presetPut("sparse_attention", spa);
      presetPut("sparse_tau", Number(preset.sparse_tau));
      presetPut("sparse_keep", Number(preset.sparse_keep));
      presetPut("sparse_start", Number(preset.sparse_start));
      presetPut("sparse_end", Number(preset.sparse_end));
      presetPut("sparse_dense_blocks", String(preset.sparse_dense_blocks || ""));
      presetPut("sparse_min_tokens", Number(preset.sparse_min_tokens));
      presetPut("sparse_extra_tokens", Number(preset.sparse_extra_tokens));
      const sink = presetCombo("sparse_sink", preset.sparse_sink, "");
      if (sink !== null) presetPut("sparse_sink", sink);
      presetPut("sparse_verbose", !!preset.sparse_verbose);
      presetPut("lowvram_heads", Number(preset.lowvram_heads));
      presetPut("lowvram_on", !!preset.lowvram_on);
      presetPut("ff_chunks", Number(preset.ff_chunks));
      presetPut("ff_chunks_on", !!preset.ff_chunks_on);
      presetPut("ff_seq_threshold", Number(preset.ff_seq_threshold));
      presetPut("ff_seq_on", !!preset.ff_seq_on);
      presetPut("shift_video", Number(preset.shift[0]));
      presetPut("shift_audio", Number(preset.shift[1]));
      const resOpt = presetHeadCombo("resolution", preset.resolution);
      if (resOpt !== null) presetPut("resolution", resOpt);
      const aspOpt = presetHeadCombo("aspect", preset.aspect);
      if (aspOpt !== null) presetPut("aspect", aspOpt);
      if (opts.seconds) {
        for (const s of state.plan.segments) s.seconds = Number(preset.seconds);
      }
      // 角色替换：切到该模式后按每镜的「替换区间 / 完整视频替换」重算成片时长
      if (mode === "subject_video_rewrite") {
        try { syncAllRoleWindows(); } catch (e) { /* ignore */ }
      }
      // 其他模式：若遗留了角色替换的窗口字段，不影响其它模式的 seg.seconds
      node.__xqPresetInfo = { mode: mode, seconds: opts.seconds !== false };
      try {
        if (typeof node.setDirtyCanvas === "function") node.setDirtyCanvas(true, true);
      } catch (e) { /* ignore */ }
      return true;
    } finally {
      node.__xqApplyingPreset = prev;
    }
  }
  function presetNumEq(a, b) {
    const x = Number(a);
    const y = Number(b);
    return Number.isFinite(x) && Number.isFinite(y) && Math.abs(x - y) < 1e-6;
  }
  // 纯参数部分（步数 / cfg / 采样器 / 调度器 / sigmas / 稀疏 / 偏移 / 开关 / 分辨率比例 / LoRA）
  function presetParamsMatch(p) {
    const val = (n) => { const w = presetWidget(n); return w ? w.value : undefined; };
    const txt = (v) => String(v == null ? "" : v).replace(/\s+/g, "").toLowerCase();
    if (!presetNumEq(val("steps"), p.steps)) return false;
    if (!presetNumEq(val("cfg"), p.cfg)) return false;
    if (txt(val("sampler")) !== txt(p.sampler)) return false;
    if (txt(val("scheduler")) !== txt(p.scheduler)) return false;
    if (txt(val("custom_sigmas")) !== txt(p.sigmas)) return false;
    if (!presetNumEq(val("sparse_start"), p.sparse_start)) return false;
    if (!presetNumEq(val("shift_video"), p.shift[0])) return false;
    if (!presetNumEq(val("shift_audio"), p.shift[1])) return false;
    if (!!val("lowvram_on") !== !!p.lowvram_on) return false;
    if (!!val("ff_chunks_on") !== !!p.ff_chunks_on) return false;
    if (headOf(val("resolution")) !== p.resolution) return false;
    if (headOf(val("aspect")) !== p.aspect) return false;
    for (let n = 1; n <= 3; n++) {
      const item = p.loras[n - 1];
      const on = !!val("lora_on_" + n);
      const name = basename(String(val("lora_" + n) || ""));
      if (item) {
        if (!on) return false;
        if (!presetNumEq(val("lora_w_" + n), item[2])) return false;
        const hit = name.toLowerCase() === String(item[0]).toLowerCase() || name.toLowerCase().includes(String(item[1]).toLowerCase());
        if (!hit) return false;
      } else if (on) {
        return false;
      }
    }
    return true;
  }
  function presetModelsMatch(p) {
    const val = (n) => { const w = presetWidget(n); return w ? w.value : undefined; };
    const pred = (name, pair) => {
      const v = String(val(name) || "").toLowerCase();
      return v === String(pair[0]).toLowerCase() || v.includes(String(pair[1]).toLowerCase());
    };
    return pred("unet_name", p.unet) && pred("clip_name", p.clip) &&
           pred("video_vae_name", p.video_vae) && pred("audio_vae_name", p.audio_vae);
  }
  // v1.5.x 节点初始默认值（未改动时的"出厂参数"）
  const LEGACY_PRESET_LOOK = {
    steps: 25, cfg: 1.0, sampler: "res_multistep", scheduler: "simple", sigmas: "",
    sparse_start: 0.2, shift: [12.0, 3.0], lowvram_on: true, ff_chunks_on: true,
    aspect: "16:9", resolution: "0.4", loras: [],
  };
  function looksPristine() {
    for (const k of Object.keys(MODE_PRESETS)) {
      const p = MODE_PRESETS[k];
      if (presetParamsMatch(p) && presetModelsMatch(p)) return true;
    }
    return presetParamsMatch(LEGACY_PRESET_LOOK);
  }

  // ------------------------------------------------------------ @ 素材提及
  // 重新载入工作流时会重建节点：先移除上一个面板遗留的候选浮层，避免多个同名浮层叠在页面里。
  document.querySelectorAll(".xq-mention").forEach((el) => el.remove());
  const mentionEl = document.createElement("div");
  mentionEl.className = "xq-mention";
  document.body.appendChild(mentionEl);
  let mentionState = null;

  function closeMention() {
    mentionState = null;
    mentionEl.style.display = "none";
    mentionEl.innerHTML = "";
  }

  function audioOffset(scope, mode, seg) {
    if (mode !== "subject_ref") return 0;
    const sh = state.plan.shared;
    const vids = scope === "seg"
      ? [...(sh.videos || []), ...((seg && seg.refs && seg.refs.videos) || [])]
      : [...(sh.videos || [])];
    const va = scope === "seg"
      ? [...(sh.video_audios || []), ...((seg && seg.refs && seg.refs.video_audios) || [])]
      : [...(sh.video_audios || [])];
    let n = 0;
    for (let i = 0; i < vids.length; i++) if (va[i]) n++;
    return n;
  }

  function mentionItems(scope) {
    const mode = planCode();
    const seg = cur();
    const sh = state.plan.shared;
    const out = [];
    // 图生视频：只有一张参考图（存在镜头的 first 字段），<Picture 1> 指向它
    if (mode === "first_frame") {
      if (seg && seg.first) {
        out.push({ tag: "<Picture 1>", label: `参考图 1 · ${basename(seg.first)}`, kind: "image", name: seg.first });
      }
      return out;
    }
    // 首尾帧视频：首帧图 / 尾帧图按上传顺序依次占用 <Picture 1> / <Picture 2>（只传尾帧图时它是 <Picture 1>）
    if (mode === "first_last") {
      let ord = 1;
      if (seg && seg.first) {
        out.push({ tag: `<Picture ${ord}>`, label: `首帧图 · ${basename(seg.first)}`, kind: "image", name: seg.first });
        ord++;
      }
      if (seg && seg.last) {
        out.push({ tag: `<Picture ${ord}>`, label: `尾帧图 · ${basename(seg.last)}`, kind: "image", name: seg.last });
      }
      return out;
    }
    if (!REF_MODES.includes(mode)) return out;
    const shImgs = sh.images || [];
    const segImgs = scope === "seg" ? ((seg && seg.refs && seg.refs.images) || []) : [];
    [...shImgs, ...segImgs].forEach((nm, i) => {
      out.push({ tag: `<Picture ${i + 1}>`, label: `参考图 ${i + 1} · ${basename(nm)}`, kind: "image", name: nm });
    });
    const shVids = sh.videos || [];
    const segVids = scope === "seg" ? ((seg && seg.refs && seg.refs.videos) || []) : [];
    if (mode === "subject_ref") {
      [...shVids, ...segVids].forEach((nm, i) => {
        out.push({ tag: `<Video ${i + 1}>`, label: `参考视频 ${i + 1} · ${basename(nm)}`, kind: "video", name: nm });
      });
    } else if (mode === "subject_video_rewrite") {
      let ord = 1;
      if (scope === "seg" && seg && seg.source && seg.source.file) {
        out.push({ tag: "<Video 1>", label: `源视频 · ${basename(seg.source.file)}`, kind: "video", name: seg.source.file });
        ord = 2;
      } else {
        ord = 2; // 源视频在每个镜头里都占 <Video 1>
      }
      [...shVids, ...segVids].forEach((nm, i) => {
        out.push({ tag: `<Video ${ord + i}>`, label: `参考视频 ${ord + i} · ${basename(nm)}`, kind: "video", name: nm });
      });
    }
    const off = audioOffset(scope, mode, seg);
    const shAuds = sh.audios || [];
    const segAuds = scope === "seg" ? ((seg && seg.refs && seg.refs.audios) || []) : [];
    [...shAuds, ...segAuds].forEach((nm, i) => {
      out.push({ tag: `<Audio ${off + i + 1}>`, label: `参考音频 ${off + i + 1} · ${basename(nm)}`, kind: "audio", name: nm });
    });
    return out;
  }

  function positionMention() {
    if (!mentionState) return;
    const r = mentionState.textarea.getBoundingClientRect();
    const w = Math.min(430, Math.max(220, r.width));
    mentionEl.style.left = Math.max(8, Math.min(window.innerWidth - w - 8, r.left)) + "px";
    const mh = Math.min(260, mentionEl.offsetHeight || 120);
    let top = r.bottom + 4;
    if (top + mh > window.innerHeight - 8) top = Math.max(8, r.top - mh - 4);
    mentionEl.style.top = top + "px";
  }

  function renderMention() {
    if (!mentionState) return;
    const { items, active } = mentionState;
    if (!items.length) {
      mentionEl.innerHTML = `<div class="xq-mention-empty">没有可引用的素材：当前模式下还没有上传参考图 / 参考视频 / 参考音频</div>`;
    } else {
      mentionEl.innerHTML = items.map((it, i) =>
        `<div class="xq-mention-item ${i === active ? "active" : ""}" data-mi="${i}"><span class="xq-mention-tag">${esc(it.tag)}</span><span>${esc(it.label)}</span></div>`
      ).join("");
    }
    mentionEl.style.display = "block";
    positionMention();
  }

  function filterMention(textarea) {
    if (!mentionState) return;
    const val = textarea.value;
    if (textarea !== mentionState.textarea || val[mentionState.atPos] !== "@") {
      closeMention();
      return;
    }
    const caret = textarea.selectionStart == null ? val.length : textarea.selectionStart;
    const q = val.slice(mentionState.atPos + 1, caret).trim().toLowerCase();
    const all = mentionState.all;
    const items = q ? all.filter((it) => `${it.label} ${it.name} ${it.tag}`.toLowerCase().includes(q)) : all;
    mentionState.items = items;
    mentionState.active = Math.max(0, Math.min(mentionState.active, items.length - 1));
    renderMention();
  }

  function openMention(textarea, scope, atPos) {
    const all = mentionItems(scope);
    mentionState = { textarea, scope, atPos, all, items: all, active: 0 };
    renderMention();
  }

  function chooseMention(i) {
    if (!mentionState) return;
    const it = mentionState.items[i];
    if (!it) { closeMention(); return; }
    const t = mentionState.textarea;
    const start = mentionState.atPos;
    const caret = t.selectionStart == null ? start + 1 : t.selectionStart;
    const end = Math.max(caret, start + 1);
    const val = t.value.slice(0, start) + it.tag + " " + t.value.slice(end);
    t.value = val;
    const pos = start + it.tag.length + 1;
    try { t.focus(); t.setSelectionRange(pos, pos); } catch (e) { /* ignore */ }
    if (mentionState.scope === "shared") {
      state.plan.shared.prompt = val;
    } else {
      cur().prompt = val;
      const card = root.querySelector(`.xq-card[data-idx="${state.sel}"] .prompt`);
      if (card) card.textContent = val || "（空提示词）";
    }
    syncWidget();
    closeMention();
  }

  mentionEl.addEventListener("mousedown", (e) => {
    e.preventDefault();
    const item = e.target.closest ? e.target.closest(".xq-mention-item") : null;
    if (item) chooseMention(Number(item.dataset.mi));
  });
  document.addEventListener("mousedown", (e) => {
    if (!mentionState) return;
    if (e.target === mentionEl || (mentionEl.contains && mentionEl.contains(e.target))) return;
    if (e.target === mentionState.textarea) return;
    closeMention();
  });
  const onAnyScroll = (e) => {
    if (!mentionState) return;
    const t = e.target;
    if (t && t.nodeType && mentionEl.contains(t)) return;
    closeMention();
  };
  window.addEventListener("scroll", onAnyScroll, true);

  // ------------------------------------------------------------------ 渲染
  function thumbHtml(name) {
    if (!name) return "";
    const k = assetKind(name);
    if (k === "image") return `<img src="${esc(assetUrl(name))}" alt="">`;
    if (k === "video") return `<video class="xq-vthumb" src="${esc(assetUrl(name))}#t=0.1" muted playsinline preload="auto"></video>`;
    return `<span class="xq-ico">♪</span>`;
  }

  // 统一方形素材窗口：图片显示缩略图；视频显示封面（首帧）＋文件名；音频显示音符图标＋文件名
  const KIND_OF = { images: "image", videos: "video", audios: "audio" };
  function slotHtml(kindKey, name, tag, delAct, idx) {
    const kind = KIND_OF[kindKey] || "image";
    const media = kind === "image"
      ? `<img src="${esc(assetUrl(name))}" alt="">`
      : kind === "video"
        ? `<video class="xq-vthumb" src="${esc(assetUrl(name))}#t=0.1" muted playsinline preload="auto"></video>`
        : `<span class="xq-ico">♪</span>`;
    const fname = `<span class="fname">${esc(basename(name))}</span>`;
    const del = delAct ? `<span class="del" data-act="${delAct}" data-kind="${kindKey}" data-idx="${idx}">✕</span>` : "";
    // v1.6.2：已有素材的窗口同样可作为拖放目标 —— 把新素材直接拖到旧素材上松开即可替换（无需先点 ✕ 删除）
    const drop = delAct ? ` data-drop-act="${delAct}" data-kind="${kindKey}" data-idx="${esc(idx)}"` : "";
    return `<div class="xq-slot"${drop} title="${esc(name)}（可直接把新素材拖到此处替换）"><span class="tag">${esc(tag)}</span>${media}${fname}${del}</div>`;
  }

  function emptySlotHtml(kindKey, act, label, sub, title) {
    return `<div class="xq-slot" data-act="${act}" data-kind="${kindKey}" title="${esc(title || "")}"><span>${esc(label)}</span>${sub ? `<span class="sub">${esc(sub)}</span>` : ""}</div>`;
  }

  function segRefsHtml(seg, mode) {
    if (!REF_MODES.includes(mode)) return "";
    const sh = state.plan.shared;
    const refs = seg.refs;
    let html = "";
    // 参考图：公共 + 镜头合计固定显示 9 个方形上传窗口（公共已上传 + 镜头已上传 + 剩余空位）
    const imgTotal = sh.images.length + refs.images.length;
    let imgSlots = "";
    sh.images.forEach((nm, i) => { imgSlots += slotHtml("images", nm, `共图${i + 1}`, "del-shared", i); });
    refs.images.forEach((nm, i) => { imgSlots += slotHtml("images", nm, `图${sh.images.length + i + 1}`, "del-ref", i); });
    for (let k = 0; k < Math.max(0, MAX_IMG - imgTotal); k++) {
      const n = imgTotal + k + 1;
      imgSlots += emptySlotHtml("images", "add-ref", `＋图${n}`, "", `上传参考图 ${n}`);
    }
    html += `<div class="xq-row" style="margin-top:8px"><span class="xq-label">参考图（合计 ${imgTotal}/${MAX_IMG}，含公共 ${sh.images.length}；共 9 个上传窗口）</span></div>`;
    html += `<div class="xq-grid">${imgSlots}</div>`;
    if (mode === "subject_ref") {
      // 参考视频：公共 + 镜头合计固定 3 个方形上传窗口，每条 ≤15 秒，窗口内显示视频封面图 + 文件名
      const vidTotal = sh.videos.length + refs.videos.length;
      let vidSlots = "";
      sh.videos.forEach((nm, i) => { vidSlots += slotHtml("videos", nm, `共视${i + 1}`, "del-shared", i); });
      refs.videos.forEach((nm, i) => { vidSlots += slotHtml("videos", nm, `视${sh.videos.length + i + 1}`, "del-ref", i); });
      for (let k = 0; k < Math.max(0, MAX_VID - vidTotal); k++) {
        const n = vidTotal + k + 1;
        vidSlots += emptySlotHtml("videos", "add-ref", `＋视频${n}`, "≤15秒", `上传参考视频 ${n}（每条 ≤15 秒）`);
      }
      html += `<div class="xq-row" style="margin-top:8px"><span class="xq-label">参考视频（每条 ≤15 秒，合计 ${vidTotal}/${MAX_VID}，含公共 ${sh.videos.length}；共 3 个上传窗口）</span></div>`;
      html += `<div class="xq-grid">${vidSlots}</div>`;
    }
    // 参考音频：公共 + 镜头合计固定 3 个方形上传窗口，每条 ≤15 秒，窗口内显示音符图标 + 文件名
    const audTotal = sh.audios.length + refs.audios.length;
    const off = audioOffset("seg", mode, seg);
    let audSlots = "";
    sh.audios.forEach((nm, i) => { audSlots += slotHtml("audios", nm, `共音${off + i + 1}`, "del-shared", i); });
    refs.audios.forEach((nm, i) => { audSlots += slotHtml("audios", nm, `音${off + sh.audios.length + i + 1}`, "del-ref", i); });
    for (let k = 0; k < Math.max(0, MAX_AUD - audTotal); k++) {
      const n = off + audTotal + k + 1;
      audSlots += emptySlotHtml("audios", "add-ref", `＋音频${n}`, "≤15秒", `上传参考音频 ${n}（每条 ≤15 秒）`);
    }
    html += `<div class="xq-row" style="margin-top:8px"><span class="xq-label">参考音频（每条 ≤15 秒，合计 ${audTotal}/${MAX_AUD}，含公共 ${sh.audios.length}；共 3 个上传窗口）</span></div>`;
    html += `<div class="xq-grid">${audSlots}</div>`;
    html += `<div class="xq-hint" style="margin-top:6px">提示：在提示词输入框中输入 @，会列出当前模式下已上传的参考图 / 参考视频 / 参考音频（每条都带文件名），选择后自动插入 &lt;Picture N&gt; / &lt;Video N&gt; / &lt;Audio N&gt; 标签。${mode === "subject_ref" ? "多参视频：每条参考视频、每条参考音频都不能超过 15 秒，超过 15 秒会被拒绝上传。" : ""}</div>`;
    return html;
  }

  function sourceHtml(seg, mode) {
    const src = seg.source;
    const media = src.file
      ? `<span class="tag">源视频</span><video class="xq-vthumb" src="${esc(assetUrl(src.file))}#t=0.1" muted playsinline preload="auto"></video><span class="fname">${esc(basename(src.file))}</span>`
      : `<span>＋源视频</span><span class="sub">支持分段替换</span>`;
    return `<div class="xq-row" style="margin-top:8px;align-items:flex-start">
        <div class="xq-slot" data-act="upload-source" title="上传源视频（作为 &lt;Video 1&gt;；可在上方按「X 秒到 Y 秒」只替换其中一段）">${media}</div>
        <div style="flex:1;min-width:260px;display:flex;flex-direction:column;gap:5px">
          <div class="xq-row">
            <span class="xq-label">源视频（作为 &lt;Video 1&gt;）</span>
            ${src.file ? `<span class="xq-btn small danger" data-act="clear-source">清除</span>` : ""}
          </div>
          <div class="xq-row">
            <span class="xq-label">声音</span>
            <select class="xq-select" data-bind="source.audio" title="保留源视频原声：成片音轨直接使用源视频对应替换区间的声音（源视频没有音轨时自动回退为模型生成声音）；模型生成声音：使用模型生成的音轨；静音：成片音轨静音">${Object.keys(AUDIO_POLICY_LABEL).map((k) => `<option value="${k}" ${src.audio === k ? "selected" : ""}>${AUDIO_POLICY_LABEL[k]}</option>`).join("")}</select>
          </div>
          <div class="xq-hint" data-role="range-info" style="color:#b9c7e6">${esc(roleRangeInfo(seg))}</div>
          <div class="xq-hint">角色替换：源视频窗口占用 &lt;Video 1&gt;；只替换哪一段由上方「替换区间 从 X 秒 到 Y 秒」决定（0 到 0 或勾选「完整视频替换」= 整段源视频，单次 ≤15.5 秒，成片时长 = 区间长度）；角色参考图用 &lt;Picture 1&gt; 指代。需配 ref2va 底模 + 角色替换专用 LoRA（如 minimax_h3_character_swap_v1.5(角色替换).safetensors）${src.file && assetKind(src.file) !== "video" ? "。（提示：当前文件扩展名不像视频，请确认）" : ""}</div>
        </div>
      </div>`;
  }

  function stillSlotHtml(field, name, tag) {
    const media = name
      ? `<span class="tag">${tag}</span><img src="${esc(assetUrl(name))}" alt=""><span class="fname">${esc(basename(name))}</span><span class="del" data-act="clear-still" data-field="${field}">✕</span>`
      : `<span>＋${tag}</span>`;
    return `<div class="xq-slot big" data-act="upload-still" data-field="${field}" title="上传${tag}">${media}</div>`;
  }

  function stillHtml(seg, mode) {
    if (mode === "first_frame") {
      const first = stillSlotHtml("first", seg.first, "参考图");
      return `<div class="xq-row" style="margin-top:8px;align-items:flex-start">${first}<div class="xq-hint" style="flex:1;min-width:280px;line-height:1.8">图生视频：通过单张参考图生成视频，<b>仅支持上传一张图片</b>（不需要也不提供参考视频、参考音频窗口）。<br>上传后，在提示词输入框中输入 @ 即可引用这张参考图（自动插入 &lt;Picture 1&gt;）。<br>点窗口可上传 / 更换图片；鼠标移到图片上点右上角 ✕ 可删除。</div></div>`;
    }
    const first = stillSlotHtml("first", seg.first, "首帧图");
    const last = stillSlotHtml("last", seg.last, "尾帧图");
    return `<div class="xq-row" style="margin-top:8px;align-items:flex-start">${first}${last}<div class="xq-hint" style="flex:1;min-width:220px;line-height:1.8">首尾帧视频：首帧图 / 尾帧图至少上传一张（只填尾帧图也可以）。<br>上传后，在提示词输入框中输入 @ 可引用已上传的图：首帧图 &lt;Picture 1&gt;、尾帧图 &lt;Picture 2&gt;（只传尾帧图时它是 &lt;Picture 1&gt;）。<br>画面按画布自动缩放 / 裁切。</div></div>`;
  }

  function inspectorHtml() {
    const seg = cur();
    const mode = effMode();
    const segIdx = state.sel;
    const hasStill = mode === "first_frame" ? !!seg.first : (mode === "first_last" ? !!(seg.first || seg.last) : false);
    const linkAllowed = segIdx > 0 && !(STILL_MODES.includes(mode) && hasStill);
    let modeBlock = "";
    if (mode === "text_only") {
      modeBlock = `<div class="xq-hint" style="margin-top:6px">文生视频：只需要提示词。内置加载 fl2va UNET，直接生成带声音的视频。</div>`;
    } else if (mode === "first_frame") {
      // 图生视频：只保留一个「参考图」上传窗口（单张图），不显示 9 图网格与参考音频窗口
      modeBlock = stillHtml(seg, mode);
    } else if (mode === "first_last") {
      modeBlock = stillHtml(seg, mode);
    } else if (mode === "subject_ref") {
      modeBlock = segRefsHtml(seg, mode);
    } else if (mode === "subject_video_rewrite") {
      modeBlock = sourceHtml(seg, mode) + segRefsHtml(seg, mode);
    }
    const isRole = mode === "subject_video_rewrite";
    const roleFull = !!(seg.source && seg.source.full);
    const durCtlHtml = isRole
      ? `<label class="xq-label xq-check" title="勾选后整段源视频全部替换（等价于 0 秒到 0 秒），替换区间自动归 0"><input type="checkbox" data-bind="source.full" ${roleFull ? "checked" : ""}> 完整视频替换</label>
        <span class="xq-ctl" title="只替换源视频这一段：0 到 0（或勾选「完整视频替换」）= 整段源视频；0 到 5 = 只替换前 5 秒；6 到 10 = 只替换第 6~10 秒；成片时长 = 区间长度（单次 ≤15.5 秒）"><span class="xq-label">替换区间</span><input class="xq-input num sm" type="number" step="0.1" min="0" data-bind="source.start" value="${esc(roleFull ? 0 : seg.source.start)}" ${roleFull ? "disabled" : ""} title="从源视频第几秒开始替换（0 = 从首帧开始）"><span class="xq-label">秒 到</span><input class="xq-input num sm" type="number" step="0.1" min="0" data-bind="source.end" value="${esc(roleFull ? 0 : seg.source.end)}" ${roleFull ? "disabled" : ""} title="到源视频第几秒结束（0 = 到视频结尾；0 到 0 = 整段源视频）"><span class="xq-label">秒</span></span>`
      : `<span class="xq-ctl"><span class="xq-label">时长(秒)</span><input class="xq-input num" type="number" min="0.2" max="15" step="0.1" data-bind="seg.seconds" value="${esc(seg.seconds)}"></span>`;
    return `
      <div class="xq-row">
        <span class="xq-badge">第 ${segIdx + 1} 镜</span>
        <span class="xq-badge">模式由节点 mode 决定：${MODE_LABEL[mode] || mode}</span>
        ${durCtlHtml}
        <span class="xq-ctl"><span class="xq-label">种子(-1继承)</span><input class="xq-input num" type="number" step="1" data-bind="seg.seed" value="${seg.seed === null ? -1 : esc(seg.seed)}"></span>
        <label class="xq-label"><input type="checkbox" data-bind="seg.link" ${seg.link ? "checked" : ""} ${linkAllowed ? "" : "disabled"}> 接续上一镜</label>
        <span class="xq-ctl"><span class="xq-label" title="对应原生控件 run_mode，与所有镜头同步">生成方式</span><select class="xq-select compact" data-bind="node.run_mode" title="一次性生成整片 / 分段生成（自动补齐未缓存镜头，已缓存复用，全部就绪后自动拼接；选完即同步到所有镜头）">${RUN_MODE_OPTIONS.map((o) => `<option value="${esc(o)}" ${runModeChoice() === o ? "selected" : ""}>${codeOf(o) === "segment" ? "分段生成（自动拼接）" : "一次性生成整片"}</option>`).join("")}</select></span>
      </div>
      <textarea class="xq-area" data-bind="seg.prompt" placeholder="写这一镜的提示词（六段式：subject_definitions / summary / retention_analysis / detailed_description / overall_soundscape / non_diegetic_music）。输入 @ 可直接引用已上传的素材（图生视频引用参考图，首尾帧视频引用首帧图 / 尾帧图，多参视频引用参考图 / 参考视频 / 参考音频，角色替换引用源视频 / 参考图 / 参考音频），自动插入 <Picture N> / <Video N> / <Audio N> 标签。">${esc(seg.prompt)}</textarea>
      ${MENTION_MODES.includes(mode) ? `<div class="xq-hint" style="margin-top:3px">${(() => { const mi = mentionItems("seg"); return mi.length ? `输入 @ 可插入引用（当前共 ${mi.length} 项）：` + mi.map((it) => `${esc(it.tag)} ${esc(it.label)}`).join(" · ") : "还没有上传参考素材：上传后在提示词框输入 @ 即可引用（会列出文件名）"; })()}</div>` : ""}
      ${modeBlock}
      ${state.plan.shared.prompt ? `<div class="xq-hint" style="margin-top:4px">公共提示词会拼接在本镜提示词之前。</div>` : ""}
    `;
  }

  function sharedHtml() {
    const sh = state.plan.shared;
    const mode = planCode();
    const showRefs = REF_MODES.includes(mode);
    const showVids = mode === "subject_ref";
    const seg = cur();
    const imgTotal = sh.images.length + seg.refs.images.length;
    const vidTotal = sh.videos.length + seg.refs.videos.length;
    const audTotal = sh.audios.length + seg.refs.audios.length;
    const offShared = audioOffset("shared", mode, seg);
    let imgs = "";
    sh.images.forEach((nm, i) => { imgs += slotHtml("images", nm, `共图${i + 1}`, "del-shared", i); });
    if (imgTotal < MAX_IMG) imgs += emptySlotHtml("images", "add-shared", "＋共享图", "", "上传公共参考图");
    let vids = "";
    sh.videos.forEach((nm, i) => { vids += slotHtml("videos", nm, `共视${i + 1}`, "del-shared", i); });
    if (vidTotal < MAX_VID) vids += emptySlotHtml("videos", "add-shared", "＋共享视频", "≤15秒", "上传公共参考视频（每条 ≤15 秒）");
    let auds = "";
    sh.audios.forEach((nm, i) => { auds += slotHtml("audios", nm, `共音${offShared + i + 1}`, "del-shared", i); });
    if (audTotal < MAX_AUD) auds += emptySlotHtml("audios", "add-shared", "＋共享音频", "≤15秒", "上传公共参考音频（每条 ≤15 秒）");
    const refSizeSel = showRefs ? `<span class="xq-label">参考图上限缩放</span>
          <select class="xq-select" data-bind="shared.ref_image_size"><option value="match" ${sh.ref_image_size === "match" ? "selected" : ""}>match（匹配画布像素量，快）</option><option value="max" ${sh.ref_image_size === "max" ? "selected" : ""}>max（2048 短边，最像但慢）</option></select>` : "";
    const noRefHint = mode === "first_frame"
      ? "图生视频：仅支持上传一张参考图（用上方镜头的「参考图」窗口上传），不使用公共参考素材。"
      : (mode === "first_last"
        ? "首尾帧视频：不使用参考素材，首帧图 / 尾帧图在上方镜头里上传。"
        : "当前模式不使用参考素材。参考图 / 参考视频 / 参考音频槽在「多参视频 / 角色替换」模式下显示。");
    return `<details class="xq-shared" ${state.sharedOpen ? "open" : ""} data-act="toggle-shared">
      <summary>公共参数（共享提示词 / 参考素材，作用于所有镜头）</summary>
      <div style="margin-top:6px">
        <textarea class="xq-area" data-bind="shared.prompt" placeholder="公共提示词（可选）：角色设定、画面风格、镜头语言…会拼在每一镜提示词之前。输入 @ 可引用当前模式下已上传的素材。">${esc(sh.prompt)}</textarea>
        ${showRefs ? `
        <div class="xq-row" style="margin-top:4px">${refSizeSel}
          <span class="xq-hint">公共+镜头合计上限：图 ${imgTotal}/${MAX_IMG}${showVids ? ` · 视频 ${vidTotal}/${MAX_VID}` : ""} · 音频 ${audTotal}/${MAX_AUD}</span></div>
        <div class="xq-row" style="margin-top:6px"><span class="xq-label">公共参考图（${sh.images.length}）</span></div>
        <div class="xq-grid">${imgs}</div>
        ${showVids ? `<div class="xq-row" style="margin-top:6px"><span class="xq-label">公共参考视频（每条 ≤15 秒，${sh.videos.length}）</span></div>
        <div class="xq-grid">${vids}</div>` : ""}
        <div class="xq-row" style="margin-top:6px"><span class="xq-label">公共参考音频（每条 ≤15 秒，${sh.audios.length}）</span></div>
        <div class="xq-grid">${auds}</div>` : `<div class="xq-hint" style="margin-top:4px">${noRefHint}</div>`}
      </div>
    </details>`;
  }

  function specText() {
    const [w, h] = dimsFor(resWidget ? resWidget.value : "", aspWidget ? aspWidget.value : "");
    const ah = headOf(aspWidget ? aspWidget.value : "");
    let aspName = "";
    for (const row of ASPECT_ROWS) if (row[0] === ah) { aspName = row[0] + " " + row[1]; break; }
    const sum = state.plan.segments.reduce((a, sg) => a + (Number(sg.seconds) || 0), 0);
    return `成片规格：${w}×${h} · ${aspName || "16:9 宽屏"} · 24fps 原生帧序列（帧率在「合并为视频」节点 frame_rate 设置，建议 24）· 总时长 ${sum.toFixed(2)}s（各镜时长相加，共 ${Math.round(sum * 24)} 帧）`;
  }

  function runHint() {
    const rm = codeOf(runModeWidget ? runModeWidget.value : "all");
    if (rm === "segment") {
      return "生成方式：分段生成 · 真正的逐镜分段：每镜单独排队（每镜一条独立进度条）→ 跑完一镜释放显存 → 再跑下一镜 → 最后一镜完成后自动拼接全部镜头输出成片（镜头多 / 显存小时请用这个）";
    }
    return "生成方式：一次性生成整片（全部镜头按顺序生成并拼接）· 显存不够时在下方「接续上一镜」后方把生成方式改为「分段生成」即可（逐镜排队、逐镜释放显存）";
  }

  function headerSpecHtml() {
    const rv = resWidget ? resWidget.value : "";
    const av = aspWidget ? aspWidget.value : "";
    return `
      <span class="xq-label">比例</span>
      <select class="xq-select compact" data-bind="node.aspect" title="视频比例（成片严格按这个比例输出）">${ASPECT_OPTIONS.map((o) => `<option value="${esc(o)}" ${av === o ? "selected" : ""}>${esc(o)}</option>`).join("")}</select>
      <span class="xq-label">分辨率</span>
      <select class="xq-select compact" data-bind="node.resolution" title="视频分辨率（成片严格按这个尺寸输出）">${RES_OPTIONS.map((o) => `<option value="${esc(o)}" ${rv === o ? "selected" : ""}>${esc(o)}</option>`).join("")}</select>
    `;
  }

  function cardsHtml() {
    return state.plan.segments.map((seg, i) => {
      const mode = effMode();
      const thumbName = (REF_MODES.includes(mode) ? (seg.refs.images[0] || "") : "") || seg.first || seg.last || (seg.source && seg.source.file) || (seg.refs.videos[0] || "");
      const thumb = thumbName ? thumbHtml(thumbName) : "";
      const linkChip = i === 0 ? "" : (seg.link ? `<span class="xq-chip link">续</span>` : `<span class="xq-chip cut">切</span>`);
      return `<div class="xq-card ${i === state.sel ? "active" : ""}" data-act="select-seg" data-idx="${i}">
        <div class="thumb">${thumb || `<span>${MODE_LABEL[mode] || mode}</span>`}</div>
        <div class="meta"><span class="idx" style="position:static">${i + 1}</span><span>${esc(seg.seconds)}s</span>${linkChip}</div>
        <div class="prompt">${esc(seg.prompt || "（空提示词）")}</div>
        <div class="meta"><span class="xq-chip">${MODE_LABEL[mode] || mode}</span></div>
      </div>`;
    }).join("");
  }

  function render() {
    if (!state.ready) return;
    syncPlanMode();
    root.innerHTML = `
      <div class="xq-row">
        <span class="xq-title">织影台 · 镜头编排</span>
        ${headerSpecHtml()}
        <span class="xq-sep"></span>
        <button class="xq-btn primary" data-act="add-seg">＋新镜头</button>
        <button class="xq-btn" data-act="dup-seg">复制</button>
        <button class="xq-btn" data-act="move-up">←</button>
        <button class="xq-btn" data-act="move-down">→</button>
        <button class="xq-btn danger" data-act="del-seg">删除</button>
        <span class="xq-sep"></span>
        <button class="xq-btn" data-act="import">导入计划</button>
        <button class="xq-btn" data-act="export">导出计划</button>
      </div>
      <div class="xq-strip">${cardsHtml()}</div>
      <div class="xq-panel">
        ${inspectorHtml()}
        ${sharedHtml()}
      </div>
      <div class="xq-row"><span class="xq-hint" data-role="spec">${esc(specText())}</span></div>
      <div class="xq-row"><span class="xq-hint">${esc(runHint())}</span></div>
      <div class="xq-row"><span class="xq-hint">比例 / 分辨率在上方直接选；帧率在「合并为视频」节点的 frame_rate 设置（建议 24）。总时长 = 各镜时长相加（节点逐帧精确对齐到设定总时长）；单镜 0.2–15s，输入超过 15 会自动跳成 15s。提示词框输入 @ 可直接引用已上传的素材（图生视频引用参考图；首尾帧视频引用首帧图 / 尾帧图；多参视频、角色替换引用参考图 / 参考视频 / 参考音频）。节点最下方是「实时预览」面板：生成时实时播放采样画面，每镜结束回放成片，全部完成后连播成片。</span></div>
    `;
  }

  function bindPath(path) {
    const parts = path.split(".");
    const seg = cur();
    if (parts[0] === "seg") {
      return (val) => {
        if (parts.length === 2) seg[parts[1]] = val;
        else if (parts[1] === "source") seg.source[parts[2]] = val;
        else if (parts[1] === "refs") seg.refs[parts[2]] = val;
      };
    }
    if (parts[0] === "shared") {
      return (val) => { state.plan.shared[parts[1]] = val; };
    }
    return () => {};
  }

  root.addEventListener("input", (e) => {
    const t = e.target;
    if (!t || !t.dataset || !t.dataset.bind) return;
    const path = t.dataset.bind;
    const seg = cur();
    if (path === "seg.prompt" || path === "shared.prompt") {
      bindPath(path)(t.value);
      syncWidget();
      if (path === "seg.prompt") {
        const card = root.querySelector(`.xq-card[data-idx="${state.sel}"] .prompt`);
        if (card) card.textContent = t.value || "（空提示词）";
      }
      try {
        const caret = t.selectionStart == null ? t.value.length : t.selectionStart;
        const scope = path === "shared.prompt" ? "shared" : "seg";
        if (mentionState && mentionState.textarea === t) {
          if (t.value[mentionState.atPos] === "@") filterMention(t);
          else closeMention();
        } else if (t.value.slice(0, caret).endsWith("@")) {
          openMention(t, scope, caret - 1);
        } else if (mentionState) {
          closeMention();
        }
      } catch (err) { /* ignore */ }
    } else if (path === "seg.seconds") {
      let rawNum = Number(t.value);
      // 时长超过 15 秒：自动跳成 15 秒
      if (Number.isFinite(rawNum) && rawNum > 15) {
        t.value = "15";
        rawNum = 15;
      }
      const v = Math.max(0.2, Math.min(15, Number.isFinite(rawNum) && t.value !== "" ? rawNum : 5));
      seg.seconds = v;
      const card = root.querySelector(`.xq-card[data-idx="${state.sel}"] .meta span:nth-child(2)`);
      if (card) card.textContent = v + "s";
      syncWidget();
    } else if (path === "seg.seed") {
      const v = Math.trunc(Number(t.value));
      seg.seed = Number.isFinite(v) && v >= 0 ? v : null;
      syncWidget();
    } else if (path === "source.start" || path === "source.end") {
      if (seg.source.full) return;
      const v = Math.max(0, Number(t.value) || 0);
      seg.source[path.split(".")[1]] = v;
      syncWidget();
      try { syncRoleWindow(seg); } catch (e) { /* ignore */ }
    }
  });

  root.addEventListener("keydown", (e) => {
    if (!mentionState || e.target !== mentionState.textarea) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      if (mentionState.items.length) {
        mentionState.active = Math.min(mentionState.items.length - 1, mentionState.active + 1);
        renderMention();
      }
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      if (mentionState.items.length) {
        mentionState.active = Math.max(0, mentionState.active - 1);
        renderMention();
      }
    } else if (e.key === "Enter" || e.key === "Tab") {
      if (mentionState.items.length) {
        e.preventDefault();
        chooseMention(mentionState.active);
      }
    } else if (e.key === "Escape") {
      e.preventDefault();
      closeMention();
    }
  });

  root.addEventListener("change", (e) => {
    const t = e.target;
    if (!t || !t.dataset || !t.dataset.bind) return;
    const path = t.dataset.bind;
    if (path === "node.aspect") {
      if (aspWidget) aspWidget.value = t.value;
      syncWidget();
      render();
      return;
    }
    if (path === "node.resolution") {
      if (resWidget) resWidget.value = t.value;
      syncWidget();
      render();
      return;
    }
    if (path === "node.run_mode") {
      if (runModeWidget) runModeWidget.value = t.value;
      syncWidget();
      render();
      return;
    }
    const seg = cur();
    if (path === "seg.seconds") {
      let v = Number(t.value);
      if (!Number.isFinite(v)) v = 5;
      v = Math.max(0.2, Math.min(15, v));
      t.value = String(v);
      seg.seconds = v;
      const card = root.querySelector(`.xq-card[data-idx="${state.sel}"] .meta span:nth-child(2)`);
      if (card) card.textContent = v + "s";
      syncWidget();
    } else if (path === "seg.link") {
      seg.link = !!t.checked;
      syncWidget();
      render();
    } else if (path === "source.full") {
      seg.source.full = !!t.checked;
      if (seg.source.full) { seg.source.start = 0; seg.source.end = 0; }
      syncWidget();
      render();
      try { syncRoleWindow(seg); } catch (e) { /* ignore */ }
    } else if (path === "source.start" || path === "source.end") {
      if (!seg.source.full) {
        const k = path.split(".")[1];
        seg.source[k] = Math.max(0, Number(t.value) || 0);
      }
      syncWidget();
      render();
      try { syncRoleWindow(seg); } catch (e) { /* ignore */ }
    } else if (path === "source.audio") {
      seg.source.audio = t.value;
      syncWidget();
    } else if (path === "shared.ref_image_size") {
      state.plan.shared.ref_image_size = t.value;
      syncWidget();
    }
  });

  root.addEventListener("toggle", (e) => {
    const d = e.target;
    if (d && d.classList && d.classList.contains("xq-shared")) state.sharedOpen = d.open;
  }, true);

  // v1.6.0：file 可选 —— 点击上传时走文件选择框；拖拽上传时直接传入拖进来的 File。
  async function addRefAsset(target, kind, file) {
    const mode = planCode();
    if (!refMode(mode)) return;
    const seg = cur();
    const sh = state.plan.shared;
    // 角色替换：源视频占用 <Video 1>，参考视频最多还能放 2 段（后端上限共 3 段）
    const maxVid = mode === "subject_video_rewrite" ? MAX_VID - 1 : MAX_VID;
    const max = kind === "images" ? MAX_IMG : kind === "videos" ? maxVid : MAX_AUD;
    const total = sh[kind].length + seg.refs[kind].length;
    if (total >= max) {
      alert(`参考${kind === "images" ? "图" : kind === "videos" ? "视频" : "音频"}已达上限 ${max}（公共 + 镜头合计${kind === "videos" && mode === "subject_video_rewrite" ? "；角色替换的源视频占 <Video 1>" : ""}）`);
      return;
    }
    const want = kind === "images" ? "image" : kind === "videos" ? "video" : "audio";
    const name = file ? await uploadFileToServer(file, want, kind !== "images") : await uploadAsset(want, kind !== "images");
    if (!name) return;
    const dst = target === "seg" ? cur().refs : state.plan.shared;
    if (kind === "videos") {
      dst.videos.push(name);
      while (dst.video_audios.length < dst.videos.length) dst.video_audios.push("");
    } else {
      dst[kind].push(name);
    }
    syncWidget();
    render();
  }

  root.addEventListener("click", async (e) => {
    const t = e.target.closest ? e.target.closest("[data-act]") : null;
    if (!t) return;
    const act = t.dataset.act;
    if (act === "noop" || act === "toggle-shared") return;
    e.stopPropagation();
    closeMention();
    const seg = cur();
    const idx = state.sel;

    if (act === "select-seg") {
      state.sel = Number(t.dataset.idx) || 0;
      render();
    } else if (act === "add-seg") {
      state.plan.segments.push(defaultSegment(planCode()));
      state.sel = state.plan.segments.length - 1;
      syncWidget();
      render();
    } else if (act === "dup-seg") {
      const copy = JSON.parse(JSON.stringify(seg));
      copy.mode = planCode();
      state.plan.segments.splice(idx + 1, 0, copy);
      state.sel = idx + 1;
      syncWidget();
      render();
    } else if (act === "del-seg") {
      if (state.plan.segments.length <= 1) return;
      state.plan.segments.splice(idx, 1);
      state.sel = Math.max(0, idx - 1);
      syncWidget();
      render();
    } else if (act === "move-up") {
      if (idx <= 0) return;
      const a = state.plan.segments;
      [a[idx - 1], a[idx]] = [a[idx], a[idx - 1]];
      state.sel = idx - 1;
      syncWidget();
      render();
    } else if (act === "move-down") {
      const a = state.plan.segments;
      if (idx >= a.length - 1) return;
      [a[idx + 1], a[idx]] = [a[idx], a[idx + 1]];
      state.sel = idx + 1;
      syncWidget();
      render();
    } else if (act === "export") {
      const blob = new Blob([JSON.stringify(state.plan, null, 2)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = (state.plan.title || "xingqi_weave_plan") + ".json";
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    } else if (act === "import") {
      const input = document.createElement("input");
      input.type = "file";
      input.accept = ".json,application/json";
      input.style.display = "none";
      document.body.appendChild(input);
      input.addEventListener("change", () => {
        const f = input.files && input.files[0];
        document.body.removeChild(input);
        if (!f) return;
        const fr = new FileReader();
        fr.onload = () => {
          try {
            state.plan = normalizeForUi(JSON.parse(String(fr.result)));
            state.plan.mode = planCode();
            for (const s of state.plan.segments) s.mode = planCode();
            state.sel = 0;
            syncWidget();
            render();
          } catch (err) {
            alert("计划文件解析失败：" + err);
          }
        };
        fr.readAsText(f);
      });
      input.click();
    } else if (act === "upload-still") {
      const field = t.dataset.field;
      const name = await uploadAsset("image");
      if (name) { seg[field] = name; syncWidget(); render(); }
    } else if (act === "clear-still") {
      const field = t.dataset.field;
      seg[field] = "";
      syncWidget();
      render();
    } else if (act === "upload-source") {
      const name = await uploadAsset("video", false);
      if (name) {
        seg.source.file = name;
        seg.source.full = false;
        seg.source.start = 0;
        seg.source.end = 0;
        syncWidget();
        render();
        try { syncRoleWindow(seg); } catch (e) { /* ignore */ }
      }
    } else if (act === "clear-source") {
      seg.source.file = "";
      syncWidget();
      render();
    } else if (act === "add-ref") {
      await addRefAsset("seg", t.dataset.kind);
    } else if (act === "del-ref") {
      const kind = t.dataset.kind;
      const i = Number(t.dataset.idx);
      seg.refs[kind].splice(i, 1);
      if (kind === "videos" && seg.refs.video_audios.length > i) seg.refs.video_audios.splice(i, 1);
      syncWidget();
      render();
    } else if (act === "add-shared") {
      await addRefAsset("shared", t.dataset.kind);
    } else if (act === "del-shared") {
      const kind = t.dataset.kind;
      const i = Number(t.dataset.idx);
      state.plan.shared[kind].splice(i, 1);
      if (kind === "videos" && state.plan.shared.video_audios.length > i) state.plan.shared.video_audios.splice(i, 1);
      syncWidget();
      render();
    }
  });

  // ====================================================== v1.6.0 拖拽上传
  // 所有上传窗口（参考图 / 参考视频 / 参考音频 / 公共参考素材 / 首尾帧图 / 角色替换源视频）
  // 既支持点击选择文件，也支持把素材文件直接拖到窗口上松开上传。
  function fileKindOf(f) {
    const t = String((f && f.type) || "");
    if (t.startsWith("video/")) return "video";
    if (t.startsWith("audio/")) return "audio";
    if (t.startsWith("image/")) return "image";
    const nm = String((f && f.name) || "").toLowerCase();
    if (/\.(mp4|mov|webm|mkv|avi|m4v)$/.test(nm)) return "video";
    if (/\.(mp3|wav|flac|ogg|m4a|aac|opus)$/.test(nm)) return "audio";
    return "image";
  }
  const DROP_SLOT_ACTS = ["add-ref", "add-shared", "upload-still", "upload-source"];
  function dropSlotOf(target) {
    const el = target && target.closest ? target.closest(".xq-slot") : null;
    if (!el) return null;
    if (el.dataset.act && DROP_SLOT_ACTS.includes(el.dataset.act)) return el;
    // v1.6.2：已有素材的窗口（带 data-drop-act）也接受拖放 → 直接替换旧素材
    if (!el.dataset.act && el.dataset.dropAct) return el;
    return null;
  }
  function hasFileDrag(e) {
    const dt = e.dataTransfer;
    if (!dt) return false;
    try {
      if (dt.types && Array.from(dt.types).includes("Files")) return true;
    } catch (err) { /* ignore */ }
    return !!(dt.files && dt.files.length);
  }
  function clearDropHover() {
    root.querySelectorAll(".xq-slot.xq-drop").forEach((el) => el.classList.remove("xq-drop"));
  }
  root.addEventListener("dragenter", (e) => {
    if (!hasFileDrag(e)) return;
    const slot = dropSlotOf(e.target);
    if (!slot) return;
    e.preventDefault(); e.stopPropagation();
    clearDropHover();
    slot.classList.add("xq-drop");
  }, true);
  root.addEventListener("dragover", (e) => {
    if (!hasFileDrag(e)) return;
    const slot = dropSlotOf(e.target);
    e.preventDefault(); e.stopPropagation();   // 面板内任何位置都拦住浏览器"直接打开文件"
    if (!slot) return;
    try { e.dataTransfer.dropEffect = "copy"; } catch (err) { /* ignore */ }
    if (!slot.classList.contains("xq-drop")) { clearDropHover(); slot.classList.add("xq-drop"); }
  }, true);
  root.addEventListener("dragleave", (e) => {
    const slot = dropSlotOf(e.target);
    if (slot && (!e.relatedTarget || !slot.contains(e.relatedTarget))) slot.classList.remove("xq-drop");
  }, true);
  root.addEventListener("drop", async (e) => {
    if (!hasFileDrag(e)) return;
    e.preventDefault(); e.stopPropagation();
    const slot = dropSlotOf(e.target);
    clearDropHover();
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (!f || !slot) return;
    try { await dropFileToSlot(slot, f); } catch (err) { alert("上传失败：" + err); }
  }, true);

  function replaceRefAsset(slot, name) {
    const act = slot.dataset.dropAct;            // del-ref（镜头参考素材） / del-shared（公共参考素材）
    const kindKey = slot.dataset.kind;
    const idx = Number(slot.dataset.idx);
    const dst = act === "del-shared" ? state.plan.shared : cur().refs;
    if (!dst || !Array.isArray(dst[kindKey]) || !(idx >= 0) || idx >= dst[kindKey].length) return;
    dst[kindKey][idx] = name;
    if (kindKey === "videos") {
      while (dst.video_audios.length < dst.videos.length) dst.video_audios.push("");
      if (idx < dst.video_audios.length) dst.video_audios[idx] = "";
    }
    syncWidget();
    render();
  }

  async function dropFileToSlot(slot, f) {
    const kindName = (k) => (k === "image" ? "图片" : k === "video" ? "视频" : "音频");
    if (!slot.dataset.act && slot.dataset.dropAct) {
      // v1.6.2：拖到已有素材的窗口上 → 校验类型后上传并直接替换该位置的原素材（不需要先删除）
      const kindKey = slot.dataset.kind;
      const expect = kindKey === "images" ? "image" : kindKey === "videos" ? "video" : "audio";
      const got = fileKindOf(f);
      if (got !== expect) { alert(`这个窗口已有素材，只能拖入${kindName(expect)}文件来替换（你拖进来的是${kindName(got)}）。`); return; }
      const name = await uploadFileToServer(f, expect, expect !== "image");
      if (name) replaceRefAsset(slot, name);
      return;
    }
    const act = slot.dataset.act;
    const got = fileKindOf(f);
    if (act === "upload-still") {
      if (got !== "image") { alert(`首/尾帧窗口只能放图片文件（你拖进来的是${kindName(got)}）。`); return; }
      const name = await uploadFileToServer(f, "image", false);
      if (name) { cur()[slot.dataset.field || "first"] = name; syncWidget(); render(); }
      return;
    }
    if (act === "upload-source") {
      if (got !== "video") { alert(`源视频窗口只能放视频文件（你拖进来的是${kindName(got)}）。`); return; }
      const name = await uploadFileToServer(f, "video", false);
      if (name) {
        const sg = cur();
        sg.source.file = name;
        sg.source.full = false;
        sg.source.start = 0;
        sg.source.end = 0;
        syncWidget();
        render();
        try { syncRoleWindow(sg); } catch (e) { /* ignore */ }
      }
      return;
    }
    // add-ref / add-shared：按窗口的 data-kind（images / videos / audios）校验类型后走同一套追加逻辑
    const kindKey = slot.dataset.kind || (got === "image" ? "images" : got === "video" ? "videos" : "audios");
    const expect = kindKey === "images" ? "image" : kindKey === "videos" ? "video" : "audio";
    if (got !== expect) { alert(`这个窗口只能放${kindName(expect)}文件（你拖进来的是${kindName(got)}）。`); return; }
    await addRefAsset(act === "add-shared" ? "shared" : "seg", kindKey, f);
  }

  // keep in sync when the node's widgets change
  if (modeWidget) {
    const orig = modeWidget.callback;
    modeWidget.callback = function () {
      const r = orig ? orig.apply(this, arguments) : undefined;
      try {
        if (!node.__xqApplyingPreset) applyModePreset(planCode(), { seconds: true });
        syncPlanMode();
        syncWidget();
        render();
      } catch (e) { /* ignore */ }
      return r;
    };
  }
  for (const w of [resWidget, aspWidget, runModeWidget]) {
    if (!w) continue;
    const orig = w.callback;
    w.callback = function () {
      const r = orig ? orig.apply(this, arguments) : undefined;
      try { render(); } catch (e) { /* ignore */ }
      return r;
    };
  }
  const origWidgetChanged = node.onWidgetChanged;
  node.onWidgetChanged = function (name, value, oldValue, widget) {
    const r = origWidgetChanged ? origWidgetChanged.apply(this, arguments) : undefined;
    try {
      if (name === "mode") {
        if (!node.__xqApplyingPreset) applyModePreset(planCode(), { seconds: true });
        syncPlanMode();
        syncWidget();
        render();
      } else if (name === "resolution" || name === "aspect" || name === "run_mode") {
        render();
      }
    } catch (e) { /* ignore */ }
    return r;
  };

  // ====================================================== v1.5.1 实时预览面板
  // 位置：节点最底部。它只负责「显示视频生成的过程」——后端在采样过程中通过事件
  // xq_h3_preview 推来每一步的 JPEG 帧（base64），这里按队列逐帧播放；采样结束
  // （本镜完成 / 全部完成）后画面立即停止在最后一帧，不做任何成片回放；最终成片
  // 只通过节点 images / audio 输出到下游「合并为视频」。纯原创，不依赖任何第三方节点。
  const PV_HEIGHT = 620;
  const pvRoot = document.createElement("div");
  pvRoot.className = "xq-pv";
  xqForwardWheel(pvRoot);
  pvRoot.innerHTML = `
    <div class="xq-pv-head">
      <span class="xq-pv-title">实时预览</span>
      <span class="xq-pv-state">待机 · 点击「运行」后这里实时显示生成画面</span>
      <span class="xq-pv-dec"></span>
    </div>
    <div class="xq-pv-stage">
      <img class="xq-pv-img" alt="实时预览" draggable="false" />
      <div class="xq-pv-empty">尚未开始生成<br/>运行时：采样每一步的中间画面会在这里实时播放；生成结束即停止画面，成片由节点输出到下游「合并为视频」</div>
      <div class="xq-pv-badge"></div>
      <div class="xq-pv-clock"></div>
    </div>
    <div class="xq-pv-bar"><div class="xq-pv-fill"></div></div>
    <div class="xq-pv-foot">
      <span class="xq-pv-step">第 0/0 步</span>
      <span class="xq-pv-sigma"></span>
      <span class="xq-pv-grow xq-pv-prompt"></span>
      <span class="xq-pv-elapsed">0.0s</span>
    </div>
  `;
  const pvEl = {
    state: pvRoot.querySelector(".xq-pv-state"),
    dec: pvRoot.querySelector(".xq-pv-dec"),
    img: pvRoot.querySelector(".xq-pv-img"),
    empty: pvRoot.querySelector(".xq-pv-empty"),
    badge: pvRoot.querySelector(".xq-pv-badge"),
    clock: pvRoot.querySelector(".xq-pv-clock"),
    fill: pvRoot.querySelector(".xq-pv-fill"),
    step: pvRoot.querySelector(".xq-pv-step"),
    sigma: pvRoot.querySelector(".xq-pv-sigma"),
    prompt: pvRoot.querySelector(".xq-pv-prompt"),
    elapsed: pvRoot.querySelector(".xq-pv-elapsed"),
  };
  const pv = {
    shots: 0, shot: 0,
    queue: [],            // 采样过程中待播放的帧（dataURL）；播空即停，不循环回放
    tick: 0,
  };
  const pvDataUrl = (b64) => "data:image/jpeg;base64," + b64;

  function pvSetText(t, cls) {
    pvEl.state.textContent = t;
    pvEl.state.className = "xq-pv-state" + (cls ? " " + cls : "");
  }
  function pvSetBadge(t) {
    if (t) { pvEl.badge.textContent = t; pvEl.badge.classList.add("on"); }
    else { pvEl.badge.classList.remove("on"); }
  }
  function pvSetProgress(a, b, indet) {
    if (indet) { pvEl.fill.classList.add("indet"); pvEl.fill.style.width = ""; return; }
    pvEl.fill.classList.remove("indet");
    const r = b > 0 ? Math.max(0, Math.min(1, a / b)) : 0;
    pvEl.fill.style.width = (r * 100).toFixed(1) + "%";
  }
  function pvSetStep(a, b, sigma) {
    pvEl.step.textContent = b > 0 ? `第 ${a}/${b} 步` : "第 0/0 步";
    pvEl.sigma.textContent = (sigma !== null && sigma !== undefined) ? `sigma ${sigma}` : "";
  }
  function pvShow(src) {
    if (!src) return;
    pvEl.empty.style.display = "none";
    if (pvEl.img.getAttribute("src") !== src) pvEl.img.src = src;
    pvEl.img.classList.add("on");
  }

  // 更新节点左上角红色实时计数（并请求画布重绘）
  function xqRunSet(patch) {
    try {
      if (!node.__xqRun) node.__xqRun = { active: false, shot: 0, shots: 0, step: 0, total: 0, phase: "" };
      Object.assign(node.__xqRun, patch || {});
      if (app && app.canvas) app.canvas.setDirty(true, true);
    } catch (e) { /* ignore */ }
  }

  function pvOnEvent(ev) {
    if (!ev || typeof ev !== "object") return;
    const k = ev.kind;
    if (k === "arm") {
      pvSetText("准备中：加载模型 / 编码素材…（预览与计数已就绪）", "run");
      pvSetBadge("准备中");
      pvSetProgress(0, 1, true);
      xqRunSet({ active: true, shot: 0, shots: pv.shots || 0, step: 0, total: 0, phase: "prep" });
      return;
    }
    if (k === "reset") {
      pv.shots = Number(ev.shots) || 0;
      pv.shot = 0;
      pv.queue = [];
      pvSetProgress(0, 1, true);
      pvSetStep(0, 0, null);
      pvSetBadge("");
      pvEl.elapsed.textContent = "0.0s";
      pvEl.prompt.textContent = "";
      pvSetText(`准备中 · ${ev.run_mode === "segment" ? "分段生成（逐镜排队）" : "一次性生成整片"} · 共 ${pv.shots} 镜${ev.mode_title ? " · " + ev.mode_title : ""}`, "run");
      xqRunSet({ active: true, shot: Number(ev.shot) || 0, shots: pv.shots, step: 0, total: 0, phase: "prep" });
      return;
    }
    if (k === "shot_start") {
      pv.shots = Number(ev.shots) || pv.shots;
      pv.shot = Number(ev.shot) || 1;
      pv.queue = [];
      const totalSteps = Number(ev.steps) || 0;
      pvSetProgress(0, 1, true);
      pvSetStep(0, totalSteps, null);
      pvEl.elapsed.textContent = "0.0s";
      pvEl.prompt.textContent = ev.prompt ? `提示词：${ev.prompt}` : "";
      pvSetBadge(`第 ${pv.shot}/${pv.shots} 镜 · 采样中`);
      pvSetText(`正在生成第 ${pv.shot}/${pv.shots} 镜（设定 ${Number(ev.seconds || 0).toFixed(2)}s${totalSteps ? ` · 共 ${totalSteps} 步` : ""}）…`, "run");
      xqRunSet({ active: true, shot: pv.shot, shots: pv.shots, step: 0, total: totalSteps, phase: "run" });
      return;
    }
    if (k === "step") {
      pv.shots = Number(ev.shots) || pv.shots;
      pv.shot = Number(ev.shot) || pv.shot;
      for (const b of (Array.isArray(ev.frames) ? ev.frames : [])) pv.queue.push(pvDataUrl(b));
      if (pv.queue.length > 15) pv.queue.splice(0, pv.queue.length - 15);
      pvSetProgress(Number(ev.step) || 0, Number(ev.total) || 1, false);
      pvSetStep(Number(ev.step) || 0, Number(ev.total) || 0, ev.sigma);
      pvEl.elapsed.textContent = `${Number(ev.elapsed || 0).toFixed(1)}s`;
      if (ev.decoder) pvEl.dec.textContent = `预览解码：${ev.decoder}`;
      pvSetBadge(`第 ${pv.shot}/${pv.shots} 镜 · 第 ${ev.step}/${ev.total} 步`);
      pvSetText(`正在生成第 ${pv.shot}/${pv.shots} 镜 · 第 ${ev.step}/${ev.total} 步${ev.sigma != null ? ` · sigma ${ev.sigma}` : ""}`, "run");
      xqRunSet({ active: true, shot: pv.shot, shots: pv.shots, step: Number(ev.step) || 0, total: Number(ev.total) || 0, phase: "run" });
      return;
    }
    if (k === "shot_done") {
      const i = Number(ev.shot) || pv.shot || 1;
      pv.shot = i;
      pvSetProgress(1, 1, false);
      pvSetBadge(`第 ${i}/${pv.shots || i} 镜 · 生成结束`);
      pvSetText(`第 ${i}/${pv.shots || i} 镜生成结束：${ev.frame_count} 帧 · ${Number(ev.seconds || 0).toFixed(2)}s${ev.cached ? " · 缓存复用" : ""} · 耗时 ${Number(ev.elapsed || 0).toFixed(1)}s（画面已停止）`, "done");
      pvEl.elapsed.textContent = `${Number(ev.elapsed || 0).toFixed(1)}s`;
      xqRunSet({ active: true, shot: i, shots: pv.shots || i, step: 0, total: 0, phase: "done" });
      return;
    }
    if (k === "finished") {
      pvSetBadge("生成完成");
      pvSetText(`生成完成：${ev.shots} 镜 · ${Number(ev.frame_count || 0)} 帧 · ${Number(ev.seconds || 0).toFixed(2)}s · 总耗时 ${Number(ev.elapsed || 0).toFixed(1)}s（预览已停止，成片输出到「合并为视频」节点）`, "done");
      pvEl.elapsed.textContent = `${Number(ev.elapsed || 0).toFixed(1)}s`;
      xqRunSet({ active: false, step: 0, total: 0, phase: "" });
      return;
    }
    if (k === "error") {
      pvSetProgress(0, 1, false);
      pvSetBadge("");
      pvSetText(`运行出错：${ev.message || "未知错误"}`, "err");
      xqRunSet({ active: false, step: 0, total: 0, phase: "" });
    }
  }

  // 播放器：只播采样帧队列（约 110ms 一帧）。队列播空即停，绝不循环回放成片。
  const pvTimer = setInterval(() => {
    if (!node.graph) { clearInterval(pvTimer); return; }
    pv.tick++;
    if (pv.queue.length) pvShow(pv.queue.shift());
  }, 110);

  const pvWidget = node.addDOMWidget("xq_preview", "xq_preview", pvRoot, {
    getValue: () => "",
    setValue: () => {},
    serialize: false,
    hideOnZoom: false,
  });
  pvWidget.computeSize = (width) => [width || 960, PV_HEIGHT];
  // v1.5.2：成片送达确认 —— 预览面板只显示过程，成片走「合并为视频」节点。
  // 全部生成完成后，从该节点的真实输出（app.nodeOutputs）读出成片文件名显示在这里，
  // 让"是否真的传输到了「合并为视频」"每次都能直接核验。
  function pvVhsDone(name) {
    pvSetBadge(`已送达「合并为视频」`);
    pvSetText(`成片已真实输出到「合并为视频」节点：${name}`, "done");
  }
  node.__xqPreview = { onEvent: pvOnEvent, vhsDone: pvVhsDone };
  keepDomWidgetsAttached();

  // v1.5.2：移除 v1.5.1 自绘的红色计数 —— ComfyUI 原生在节点右上角就有运行进度/耗时
  // 徽章（由 progress_state 事件驱动），自绘红字反而盖住了原生徽章的位置。

  function ensureNodeSize() {
    try {
      const minW = 980;
      let minH = 2180;
      try {
        // v1.5.0: 节点高度按实际控件累加（含底部实时预览面板），不再写死
        if (typeof node.computeSize === "function") {
          const cs = node.computeSize();
          if (cs && Number.isFinite(cs[1])) minH = Math.max(minH, Math.ceil(cs[1]) + 6);
        }
      } catch (e) { /* ignore */ }
      const w = Math.max((node.size && node.size[0]) || 0, minW);
      const h = Math.max((node.size && node.size[1]) || 0, minH);
      if (!node.size || node.size[0] !== w || node.size[1] !== h) {
        if (typeof node.setSize === "function") node.setSize([w, h]);
        else if (node.size) { node.size[0] = w; node.size[1] = h; }
      }
    } catch (e) { /* ignore */ }
  }

  const origConfigure = node.onConfigure;
  node.onConfigure = function () {
    const r = origConfigure ? origConfigure.apply(this, arguments) : undefined;
    try { loadFromWidget(); ensureNodeSize(); } catch (e) { console.warn("[XingQi] plan load failed", e); }
    return r;
  };

  loadFromWidget();
  ensureNodeSize();
}

// ---------------------------------------------------------------------------
// Backward compatibility:
//   * v1.3.x workflows: widget order started with `plan`, no built-in loaders,
//     no LoRA slots, and removed modes (video_rewrite / mixed).
//   * v1.2.x workflows: widget order started with `mode` and mode sat at index 0.
//   * old per-mode node titles are dropped.
// ---------------------------------------------------------------------------
const LEGACY_MODE_CODES = ["mixed", "text_only", "first_frame", "first_last", "subject_ref", "video_rewrite", "subject_video_rewrite"];
const LEGACY_TITLE_RE = /^织影台[｜|]\s*.+[（(][a-z_]+[）)]$/;

function isLegacyWidgets(arr) {
  if (!Array.isArray(arr) || arr.length < 2) return false;
  const first = arr[0];
  if (typeof first !== "string" || !first.includes("｜")) return false;
  const head = first.split("｜")[0].trim();
  if (!LEGACY_MODE_CODES.includes(head)) return false;
  return typeof arr[1] === "string" && arr[1].trim().startsWith("{");
}

function isNewWidgets(arr) {
  if (!Array.isArray(arr) || arr.length < 30) return false;
  const first = arr[0];
  if (typeof first !== "string") return false;
  const t = first.trim();
  return !t.startsWith("{") && !t.includes("｜");
}

// v1.4.8 新增 3 个性能补丁开关，旧工作流按名迁移时补齐默认值。
function normalizeV148Values(values) {
  return NEW_WIDGET_NAMES.map((n, i) => {
    let v = values[i];
    if (v === undefined) {
      if (n in PERF_SWITCH_DEFAULTS) v = PERF_SWITCH_DEFAULTS[n];
      else if (n in PERF_WIDGET_DEFAULTS) v = PERF_WIDGET_DEFAULTS[n];
      else if (n === "custom_sigmas") v = "";
      else if (n.startsWith("lora_on_")) v = false;
    }
    return v;
  });
}

function noSwitchToNew(raw) {
  // Pre-switch v1.4.0 layout (31 widgets): insert lora_on_N=false before each lora slot.
  const named = {};
  NEW_WIDGET_NAMES_NO_SWITCH.forEach((n, i) => { if (i < raw.length) named[n] = raw[i]; });
  const values = NEW_WIDGET_NAMES.map((n) => {
    if (n.startsWith("lora_on_")) return false;
    if (n === "custom_sigmas") return ""; // v1.4.0 had no custom sigmas widget
    if (n in PERF_WIDGET_DEFAULTS) return PERF_WIDGET_DEFAULTS[n];
    return named[n];
  });
  if (named.studio === undefined) values[values.length - 1] = named.plan || "{}";
  return values;
}

function v142ToNew(raw) {
  // v1.4.2 layout (34 widgets): insert custom_sigmas="" after scheduler + perf defaults.
  const named = {};
  NEW_WIDGET_NAMES_V142.forEach((n, i) => { if (i < raw.length) named[n] = raw[i]; });
  return NEW_WIDGET_NAMES.map((n) => {
    if (n === "custom_sigmas") return "";
    if (n in PERF_WIDGET_DEFAULTS) return PERF_WIDGET_DEFAULTS[n];
    return named[n];
  });
}

function v143ToNew(raw) {
  // v1.4.3 draft layout (35 widgets): insert perf defaults after custom_sigmas.
  const named = {};
  NEW_WIDGET_NAMES_V143.forEach((n, i) => { if (i < raw.length) named[n] = raw[i]; });
  return NEW_WIDGET_NAMES.map((n) => (n in PERF_WIDGET_DEFAULTS ? PERF_WIDGET_DEFAULTS[n] : named[n]));
}

function newModeFromOld(v) {
  const c = codeOf(v);
  const mapped = (c === "subject_video_rewrite") ? "subject_video_rewrite" : (MODES.includes(c) ? c : "text_only");
  return MODE_WIDGET_LABEL[mapped];
}

function fixPlanJson(text) {
  if (typeof text !== "string" || !text.trim().startsWith("{")) return text;
  let raw;
  try { raw = JSON.parse(text); } catch (e) { return text; }
  if (!raw || typeof raw !== "object") return text;
  raw.mode = MODES.includes(raw.mode) ? raw.mode : "text_only";
  if (Array.isArray(raw.segments)) {
    for (const s of raw.segments) {
      if (!s || typeof s !== "object") continue;
      s.mode = raw.mode;
      const sec = Number(s.seconds);
      if (Number.isFinite(sec)) s.seconds = Math.max(0.2, Math.min(15, sec));
    }
  }
  return JSON.stringify(raw);
}

function v13ToNew(raw) {
  // v1.3.x: [plan, resolution, aspect, fps, seed, control, steps, cfg, sampler,
  //          scheduler, shift_video, shift_audio, ref_edge, continuity, context_frames,
  //          seam_slack, keep_tail, run_mode, run_list, release_between,
  //          release_before_decode, cache_name, mode, studio]
  const planText = fixPlanJson(raw[0]);
  const studioText = typeof raw[23] === "string" ? raw[23] : planText;
  return [
    LOADER_DEFAULTS.unet_name, LOADER_DEFAULTS.clip_name,
    LOADER_DEFAULTS.video_vae_name, LOADER_DEFAULTS.audio_vae_name,
    planText, raw[1], raw[2], raw[3], raw[4], raw[5],
    raw[6], raw[7], raw[8], raw[9], raw[10], raw[11],
    raw[12], raw[13], raw[14], raw[15],
    raw[17], raw[18], raw[21],
    false, "none", 1.0, false, "none", 1.0, false, "none", 1.0,
    newModeFromOld(raw[22]), studioText,
  ];
}

function migrateLegacyInfo(info) {
  if (!info || typeof info !== "object") return info;
  let changed = false;
  const out = Object.assign({}, info);
  const raw = Array.isArray(info.widgets_values) ? info.widgets_values.slice() : null;
  if (raw && !isNewWidgets(raw)) {
    let v13 = raw;
    if (isLegacyWidgets(raw)) {
      // legacy [mode, plan, resolution, aspect, ..., cache_name, studio?] -> v1.3 order
      v13 = raw.slice(1, 23).concat([raw[0]]).concat(raw.slice(23));
    }
    if (Array.isArray(v13) && typeof v13[0] === "string" && v13[0].trim().startsWith("{")) {
      const values = normalizeV148Values(v13ToNew(v13));
      out.widgets_values = values;
      const named = {};
      NEW_WIDGET_NAMES.forEach((n, i) => { named[n] = values[i]; });
      out.widgets_values_named = named;
      changed = true;
    }
  } else if (raw && isNewWidgets(raw) && raw.length === NEW_WIDGET_NAMES_V142.length) {
    // v1.4.2 layout (34 widgets, no custom_sigmas) -> v1.4.3 (35 widgets).
    const values = normalizeV148Values(v142ToNew(raw));
    out.widgets_values = values;
    const named = {};
    NEW_WIDGET_NAMES.forEach((n, i) => { named[n] = values[i]; });
    out.widgets_values_named = named;
    changed = true;
  } else if (raw && isNewWidgets(raw) && raw.length === NEW_WIDGET_NAMES_V143.length) {
    // v1.4.3 draft layout (35 widgets, custom_sigmas, no perf widgets) -> v1.4.3 final (49 widgets).
    const values = normalizeV148Values(v143ToNew(raw));
    out.widgets_values = values;
    const named = {};
    NEW_WIDGET_NAMES.forEach((n, i) => { named[n] = values[i]; });
    out.widgets_values_named = named;
    changed = true;
  } else if (raw && isNewWidgets(raw) && (raw.length === NEW_WIDGET_NAMES_V146.length || raw.length === NEW_WIDGET_NAMES_V147.length)) {
    // v1.4.3–v1.4.6 (49 widgets, incl. fps) / v1.4.7 (48 widgets, no fps)
    // -> v1.4.8 (50 widgets, run_list removed, 3 inline perf switches added).
    const layout = raw.length === NEW_WIDGET_NAMES_V146.length ? NEW_WIDGET_NAMES_V146 : NEW_WIDGET_NAMES_V147;
    const named = {};
    layout.forEach((n, i) => { if (i < raw.length) named[n] = raw[i]; });
    const values = normalizeV148Values(NEW_WIDGET_NAMES.map((n) =>
      (n === "studio" && named.studio === undefined ? (named.plan || "{}") : named[n])));
    const vnamed = {};
    NEW_WIDGET_NAMES.forEach((n, i) => { vnamed[n] = values[i]; });
    out.widgets_values = values;
    out.widgets_values_named = vnamed;
    changed = true;
  } else if (info.widgets_values_named && typeof info.widgets_values_named === "object" &&
             typeof info.widgets_values_named.run_mode === "string") {
    // 已按名保存的旧版工作流（例如 v1.4.7 的 widgets_values_named）按名迁移。
    const named = info.widgets_values_named;
    const values = normalizeV148Values(NEW_WIDGET_NAMES.map((n) =>
      (n === "studio" && named.studio === undefined ? (named.plan || "{}") : named[n])));
    const vnamed = {};
    NEW_WIDGET_NAMES.forEach((n, i) => { vnamed[n] = values[i]; });
    out.widgets_values = values;
    out.widgets_values_named = vnamed;
    changed = true;
  } else if (raw && isNewWidgets(raw) && raw.length < NEW_WIDGET_NAMES.length) {
    const values = normalizeV148Values(noSwitchToNew(raw));
    const named = {};
    NEW_WIDGET_NAMES.forEach((n, i) => { named[n] = values[i]; });
    out.widgets_values = values;
    out.widgets_values_named = named;
    changed = true;
  }
  if (typeof out.title === "string" && LEGACY_TITLE_RE.test(out.title.trim())) {
    delete out.title;
    changed = true;
  }
  return changed ? out : info;
}

// v1.4.6 及以前保存的工作流有 5 个输出（frames/sound/fps/frame_total/report）；
// v1.4.7 移除 fps 输出后只剩 4 个（images/audio/frame_total/report）。
// 载入旧工作流时把 report 连线从第 4 槽重映射到第 3 槽，并清掉失效的 fps 连线。
function fixLegacyOutputs(node) {
  if (!Array.isArray(node.outputs) || node.outputs.length <= 4) return;
  const g = node.graph;
  const names = ["images", "audio", "frame_total", "report"];
  const types = ["IMAGE", "AUDIO", "INT", "STRING"];
  const kept = [];
  if (g && g.links) {
    for (const l of Object.values(g.links)) {
      if (String(l.origin_id) !== String(node.id)) continue;
      if (l.origin_slot === 4) {
        l.origin_slot = 3;
        kept.push(l);
      } else if (l.origin_slot === 0 || l.origin_slot === 1) {
        kept.push(l);
      } else {
        try { g.removeLink(l.id); } catch (e) { /* ignore */ }
      }
    }
  }
  node.outputs = names.map((name, i) => Object.assign({}, node.outputs[i] || {}, {
    name, type: types[i],
    links: kept.filter((l) => l.origin_slot === i).map((l) => l.id),
  }));
}

// ============================================================ v1.5.0 runtime
// 1) 预览事件桥：后端通过 PromptServer 广播 xq_h3_preview 事件（payload.node_id = 节点 id），
//    这里按节点 id 找到对应节点的预览面板并转交。
try {
  api.addEventListener("xq_h3_preview", (e) => {
    const d = e && e.detail;
    if (!d || typeof d !== "object") return;
    const id = String(d.node_id == null ? "" : d.node_id);
    const nodes = (app && app.graph && app.graph._nodes) || [];
    for (const n of nodes) {
      if (!n || !n.__xqPreview) continue;
      if (String(n.id) === id) {
        try { n.__xqPreview.onEvent(d); } catch (err) { console.warn("[XingQi] preview event failed", err); }
      }
    }
  });
} catch (e) {
  console.warn("[XingQi] preview bridge failed", e);
}

// 2) 真·分段生成：拦截运行按钮触发的 app.queuePrompt，把「一次提交跑完全部镜头」
//    拆成「每镜单独排队一次」→ ComfyUI 逐条执行：每镜一条独立进度条，跑完一镜由后端
//    卸载模型释放显存，再跑下一镜；最后一镜完成后自动拼接输出成片。
function xqToast(detail, severity, summary) {
  try {
    const t = app && app.extensionManager && app.extensionManager.toast;
    if (t && typeof t.add === "function") {
      t.add({ severity: severity || "info", summary: summary || "星启瀚途 · 分段生成", detail: String(detail || ""), life: 5000 });
      return;
    }
  } catch (e) { /* ignore */ }
  try { console.log("[XingQi]", summary || "", detail); } catch (e) { /* ignore */ }
}

function xqBuildSegmentJobs() {
  const nodes = (app && app.graph && app.graph._nodes) || [];
  const infos = [];
  for (const n of nodes) {
    if (!n || n.type !== NODE_TYPE) continue;
    if (n.mode === 2 || n.mode === 4) continue;           // 已静音 / 已绕过：不参与
    const ws = n.widgets || [];
    const rm = ws.find((w) => w && w.name === "run_mode");
    const pw = ws.find((w) => w && w.name === "plan");
    if (!rm || !pw) continue;
    let shots = 1;
    try {
      const raw = typeof pw.value === "string" ? JSON.parse(pw.value) : pw.value;
      const segs = raw && Array.isArray(raw.segments) ? raw.segments : [];
      shots = Math.max(1, segs.length);
    } catch (e) { shots = 1; }
    infos.push({ node: n, segment: codeOf(rm.value) === "segment", shots });
  }
  if (!infos.length) return null;
  const segNodes = infos.filter((i) => i.segment);
  if (!segNodes.length) return null;
  const rounds = segNodes.reduce((a, i) => Math.max(a, i.shots), 0);
  if (rounds <= 1) return null;                          // 只有一镜：无需拆分，走原生单次排队
  const jobs = [];
  for (let r = 1; r <= rounds; r++) {
    const map = {};
    for (const it of infos) {
      const id = String(it.node.id);
      if (it.segment) {
        if (r <= it.shots) map[id] = { shot: r, final: r === it.shots };
        else map[id] = { skip: true };                   // 该节点已跑完：本次只拼接缓存
      } else {
        map[id] = r === 1 ? null : { skip: true };       // 非分段节点只在第 1 轮真正生成
      }
    }
    jobs.push(map);
  }
  return jobs;
}

// v1.5.1：只保留「目标节点 + 它的全部上游」的 prompt（丢掉下游输出节点）
function xqPruneToDirector(output, directorIds) {
  const keep = new Set();
  const stack = (directorIds || []).map(String);
  while (stack.length) {
    const id = stack.pop();
    if (keep.has(id) || !output[id]) continue;
    keep.add(id);
    const inputs = output[id].inputs || {};
    for (const v of Object.values(inputs)) {
      if (Array.isArray(v) && v.length === 2 && typeof v[0] === "string" && typeof v[1] === "number" && output[v[0]]) {
        stack.push(v[0]);
      }
    }
  }
  const out = {};
  for (const id of keep) out[id] = output[id];
  return out;
}

async function xqSubmitSegmentJobs(jobs, number) {
  const graphData = await app.graphToPrompt();           // { output, workflow }
  const base = graphData.output;
  const workflow = graphData.workflow;
  const submitted = [];
  for (const jobMap of jobs) {
    const output = JSON.parse(JSON.stringify(base));
    const workerIds = [];                                 // 本轮只生成中间镜头（非 final）的分段节点
    let hasFinal = false;
    let hasPlain = false;                                 // 本轮需要走完整工作流的非分段节点
    for (const [id, job] of Object.entries(jobMap)) {
      if (!job) { hasPlain = true; continue; }
      if (job.skip) continue;
      if (job.final) hasFinal = true; else workerIds.push(String(id));
      const item = output[id];
      if (!item || !item.inputs) continue;
      let raw = null;
      try { raw = typeof item.inputs.plan === "string" ? JSON.parse(item.inputs.plan) : null; } catch (e) { raw = null; }
      if (!raw || typeof raw !== "object") continue;
      raw._job = { shot: job.shot, final: !!job.final };
      item.inputs.plan = JSON.stringify(raw);
    }
    // v1.5.1：中间镜头（非 final）不接下游 —— 精简 prompt 到「Director + 上游」，并用
    // 内部静默过渡节点吸收输出；这样「合并为视频」等下游节点只在最后一镜执行一次，
    // 收到的就是已经拼接好的完整成片（不会出现半成品 / 单镜视频）。
    let outToSubmit = output;
    if (workerIds.length && !hasFinal && !hasPlain) {
      const pruned = xqPruneToDirector(output, workerIds);
      for (const id of workerIds) {
        pruned["__xq_sink_" + id] = {
          class_type: "XingQi-H3-SegmentSink",
          _meta: { title: "XingQi 内部分段过渡" },
          inputs: { images: [id, 0], audio: [id, 1] },
        };
      }
      outToSubmit = pruned;
    }
    try {
      const res = await api.queuePrompt(number, { output: outToSubmit, workflow }, {});
      // v1.5.5：把分段轮次注册回前端 executionStore。直接 api.queuePrompt 绕过了
      // 原始排队流程，前端 activeJobId 不会指向这些轮次，executed 输出不派发给
      // 节点（VHS 预览空白）。这里 best-effort 注册任务归属并把 activeJob 指向
      // 最新一轮——分段轮次逐条执行，最后一镜（带「合并为视频」）必然是 activeJob，
      // 其成片输出会走原生派发链路显示到节点里。失败也不影响（有手动派发兜底）。
      try { xqRegisterSegmentJob(res && res.prompt_id); } catch (e) { /* ignore */ }
      submitted.push(res);
    } catch (err) {
      console.error("[XingQi] 分段提交失败", err);
      xqToast("第 " + (submitted.length + 1) + " 次提交失败：" + (err && err.message ? err.message : err), "error");
      break;
    }
  }
  if (submitted.length) {
    xqToast("已按镜头依次排队 " + submitted.length + " 次：每镜一条独立进度条、镜间释放显存；中间镜头不触发下游，最后一镜拼接完成后自动送往「合并为视频」。", "success");
  }
  return submitted;
}

// 一轮任务结束（成功 / 失败 / 中断）后清掉所有节点左上角的红色计数
function xqClearAllRunStates() {
  try {
    for (const n of ((app && app.graph && app.graph._nodes) || [])) {
      if (n && n.__xqRun && n.__xqRun.active) { n.__xqRun.active = false; n.__xqRun.step = 0; n.__xqRun.total = 0; }
    }
    if (app && app.canvas) app.canvas.setDirty(true, true);
  } catch (e) { /* ignore */ }
}
for (const evtName of ["execution_success", "execution_error", "execution_interrupted"]) {
  try { api.addEventListener(evtName, () => xqClearAllRunStates()); } catch (e) { /* ignore */ }
}

// v1.5.4：按用户要求移除节点左上角的运行耗时徽章（v1.5.2/v1.5.3 的计时显示）——
// 徽章挡住了节点图标与名称。原生 LGraphBadge 耗时方案整体下线，不再占用
// node.badges / onDrawTitle 通道；原生时长可在顶栏「活动任务 → Time elapsed」查看。

// v1.5.2：成片送达确认监听 —— 「合并为视频」(VHS_VideoCombine) 执行完会通过
// executed 事件携带真实输出（output.gifs，含成片文件名）。注意新版前端不再把
// executed 输出写入 app.nodeOutputs（分段模式下实测为空），所以这里直接从
// executed 事件读；全部生成完成后把成片文件名回填到预览面板，方便核验
// "是否真的传输到了「合并为视频」"。
// v1.5.4：长视频时 VHS 可能不产出预览 gifs（executed 里 gifs 为空），导致
// 误报「没有读到成片输出」。此时改从 /history 查询 VHS 节点的真实 outputs
// （mp4 落盘记录）确认送达，只有 history 里也确实没有输出才提示异常。
// v1.5.5：修复「合并为视频节点在分段模式下不显示视频」。根因（前端源码实测）：
// 新前端只在 prompt_id === activeJobId 时才把 executed 输出派发给节点
// （app.ts executed 监听 → setNodeOutputsByExecutionId + node.onExecuted），
// 而 activeJobId 由原始排队流程设置；分段模式直接 api.queuePrompt 绕过了该
// 流程，输出永远无法到达 VHS 节点 → 预览区空白（成片文件本身一直真实落盘）。
// 双保险：A) 在 executed 监听里手动把成片派发给 VHS 节点（onExecuted →
// updateParameters → videoEl.src=/view），保证节点一定显示成片；
// B) 每轮提交后把任务注册回前端 executionStore（xqRegisterSegmentJob），
// 恢复原生派发链路。
function xqInstallVhsConfirm() {
  if (app.__xqVhsConfirmInstalled) return;
  app.__xqVhsConfirmInstalled = true;
  let vhsGif = null;
  const directorNode = () => (app.graph._nodes || []).find((n) => (n.type || "") === "XingQiHanTu-Director");
  api.addEventListener("executed", (ev) => {
    try {
      const vhs = (app.graph._nodes || []).find((n) => n.type === "VHS_VideoCombine");
      if (!vhs || String(ev.detail && ev.detail.node) !== String(vhs.id)) return;
      const gifs = (ev.detail && ev.detail.output && ev.detail.output.gifs) || null;
      if (Array.isArray(gifs) && gifs.length) {
        vhsGif = gifs[gifs.length - 1];
        // v1.5.5：把成片手动派发给 VHS 节点（前端 activeJobId 校验在分段模式下
        // 永远失败，原生派发不生效）。onExecuted → updateParameters → videoEl.src
        // 直接指向 /view 输出，「合并为视频」节点内立即出现成片预览。
        try {
          if (typeof vhs.onExecuted === "function") vhs.onExecuted({ gifs: [vhsGif] });
          app.nodeOutputs = app.nodeOutputs || {};
          app.nodeOutputs[String(vhs.id)] = { gifs: [vhsGif] };
          if (typeof vhs.setDirtyCanvas === "function") vhs.setDirtyCanvas(true, false);
        } catch (e2) { /* ignore */ }
      }
    } catch (e) { /* ignore */ }
  });
  // v1.5.4：从 history 里找 VHS 节点真实落盘的成片文件（兼容 gifs / videos / images）
  async function xqVhsRealOutput(promptId, vhsId) {
    const bases = ["/api/history/", "/history/"];
    for (const base of bases) {
      try {
        const r = await fetch(base + String(promptId || ""), { cache: "no-store" });
        if (!r.ok) continue;
        const j = await r.json();
        const item = j && j[String(vhsId)];
        const outs = (item && item.outputs) || {};
        for (const v of Object.values(outs)) {
          const g = (v && (v.gifs || v.videos || v.images)) || null;
          if (Array.isArray(g) && g.length) {
            const last = g[g.length - 1];
            if (last && last.filename) return [last.subfolder, last.filename].filter(Boolean).join("/");
          }
        }
      } catch (e) { /* try next */ }
    }
    return null;
  }
  api.addEventListener("execution_success", (ev) => {
    // executed 在 execution_success 之前到达，再延迟一拍保证稳定
    setTimeout(async () => {
      try {
        const node = directorNode();
        const vhs = (app.graph._nodes || []).find((n) => n.type === "VHS_VideoCombine");
        let name = null;
        if (vhsGif) {
          name = [vhsGif.subfolder, vhsGif.filename].filter(Boolean).join("/");
        } else if (vhs) {
          name = await xqVhsRealOutput(ev && ev.detail && ev.detail.prompt_id, vhs.id);
        }
        if (!node || !node.__xqPreview || typeof node.__xqPreview.vhsDone !== "function") { vhsGif = null; return; }
        node.__xqPreview.vhsDone(name || "（本次没有读到「合并为视频」的成片输出，请检查该节点是否执行、缓存是否复用）");
        vhsGif = null;
      } catch (e) { /* ignore */ }
    }, 600);
  });
}

// v1.5.5：把分段轮次任务注册回前端 executionStore（best-effort，失败静默）。
// 新前端的 pinia store 可以从 app.extensionManager（workspaceStore 实例）拿到
// $pinia；executionStore 暴露 registerJobOwner(id, workflow) 与 setActiveJob(id)。
function xqRegisterSegmentJob(promptId) {
  try {
    if (!promptId || typeof app === "undefined" || !app) return false;
    let pinia = null;
    try { pinia = app.extensionManager && app.extensionManager.$pinia; } catch (e) {}
    if (!pinia) {
      const el = document.querySelector("#vue-app") || document.querySelector("[data-v-app]");
      const vapp = el && el.__vue_app__;
      const gp = vapp && ((vapp.config && vapp.config.globalProperties) || (vapp._context && vapp._context.config && vapp._context.config.globalProperties));
      pinia = gp && gp.$pinia;
    }
    const stores = pinia && pinia._s;
    if (!stores || typeof stores.get !== "function") return false;
    const exec = stores.get("executionStore");
    if (!exec || typeof exec.registerJobOwner !== "function") return false;
    const wfStore = stores.get("workflowStore");
    const wf = wfStore && (wfStore.activeWorkflow || wfStore.activeWorkflowOrNull) || null;
    if (!wf) return false;
    exec.registerJobOwner(String(promptId), wf);
    if (typeof exec.setActiveJob === "function") exec.setActiveJob(String(promptId));
    console.info("[XingQi] segment job registered to frontend store:", String(promptId));
    return true;
  } catch (e) { return false; }
}

function xqInstallSegmentQueue() {
  if (!app || app.__xqSegQueueInstalled) return;
  app.__xqSegQueueInstalled = true;
  const orig = app.queuePrompt.bind(app);
  app.__xqOrigQueuePrompt = orig;
  app.queuePrompt = async function (number, batchCount, options) {
    let jobs = null;
    try { jobs = xqBuildSegmentJobs(); } catch (e) { console.warn("[XingQi] 分段任务解析失败，按原方式排队", e); jobs = null; }
    if (!jobs) return orig(number, batchCount, options);
    return xqSubmitSegmentJobs(jobs, number);
  };
}

app.registerExtension({
  name: "XingQi.H3.Studio",
  setup() {
    try { xqInstallSegmentQueue(); } catch (e) { console.warn("[XingQi] segment queue patch failed", e); }
    try { xqInstallVhsConfirm(); } catch (e) { console.warn("[XingQi] vhs confirm failed", e); }
  },
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_TYPE) return;
    const origConfigure = nodeType.prototype.configure;
    nodeType.prototype.configure = function (info) {
      const fixed = migrateLegacyInfo(info);
      const r = origConfigure ? origConfigure.call(this, fixed) : undefined;
      try { fixLegacyOutputs(this); } catch (e) { /* ignore */ }
      try { installTitleLogo(this); } catch (e) { /* ignore */ }
      return r;
    };
    const origCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = origCreated ? origCreated.apply(this, arguments) : undefined;
      try {
        setupStudio(this);
        installTitleLogo(this);
        if (this.size) {
          this.size[0] = Math.max(this.size[0] || 980, 980);
          this.size[1] = Math.max(this.size[1] || 2180, 2180);
        }
      } catch (e) {
        console.error("[XingQi] studio setup failed", e);
      }
      return r;
    };
  },
});
