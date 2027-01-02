# XingQiHanTu-Director

[简体中文](README_ZH.md) ｜ **English** ｜ **v1.6.2**

📘 **[English Tutorial (HTML, illustrated)](docs/tutorials/en/index.html)** ｜ 🌐 **[中文教程](docs/tutorials/zh/index.html)** ｜ 🧩 **[5 example workflows](example_workflows/README.md)** ｜ 🏠 [Tutorial home](docs/index.html)

> One **all-in-one** ComfyUI node that covers the whole MiniMax H3 pipeline: shot planning → generation → continuation → segmented generation → automatic stitching → decode &amp; output.
> UNET / CLIP / video VAE / audio VAE loading and video / audio decoding are built in: plan your shots, hit Run, and wire the outputs to a single “Video Combine” node to get a finished clip with sound.

![The whole node (v1.6.2, Text-to-Video mode)](docs/images/overview.png)

---

## What's new in v1.6.2

- **Drop a new file onto a filled slot to replace its material directly (all 5 modes)**: reference images / videos / audio, shared materials, Image-to-Video reference image, First-Last Frame first / last frames, and the Character Swap source video — no need to click ✕ first. While dragging over a filled slot it turns green and shows “松开替换” (release to replace); releasing uploads and swaps the material in place. Dropping the wrong type (e.g. audio onto an image slot) shows a message and leaves the old material untouched.
- Dropping onto an empty slot still adds a new item; click-to-upload, ✕ delete, count limits and the 15-second checks are unchanged.
- **All 5 example workflows (summary folder and repo `example_workflows/`) updated**: the Note node on the left is rewritten for v1.6.2 — what the mode does, all current parameters, every widget explained, material slots and drag-to-replace usage, step-by-step instructions and tips.

---

## What's new in v1.6.1

- **Fixed the Character Swap export error at “Video Combine”**: when the source video has no audio track (e.g. `AnimateDiff_00007.mp4`) and the audio policy is “keep source audio”, the run no longer fails; it falls back to model-generated audio automatically, delivers the clip to “Video Combine”, and marks the fallback with a ⚠ line in the `report` output.
- **Run failures always reach the ComfyUI log**: every plan / weave / media error is written as `[ERROR] [XingQiHanTu-Director] 运行失败：…` to the ComfyUI console and log file, echoed to stdout, and shown in the node preview panel — no more “error dialog with nothing in the log panel”.
- **Character Swap “duration” is now “替换区间 X 秒 到 Y 秒” (replace range, seconds) + a “完整视频替换” (replace whole video) checkbox** — only for Character Swap; the other four modes keep “时长(秒)”:
  - 0 to 0 = replace the whole source video; 0 to 5 = only the first 5 s; 6 to 10 = only seconds 6–10, and so on;
  - ticking “完整视频替换” zeroes and greys out both inputs (same as 0 to 0); output shot length = range length (front-end panel and back-end `_source_window` share the same rules);
  - a single run supports up to 15.5 s; longer whole videos prompt you to untick and replace in X-to-Y segments.
- **Every mode's parameters line up with the 5 official workflows item by item** (including bypassed / ignored parameters):
  - “运行后操作” `control_after_generate`: all 5 official workflows (RandomNoise) use `randomize`; presets and new-node defaults now use `randomize` again (no longer forced to `fixed`);
  - the three inline switches (low-VRAM attention / FFN chunks / FFN seq threshold) now default to **off** (the extra nodes are bypassed in the 4 base workflows and absent from the Character Swap advanced workflow); values stay at `8 / 8 / 1024`;
  - sparse logging `sparse_verbose`: on for the 4 base workflows, off for Character Swap; attention backend, all 7 block-sparse parameters, Sigma Shift 12&3 or 3&3 and aspect / resolution all switch together with the mode.
- **About the old “起 / 止” (start / end) fields**: they were the legacy source-clip controls (`起` = start second, `止` = end second, 0 = auto = shot length). They are superseded by the shot-row “替换区间 X 秒 到 Y 秒” controls; the Character Swap panel no longer shows a separate start / end pair.
- **Character Swap 0–4 s run (audio-less source `AnimateDiff_00007.mp4`, audio = keep source audio)**: no error; 96 frames / 4.00 s / h264 + AAC 32 kHz stereo, delivered to “Video Combine”, `report` contains the fallback warning.
- All 5 example workflows, Note nodes, Chinese / English tutorials and screenshots updated to v1.6.1.

---

## What's new in v1.6.0

- **Per-mode presets identical to the 5 official workflows**: change `模式` (Mode) at the bottom of the node and every parameter resets to that mode's official workflow defaults — the 4 models, 3 LoRA slots with weights (in chain order), steps / CFG / sampler / scheduler / custom sigmas, sparse start, Sigma Shift, resolution &amp; aspect, low-VRAM and FFN switches, and the default shot length. Manual edits after switching are kept until you switch mode again; when loading old workflows, values still at old defaults (never edited) get the current mode's preset automatically, while customized workflows stay untouched. A new node starts with the Text-to-Video workflow defaults.

  | Mode | UNET | LoRA (chain order) | Sampling | Sparse start · Shift | Aspect · default length |
  |---|---|---|---|---|---|
  | Text-to-Video `text_only` | `minimax_h3_fl2va_pruned_int8_convrot` | `pika_h3_flex_fl2va_v1_bf16` ×0.75 → `minimaxh3-MysticXXX_去油腻-V4` ×0.75 | 6 steps · euler · simple · pika 6-step table | 0.2 · 12/3 | 16:9 · 0.8 (1216×672) · 10s |
  | Image-to-Video `first_frame` | `minimax_h3_fl2va_pruned_int8_convrot` | `pika_h3_flex_fl2va_v1_bf16` ×1.0 → `minimax20H3电影质感.K7KT` ×0.75 | 6 steps · lcm · simple · pika 6-step table | 0.2 · 12/3 | 16:9 · 0.4 (864×480) · 5s |
  | First-Last Frame `first_last` | `minimax_h3_fl2va_pruned_int8_convrot` | `pika_h3_flex_fl2va_v1_bf16` ×0.75 → `minimax20H3电影质感.K7KT` ×0.75 | 6 steps · lcm · simple · pika 6-step table | 0.2 · 12/3 | 16:9 · 0.4 (864×480) · 5s |
  | Multi-Reference `subject_ref` | `minimax_h3_ref2va_pruned_int8_convrot` | `pika_h3_flex_ref2va_v1_bf16` ×1.0 → `minimax_h3Motion_Repair动态修复` ×0.2 | 6 steps · lcm · simple · pika 6-step table | 0.2 · 12/3 | 9:16 · 0.4 (480×864) · 5s |
  | Character Swap `subject_video_rewrite` | `minimax_h3_ref2va_viggle_pruned_int8_convrot` | `minimax_h3_character_swap_v1.5(角色替换)` ×1.0 → `minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16` ×0.91 | 8 steps · euler · beta · sigmas empty | 0.0 · 3/3 | 9:16 · 0.8 (672×1216) · 5s |

  CLIP is always `qwen3vl_32b_minimax_h3_nvfp4_awq`, video VAE `minimax_h3_video_vae_int8_convrot`, audio VAE `minimax_h3_audio_vae_fp32`; the low-VRAM attention / FFN chunks / FFN seq threshold switches are all off (those extra nodes are bypassed in the base workflows and absent from Character Swap; the values stay 8 / 8 / 1024); “运行后操作” (control after generate) is `randomize` across all five workflows.

- **Drag &amp; drop upload on every slot**: reference images / videos / audios, shared reference assets, the image-to-video reference image, first / last frames and the character-swap source video all accept click-to-upload and drop-a-file upload; slots highlight green while hovered, wrong file types (e.g. audio onto an image slot) are rejected with a clear message, as are count-limit overflows and anything longer than 15 s.

  ![Drag hover highlight](docs/images/drag-hover.png)

- **Character Swap integrates the official “Character Swap (controllable duration) Advanced” workflow**: the source video's own audio becomes the reference audio paired with `<Video 1>` (`ref_video_audio_1`); the source duration aligns to the 17k+5 frame grid; the preset uses the advanced-workflow base model `ref2va_viggle_pruned_int8_convrot`, `beta / euler / 8 steps`, `BlockSparseAttention(sol-attn)` and `Sigma Shift 3/3`.

- **All five modes measured at 10 seconds** (RTX 4080 32 GB, ComfyUI 0.50.0): every clip really reached the “Video Combine” node and was written to disk — 240 frames / 10.00 s / 32 kHz stereo.

  | Mode | Output | Time | Result |
  |---|---|---|---|
  | Text-to-Video | 1216×672 | 196.4s | Red-lantern porch scene matches the prompt; LoRAs matched 208/208 and 104/104 keys |
  | Image-to-Video | 864×480 | 200.7s | First frame matches the reference image; lantern sways, camera pushes in |
  | First-Last Frame | 864×480 | 106.0s | Opens on the first frame, converges to the last frame |
  | Multi-Reference | 480×864 | 153.6s | Character matches the reference image |
  | Character Swap (official advanced scene) | 672×1216 | 581.7s | Woman in red → purple-haired character; camera / pose / scene preserved |

  ![Character Swap comparison (top: source video, bottom: Director output)](docs/images/role-replace-compare.png)

- **All 5 example workflows updated**: parameters equal the mode preset, shot length equals the default; the Note node on the left is rewritten for v1.6.0 (every widget explained + material slots + how to use that mode).

---

## Install &amp; requirements

| Method | Steps |
|---|---|
| ComfyUI Manager (recommended) | Install from Git URL → `https://github.com/xingqihantu/XingQiHanTu-Director` → restart ComfyUI, hard-refresh with `Ctrl + F5` |
| Comfy Registry | `comfy node install xingqihantu-director` |
| Manual | Put the repo under `ComfyUI/custom_nodes/XingQiHanTu-Director/` and restart ComfyUI |

- No extra pip dependencies (only torch / numpy / Pillow / PyAV shipped with ComfyUI).
- Requires a ComfyUI with the official MiniMax H3 nodes (`comfy_extras/nodes_minimax_h3.py`); tested on ComfyUI 0.50.0.
- Model placement: UNET → `models/diffusion_models/`, CLIP → `models/text_encoders/`, video &amp; audio VAE → `models/vae/`, LoRA → `models/loras/`; optional preview decoder `models/vae_approx/taeh3_full.safetensors`.

## The five modes at a glance

| Mode | You provide | What you get | Example workflow |
|---|---|---|---|
| `text_only` Text-to-Video | prompt only | a clip with sound from text | [`星启瀚途Director-文生视频.json`](example_workflows/星启瀚途Director-文生视频.json) |
| `first_frame` Image-to-Video | a single reference image (`<Picture 1>`) | motion starting from that image | [`星启瀚途Director-图生视频.json`](example_workflows/星启瀚途Director-图生视频.json) |
| `first_last` First-Last Frame | first and/or last frame (`<Picture 1>` / `<Picture 2>`) | starts at the first frame, ends on the last | [`星启瀚途Director-首尾帧视频.json`](example_workflows/星启瀚途Director-首尾帧视频.json) |
| `subject_ref` Multi-Reference | up to 9 images, 3 videos, 3 audios | consistent character / style / motion / voice | [`星启瀚途Director-多参视频.json`](example_workflows/星启瀚途Director-多参视频.json) |
| `subject_video_rewrite` Character Swap | source video `<Video 1>` + character image `<Picture 1>` | keeps camera &amp; motion, swaps the person | [`星启瀚途Director-角色替换.json`](example_workflows/星启瀚途Director-角色替换.json) |

## Quick start (30 seconds)

1. Add **XingQiHanTu-Director** and choose `模式` (Mode) at the bottom — models, LoRAs, sampling, aspect / resolution and default shot length are configured automatically for that official workflow.
2. Check aspect / resolution in the panel toolbar; upload materials for the mode (click a slot or drop files onto it).
3. Write shot 1's prompt (type `@` to list uploaded materials and insert `<Picture N>` / `<Video N>` / `<Audio N>`). Default duration follows the mode preset (0.2–15 s; above 15 snaps to 15).
4. Wire `images → 合并为视频 (VHS_VideoCombine).images`, `audio → 合并为视频.audio`; set `frame_rate` = 24 on Video Combine.
5. Click Run. The clip arrives in the “Video Combine” node and is saved under `output/xq_director/`; the live-preview panel at the bottom of the node shows sampling progress and `report` gives a Chinese run report.

> Fastest route: drag any JSON from [`example_workflows/`](example_workflows/README.md) onto the canvas, copy `assets/` into `input/`, and run.

## Documentation

| Document | Contents |
|---|---|
| [**English Tutorial (HTML, illustrated)**](docs/tutorials/en/index.html) | All five modes step by step, every widget explained, drag &amp; drop upload, preset comparison, example workflows, measured results and troubleshooting — with v1.6.2 screenshots |
| [**中文教程**](docs/tutorials/zh/index.html) | The same illustrated tutorial in Chinese |
| [Tutorial home](docs/index.html) | Language landing page (中文教程 / English Tutorial) |
| [Example workflows guide](example_workflows/README.md) | Materials for the 5 workflows, how to swap model file names, common edits |

## Troubleshooting

| Symptom | Fix |
|---|---|
| Node missing / UI looks old | Restart ComfyUI and hard-refresh with `Ctrl + F5` |
| `clip input is invalid` or garbled output | `clip_name` must be the Qwen3-VL text encoder for H3 (loaded as minimax type internally) |
| Multi-Reference / Character Swap wrong or errors | `unet_name` must be `ref2va` (viggle build for Character Swap); switching mode sets it automatically |
| Report says “no LoRA loaded” | Check “LoRA 槽位状态” on the report's first line: switch off, model `none` or weight 0 all mean no load |
| Out of memory / stuck on multi-shot runs | Switch `生成方式` (Run mode) to `分段生成` (Segmented) or lower the resolution tier |
| Changed model / LoRA but result is stale | Change `cache_name` or delete `output/xingqi_h3_cache/<tag>_<node id>/` |
| Character Swap blends poorly (ghost) | Use the official six-part prompt; keep LoRA order character_swap → turbo_8step; source ≤15 s with audio |

## License

Plugin code is MIT licensed (see [`LICENSE`](LICENSE)). MiniMax H3 model weights follow their own community license, which the plugin license does not cover.
