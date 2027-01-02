# 示例工作流 · 5 套（v1.6.2 · 全部实测通过）

这里按插件的 **5 种编排模式** 各放一套工作流，全部是 **ComfyUI 网页界面格式（UI 格式）JSON**，直接拖进 ComfyUI 画布就能打开、修改、运行。每套工作流左边都有一个 **「注释」节点**，已重写为 v1.6.2 说明：本模式的作用、当前全部参数、每个控件的逐项解释、素材窗口与拖拽上传（已有素材的窗口可直接拖新素材上去替换，悬停显示「松开替换」）、使用步骤、要点。

- 图解版教程：[**中文教程**](../docs/tutorials/zh/index.html) ｜ [**English Tutorial**](../docs/tutorials/en/index.html)
- 实测环境：ComfyUI 0.50.0 + 真实 MiniMax H3 权重 + RTX 4080 32GB。

**工作流结构**：`注释` → `XingQiHanTu-Director`（一体式节点：UNET / CLIP / 视频 VAE / 音频 VAE 加载与视频 / 音频解码全部内置）→ `合并为视频（VHS_VideoCombine）`；主节点的 `report` 接 `预览任意（运行报告）`。不需要外接加载器或 VAE 解码节点。

**参数规则**：切到对应「模式」时，节点参数自动等于该模式官方工作流预设——本目录的 5 套 JSON 已按预设逐项设置好。另：上传窗口都支持点击上传与拖拽上传；窗口里已有素材时，直接把新素材拖到该窗口上松开即可替换原素材（无需先删除）。

| 文件 | 模式（mode） | UNET | 镜头 / 默认时长 | 用到的素材 | 种子 / 缓存标签 | 实测成片（10 秒） |
|---|---|---|---|---|---|---|
| `星启瀚途Director-文生视频.json` | `text_only` 文生视频 | `fl2va_pruned_int8_convrot` | 1 镜 × 10 秒 | 无 | 1101 / `wf_text_only` | 1216×672 · 240 帧 / 10.00s · 196.4s |
| `星启瀚途Director-图生视频.json` | `first_frame` 图生视频 | `fl2va_pruned_int8_convrot` | 1 镜 × 5 秒（单张参考图） | `xingqi_h3/test_first.jpg` | 1102 / `wf_first_frame` | 864×480 · 240 帧 / 10.00s（时长改成 10 秒）· 200.7s |
| `星启瀚途Director-首尾帧视频.json` | `first_last` 首尾帧视频 | `fl2va_pruned_int8_convrot` | 1 镜 × 5 秒 | `test_first.jpg` + `test_last.jpg` | 1103 / `wf_first_last` | 864×480 · 240 帧 / 10.00s（时长改成 10 秒）· 106.0s |
| `星启瀚途Director-多参视频.json` | `subject_ref` 多参视频 | `ref2va_pruned_int8_convrot` | 1 镜 × 5 秒 | `合欢宗女弟子1.png`（公共参考图） | 1104 / `wf_subject_ref` | 480×864 · 240 帧 / 10.00s（时长改成 10 秒）· 153.6s |
| `星启瀚途Director-角色替换.json` | `subject_video_rewrite` 角色替换 | `ref2va_viggle_pruned_int8_convrot` | 1 镜 × 4 秒（替换区间 0.3 秒 到 4.3 秒，保留源视频原声） | `xingqi_h3/src_test.mp4` + `合欢宗女弟子1.png` | 1105 / `wf_subject_video_rewrite` | 672×1216 · 240 帧 / 10.00s · 官方进阶版场景 581.7s；另实测无音轨源视频 0~4 秒：96 帧 / 4.00s（182.7s） |

各模式预设参数（模型 / LoRA 顺序与强度 / 采样 / 画幅）见 [中文教程第 7 节](../docs/tutorials/zh/index.html#s7) 或 [English Tutorial §7](../docs/tutorials/en/index.html#s7)。

## 怎么用（3 步）

1. **放素材**：把 `assets/` 里的内容**原样复制到 `ComfyUI/input/` 下**（保持目录结构）：

```
ComfyUI/input/
├── 合欢宗女弟子1.png          ← 复制自 example_workflows/assets/合欢宗女弟子1.png
└── xingqi_h3/
    ├── test_first.jpg         ← 复制自 example_workflows/assets/xingqi_h3/test_first.jpg
    ├── test_last.jpg          ← 复制自 example_workflows/assets/xingqi_h3/test_last.jpg
    └── src_test.mp4           ← 复制自 example_workflows/assets/xingqi_h3/src_test.mp4
```

2. **加载工作流**：把 JSON 文件直接拖进 ComfyUI 画布（或菜单「工作流 → 打开」）。载入后就是排好的样子：注释 → XingQiHanTu-Director → 合并为视频（自带保存输出）+ 预览任意。
3. **确认模型文件名**：4 个内置模型下拉 + 2 条 LoRA 用的是本机实测文件名（`qwen3vl_32b_minimax_h3_nvfp4_awq` / `minimax_h3_video_vae_int8_convrot` / `minimax_h3_audio_vae_fp32` 等）；如果你机器上的文件名不同，在对应下拉里选一次即可。然后点「运行」。

## assets 素材说明

| 文件 | 说明 |
|---|---|
| `assets/合欢宗女弟子1.png` | 多参视频 / 角色替换用的角色参考图（对应提示词里的 `<Picture 1>`） |
| `assets/xingqi_h3/test_first.jpg` | 首帧测试图（红灯笼木廊） |
| `assets/xingqi_h3/test_last.jpg` | 尾帧测试图（镜头推近后的红灯笼木廊） |
| `assets/xingqi_h3/src_test.mp4` | 角色替换用的源视频片段：960×540、4.6 秒、含原声（示例的替换区间 0.3 秒 到 4.3 秒正好落在里面） |

## 每套工作流在演示什么

- **文生视频**（`text_only`）：只写提示词，1 镜 10 秒、16:9 ｜ 0.8（1216×672）；UNET `fl2va`，LoRA `pika_h3_flex_fl2va_v1_bf16 ×0.75` → `minimaxh3-MysticXXX_去油腻-V4 ×0.75`，6 步 euler + pika 6 步表。
- **图生视频**（`first_frame`）：单张「参考图」窗口上传 `xingqi_h3/test_first.jpg`，提示词用 `<Picture 1>` 指代；16:9 ｜ 0.4（864×480），5 秒；UNET `fl2va`，LoRA `pika_h3_flex_fl2va_v1_bf16 ×1.0` → `minimax20H3电影质感.K7KT ×0.75`，6 步 lcm。
- **首尾帧视频**（`first_last`）：首帧 `test_first.jpg` + 尾帧 `test_last.jpg`，由模型补全中间过渡；`<Picture 1>` = 首帧图、`<Picture 2>` = 尾帧图；16:9 ｜ 0.4，5 秒；UNET `fl2va`，LoRA `pika_h3_flex_fl2va_v1_bf16 ×0.75` → `minimax20H3电影质感.K7KT ×0.75`，6 步 lcm。
- **多参视频**（`subject_ref`）：公共参考图挂 `合欢宗女弟子1.png`，提示词用 `<Subject 1>` / `<Picture 1>` 引用；9:16 ｜ 0.4（竖幅成片 480×864），5 秒；UNET `ref2va`，LoRA `pika_h3_flex_ref2va_v1_bf16 ×1.0` → `minimax_h3Motion_Repair动态修复 ×0.2`，6 步 lcm。
- **角色替换**（`subject_video_rewrite`）：源视频 `xingqi_h3/src_test.mp4`、镜头行「替换区间」0.3 秒 到 4.3 秒（只替换这一段，成片 4 秒；填 0 到 0 或勾选「完整视频替换」= 整段源视频）、声音策略「保留源视频原声」，公共参考图挂 `合欢宗女弟子1.png`；提示词用 `<Video 1>` 与 `<Picture 1>` 把主体换成参考图里的角色；9:16 ｜ 0.8（成片 672×1216），5 秒；UNET `ref2va_viggle`，LoRA `minimax_h3_character_swap_v1.5(角色替换) ×1.0` → `minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16 ×0.91`，8 步 euler / beta、自定义 sigmas 留空；源视频自带音轨会自动作为 `<Video 1>` 的参考音轨送入模型。若源视频没有音轨（如 `AnimateDiff_00007.mp4`），声音选「保留源视频原声」不再报错：自动回退为模型生成声音，并在 report 里给出警告。

## 常见改动

- **切换模式 = 重置预设**：在节点最下方换「模式」，参数立即变成该模式官方工作流默认值；换完后你手动改的参数会保留到下次切换模式。
- **开关 / 调整 LoRA**：节点有 3 个 LoRA 槽位（`lora_on_N` 行尾开关 + `lora_N` 模型 + `loraN强度`），按从上到下顺序串联；关掉某个槽位只影响它自己。运行报告开头写明「LoRA 槽位状态」与「LoRA 应用明细」（命中键数）。
- **改比例 / 分辨率**：面板顶栏直接选「比例」「分辨率」，成片严格按所选规格输出（与素材原本比例无关）。
- **改帧率**：在「合并为视频」(VHS_VideoCombine) 的 `frame_rate` 设置（节点输出 24fps 原生帧序列，建议 24；成片时长 = 帧数 ÷ frame_rate）。
- **提示词引用素材**：提示词框输入 `@` 弹出当前模式已上传素材（标签 + 文件名），选中自动插入 `<Picture N>` / `<Video N>` / `<Audio N>`。
- **单镜时长**：文生 / 图生 / 首尾帧 / 多参视频用「时长(秒)」（0.2–15 秒，输入超过 15 自动跳成 15）；角色替换模式改为「完整视频替换」勾选 +「替换区间 [X] 秒 到 [Y] 秒」（0 到 0 或勾选完整视频替换 = 整段源视频；0 到 5 = 前 5 秒；6 到 10 = 第 6~10 秒；成片时长 = 区间长度，单次 ≤15.5 秒）。
- **分段生成（低显存）**：镜头行「接续上一镜」右侧把「生成方式」切到「分段生成」后点运行——逐镜排队（每镜独立进度条）、镜间智能显存管理、已缓存镜头自动复用、最后一镜完成后自动拼接送进「合并为视频」。
- **换种子 / 强制重跑**：`seed` 改任意整数（第 N 镜默认 `seed + N − 1`；镜头行「种子(继承)」可单镜覆盖）；避开缓存就改 `cache_name`，或删除 `ComfyUI/output/xingqi_h3_cache/<缓存标签>_<节点id>/`。

## 换成你自己的素材时注意

- 多参视频 / 角色替换里提示词引用的是 `<Picture 1>`、`<Video 1>` 等编号（公共素材在前、镜头素材在后），换图后编号不变即可。
- 首帧 / 尾帧 / 参考图的比例可以随便（图片会被铺满到画布）；成片比例与分辨率只由面板顶部的「比例」「分辨率」决定。
- 带参考图的图生视频镜头、带首帧 / 尾帧图的首尾帧镜头不能勾「接续上一镜」。
- 源视频固定占用 `<Video 1>`，替换区间单次 ≤ 15.5 秒（整段源视频更长时请取消「完整视频替换」，用「X 秒到 Y 秒」分段替换）；本版角色替换面板只提供源视频 + 参考图（9）+ 参考音频（3）窗口。
- 图生视频预设 UNET 是 `fl2va`（关键帧管线）；改成 `ref2va` 也能跑（参考条件管线 + AddGuide 钉第 0 帧）。多参视频 / 角色替换必须用 `ref2va`。
- 角色替换效果不好时：用官方六段式提示词（`subject_definitions` / `summary` / `retention_analysis` / `detailed_description` / `overall_soundscape` / `non_diegetic_music`），并确认两条 LoRA 顺序是 character_swap → turbo_8step。

更多说明见 [中文教程](../docs/tutorials/zh/index.html) 与 [English Tutorial](../docs/tutorials/en/index.html)。
