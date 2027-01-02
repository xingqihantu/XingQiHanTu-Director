# XingQiHanTu-Director · 星启瀚途 H3 织影台

**简体中文** ｜ [English](README.md) ｜ **版本 v1.6.2**

📘 **[中文教程（HTML 图文）](docs/tutorials/zh/index.html)** ｜ 🌐 **[English Tutorial](docs/tutorials/en/index.html)** ｜ 🧩 **[5 套示例工作流](example_workflows/README.md)** ｜ 🏠 [教程首页](docs/index.html)

> 一个**一体式** ComfyUI 节点，搞定 MiniMax H3 的「多镜头编排 → 生成 → 接续 → 分段生成 → 自动拼接 → 解码输出」。
> UNET / CLIP / 视频 VAE / 音频 VAE 加载与视频 / 音频解码全部内置，排好镜头点运行，输出直接接一个「合并为视频」节点就是带声音的完整成片。

![节点全貌（v1.6.2 文生视频模式）](docs/images/overview.png)

---

## v1.6.2 更新

- **素材窗口已有素材时，直接把新素材拖上去即可替换原素材（全部 5 个模式）**：参考图 / 参考视频 / 参考音频 / 公共参考素材 / 图生视频参考图 / 首尾帧首帧·尾帧图 / 角色替换源视频，不再需要先点右上角 ✕ 删除。拖拽悬停时窗口绿色高亮并显示「松开替换」，松开即上传并替换该窗口原素材；拖入类型与窗口不符（例如把音频拖到图片窗口）会弹出提示，原素材保持不变。
- 空窗口拖入仍是新增素材；点击窗口选择文件、✕ 删除、数量上限与 15 秒时长校验等原有行为全部保持不变。
- **5 套示例工作流（工作流汇总目录与仓库 `example_workflows/`）同步更新**：左侧「注释」节点全部改写为 v1.6.2 说明——本模式作用、当前全部参数、每个参数控件的作用介绍、素材窗口与拖拽替换方法、使用步骤与要点。

---

## v1.6.1 更新

- **修复角色替换导出到「合并为视频」报错**：源视频没有音轨（如 `AnimateDiff_00007.mp4`）且声音策略选「保留源视频原声」时，不再抛错中断；自动回退为「模型生成声音」，成片正常送达「合并为视频」，并在运行报告（report）里用 ⚠ 标出回退原因。
- **运行失败一定写进 ComfyUI 日志**：所有计划 / 织影 / 音视频错误都以 `[ERROR] [XingQiHanTu-Director] 运行失败：…` 写入 ComfyUI 控制台与日志文件，同时打到 stdout 并显示在节点预览面板，不再出现「弹窗报错但日志面板没有记录」。
- **角色替换模式「时长」改为「替换区间 X 秒 到 Y 秒」+「完整视频替换」勾选**（只改角色替换，其它 4 个模式仍是「时长(秒)」）：
  - 0 秒到 0 秒 = 整段源视频全部替换；0 到 5 = 只替换源视频前 5 秒；6 到 10 = 只替换第 6~10 秒，以此类推；
  - 勾选「完整视频替换」后两个输入框自动归 0 并变灰，等价于 0 到 0；成片时长 = 区间长度（前端面板与后端 `_source_window` 同一套规则）；
  - 单次替换上限 15.5 秒，整段源视频更长时提示取消勾选、改用「X 秒到 Y 秒」分段替换。
- **全模式参数与 5 套官方工作流逐项对齐**（含被旁路 / 忽略的参数）：
  - 「运行后操作」`control_after_generate`：5 套官方工作流（RandomNoise）均为 `randomize`，节点预设与新建节点默认值已改回 `randomize`（不再固定为 `fixed`）；
  - 低显存注意力 / FFN 分块 / FFN 序列阈值三个行尾开关默认全部**关闭**（4 套基础工作流里外挂节点被旁路，角色替换进阶版没有这两个节点）；数值仍保留 `8 / 8 / 1024`；
  - 稀疏日志 `sparse_verbose`：4 套基础工作流开、角色替换关；注意力后端 / 块稀疏全部 7 个参数 / Sigma Shift 12&3 或 3&3 / 分辨率比例均随模式切换一次到位。
- **「起」「止」说明**：它们是旧版源视频截取参数（`起` = 从源视频第几秒开始，`止` = 到第几秒结束、0 = 自动按镜头时长取段），现已被镜头行的「替换区间 X 秒 到 Y 秒」取代，角色替换面板不再单独显示「起 / 止」。
- **角色替换 0~4 秒实测（无音轨源视频 `AnimateDiff_00007.mp4`，声音=保留源视频原声）**：不再报错，96 帧 / 4.00s / h264 + AAC 32kHz 立体声，成片送达「合并为视频」，report 含回退警告。
- 5 套示例工作流、注释节点、中英文教程与截图同步更新到 v1.6.1。

---

## v1.6.0 更新

- **模式预设与 5 套官方工作流逐项一致**：在节点最下方切换「模式」，节点全部参数立即重置成该模式对应官方工作流的默认值——4 个模型、3 个 LoRA 槽位与强度（含串联顺序）、步数 / CFG / 采样器 / 调度器 / 自定义 sigmas、稀疏起始位置、Sigma Shift、分辨率与比例、低显存与 FFN 开关、默认单镜时长。切换后手动改过的参数会保留，直到你再次切换模式；导入旧工作流时，仍是旧默认值（未手改）的会自动套用当前模式预设，已手改过的原样保留；新建节点的初始参数 = 文生视频工作流参数。

  | 模式 | UNET | LoRA（按串联顺序） | 采样 | 稀疏起始 · Shift | 画幅 · 默认时长 |
  |---|---|---|---|---|---|
  | 文生视频 `text_only` | `minimax_h3_fl2va_pruned_int8_convrot` | `pika_h3_flex_fl2va_v1_bf16` ×0.75 → `minimaxh3-MysticXXX_去油腻-V4` ×0.75 | 6 步 · euler · simple · pika 6 步表 | 0.2 · 12/3 | 16:9 · 0.8（1216×672）· 10s |
  | 图生视频 `first_frame` | `minimax_h3_fl2va_pruned_int8_convrot` | `pika_h3_flex_fl2va_v1_bf16` ×1.0 → `minimax20H3电影质感.K7KT` ×0.75 | 6 步 · lcm · simple · pika 6 步表 | 0.2 · 12/3 | 16:9 · 0.4（864×480）· 5s |
  | 首尾帧视频 `first_last` | `minimax_h3_fl2va_pruned_int8_convrot` | `pika_h3_flex_fl2va_v1_bf16` ×0.75 → `minimax20H3电影质感.K7KT` ×0.75 | 6 步 · lcm · simple · pika 6 步表 | 0.2 · 12/3 | 16:9 · 0.4（864×480）· 5s |
  | 多参视频 `subject_ref` | `minimax_h3_ref2va_pruned_int8_convrot` | `pika_h3_flex_ref2va_v1_bf16` ×1.0 → `minimax_h3Motion_Repair动态修复` ×0.2 | 6 步 · lcm · simple · pika 6 步表 | 0.2 · 12/3 | 9:16 · 0.4（480×864）· 5s |
  | 角色替换 `subject_video_rewrite` | `minimax_h3_ref2va_viggle_pruned_int8_convrot` | `minimax_h3_character_swap_v1.5(角色替换)` ×1.0 → `minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16` ×0.91 | 8 步 · euler · beta · sigmas 留空 | 0.0 · 3/3 | 9:16 · 0.8（672×1216）· 5s |

  CLIP 统一 `qwen3vl_32b_minimax_h3_nvfp4_awq`、视频 VAE 统一 `minimax_h3_video_vae_int8_convrot`、音频 VAE 统一 `minimax_h3_audio_vae_fp32`；低显存注意力 / FFN 分块 / FFN 序列阈值三个开关全部关闭（官方工作流里这两个外挂节点被旁路或不存在，数值保留 8 / 8 / 1024）；「运行后操作」统一为 randomize。

- **所有上传窗口支持拖拽上传**：参考图 / 参考视频 / 参考音频 / 公共参考素材 / 图生参考图 / 首尾帧图 / 角色替换源视频，全部支持「点击选择文件」与「把文件直接拖到窗口上松开」；悬停时窗口绿色高亮，类型不符（如音频拖进图片窗口）弹出提示且不会入列，超过数量上限或 15 秒同样拦截。

  ![拖拽悬停高亮](docs/images/drag-hover.png)

- **角色替换整合官方「角色替换（可控视频时长）进阶版」工作流**：源视频自带音轨自动作为 `<Video 1>` 的配套参考音轨（`ref_video_audio_1`）一起送进模型；源视频按 17k+5 帧网格对齐；预设采用进阶版底模 `ref2va_viggle_pruned_int8_convrot`、`beta / euler / 8 步`、`BlockSparseAttention(sol-attn)`、`Sigma Shift 3/3`。

- **五种模式 10 秒实机实测**（RTX 4080 32G，ComfyUI 0.50.0）：每次成片都真实送达「合并为视频」节点并落盘，240 帧 / 10.00s / 32kHz 立体声。

  | 模式 | 输出 | 耗时 | 结果 |
  |---|---|---|---|
  | 文生视频 | 1216×672 | 196.4s | 红灯笼木廊镜头符合提示词；LoRA 命中 208/208、104/104 键 |
  | 图生视频 | 864×480 | 200.7s | 首帧与参考图一致，灯笼摆动、镜头推进 |
  | 首尾帧视频 | 864×480 | 106.0s | 首帧 = 首帧图，末段贴合尾帧图 |
  | 多参视频 | 480×864 | 153.6s | 人物与参考图一致 |
  | 角色替换（官方进阶版场景） | 672×1216 | 581.7s | 红衣女子 → 紫发紫衣角色，机位 / 姿态 / 场景一致 |

  ![角色替换对比（上排源视频，下排成片）](docs/images/role-replace-compare.png)

- **5 套示例工作流同步更新**：参数 = 对应模式预设、单镜时长 = 默认预设时长；左侧注释节点全部重写为 v1.6.0 说明（参数控件逐项 + 本模式素材窗口 + 使用方法）。

---

## 安装与前置要求

| 方式 | 步骤 |
|---|---|
| ComfyUI Manager（推荐） | Install from Git URL → `https://github.com/xingqihantu/XingQiHanTu-Director` → 重启 ComfyUI 后 `Ctrl + F5` 强刷 |
| Comfy Registry | `comfy node install xingqihantu-director` |
| 手动 | 仓库放入 `ComfyUI/custom_nodes/XingQiHanTu-Director/`，重启 ComfyUI |

- 无需额外 pip 依赖（只用 ComfyUI 自带的 torch / numpy / Pillow / PyAV）。
- 需要自带官方 MiniMax H3 节点（`comfy_extras/nodes_minimax_h3.py`）的 ComfyUI；实机验证版本 ComfyUI 0.50.0。
- 模型放置：UNET → `models/diffusion_models/`，CLIP → `models/text_encoders/`，视频 VAE 与音频 VAE → `models/vae/`，LoRA → `models/loras/`；可选预览解码器 `models/vae_approx/taeh3_full.safetensors`。

## 五种模式速览

| 模式 | 你要给什么 | 成片看点 | 示例工作流 |
|---|---|---|---|
| `text_only` 文生视频 | 只要提示词 | 文字直接生成带声音的视频 | [`星启瀚途Director-文生视频.json`](example_workflows/星启瀚途Director-文生视频.json) |
| `first_frame` 图生视频 | 单张参考图（仅一张，`<Picture 1>`） | 从这张图开始往下演 | [`星启瀚途Director-图生视频.json`](example_workflows/星启瀚途Director-图生视频.json) |
| `first_last` 首尾帧视频 | 首帧和 / 或尾帧（`<Picture 1>` / `<Picture 2>`） | 首帧出发、末段贴合尾帧 | [`星启瀚途Director-首尾帧视频.json`](example_workflows/星启瀚途Director-首尾帧视频.json) |
| `subject_ref` 多参视频 | 参考图 ≤9、参考视频 ≤3、参考音频 ≤3 | 固定角色 / 风格 / 动作 / 音色 | [`星启瀚途Director-多参视频.json`](example_workflows/星启瀚途Director-多参视频.json) |
| `subject_video_rewrite` 角色替换 | 源视频 `<Video 1>` + 角色参考图 `<Picture 1>` | 保留机位动作，把人物换成参考角色 | [`星启瀚途Director-角色替换.json`](example_workflows/星启瀚途Director-角色替换.json) |

## 30 秒上手

1. 添加 **XingQiHanTu-Director**，在节点最下方把「模式」选成你要的模式——模型、LoRA、采样参数、分辨率比例、单镜时长会自动按官方工作流配好。
2. 在面板顶栏确认「比例」「分辨率」；按模式上传素材（点击窗口或把文件拖进窗口）。
3. 给第 1 镜写提示词（输入 `@` 弹出已上传素材，选中自动插入 `<Picture N>` / `<Video N>` / `<Audio N>`），时长默认 = 模式预设（0.2–15 秒，超过 15 自动跳 15）。
4. 接线：`images → 合并为视频（VHS_VideoCombine）.images`、`audio → 合并为视频.audio`；帧率在「合并为视频」的 `frame_rate` 设 24。
5. 点「运行」。成片输出到「合并为视频」节点并落盘 `output/xq_director/`；节点最底部实时预览面板显示采样过程，`report` 输出中文运行报告。

> 懒人路线：把 [`example_workflows/`](example_workflows/README.md) 里任意一个 JSON 拖进画布，把 `assets/` 复制到 `input/`，点运行。

## 文档

| 文档 | 说明 |
|---|---|
| [**中文教程（HTML 图文）**](docs/tutorials/zh/index.html) | 五种模式逐项使用方法、全部控件说明、拖拽上传、模式预设对照、示例工作流、实测与排错，全部配 v1.6.2 实机截图 |
| [**English Tutorial**](docs/tutorials/en/index.html) | 与中文教程一一对应的英文图文教程 |
| [教程首页](docs/index.html) | 语言入口（中文教程 / English Tutorial） |
| [示例工作流说明](example_workflows/README.md) | 5 套工作流的素材、模型文件名替换与常见改动 |

## 排错速查

| 现象 | 处理 |
|---|---|
| 找不到节点 / 界面还是旧样子 | 重启 ComfyUI + 浏览器 `Ctrl + F5` 强刷 |
| 生成报错 `clip input is invalid` / 输出乱码 | `clip_name` 选 H3 用的 Qwen3-VL 文本编码器（节点内部固定以 minimax 类型加载） |
| 多参 / 角色替换结果不对或报错 | `unet_name` 必须是 `ref2va`（角色替换为 viggle 版）；切换模式会自动配好 |
| 报告写「未加载任何 LoRA」 | 看报告首行「LoRA 槽位状态」：开关没开、模型 `none`、权重 0 都不会加载 |
| 一次生成多镜爆显存 / 卡住 | 把「生成方式」改为「分段生成」，或降低分辨率档位 |
| 换了模型 / LoRA 但结果还是旧的 | 改 `cache_name`，或删除 `output/xingqi_h3_cache/<标签>_<节点id>/` |
| 角色替换效果差（半透明虚影） | 用官方六段式提示词；确认 LoRA 顺序 character_swap → turbo_8step、源视频 ≤15 秒且带音轨 |

## 许可

插件代码为 MIT 许可（见 [`LICENSE`](LICENSE)）。MiniMax H3 模型权重遵循其自身的社区许可，插件许可不覆盖模型许可。
