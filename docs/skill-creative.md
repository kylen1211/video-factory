# Creative 模式 — 创意包装 Pipeline

> 由 `video-factory` 技能索引路由到此文档。执行前请确保已读取主技能文件。

## 流程概览

```
Ingest (如需) → LLM 创意方案 → 用户确认 → 素材生成 → Produce
```

---

## 创意菜单 (Agent 选配)

### 文字动画

| ID | 效果 | 适用场景 |
|----|------|----------|
| `fade_line` | 逐行淡入, 整体淡出 | 多行文字, 片头/片尾 |
| `scale_fade` | 从小到大缩放 + 淡入 | 单行标题, 诗词金句 |
| `typewriter` | 逐字出现, 打字机效果 | 短句, 创意插入 |

### 背景类型

| ID | 效果 | 适用场景 |
|----|------|----------|
| `solid` | 纯色背景 | 简洁风格 |
| `gradient` | 双色渐变 | 现代感, 片尾 |
| `blur_keyframe` | 模糊关键帧 | 与原视频风格一致 |
| `ken_burns` | 模糊关键帧 + 缓慢缩放推进 | 史诗感, 诗词场景 |

### BGM 风格

| ID | 效果 |
|----|------|
| `epic` | 史诗感音乐 (战争/热血) |
| `gentle` | 轻柔音乐 (文化/情感) |
| 外部文件路径 | 用户自定义 BGM |

---

## Step 1: Ingest

已有 job_dir 则跳过。否则同 Factory Step 1。

---

## Step 2: LLM 创意方案 (Skill 层执行)

### 2.1 理解视频内容

读取 `artifacts.metadata.title`, `artifacts.subtitle_segments`, `artifacts.screenshots`, `artifacts.metadata.duration_s`

### 2.2 生成 production 配置

根据用户需求 + 视频内容, 生成 `production.*` JSON:

```
基于以下视频信息和用户需求, 生成创意加工配置。

## 视频信息
- 标题: {title}
- 时长: {duration_s}s
- 内容摘要: {subtitle_summary}
- 可用关键帧: {screenshot_list}

## 用户需求
{user_request}

## 可选菜单
- 文字动画: fade_line, scale_fade, typewriter
- 背景类型: solid, gradient, blur_keyframe, ken_burns
- BGM: epic, gentle, 或无
- 水印位置: top-right, top-left, bottom-right, bottom-left

## 输出 (严格 JSON, 所有字段可选)
{
  "watermark": {
    "text": "水印文字",
    "position": "top-right",
    "opacity": 0.7,
    "size_pct": 3.0,
    "margin_pct": 2.0
  },
  "intro": {
    "text": "片头文案",
    "duration_s": 4,
    "background": {"type": "blur_keyframe", "source": "keyframe_001", "blur": 15},
    "text_animation": "scale_fade",
    "tts": true,
    "bgm": {"track": "epic", "volume": 0.25}
  },
  "outro": {
    "text": "片尾文案",
    "duration_s": 5,
    "background": {"type": "gradient", "colors": ["#1a1a2e", "#16213e"]},
    "text_animation": "fade_line",
    "tts": true
  },
  "creative_inserts": [
    {
      "timestamp_s": 时间点(秒),
      "type": "poem",
      "text": ["诗句第一行", "诗句第二行"],
      "attribution": "作者《出处》",
      "duration_s": 8,
      "background": {"type": "ken_burns", "source": "keyframe_006", "blur": 8, "zoom": 1.15},
      "text_animation": "scale_fade",
      "tts": true,
      "bgm": {"track": "epic", "volume": 0.3}
    }
  ],
  "logo_replace": {
    "new_text": "替换文字",
    "auto_detect": true,
    "hint_position": null,
    "font_color": "auto",
    "preserve_icon": true
  }
}
```

**配置规则**:
1. 所有字段可选 — 用户没提到的功能不要强行加
2. `background.source` 必须引用 screenshots 中实际存在的关键帧文件名
3. `creative_inserts.timestamp_s` 选在视频内容的自然过渡点
4. 只要水印就只生成 watermark, 不加片头片尾
5. Logo 替换未指定位置 → `auto_detect: true`

### 2.3 写入 job.json

将配置写入 `data['production']`

**写入前必须向用户确认**: 用表格展示创意方案, 等待确认/调整。

### ✅ Checkpoint 2 (Creative)

| 检查项 | 方式 |
|--------|------|
| production 配置已写入 job.json | 读 job.json |
| background.source 引用的文件存在 | 检查截图路径 |
| duration_s > 0 (每个 segment) | 检查配置值 |
| timestamp_s 在视频时长范围内 | 对比 metadata.duration_s |
| 用户已确认方案 | 交互确认 |

---

## Step 3: 素材生成 (串行执行, 控制内存)

**3a. Logo 检测 + 替换** (如配置了 logo_replace):
```bash
cd ~/git/project/video-factory && uv run python3 tools/pipeline/logo.py --job-dir "<JOB_DIR>"
```

**3b. 片头/片尾/创意插入** (如配置了 intro/outro/creative_inserts):
```bash
cd ~/git/project/video-factory && uv run python3 tools/generators/bumper.py --job-dir "<JOB_DIR>"
```

**内存控制**: logo → bumper 串行 (峰值 5-8GB)

### ✅ Checkpoint 3 (Creative)

| 检查项 | 方式 |
|--------|------|
| Logo overlay PNG 存在且 > 0 (如配置) | 检查 artifacts.logo_replace.overlay_path |
| 每个 bumper MP4 存在且 > 0 | 检查 artifacts.bumper_intro/outro/inserts |
| Bumper 时长与配置一致 | 读 job.json 对比 |
| Bumper A/V 对齐 (偏差 < 0.1s) | 自动 (align_av_duration) |

**Agent 视觉评审** (look_at): 对生成的 bumper 截取首帧确认文字清晰、背景正确、Logo 替换自然。

---

## Step 4: Produce

同 Factory Step 4。合成流程:
```
原视频 (CFR 30fps)
  → Logo 替换 overlay (全程)
  → 水印叠加 (按比例)
  → crossfade 拼接: [片头] → 原片(前半) → [创意插入] → 原片(后半) → [片尾]
  → 替换音轨 (TTS 或保留原声)
  → 响度归一化
  → G4 → 输出
```

**crossfade 默认 0.5s**。
