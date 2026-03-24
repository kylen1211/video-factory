# Factory 模式 — 翻译配音 Pipeline

> 由 `video-factory` 技能索引路由到此文档。执行前请确保已读取主技能文件。

## 流程概览

```
Ingest → LLM翻译 → TTS合成 + 素材渲染 → Produce
```

---

## Step 1: Ingest (采集)

```bash
cd ~/git/project/video-factory && uv run python3 tools/pipeline/ingest.py --url "<YOUTUBE_URL>"
```

**输出** (写入 job.json):
- `artifacts.video_path` — 视频文件
- `artifacts.audio_path` — 音频
- `artifacts.subtitle_segments` — 字幕分段 (含单词级时间戳)
- `artifacts.screenshots` — 关键帧截图
- `artifacts.metadata` — 元数据 (标题, 时长, 字幕来源)

**G1** (Tool 自动): 时长 ≤ 40min, 分辨率 ≥ 480p, 字幕可用

### ✅ Checkpoint 1

| 检查项 | 方式 |
|--------|------|
| `stages.ingest.status` == "done" | 读 job.json |
| `artifacts.video_path` 文件存在且 > 0 | 读 job.json |
| `artifacts.subtitle_segments` 非空 | 读 job.json |

**Agent 决策**:
- 字幕来源 WhisperX → 抽查 3-5 段确认转写质量, 质量差则警告用户
- G1 失败 → 读 `stages.ingest.error_code` + `gates.failed`, 报告用户

**失败策略**: max_retries=1 (网络问题可重试), 无法恢复则报告用户

---

## Step 2: LLM 分析 (Skill 层执行, 不调 Python Tool)

读取 `artifacts.subtitle_segments`, 依次执行 3 个子步骤:

### Step 2.1: 三步翻译法

**模型**: Claude

```
你是专业的中英文视频翻译专家。请对以下英文字幕进行三步翻译:

## 原文字幕
{subtitle_text}

## 第一步: 直译
逐句翻译, 保持原意不变。

## 第二步: 反思
检查: 术语一致性、语境偏差、文化适配、数据准确性

## 第三步: 意译
基于反思, 重新翻译为流畅自然的中文解说词:
- 适合口播朗读, 句子简短有力
- 保留所有关键数据和数字
- 总字数 ≈ 视频时长 × 3 字/秒
```

写入: `artifacts.cn_script`

### Step 2.2: 数据点提取

**模型**: GPT-4o

```
从以下视频字幕中提取所有可量化的数据点。

## 字幕内容
{subtitle_text}

## 输出 (严格 JSON)
{
  "summary": "一句话摘要 (≤100字)",
  "data_points": [
    {
      "label": "标签 (中文)",
      "value": 数值,
      "unit": "USD|CNY|%|count|other",
      "timestamp_s": 首次出现时间(秒),
      "card_type": "single_stat|comparison|mini_table|key_insight",
      "context": "上下文 (一句话)"
    }
  ]
}

规则: 只提取明确数字, 每分钟 ≤ 5 个数据点
```

**G2** (Skill 层): 用 `common.validate_llm_output()` 校验 JSON Schema

**JSON Schema**:
```json
{
  "type": "object",
  "required": ["summary", "data_points"],
  "properties": {
    "summary": {"type": "string", "maxLength": 500},
    "data_points": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["label", "value", "unit", "timestamp_s"],
        "properties": {
          "label": {"type": "string"},
          "value": {"type": "number"},
          "unit": {"type": "string", "enum": ["USD", "CNY", "%", "count", "other"]},
          "timestamp_s": {"type": "number", "minimum": 0},
          "card_type": {"type": "string", "enum": ["single_stat", "comparison", "mini_table", "key_insight"]},
          "context": {"type": "string"}
        }
      }
    }
  }
}
```

写入: `artifacts.summary`, `artifacts.data_points`

### Step 2.3: 图表规格生成 (可选)

**模型**: GPT-4o — 当 data_points 有 3+ 相关数据可构成趋势/对比时生成 chart_specs。

写入: `artifacts.chart_specs`

### ✅ Checkpoint 2

| 检查项 | 方式 |
|--------|------|
| `artifacts.cn_script` 非空 | 读 job.json |
| `artifacts.data_points` 合法数组 | JSON Schema 校验 |
| 所有 `timestamp_s` 在视频时长范围内 | 对比 metadata.duration_s |

**Agent 决策**:
- 翻译质量: 抽查 3 段, 确认语义准确、术语一致
- 字数估算: cn_script 总字数 ÷ 3 ≈ 预期 TTS 秒数, 与视频时长对比, 偏差大则提前调整

**失败策略**: Schema 校验失败 → 错误信息附加到 prompt 重试 (max_retries=2), 2次后报告用户

---

## Step 3: TTS 合成 + 渲染准备

**3a. 数据卡片渲染**:
```bash
cd ~/git/project/video-factory && uv run python3 tools/generators/card.py --job-dir "<JOB_DIR>"
```

**3b. 图表生成** (chart_specs 非空时):
```bash
cd ~/git/project/video-factory && uv run python3 tools/generators/chart.py --job-dir "<JOB_DIR>"
```

**3c. TTS 合成**:
```bash
cd ~/git/project/video-factory && uv run python3 tools/generators/tts.py --job-dir "<JOB_DIR>"
```

**G3** (Tool 自动):
- TTS 时长 vs 视频时长: ≤3% 通过, 3-8% atempo, >8% 失败
- 静音检测: >3s 警告

### ✅ Checkpoint 3

| 检查项 | 方式 |
|--------|------|
| `stages.tts.status` == "done" | 读 job.json |
| `artifacts.tts_audio_path` 存在且 > 0 | 读 job.json |
| `gates.gate_3` 各项 pass | 读 job.json |
| 卡片/图表文件存在 (如有) | 检查 artifacts.card_overlays / chart_overlays |

**Agent 决策**:
- 时长偏差 3-8%: G3 已自动设置 `sync_strategy.method=atempo`, 确认 factor 合理即可放行
- 时长偏差 >8%: 回到 Step 2.1 重写解说词:
  ```
  上次解说词时长偏差 {diff_pct}%。视频 {video_duration}s, TTS {tts_duration}s。
  目标约 {target_chars} 字 (3字/秒), 保留关键数据, 精简修饰语句。
  ```

**失败策略**:
- TTS 网络失败: max_retries=1
- 偏差 >8%: 重写解说词 (max_retries=2), 2次后报告用户
- 卡片/图表失败: 警告但不阻断 (produce 可不叠加)

---

## Step 4: Produce (视频合成)

```bash
cd ~/git/project/video-factory && uv run python3 tools/pipeline/produce.py --job-dir "<JOB_DIR>"
```

**G4** (Tool 自动):
- 输出文件存在且 > 0
- 时长偏差 ≤ 2%
- 削波检测 + 自动修复
- 音轨存在

输出: `~/git/project/video-factory/output/{job_id}_final.mp4`

### ✅ Checkpoint 4 (最终验收)

| 检查项 | 方式 |
|--------|------|
| `stages.produce.status` == "done" | 读 job.json |
| `artifacts.output_path` 文件存在 | 读 job.json |
| `gates.gate_4` 各项 pass | 读 job.json |

**Agent 视觉评审** (look_at):
```bash
cd ~/git/project/video-factory && uv run python3 -c "
import sys; sys.path.insert(0, 'tools')
from core.probe import extract_keyframes
extract_keyframes('<OUTPUT_PATH>', '<JOB_DIR>/final_check', count=3)
"
```
对抽取的关键帧 look_at 确认:
- 画面完整, 无黑屏/花屏
- 数据卡片/图表位置正确、文字清晰
- 水印位置和透明度合理 (如有)

**诊断确认** (可选):
```bash
cd ~/git/project/video-factory && uv run python3 tools/pipeline/diagnose.py <JOB_DIR>
```

**失败策略**:
- G4 失败: 读 error_code, 定位问题阶段回退重跑
- 视觉评审不通过: 定位具体问题, 回退到对应 Step
- max_retries=2, 超过报告用户并附 diagnose 输出
