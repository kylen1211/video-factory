# Video Factory — 视频加工厂

> 自动化视频二创流水线: YouTube 翻译配音 + 电影精细化二创

---

## 项目简介

Video Factory 是一个自动化视频加工流水线, 支持两种工作模式:

1. **YouTube 翻译配音** — 输入 URL, 输出带中文配音 + 数据可视化的视频
2. **D3 电影二创** — 输入长片电影, 输出精细化压缩剪辑 + 字幕对齐 + 解说配音的二创视频

核心理念: **工厂流水线** — 合格品进入下一步, 不合格品打回重做。

---

## 系统架构

### 分层设计

```
tools/
├── core/          基础能力层 — 纯工具, 零业务逻辑
│   ├── probe.py         媒体探测 (时长/分辨率/帧率)
│   ├── encode.py        编码转换 (VFR→CFR)
│   ├── audio.py         音频处理 (提取/响度/混音/变速)
│   ├── fingerprint.py   文件指纹 (SHA256, 阶段级变更检测)    [D3]
│   └── error_codes.py   错误分类 (可重试/可降级/不可恢复)     [D3]
│
├── ops/           操作层 — 单一职责, 输入路径→输出路径
│   ├── overlay.py       图片/水印叠加
│   ├── concat.py        视频拼接 (crossfade)
│   ├── cut.py           视频切割
│   └── effects.py       特效 (模糊/推拉缩放)
│
├── detect/        检测层 — 只分析, 不修改
│   └── logo.py          Logo OCR 检测
│
├── enhance/       增强层 — 可选的后处理增强
│   ├── crop.py          智能裁切
│   ├── ducking.py       人声/BGM 闪避混音
│   ├── inpaint.py       通用遮挡物擦除
│   ├── normalize.py     响度归一化
│   ├── scene.py         场景分析
│   ├── subtitle.py      字幕渲染
│   ├── vocal_separate.py 人声分离
│   ├── watermark_removal.py  固定水印自动检测+去除 (主入口)
│   ├── wm_detect.py     水印检测 (时域统计)
│   ├── wm_inpaint.py    Inpaint 策略 (LaMa 关键帧聚类修复)
│   ├── wm_cover.py      Cover 策略 (ffmpeg delogo 兜底)
│   └── wm_subtract.py   Subtract 策略 (alpha 反算)
│
├── generators/    生成层 — 生产新素材
│   ├── bumper.py          片头/片尾/创意插入 (MoviePy)
│   ├── tts.py             TTS 合成 (edge-tts)
│   ├── card.py            数据卡片渲染 (Pillow)
│   ├── chart.py           动态图表 (Matplotlib)
│   └── subtitle_builder.py 字幕构建 (WhisperX 对齐)         [D3]
│
├── pipeline/      编排层 — 唯一读写 job.json 的地方
│   ├── preflight.py         环境预检 (FFmpeg/WhisperX/磁盘)  [D3]
│   ├── ingest.py            采集 (下载/ASR/关键帧)
│   ├── analysis.py          分析 (场景检测/Gate 2/片段绑定)   [D3]
│   ├── produce.py           合成 (双引擎渲染 + 指纹校验)
│   ├── consistency_gate.py  一致性门控 (三维评分)             [D3]
│   ├── narrative_planner.py 叙事排序 (装配顺序规划)           [D3]
│   ├── qc_report.py         质量报告 (聚合所有门控结果)        [D3]
│   ├── scene_map.py         场景映射
│   ├── scene_split.py       场景切割
│   ├── scene_assemble.py    场景装配
│   ├── logo.py              Logo 替换编排
│   └── diagnose.py          诊断脚本
│
└── common.py      公共设施 — JobManifest, Gate, TimelineManifest, 文件锁
```

### 层级依赖规则

```
             pipeline/
          ↙   ↓    ↓   ↘
    core/   ops/  generators/  detect/  enhance/
         ↘   ↓    ↙
         common.py
```

- **pipeline/** 可调用所有层, 是唯一读写 job.json 的地方
- **core/ops/generators/detect/enhance/** 只调用 common.py 和 core/, 不读 job.json
- 禁止下层调上层, 禁止同级互调 (ops ↔ detect)

---

## D3 电影二创 Pipeline

### 核心概念

| 概念 | 说明 |
|------|------|
| **TimelineManifest** | 单一数据源, 记录所有片段的绑定关系和状态 |
| **文本↔片段 KV 绑定** | 文案文字绑定到切好的视频片段, 每个片段独立处理 |
| **指纹级联失效** | 上游文件变更自动检测, 下游阶段标记失效并重新处理 |
| **质量门控** | 对齐门控 (P95 ≤ 0.30s) + 一致性门控 (≥ 0.82) |
| **人工确认点** | 仅在整体文案排版时需要人工确认, 原片回放自动处理 |

### 处理流程

```
电影原片
   │
   ▼
┌──────────────────────────────────────────────────┐
│ 1. PREFLIGHT — 环境预检                           │
│    检查: FFmpeg, WhisperX, edge-tts, 磁盘空间     │
│    工具: preflight.py --job-dir <DIR>             │
└──────────────────────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────────────────────┐
│ 2. INGEST — 采集入库                              │
│    下载视频, 提取音频, ASR 识别字幕, 截取关键帧    │
│    Gate 1: 时长 ≤ 40min, 分辨率 ≥ 480p            │
│    工具: ingest.py --url <URL> 或 --job-dir <DIR> │
└──────────────────────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────────────────────┐
│ 3. ANALYSIS — 场景分析 + 片段绑定                  │
│    场景检测, 生成 TimelineManifest                 │
│    构建文本↔片段 KV 绑定                           │
│    Gate 2: 脚本覆盖率 ≥ 82%, 数据密度检查          │
│    工具: analysis.py --job-dir <DIR>              │
│          analysis.py --job-dir <DIR> --build-bindings │
└──────────────────────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────────────────────┐
│ 4. SUBTITLE BUILD — 字幕构建                       │
│    WhisperX 音频对齐, 生成精准时间戳字幕           │
│    对齐门控: P95 ≤ 0.30s, 均值 ≤ 0.15s            │
│    工具: subtitle_builder.py --job-dir <DIR>      │
└──────────────────────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────────────────────┐
│ 5. CONSISTENCY GATE — 一致性检查                   │
│    三维评分: 文本-字幕匹配 + 字幕-音频对齐          │
│              + 音频-视频同步                        │
│    阈值: 最低 0.82, 目标 0.90                      │
│    工具: consistency_gate.py --job-dir <DIR>       │
└──────────────────────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────────────────────┐
│ 6. NARRATIVE PLAN — 叙事排序                       │
│    按时间线生成装配顺序                             │
│    ★ 人工确认: 审核文案排版布局                      │
│    工具: narrative_planner.py --job-dir <DIR>      │
└──────────────────────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────────────────────┐
│ 7. PRODUCE — 合成输出                              │
│    指纹校验 (跳过未变更的片段)                      │
│    TTS + 视频装配 + 响度归一化                      │
│    工具: produce.py --job-dir <DIR>                │
└──────────────────────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────────────────────┐
│ 8. QC REPORT — 质量报告                            │
│    聚合所有门控结果, 生成最终质量报告               │
│    工具: qc_report.py --job-dir <DIR>              │
└──────────────────────────────────────────────────┘
   │
   ▼
output/<job_id>_final.mp4
```

---

## 质量门控系统

### 门控总览

| 门控 | 阶段 | 检查项 | 类型 |
|------|------|--------|------|
| Gate 1 | Ingest | 时长 ≤ 40min, 分辨率 ≥ 480p, 字幕可用 | 阻断/告警 |
| Gate 2 | Analysis | Schema 校验, 脚本覆盖率 ≥ 82%, 数据密度 ≤ 5/min | 阻断/修剪 |
| Gate 3 | TTS | 音画同步差异 (≤3% 免调/3-8% atempo/>8% 重写) | 阻断/调整 |
| Gate 4 | Produce | 输出有效, 时长偏差 ≤ 2%, 削波检测+修复 | 阻断/自动修复 |
| Gate 7 | Watermark Removal | 输出存在, 时长偏差 ≤ 0.5%, 分辨率不变, 非水印区域 PSNR > 40dB | 阻断 (详见 `docs/watermark-removal.md`) |
| Alignment | Subtitle Build | P95 ≤ 0.30s, 均值 ≤ 0.15s | [D3] |
| Consistency | 一致性检查 | 三维评分 ≥ 0.82 (文本+字幕+音频+视频) | [D3] |

### 指纹机制 [D3]

- 每个阶段的输入文件计算 SHA256 指纹
- 重跑时比对指纹, 未变更则跳过 (省时)
- 上游变更自动级联失效下游阶段 (`invalidate_downstream`)
- 错误自动分类: 可重试 (2次) / 可降级 (1次) / 不可恢复 (0次)

---

## 使用说明

所有命令通过 `uv run` 执行, 无需手动激活虚拟环境。

### 环境要求

| 项目 | 要求 |
|------|------|
| Python | 3.12+ (uv 管理) |
| FFmpeg | 8.0+ |
| 磁盘 | 每个视频约 5GB 中间产物 |
| 内存 | 16GB+ (WhisperX) |

### D3 电影二创 — 逐步执行

```bash
cd ~/git/project/video-factory
JOB=jobs/<job_id>

# 0. 环境预检
uv run python3 tools/pipeline/preflight.py --job-dir $JOB

# 1. 采集
uv run python3 tools/pipeline/ingest.py --url "<URL>"

# 2. 分析 + 片段绑定
uv run python3 tools/pipeline/analysis.py --job-dir $JOB
uv run python3 tools/pipeline/analysis.py --job-dir $JOB --build-bindings

# 3. 字幕构建
uv run python3 tools/generators/subtitle_builder.py --job-dir $JOB

# 4. 一致性检查
uv run python3 tools/pipeline/consistency_gate.py --job-dir $JOB

# 5. 叙事排序 (人工确认文案排版)
uv run python3 tools/pipeline/narrative_planner.py --job-dir $JOB

# 6. 合成
uv run python3 tools/pipeline/produce.py --job-dir $JOB

# 7. 质量报告
uv run python3 tools/pipeline/qc_report.py --job-dir $JOB
```

### YouTube 翻译配音 — 通过 Skill 执行

在 OpenCode 中直接说:
```
帮我加工这个视频 https://www.youtube.com/watch?v=xxxxx
```

或手动逐步:
```bash
cd ~/git/project/video-factory

# 1. 采集
uv run python3 tools/pipeline/ingest.py --url "<URL>"

# 2. LLM 分析 (在 OpenCode 中执行三步翻译 + 数据提取)

# 3. 数据卡片 + 图表 + TTS
uv run python3 tools/generators/card.py --job-dir $JOB
uv run python3 tools/generators/chart.py --job-dir $JOB
uv run python3 tools/generators/tts.py --job-dir $JOB

# 4. 合成
uv run python3 tools/pipeline/produce.py --job-dir $JOB
```

### 查看 Job 状态

```bash
uv run python3 -c "
import json
with open('jobs/<job_id>/job.json') as f:
    d = json.load(f)
print('Status:', d['status'])
for stage, info in d['stages'].items():
    print(f'  {stage}: {info[\"status\"]} (attempt: {info[\"attempt\"]})')
"
```

### 回归测试

```bash
uv run python3 tests/regression/run_regression.py
# 预期: 7/7 PASSED
```

---

## 配置说明

`config.json` — 全局配置, schema v4.0

### 关键配置项

| 分区 | 配置 | 说明 |
|------|------|------|
| `resources` | `whisperx_model: "base"` | ASR 模型 (base/small) |
| `resources` | `edge_tts_max_concurrent: 3` | TTS 并发数 |
| `gates.gate_1` | `max_duration_min: 40` | 视频时长上限 |
| `gates.gate_2` | `script_coverage_min: 0.82` | 脚本覆盖率阈值 |
| `gates.gate_alignment` | `p95_max_s: 0.30` | 字幕对齐 P95 阈值 |
| `gates.gate_consistency` | `min_score: 0.82` | 一致性最低分 |
| `tts` | `voice: "zh-CN-YunxiNeural"` | TTS 语音 |
| `d3_movie_recreation` | `enabled: false` | D3 模式开关 |
| `fingerprint` | `algorithm: "sha256"` | 指纹算法 |

### TTS 语音选项

| 语音 ID | 风格 |
|---------|------|
| `zh-CN-YunxiNeural` | 男声, 新闻播报 (默认) |
| `zh-CN-XiaoxiaoNeural` | 女声, 温暖助手 |
| `zh-CN-YunjianNeural` | 男声, 沉稳纪录片 |
| `zh-CN-XiaoyiNeural` | 女声, 活泼娱乐 |

---

## 文件清单

```
video-factory/
├── config.json              全局配置 (门控阈值, 资源限制, D3 参数)
├── pyproject.toml           uv 项目配置 + 依赖
├── uv.lock                  依赖锁文件
├── docs/
│   ├── guide.md             本文档
│   └── watermark-removal.md 水印去除模块详细文档 (算法/策略/集成点, 后期优化时参考)
├── jobs/                    Job 工作空间 (每个视频一个目录)
│   └── <job_id>/
│       ├── job.json         Job Manifest (状态 + 产物 + 门控结果)
│       └── ...              视频/音频/字幕/卡片等中间产物
├── output/                  最终输出
├── tests/
│   └── regression/
│       └── run_regression.py  7 项回归测试 (D3 pipeline)
└── tools/
    ├── common.py            公共设施 (JobManifest, Gate, TimelineManifest, 文件锁)
    ├── core/                基础能力 (探测/编码/音频/指纹/错误码)
    ├── ops/                 原子操作 (叠加/拼接/切割/特效)
    ├── detect/              检测 (Logo OCR)
    ├── enhance/             增强 (裁切/混音/修复/归一化/场景/字幕/人声分离/水印去除)
    ├── generators/          素材生成 (片头片尾/TTS/卡片/图表/字幕构建)
    └── pipeline/            编排调度 (预检/采集/分析/合成/门控/质量报告)
```

---

*Video Factory v4.0 | Author: Jimi | Last updated: 2026-02-20*
