# Scene 模式 — 场景混编 Pipeline

> 由 `video-factory` 技能索引路由到此文档。执行前请确保已读取主技能文件。

## 流程概览

```
SceneDetect → SceneSplit → LLM评分 → SceneMap → 用户确认 → Assemble
```

**唯一人工确认点**: Step 4 Checkpoint (SceneMap 生成后, Assemble 之前)。其余全自动。

**降级路径**: LLM 评分失败 → 自动降级为 keyword 模式 (`scene_map --mode auto`), 不阻断流程。

---

## Artifact 数据链

```
scene.py          → 写入: artifacts.enhance.scene_changes_path
                  → 写入: stages.scene_detect.status
                     (running/done/failed 生命周期)
                     (注意: 嵌套在 enhance 下!)

scene_split.py    → 读取: artifacts.enhance.scene_changes_path
                  → 读取: artifacts.subtitle_segments
                  → 读取: artifacts.video_path / artifacts.source_video_path
                  → 写入: artifacts.scene_segments
                  → 写入: artifacts.scene_split_path

scene_map.py      → 读取: artifacts.scene_segments (或 artifacts.scene_split_path 作为 fallback)
                  → 读取: artifacts.metadata.duration_s
                  → 写入: artifacts.scene_map_path
                  → 写入: scene_map (job.json 顶层字段)

scene_assemble.py → 读取: artifacts.scene_map_path
                  → 读取: artifacts.source_video_path / artifacts.video_path
                  → 写入: artifacts.scene_assembled_path
                     (注意: 过去时态 assembled, 非 assemble!)
                  → 写入: artifacts.video_path (更新为组装后的输出)
```

> ⚠️ **易错路径**: `scene_changes_path` 在 `artifacts.enhance` 下 (非 `artifacts` 根), `scene_assembled_path` 是过去时态。

---

## 数据格式

### scene_segment (scene_split.py 输出)

```json
{
  "scene_id": "S001",
  "type": "narration",
  "start_s": 0.0,
  "end_s": 5.2,
  "duration_s": 5.2,
  "text": "combined subtitle text",
  "subtitle_count": 3
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `scene_id` | string | 格式 `S001`, `S002`, ... |
| `type` | string | `"narration"` (有字幕) 或 `"visual_only"` (纯画面) |
| `start_s` | float | 片段开始时间 (秒) |
| `end_s` | float | 片段结束时间 (秒) |
| `duration_s` | float | 片段时长 (秒) |
| `text` | string | 该片段内所有字幕的拼接文本 (visual_only 为空) |
| `subtitle_count` | int | 覆盖的字幕条数 (visual_only 为 0) |

### scene_map.json (scene_map.py 输出)

```json
{
  "video_id": "job_id_here",
  "source_duration_s": 120.5,
  "mode": "llm",
  "scoring_source": "llm",
  "auto_config": {
    "target_duration_s": 42.175,
    "min_importance": 2.0,
    "keep_ratio": 0.35
  },
  "scenes": [
    {
      "id": "S001",
      "summary": "一句话摘要",
      "mood": "tense",
      "scores": {
        "narrative_tension": 4,
        "info_density": 2,
        "visual_impact": 3,
        "independence": 3
      },
      "importance": 3,
      "start_s": 0.0,
      "end_s": 5.2,
      "transcript": "原始转录文本",
      "keep": true,
      "user_note": ""
    }
  ]
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `video_id` | string | job ID |
| `source_duration_s` | float | 原视频总时长 |
| `mode` | string | `"llm"` / `"auto"` / `"manual"` / `"hybrid"` |
| `scoring_source` | string | 实际评分来源: `"llm"` / `"keywords"` / `"keyword_fallback"` |
| `auto_config` | object | 自动保留策略参数 |
| `scenes[].id` | string | 场景 ID (对应 scene_segment.scene_id) |
| `scenes[].scores` | object | 4 维度评分, 各 1-5 整数 |
| `scenes[].importance` | int | 综合重要性 1-5 |
| `scenes[].mood` | string | `neutral \| tense \| calm \| exciting \| dramatic \| informative` |
| `scenes[].keep` | bool | 保留决策 |
| `scenes[].user_note` | string | 用户手动备注 (初始为空) |

### LLM 评分文件 (llm_scores.json)

Agent 调用 LLM 评分后写入 `<JOB_DIR>/llm_scores.json`:

```json
[
  {
    "id": "S001",
    "summary": "一句话摘要",
    "mood": "tense",
    "scores": {
      "narrative_tension": 4,
      "info_density": 2,
      "visual_impact": 3,
      "independence": 3
    },
    "importance": 3
  }
]
```

**评分维度**:
- `narrative_tension`: 叙事张力 (1=平淡, 5=高潮)
- `info_density`: 信息密度 (1=空话, 5=核心论点)
- `visual_impact`: 视觉冲击 (1=静态, 5=震撼画面)
- `independence`: 独立性 (1=离开上下文看不懂, 5=完全独立)

---

## Step 1: Scene Detect (场景检测)

```bash
cd ~/git/project/video-factory && uv run python3 tools/enhance/scene.py --job-dir "<JOB_DIR>"
```

**功能**: PySceneDetect 检测镜头切换点。自适应阈值 (根据视频时长自动选择), 强制最短场景时长。

**CLI 参数**:
- `--threshold <float>`: 手动指定阈值 (默认 null = 从 config 自适应)
- `--min-scene-len <seconds>`: 最短场景时长秒数 (默认从 config.json 读取, 通常 1.5s)

**输出** (写入 job.json):
- `artifacts.enhance.scene_changes_path` — 场景切换点 JSON 文件

**阶段生命周期**:
- `scene.py` 启动时调用 `update_stage("scene_detect", "running")`
- 成功时调用 `update_stage("scene_detect", "done")`
- 失败时调用 `update_stage("scene_detect", "failed")`

**torchcodec 预检查**:
- 运行 scenedetect 前会检查 torchcodec 可用性
- 若不可用 (macOS arm64 常见), 仅记录 warning, 不阻断流程
- 后续由 WhisperX fallback 路径兜底

**Gate**: `scene_detect` — 场景数 > 0

### ✅ Checkpoint 1 (Scene Detect)

| 检查项 | 方式 |
|--------|------|
| `stages.scene_detect.status` == "done" | 读 job.json |
| `artifacts.enhance.scene_changes_path` 文件存在且 > 0 | 读 job.json |
| 场景数量合理 (非 0, 非过多) | 读 scene_changes 文件 |

**Agent 决策**:
- 场景数 < 3 → 阈值可能过高, 可尝试 `--threshold` 降低 5-10 重跑
- 场景数 > 视频秒数/2 → 阈值过低, 但 min-scene-len 会兜底, 检查即可

**失败策略**: max_retries=1 (调整阈值重试), 无法恢复则报告用户

---

## Step 2: Scene Split (场景切分)

```bash
cd ~/git/project/video-factory && uv run python3 tools/pipeline/scene_split.py --job-dir "<JOB_DIR>"
```

**功能**: 将 WhisperX 字幕时间戳与场景切换点交叉对齐, 生成片段列表。双向合并消除过短片段, 保留无字幕的纯画面场景 (`type: "visual_only"`)。

**输出** (写入 job.json):
- `artifacts.scene_segments` — 场景片段数组 (见上方数据格式)
- `artifacts.scene_split_path` — 输出 JSON 文件路径

**Gate**: `g6_scene` (scene_split 阶段)
- `g6_scene.1_scene_count`: 场景数 > 0
- `g6_scene.2_coverage`: 字幕覆盖率 ≥ 95%
- `g6_scene.3_min_duration`: 最短片段 ≥ min_segment_duration_s

### ✅ Checkpoint 2 (Scene Split)

| 检查项 | 方式 |
|--------|------|
| `stages.scene_split.status` == "done" | 读 job.json |
| `artifacts.scene_segments` 非空数组 | 读 job.json |
| 无 sub-1s 片段 | 检查 gate g6_scene.3_min_duration |
| 字幕覆盖率 ≥ 95% | 检查 gate g6_scene.2_coverage |

**Agent 决策**:
- 覆盖率 < 95% → 检查是否有大量 visual_only 片段 (正常, 纯画面场景无字幕)
- sub-1s 片段存在 → gate 会警告, 但双向合并应已消除, 若仍有则检查 config.json `scene_split.min_segment_duration_s`

**失败策略**: 若 scene_detect 未产出有效数据 → 回退 Step 1 重跑

---

## Step 3: LLM 评分 (Skill 层执行, 不调 Python Tool)

> 此步骤由 Agent 直接执行 (同 Factory Step 2 模式), 不通过 Python 脚本调用 LLM。

### 3.1 读取场景数据

从 job.json 读取 `artifacts.scene_segments`, 提取每个片段的评分输入:

```json
[
  {"id": "S001", "text": "场景转录文本", "start_s": 0.0, "end_s": 5.2, "duration_s": 5.2},
  {"id": "S002", "text": "...", "start_s": 5.2, "end_s": 12.0, "duration_s": 6.8}
]
```

**字段映射**: scene_segments 中的 `scene_id` → `id` (格式: S001), `text` → `text`

### 3.2 格式化 Prompt

读取 `tools/scoring/prompts/scene_scoring.md` 中的 System Prompt 和 User Prompt Template。

将 `{{scenes_json}}` 替换为上一步提取的 JSON 数组。

### 3.3 调用 LLM

**模型**: Claude (使用当前 Agent 可用的模型, 无需额外配置 API Key)

直接调用 LLM 完成评分。若场景数 > 50, 分批评分 (每批 25 个), 合并结果。

### 3.4 校验输出

LLM 返回的 JSON 数组须满足:
- 每个元素必须包含: `id`, `scores` (4 维度, 1-5 整数), `importance` (1-5), `summary`, `mood`
- `mood` 取值: `neutral | tense | calm | exciting | dramatic | informative`
- `id` 必须与输入的场景 id 一一对应

校验逻辑参考 `tools/scoring/schema.py` 中的 `validate_scores()` 函数。

### 3.5 写入评分文件

将校验通过的 JSON 数组写入 `<JOB_DIR>/llm_scores.json`。

### 3.6 CLI Alternative (Standalone Tool)

For reproducible, automated LLM scoring without Agent involvement:

```bash
cd ~/git/project/video-factory && uv run python3 -m tools.scoring.cli \
  --segments-file <JOB_DIR>/scene_split.json \
  --output <JOB_DIR>/llm_scores.json \
  --strategy fallback
```

**CLI Strategies**:
- `keywords`: Keyword-only scoring (fast, no API needed)
- `llm`: LLM-only scoring (requires API key)
- `fallback`: LLM with automatic keyword fallback on failure (recommended)

**Key options**: `--model`, `--batch-size`, `--max-retries`. See `--help` for full list.

> The CLI uses `tools/scoring/cli.py` -> `strategies.py` -> `llm_scorer.py`. It's independent of the pipeline and can be used standalone for scoring any scene segment JSON.

### ✅ Checkpoint 3 (LLM Scoring)

| 检查项 | 方式 |
|--------|------|
| `llm_scores.json` 文件存在且 > 0 | 检查文件 |
| JSON 数组长度 = scene_segments 数量 | 对比 |
| 所有 scores 值在 1-5 范围内 | 读取校验 |
| importance 分布合理 (非全5, 非全1) | 抽查 |

**Agent 决策**:
- 抽查 3-5 个场景的 summary, 确认 LLM 理解了视频内容
- importance 全部相同 → 评分质量差, 重新调用 (附加 "请区分场景重要性, 避免所有场景同分" 提示)

**失败策略**:
- JSON 格式错误 → 错误信息附加到 prompt 重试 (max_retries=2)
- 2 次失败 → **自动降级**: 跳过 LLM 评分, Step 4 改用 `--mode auto` (关键词评分)
- 降级时在 job.json 记录: `scoring_source: "keyword_fallback"`

---

## Step 4: Scene Map (场景映射)

**LLM 模式** (正常路径):
```bash
cd ~/git/project/video-factory && uv run python3 tools/pipeline/scene_map.py --job-dir "<JOB_DIR>" --mode llm --scores-file "<JOB_DIR>/llm_scores.json"
```

**降级模式** (LLM 评分失败时):
```bash
cd ~/git/project/video-factory && uv run python3 tools/pipeline/scene_map.py --job-dir "<JOB_DIR>" --mode auto
```

**CLI 参数**:
- `--mode {manual,auto,hybrid,llm}`: 评分模式 (llm 需配合 --scores-file)
- `--scores-file <path>`: LLM 评分结果 JSON 路径
- `--target-duration-s <seconds>`: 目标保留时长 (可选, auto/hybrid 参考)

**功能**: 读取评分 → 计算综合分 → 按阈值决定保留/删除 → 生成 scene_map.json

**配置解析**:
- `scene_map.py` 从 `config.json` 的 `scene_map` 段读取 `default_mode` 和 `fallback_mode`
- CLI 未显式传 `--mode` 时, 使用 `default_mode` (默认 `"llm"`)
- LLM 评分失败时, 使用 `fallback_mode` (默认 `"auto"`)

**评分来源标记**:
- `scoring_source` 在 LLM 请求但降级到关键词时写为 `"keyword_fallback"`

**输出** (写入 job.json):
- `artifacts.scene_map_path` — scene_map JSON 文件路径

**Gate**: `g6_scene` (scene_map 阶段)
- `g6_scene.1_scene_count`: 总场景数
- `g6_scene.2_kept_count`: 保留场景数 > 0

### ✅ Checkpoint 4 (Scene Map) — ⚠️ 唯一人工确认点

| 检查项 | 方式 |
|--------|------|
| `stages.scene_map.status` == "done" | 读 job.json |
| `artifacts.scene_map_path` 文件存在 | 读 job.json |
| 保留场景数 > 0 | 检查 gate g6_scene.2_kept_count |
| 保留比例合理 (通常 30%-70%) | 计算 kept/total |

**Agent 决策 — 用表格展示 scene_map 并等待用户确认**:

展示格式:
```
| 场景 | 时间范围 | 时长 | 重要性 | 决策 | 评分来源 | 摘要 |
|------|---------|------|--------|------|---------|------|
| S001 | 0:00-0:05 | 5.2s | 4 | ✅ 保留 | llm | 悬念式引导 |
| S002 | 0:05-0:12 | 6.8s | 2 | ❌ 删除 | llm | 寒暄过渡 |
| S003 | 0:12-0:20 | 8.0s | — | 🎬 保留 | visual_only | (纯画面) |
```

**等待用户**:
- 确认 → 进入 Step 5
- 调整 → 用户可指定 "保留 S002" / "删除 S005" → 修改 scene_map.json 后重新展示
- 重跑 → 用户觉得评分整体不对 → 回到 Step 3 重新评分

**失败策略**: 此步为人工确认, 无自动重试

---

## Step 5: Scene Assemble (场景组装)

```bash
cd ~/git/project/video-factory && uv run python3 tools/pipeline/scene_assemble.py --job-dir "<JOB_DIR>"
```

**CLI 参数**:
- `--fade-duration-s <seconds>`: crossfade 转场时长 (默认 0.5s, 从 config.json 读取)

**功能**: 按 scene_map 执行视频剪辑。3-pass 短片段合并 (backward → forward → extend), 自动裁减过短片段的 crossfade, 遇到无法处理的片段 WARNING 跳过 (不 crash)。

**输出**:
- `<JOB_DIR>/scene_segments/` — 各片段 MP4 文件
- `<JOB_DIR>/scene_assembled.mp4` — 最终拼接视频
- `artifacts.scene_assembled_path` — 输出路径 (写入 job.json, 注意过去时态 `assembled`)
- `artifacts.video_path` — 更新为组装后的输出路径

**Gate**: `g6_scene` (scene_assemble 阶段)
- `g6_scene.3_keep_count`: 实际保留片段数
- `g6_scene.4_output_exists`: 输出文件存在
- `g6_scene.5_output_duration`: 输出时长 > 0

### ✅ Checkpoint 5 (Scene Assemble — 最终验收)

| 检查项 | 方式 |
|--------|------|
| `stages.scene_assemble.status` == "done" | 读 job.json |
| `artifacts.scene_assembled_path` 文件存在且 > 0 | 读 job.json |
| 输出时长与 scene_map 保留总时长大致一致 | 对比 (±5%) |
| 无 WARNING 跳过的关键片段 | 检查日志输出 |

**Agent 视觉评审** (look_at):
```bash
cd ~/git/project/video-factory && uv run python3 -c "
import sys; sys.path.insert(0, 'tools')
from core.probe import extract_keyframes
extract_keyframes('<SCENE_ASSEMBLED_PATH>', '<JOB_DIR>/scene_check', count=3)
"
```
对抽取的关键帧 look_at 确认:
- 画面完整, 无黑屏/花屏
- 转场自然, 无跳帧/卡顿感
- 保留的场景与 scene_map 决策一致

**失败策略**:
- 某片段 ffmpeg 失败 (WARNING 跳过) → 检查原始视频对应时间段是否损坏
- 输出时长偏差 > 5% → 检查 scene_map 是否有误, 回退 Step 4
- max_retries=1, 超过报告用户

---

## 配置参考 (config.json)

```json
{
  "scene_detect": {
    "threshold": null,
    "threshold_auto": true,
    "threshold_rules": {
      "short": {"max_duration_s": 300, "threshold": 30.0},
      "medium": {"max_duration_s": 1200, "threshold": 27.0},
      "long": {"threshold": 24.0}
    },
    "min_scene_len_s": 1.5
  },
  "scene_split": {
    "min_segment_duration_s": 1.5,
    "preserve_visual_only": true
  },
  "scene_assemble": {
    "fade_duration_s": 0.5,
    "min_segment_duration_s": null
  },
  "scene_map": {
    "default_mode": "llm",
    "fallback_mode": "auto",
    "llm_model": null,
    "auto_config": {
      "min_importance": 2.0,
      "keep_ratio": 0.35
    }
  }
}
```

配置解析同时支持平铺键 (如 `scene_map.keep_ratio`) 和嵌套键 (如 `scene_map.auto_config.keep_ratio`)。若同时存在, 嵌套键优先。

**联动规则**:
- `scene_split.min_segment_duration_s` ≥ `scene_assemble.fade_duration_s × 2` (否则 crossfade 无法应用)
- `scene_detect.min_scene_len_s` ≥ `scene_split.min_segment_duration_s` (检测层兜底)

---

## Cookie Support (yt-dlp)

The ingest pipeline supports browser cookie forwarding for age-gated or region-locked videos:

```bash
cd ~/git/project/video-factory && uv run python3 tools/pipeline/ingest.py \
  --url "https://youtube.com/watch?v=xxx" \
  --cookies-from-browser chrome
# OR
  --cookies-file /path/to/cookies.txt
```

**Options**:
- `--cookies-from-browser {chrome,firefox,edge,safari}`: Extract cookies from browser automatically
- `--cookies-file <path>`: Use a Netscape-format cookies.txt file

> Cookie options are passed through to yt-dlp. Use when encountering "Sign in to confirm your age" or geo-restriction errors.

## Auto Cleanup

On each successful `ingest.py` run, the pipeline automatically cleans up old job directories:

- **Trigger**: Called after ingest completes successfully via `maybe_cleanup()`
- **Scope**: Only removes jobs with status `done` or `failed` older than `retention_days` (default: 7)
- **Safety**: Active/running jobs are never deleted. Broken manifests are skipped.

Configuration: `cleanup_old_jobs(workspace_dir, retention_days=7)` in `tools/common.py`.

---

## 错误码参考

### scene.py (场景检测)

| 错误码 | 含义 |
|--------|------|
| `E_SCENE_CSV_MISSING` | 场景检测 CSV 输出缺失 |
| `E_SCENE_CLI_FAILED` | scenedetect CLI 执行失败 |
| `E_SCENE_CLI_MISSING` | scenedetect 命令未安装 |
| `E_SCENE_CSV_INVALID` | CSV 格式无效 |
| `E_SCENE_INPUT_MISSING` | 输入视频文件缺失 |

### scene_split.py (场景切分)

| 错误码 | 含义 |
|--------|------|
| `E_SCENE_SPLIT_SCENE_FILE_NOT_FOUND` | 场景变化文件不存在 |
| `E_SCENE_SPLIT_SCENE_FILE_INVALID` | 场景变化文件格式无效 |
| `E_SCENE_SPLIT_SCENE_EMPTY` | 场景变化文件为空 |
| `E_SCENE_SPLIT_VIDEO_MISSING` | 视频文件缺失 |
| `E_SCENE_SPLIT_SUBTITLE_MISSING` | 字幕数据缺失 |
| `E_SCENE_SPLIT_SUBTITLE_EMPTY` | 字幕数据为空 |
| `E_SCENE_SPLIT_EMPTY` | 切分结果为空 |

### scene_map.py (场景映射)

| 错误码 | 含义 |
|--------|------|
| `E_SCENE_MAP_SPLIT_NOT_FOUND` | scene_split 输出文件不存在 |
| `E_SCENE_MAP_SPLIT_INVALID` | scene_split 数据格式无效 |
| `E_SCENE_MAP_SPLIT_EMPTY` | scene_split 数据为空 |
| `E_SCENE_MAP_SEGMENTS_MISSING` | scene_segments 缺失 |
| `E_SCENE_MAP_EMPTY` | 映射结果为空 |
| `E_SCENE_MAP_GATE_FAILED` | G6 门禁检查失败 |

### scene_assemble.py (场景组装)

| 错误码 | 含义 |
|--------|------|
| `E_SCENE_ASSEMBLE_SCENE_MAP_MISSING` | scene_map 配置缺失 |
| `E_SCENE_ASSEMBLE_SCENE_MAP_NOT_FOUND` | scene_map 文件不存在 |
| `E_SCENE_ASSEMBLE_SCENE_MAP_INVALID` | scene_map 格式无效 |
| `E_SCENE_ASSEMBLE_SCENE_MAP_EMPTY` | scene_map 场景列表为空 |
| `E_SCENE_ASSEMBLE_SEGMENT_INVALID` | 片段参数无效 |
| `E_SCENE_ASSEMBLE_FADE_INVALID` | fade 时长参数无效 |
| `E_SCENE_ASSEMBLE_VIDEO_MISSING` | 源视频缺失 |
| `E_SCENE_ASSEMBLE_VIDEO_NOT_FOUND` | 源视频文件不存在 |
| `E_SCENE_ASSEMBLE_VIDEO_DURATION_INVALID` | 源视频时长无效 |
| `E_SCENE_ASSEMBLE_KEEP_EMPTY` | 无保留片段 |
| `E_SCENE_ASSEMBLE_NO_VALID_SEGMENTS` | 无有效片段可组装 |
| `E_SCENE_ASSEMBLE_GATE_FAILED` | G6 门禁检查失败 |
