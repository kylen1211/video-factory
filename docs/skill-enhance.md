# Enhance 模式 — 质感增强 Pipeline

> 由 `video-factory` 技能索引路由到此文档。执行前请确保已读取主技能文件。

## 流程概览

```
需求识别 → 配置生成 → 用户确认 → 执行增强 → Checkpoint
```

---

## 需求识别

| 用户表述 | 识别意图 | 对应工具 |
|----------|----------|----------|
| "声音忽大忽小" / "统一音量" | 响度问题 | `normalize.py` |
| "转成竖屏" / "裁剪视频" | 比例转换 | `crop.py` |
| "去掉水印" / "擦除文字" | 画面修复 | `inpaint.py` |
| "背景音太大" / "人声听不清" | 混音问题 | `ducking.py` |
| "字幕好看点" / "动态字幕" | 字幕样式 | `subtitle.py` |
| "找到镜头切换点" | 分析需求 | `scene.py` |

**可多选**: 如用户说"帮我优化一下" → Agent 检查 job.json 并推荐:
- 如果有 TTS → 推荐 `normalize.py` + `ducking.py`
- 如果横屏要做竖屏 → 推荐 `crop.py`

---

## Step 1: 配置生成

根据识别的需求生成 `enhancement.*` JSON, 写入 job.json。
**必须向用户确认**: 用表格展示要执行的增强项。

---

## Step 2: 执行增强 (串行执行)

```bash
# 响度归一化
cd ~/git/project/video-factory && uv run python3 tools/enhance/normalize.py --job-dir "<JOB_DIR>"

# 智能裁剪
cd ~/git/project/video-factory && uv run python3 tools/enhance/crop.py --job-dir "<JOB_DIR>"

# 水印擦除
cd ~/git/project/video-factory && uv run python3 tools/enhance/inpaint.py --job-dir "<JOB_DIR>"

# 背景音闪避
cd ~/git/project/video-factory && uv run python3 tools/enhance/ducking.py --job-dir "<JOB_DIR>"

# 字幕特效
cd ~/git/project/video-factory && uv run python3 tools/enhance/subtitle.py --job-dir "<JOB_DIR>"
```

**执行顺序**: normalize → crop → inpaint → ducking → subtitle (后者依赖前者输出)

### ✅ Checkpoint (Enhance)

| 检查项 | 方式 |
|--------|------|
| 各阶段状态为 done | 读 job.json `stages.enhance` |
| 输出文件存在 | 检查 `artifacts.enhance.*` |
| G5a 硬指标通过 | 响度 ±2 LUFS, 峰值 ≤-1.0 dBTP |

**Agent 视觉评审** (look_at 关键帧):
- 裁剪后人物/主体未被切掉
- 水印擦除区域自然无痕迹
- 字幕清晰可读, 特效正常

---

## GPU 降级策略

| 工具 | 无 GPU 时行为 |
|------|--------------|
| normalize.py | 正常运行 (纯 FFmpeg) |
| scene.py | 正常运行 (纯 CPU) |
| ducking.py | 正常运行 (pydub) |
| crop.py | CPU fallback (YOLOv8n 支持, 慢 3-5x) |
| inpaint.py | ⚠️ 默认跳过并警告; `--force-cpu` 显式开启 CPU 降级 |
| vocal_separate.py | ⚠️ 默认跳过并警告; `--force-cpu` 启用 (Demucs htdemucs, 慢 5-10x) |
