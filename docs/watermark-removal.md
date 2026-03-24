# 水印去除模块 — 业务文档

> 版本: 2.0 | 作者: Jimi | 日期: 2026-02-19
> 状态: 已实现 (v2 — LaMa inpaint + delogo fallback)

---

## 1. 术语定义 (必读)

本项目中 "watermark" 一词在两个不同上下文中出现, **必须严格区分**:

| 术语 | 含义 | 配置命名空间 | 流水线位置 | 工具 |
|------|------|-------------|-----------|------|
| **Overlay Watermark** (加水印) | 在输出视频上叠加品牌文字/Logo | `production.watermark` | produce 阶段内部 | `produce.py` 内置 `_apply_watermark()` |
| **Watermark Removal** (去水印) | 检测并去除输入视频中已有的固定水印 | `watermark_removal` (顶层) | produce 之前, 独立 stage | `tools/enhance/watermark_removal.py` (新建) |

**命名约束**:
- 配置字段: 去水印一律使用 `watermark_removal.*`, 加水印一律使用 `production.watermark.*`
- 产物路径: 去水印产物前缀 `wm_removal_*`, 加水印产物前缀 `video_watermarked*`
- Stage 名称: `watermark_removal` (非 `watermark` 或 `remove_watermark`)
- Gate 名称: `g7_watermark_removal`
- 日志标签: `[watermark_removal]`

**禁止混用**: 任何代码和配置中, 不得出现语义模糊的 `watermark` 单独使用, 必须通过完整路径 (`watermark_removal.*` 或 `production.watermark.*`) 消歧。

---

## 2. 模块概览

### 2.1 范围

**IN (本期)**:
- 固定水印 (位置不变) 的自动检测与去除
- 单区域: 一个视频只处理一个水印区域
- 三种策略: inpaint (LaMa ML 修复), cover (delogo 覆盖), subtract (数学减法)
- 自动策略选择: LaMa 可用时优先使用 inpaint (9/10 质量), 否则降级到 cover (8/10)
- 独立 CLI 使用 + 流水线集成
- CPU 运行, LaMa 可选依赖 (`pip install simple-lama-inpainting`)

**OUT (不做)**:
- 移动水印 (位置随时间变化的水印)
- 多区域水印 (同一视频的多个水印)
- 自定义检测模型的训练或引入
- 非固定叠加物 (弹幕、滚动字幕等)

### 2.2 策略简述

| 策略 | 原理 | 质量 | 速度 | 依赖 |
|------|------|------|------|------|
| **inpaint** | LaMa 关键帧聚类修复: 提取帧 → 按水印区域相似度聚类 → 每组选代表帧用 LaMa 模型修复 → 纹理噪点注入 → 合成视频 | **9/10** (正常观看几乎不可见) | 中 (~45s/10s 视频, CPU) | `simple-lama-inpainting` |
| **cover** | ffmpeg delogo 滤镜: 基于边缘像素插值重建水印区域 | **8/10** (轻微马赛克) | 快 (单遍 ffmpeg) | 无 (ffmpeg 内置) |
| **subtract** | alpha-blend 反解公式: `content = (observed - wm*a) / (1-a)` | 高 (适用时) | 中 (流式逐帧) | 无 |

**默认策略**: `auto` — LaMa 可用时使用 `inpaint`, 否则降级到 `cover`。`subtract` 仅适用于 alpha ≤ 0.6 的低透明度水印。

---

## 3. 业务流程

```
+-----------+    +-----------+    +-------------+    +-----------+    +-----------+
|  Step 1   |--->|  Step 2   |--->|   Step 3    |--->|  Step 4   |--->|  Step 5   |
|  检测     |    |  定位     |    |  策略选择   |    |  执行     |    |  验证     |
|  Detect   |    |  Locate   |    |  Strategy   |    |  Execute  |    |  Verify   |
+-----------+    +-----------+    +-------------+    +-----------+    +-----------+
     |                |                 |                 |                |
  无水印->跳过    输出bbox坐标    auto/cover/subtract   产出clean视频   Gate G7
```

### Step 1: 水印检测 (Detect)

**目标**: 判断视频中是否存在固定水印。

**输入**: 视频文件路径

**检测逻辑**:
1. 从视频中均匀采样 60 帧 (首尾各跳过 5%)
2. 将每帧转灰度, 计算所有采样帧的逐像素时域标准差 (temporal std map)
3. 计算全帧时域标准差的中位数作为 `global_median_std`
4. 构建"静态遮罩" (static mask): 标准差 < `0.15 * global_median_std` 的像素标记为 1, 其余为 0
5. 形态学闭运算 (5x5 kernel) 填充小孔洞
6. 连通区域分析, 提取所有连通分量

**过滤规则** (满足全部才判定为水印):

| 条件 | 阈值 | 说明 |
|------|------|------|
| 面积下限 | > `max(500, frame_area * 0.0003)` | 排除噪声; 低分辨率 (360p) 时自动按比例缩小阈值 |
| 面积上限 | < 20% 帧面积 | 超大"水印"更可能是静态背景 |
| 位置约束 | 质心距最近角 < 帧对角线 30% | 水印通常在角落或边缘; **本模块只支持角落/边缘水印, 不支持画面中心水印** |
| 矩形度 | > 0.3 (bbox面积/实际面积) | 排除长条形边框等非水印元素 |

**支持范围说明**: 本模块只检测位于画面四角或边缘的固定水印 (台标、频道Logo 等)。位于画面中心的水印因与 position_score 设计不兼容而不在检测范围内, 这是已知限制。

**输出**:
- `has_watermark`: bool — 是否检测到水印
- `detection_confidence`: float [0, 1] — 检测置信度 (基于静态比例和面积)
- `detected_region`: `{x, y, width, height}` 或 null — 水印外接矩形 (绝对像素坐标)

**置信度计算**:
```
confidence = min(1.0, static_ratio * 3.0) * position_score
```
- `static_ratio` = 候选区域内静态像素占比 (越高越可能是水印)
- `position_score` = 1.0 (在角落) / 0.5 (在边缘中部) / 0.3 (在帧中心)

**判定阈值**: `confidence >= 0.4` 判定有水印

### Step 2: 水印定位 (Locate)

**前置条件**: Step 1 判定 `has_watermark = true`

**输出坐标系统**: 绝对像素坐标, 原点为视频帧左上角 (0, 0)

```
坐标格式: { x: int, y: int, width: int, height: int }

示例: { x: 0, y: 0, width: 280, height: 300 }
     表示: 左上角 (0,0) 到右下角 (280, 300) 的矩形区域
```

**bbox 扩展**: 对检测到的连通区域外接矩形四周各扩展 10 像素 (padding), 确保覆盖水印边缘渐变区:
- `x = max(0, bbox.x - 10)`
- `y = max(0, bbox.y - 10)`
- `width = min(frame_width - x, bbox.width + 20)`
- `height = min(frame_height - y, bbox.height + 20)`

**运行时**: 坐标由检测步骤自动产生, 存入 `watermark_removal.detected_region`, 无需用户手动指定。

### Step 3: 策略选择 (Strategy)

**策略源**: 来自 `watermark_removal.strategy` 配置字段

| 配置值 | 行为 |
|--------|------|
| `"auto"` | LaMa 可用 → inpaint; LaMa 不可用 → cover |
| `"inpaint"` | 强制使用 inpaint 策略, 失败时降级到 cover |
| `"cover"` | 强制使用 cover (delogo) 策略 |
| `"subtract"` | 强制使用 subtract 策略, 失败时降级到 inpaint → cover |

**`auto` 的选择规则**:
1. 检查 `simple-lama-inpainting` 是否已安装
2. 可用 → 使用 `inpaint` (9/10 质量)
3. 不可用 → 使用 `cover` (8/10 质量, 零依赖)

**降级链**: `subtract → inpaint → cover`

所有策略失败时按此链降级, 确保始终有输出。

**subtract 降级条件** (仅当用户显式指定 `"subtract"` 时触发):

| 序号 | 降级条件 | 降级动作 |
|------|---------|---------|
| 1 | 采样帧数 < 30 | 降级到 inpaint/cover, 记录 `E_WMR_INSUFFICIENT_FRAMES` |
| 2 | alpha_max < 0.05 | 降级到 inpaint/cover, 记录 `E_WMR_ALPHA_TOO_LOW` |
| 3 | alpha_p95 > 0.95 | 降级到 inpaint/cover, 记录 `E_WMR_ALPHA_TOO_HIGH` |
| 4 | 执行过程中异常 | 降级到 inpaint/cover, 记录 `E_WMR_SUBTRACT_EXCEPTION` |

### Step 4: 执行 (Execute)

#### 4a. Inpaint 策略 (LaMa 关键帧聚类修复)

**原理**: 使用 LaMa (Large Mask Inpainting) 深度学习模型对水印区域进行内容生成修复

**关键帧聚类算法**:
1. 提取视频全量帧
2. 计算相邻帧在水印区域的 MSE (阈值 50.0)
3. MSE 跳变处分割为不同聚类; 同一聚类内的帧水印背景相似
4. 每个聚类选取中间帧作为代表帧, 仅对代表帧运行 LaMa 推理
5. 将修复结果通过 alpha-blend + 纹理噪点注入应用到聚类内所有帧
6. 重组为视频并保留原始音轨

**Mask 参数** (已验证):
- 水印区域外扩 15px (确保完全覆盖)
- 上下文区域外扩 40px (给 LaMa 提供周围像素参考)
- Gaussian 羽化 (kernel=21, sigma=7) + 实心核心 (margin=10px)
- 纹理噪点注入强度 0.3 (从水印下方区域采样高频噪点)

**产物**: `{job_dir}/wm_removal_inpainted.mp4`

#### 4b. Cover 策略 (ffmpeg delogo)

**原理**: ffmpeg 内置 delogo 滤镜, 基于边缘像素插值重建水印区域

**执行**: 单遍 ffmpeg 处理, `-vf delogo=x=X:y=Y:w=W:h=H`

**产物**: `{job_dir}/wm_removal_covered.mp4`

#### 4c. Subtract 策略

**原理**: alpha-blend 反解公式恢复原始内容

**核心公式**:
```
content[x,y,t] = (observed[x,y,t] - watermark_template[x,y] * alpha[x,y]) / (1 - alpha[x,y])
```

**执行阶段**:

| 子步骤 | 输入 | 输出 | 说明 |
|--------|------|------|------|
| 4b-1. Alpha 估算 | 采样帧 (100帧) | alpha_map (h*w float32) | 时域方差比推算 + guided filter 平滑 |
| 4b-2. 模板估算 | 采样帧 + alpha_map | watermark_template (h*w*3 float64) | 时域中值投影 + guided filter |
| 4b-3. 逐帧减法 | 全量帧 (流式) + alpha + template | 输出视频 | float64 精度运算, 流式处理不加载全量帧 |

**改进点** (相对于原型 `watermark_subtract.py`):
1. **时域中值投影模板**: 用时域中值 (而非最暗帧) 估算水印模板, 降低极端帧的影响
2. **Guided filter**: 对 alpha_map 使用 guided filter (而非 Gaussian) 保留边缘结构
3. **Float64 精度**: 减法运算使用 float64 避免浮点累积误差
4. **流式处理**: 通过 ffmpeg pipe 流式读写帧, 不将全量帧加载到内存

**产物**: `{job_dir}/wm_removal_subtracted.mp4` — 完整视频, 水印区域数学恢复

### Step 5: 验证 (Verify) — Gate G7

**gate_id**: `g7_watermark_removal`

**检查项**:

| Gate ID | 检查内容 | 通过条件 | 失败处理 |
|---------|---------|---------|---------|
| `g7.1_output_exists` | 输出文件存在且大小 > 0 | 文件存在且 st_size > 0 | 标记 stage failed |
| `g7.2_duration` | 时长偏差 | abs(output_dur - input_dur) / input_dur <= 0.005 (0.5%) | 标记 stage failed |
| `g7.3_resolution` | 分辨率不变 | output_width == input_width AND output_height == input_height | 标记 stage failed |
| `g7.4_region_diff` | 水印区域确实被处理 | 水印区域 input vs output 的 MSE > 10.0 | 记录 warning (不阻断) |
| `g7.5_no_regression` | 非水印区域无退化 | 非水印区域 input vs output 的 PSNR > 40 dB | 标记 stage failed |

**对 subtract 策略的额外检查**:

| Gate ID | 检查内容 | 通过条件 | 失败处理 |
|---------|---------|---------|---------|
| `g7.6_subtract_quality` | 减法质量评分 | 水印区域与相邻干净区域的直方图相似度 > 0.6 | 降级到 cover (见 Step 3 降级规则 #3) |

**质量评分算法**:
1. 从输出视频采样 10 帧
2. 在每帧中, 提取水印区域和同尺寸相邻干净区域
3. 计算两个区域灰度直方图的 Bhattacharyya 系数 (范围 [0,1], 越高越相似)
4. 取 10 帧的平均值作为最终评分

---

## 4. 数据模型

### 4.1 配置: `watermark_removal` (job.json 顶层)

```json
{
  "watermark_removal": {
    "strategy": "auto",
    "detected_region": null,
    "detection_confidence": 0.0,
    "has_watermark": false,
    "executed_strategy": null,
    "fallback_reason": null,
    "subtract_params": {
      "sample_frames": 100,
      "alpha_smooth_sigma": 3.0,
      "strength": 1.0,
      "n_dark_frames": 20,
      "guided_filter_radius": 8,
      "guided_filter_eps": 0.01
    }
  }
}
```

**字段说明**:

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `strategy` | string | `"auto"` | 用户指定策略: `auto` / `cover` / `subtract` |
| `detected_region` | object or null | null | 检测到的水印区域 `{x, y, width, height}`, 全部为绝对像素整数 |
| `detection_confidence` | float | 0.0 | 检测置信度 [0, 1] |
| `has_watermark` | bool | false | 是否检测到水印 |
| `executed_strategy` | string or null | null | 实际执行的策略 (可能因降级与 strategy 不同) |
| `fallback_reason` | string or null | null | 降级原因 error code (未降级时为 null) |
| `subtract_params` | object | (见上) | subtract 策略的参数 (仅当 strategy=subtract 时生效) |

**`detected_region` 结构**:
```json
{
  "x": 0,
  "y": 0,
  "width": 290,
  "height": 310
}
```

### 4.2 产物: `artifacts.watermark_removal`

```json
{
  "artifacts": {
    "watermark_removal": {
      "output_video": "",
      "detection_mask_path": "",
      "alpha_map_path": "",
      "template_image_path": ""
    }
  }
}
```

| 字段 | 说明 | 产出条件 |
|------|------|---------|
| `output_video` | 去水印后的完整视频路径 | 执行了 cover 或 subtract |
| `detection_mask_path` | 检测到的水印区域可视化 (PNG, 白色=水印) | 检测到水印时 |
| `alpha_map_path` | alpha 估算热力图 (PNG, 仅 subtract 策略) | strategy=subtract 且执行了估算 |
| `template_image_path` | 水印模板可视化 (PNG, 仅 subtract 策略) | strategy=subtract 且执行了估算 |

### 4.3 Stage: `stages.watermark_removal`

```json
{
  "stages": {
    "watermark_removal": {
      "status": "pending",
      "attempt": 0,
      "error_code": null,
      "started_at": null,
      "finished_at": null
    }
  }
}
```

**状态机**:
```
pending -> running -> done     (正常完成, 包括"无水印跳过"的情况)
pending -> running -> failed   (不可恢复错误)
pending -> skipped             (流水线模式未启用此 stage 时)
```

**注意**: "未检测到水印" 的结果是 `status: "done"`, 不是 `skipped`。`skipped` 仅表示该 stage 在当前流水线配置中未被激活。

### 4.4 Gate 指标: `gates.metrics.g7_watermark_removal`

```json
{
  "gates": {
    "metrics": {
      "g7_watermark_removal": {
        "duration_s": 12.5,
        "peak_memory_mb": 256.0,
        "detection_result": "found",
        "detection_confidence": 0.82,
        "detected_region": { "x": 0, "y": 0, "width": 290, "height": 310 },
        "requested_strategy": "auto",
        "executed_strategy": "cover",
        "fallback_reason": null,
        "g7_1_output_exists": true,
        "g7_2_duration_diff_pct": 0.001,
        "g7_3_resolution_match": true,
        "g7_4_region_diff_mse": 45.2,
        "g7_5_nonregion_psnr_db": 52.3
      }
    }
  }
}
```

---

## 5. 策略规则 (完整判定树)

```
用户配置 watermark_removal.strategy
|
+-- "auto"
|   +-- Step 1 检测: has_watermark?
|       +-- false -> done (跳过, 无水印)
|       +-- true  -> LaMa 可用?
|           +-- yes -> 执行 inpaint -> Gate G7 验证 -> done
|           +-- no  -> 执行 cover (delogo) -> Gate G7 验证 -> done
|
+-- "inpaint"
|   +-- Step 1 检测: has_watermark?
|       +-- false -> done
|       +-- true  -> 执行 inpaint
|           +-- 异常? -> 降级 cover
|           +-- 成功 -> Gate G7 验证 -> done
|
+-- "cover"
|   +-- Step 1 检测: has_watermark?
|       +-- false -> done
|       +-- true  -> 执行 cover (delogo) -> Gate G7 验证 -> done
|
+-- "subtract"
    +-- Step 1 检测: has_watermark?
        +-- false -> done
        +-- true  -> 检查降级条件
            +-- 条件不满足 -> 降级 inpaint (LaMa 可用) 或 cover
            +-- 条件满足 -> 执行 subtract
                +-- 异常? -> 降级 inpaint 或 cover
                +-- 成功 -> Gate G7 验证 -> done
```

**降级链总结**: `subtract → inpaint → cover → done`

- inpaint 失败时降级到 cover
- subtract 失败时降级到 inpaint (如 LaMa 可用), 再失败降级到 cover
- cover (delogo) 本身没有降级路径, 是最终兜底
- 降级时, `executed_strategy` 记录实际执行的策略, `fallback_reason` 记录降级原因

---

## 6. 边界条件与异常处理

| 场景 | 检测 | 处理规则 | 记录 |
|------|------|---------|------|
| **无水印** | detection_confidence < 0.4 | 标记 `has_watermark: false`, stage status -> done, 不生成产物, produce 使用原始视频 | `detection_result: "none"` |
| **水印占屏比 > 20%** | 连通区域面积 > 帧面积 20% | 判定为非水印 (可能是静态背景或边框), 按"无水印"处理 | `detection_result: "rejected_too_large"`, gate warning |
| **视频太短 (< 30 帧)** | 帧数不足以做时域统计 | 若 strategy=auto/cover: 仍尝试检测 (用全量帧), 检测到则执行 cover; 若 strategy=subtract: 降级到 cover | `fallback_reason: "E_WMR_INSUFFICIENT_FRAMES"` |
| **视频太短 (< 10 帧)** | 极短视频 | 跳过水印去除, stage status -> done | `detection_result: "skipped_too_short"` |
| **cover 后仍有残留** | G7.4 region_diff_mse 较低 | 不做二次处理, 记录 warning, 流水线继续 | `gate warning: "cover_residual_low"` |
| **subtract 结果质量差** | G7.6 quality < 0.6 | 自动降级到 cover, 重新执行 cover 策略 | `fallback_reason: "E_WMR_SUBTRACT_QUALITY_FAIL"` |
| **subtract 过程异常** | Python 异常 (OOM, NaN, 除零等) | catch -> 降级到 cover | `fallback_reason: "E_WMR_SUBTRACT_EXCEPTION"` |
| **检测误判 (False Positive)** | 把非水印静态区域判为水印 | 执行 cover 后对该区域模糊处理, 不影响视频其余部分; 因为是局部操作, 影响有限 | `gate warning: "possible_false_positive"` (当 confidence < 0.6 时) |
| **输入视频损坏** | ffprobe/ffmpeg 失败 | stage status -> failed, error_code -> `E_WMR_INPUT_CORRUPT` | gate failed 记录 |
| **磁盘空间不足** | 输出写入失败 | stage status -> failed, error_code -> `E_WMR_DISK_FULL` | gate failed 记录 |

**Error Code 清单**:

| Code | 含义 | 可恢复 |
|------|------|--------|
| `E_WMR_INPUT_CORRUPT` | 输入视频无法读取 | 否 |
| `E_WMR_DISK_FULL` | 磁盘空间不足 | 否 |
| `E_WMR_INSUFFICIENT_FRAMES` | 帧数不足以做 subtract 的时域统计 | 是 (降级 cover) |
| `E_WMR_ALPHA_TOO_LOW` | 估算 alpha 过低, subtract 无意义 | 是 (降级 cover) |
| `E_WMR_ALPHA_TOO_HIGH` | 估算 alpha 过高 (p95>0.95), 分母趋零致数值不稳定 | 是 (降级 cover) |
| `E_WMR_SUBTRACT_QUALITY_FAIL` | subtract 执行后质量评分不达标 | 是 (降级 inpaint/cover) |
| `E_WMR_SUBTRACT_EXCEPTION` | subtract 过程中发生异常 | 是 (降级 inpaint/cover) |
| `E_WMR_INPAINT_EXCEPTION` | inpaint (LaMa) 过程中发生异常 | 是 (降级 cover) |

---

## 7. 性能预算

**约束**: 5 分钟视频 (30fps, 1080p, ~9000 帧) 总处理时间 < 60 秒, CPU only。

### 各阶段时间分配

| 阶段 | cover 路径 | subtract 路径 | 说明 |
|------|-----------|--------------|------|
| 帧采样 + 检测 | ~5s | ~5s | 采样 60 帧, numpy 统计, 连通区域分析 |
| Alpha + 模板估算 | -- | ~5s | 采样 100 帧, 方差计算 + 中值统计 + guided filter |
| 执行 (cover) | ~15s | -- | 单遍 ffmpeg, boxblur 滤镜 |
| 执行 (subtract) | -- | ~35s | ffmpeg pipe 流式: 读帧 -> numpy 减法 -> 写帧 |
| Gate G7 验证 | ~3s | ~5s | ffprobe + 采样帧比对 |
| **合计** | **~23s** | **~50s** | 均在 60s 预算内 |

### 内存预算

| 阶段 | 峰值内存 | 说明 |
|------|---------|------|
| 检测 (采样 60 帧) | ~1.2 GB | 60 * 1920*1080*3 * 4bytes (float32) |
| 估算 (采样 100 帧) | ~2.0 GB | 100 帧 + alpha_map + template |
| 执行 (流式) | ~50 MB | 单帧 + alpha_map + template 常驻 |

**关键设计**: 执行阶段必须使用流式处理 (ffmpeg pipe), 不加载全量帧到内存。仅检测和估算阶段需要多帧同时在内存。

---

## 8. 与现有流水线的集成点

### 8.1 新增 Stage 注册

**文件**: `tools/common.py`

| 变更项 | 当前值 | 变更后 |
|--------|-------|--------|
| `OPTIONAL_STAGES` | `("enhance", "scene_split", "scene_map", "scene_assemble")` | `("enhance", "scene_split", "scene_map", "scene_assemble", "watermark_removal")` |
| `STAGE_TO_JOB_STATUS` | 无 `watermark_removal` | 新增 `"watermark_removal": "producing"` |
| `get_active_stages()` | 无 watermark_removal 逻辑 | 当 `config.enhance_enabled` 列表包含 `"watermark_removal"` 时包含该 stage (复用现有 enhance_enabled 机制, 不新增独立开关) |
| `_ensure_manifest_defaults()` | 无 watermark_removal 默认值 | 新增 watermark_removal 配置和 artifacts 默认值 |

### 8.2 Produce 输入选择链扩展

**文件**: `tools/pipeline/produce.py` -> `_pick_source_video_path()`

当前优先级链:
```
inpainted_video -> subtitled_video -> cropped_video -> normalized_video -> scene_assembled_path -> video_path
```

变更后优先级链 (watermark_removal 输出作为最高优先):
```
wm_removal_output -> inpainted_video -> subtitled_video -> cropped_video -> normalized_video -> scene_assembled_path -> video_path
```

**新增 candidate 条目**:
```python
(
    _safe_str(_as_dict(artifacts.get("watermark_removal")).get("output_video")),
    "artifacts.watermark_removal.output_video",
    "watermark_removal",
)
```

**启用控制**: `config.enhance_enabled` 列表中包含 `"watermark_removal"` 时, produce 才会选取 watermark_removal 的产物。这是**唯一的激活开关**, 与 stage 激活条件一致, 不存在双开关。

### 8.3 流水线执行顺序

**位置**: scene_assemble 之后, produce 之前

```
... -> scene_assemble (可选) -> watermark_removal (可选) -> produce
```

**激活条件**: `config.enhance_enabled` 列表包含 `"watermark_removal"` (统一单一开关, 不新增 `watermark_removal_enabled`)

**无水印时的行为**: watermark_removal stage 正常执行检测, 判定无水印后复制 input 到 output 路径, stage status -> done; produce 使用该 output 路径 (内容与 input 相同)。

### 8.4 Gate 注册

**新增 Gate**: `g7_watermark_removal`

| Gate ID | 检查阶段 | 位置 |
|---------|---------|------|
| `g7_watermark_removal` | watermark_removal stage 完成后 | 在 stage done 之前检查 |

**与现有 Gate 的关系**:
- G1 (Ingest) → G2 (LLM) → G3 (TTS) → G4 (Produce) → G5a (Enhance) → G6 (Scene) → **G7 (Watermark Removal)**
- G7 在 watermark_removal stage 内部执行, 不影响其他 gate
- **注意**: Gate 编号沿用历史递增, 不代表执行先后顺序。实际执行顺序以流水线位置为准 (scene_assemble → watermark_removal → produce)

### 8.5 CLI 接口

**独立使用**:
```bash
cd ~/git/project/video-factory && uv run python3 tools/enhance/watermark_removal.py \
  --input video.mp4 \
  --output clean.mp4 \
  --strategy cover
```

**流水线集成使用**:
```bash
cd ~/git/project/video-factory && uv run python3 tools/enhance/watermark_removal.py \
  --job-dir "<JOB_DIR>"
```

**CLI 参数**:

| 参数 | 必填 | 默认值 | 说明 |
|------|------|--------|------|
| `--job-dir` | 二选一 | -- | 流水线模式: 从 job.json 读取配置 |
| `--input` | 二选一 | -- | 独立模式: 输入视频路径 |
| `--output` | 独立模式必填 | -- | 独立模式: 输出视频路径 |
| `--strategy` | 否 | `auto` | 策略选择: auto / cover / subtract |
| `--log-level` | 否 | `INFO` | 日志级别 |

**互斥规则**: `--job-dir` 和 `--input` 二选一, 不可同时指定。

### 8.6 配置文件扩展

**文件**: `config.json`

在 `enhance_enabled` 列表中新增 `"watermark_removal"` 选项:
```json
{
  "enhance_enabled": ["normalize", "watermark_removal"],
  "watermark_removal_strategy": "auto"
}
```

**激活方式**: 在 `enhance_enabled` 列表中包含 `"watermark_removal"` 即可激活 (复用现有机制, 不新增独立开关)。

**`watermark_removal_strategy`**: 全局默认策略, 可被 job.json 中的 `watermark_removal.strategy` 覆盖。

### 8.7 需要变更的现有文件汇总

| 文件 | 变更内容 | 风险 |
|------|---------|------|
| `tools/common.py` | OPTIONAL_STAGES 新增, STAGE_TO_JOB_STATUS 新增, get_active_stages() 中 enhance_enabled 新增 watermark_removal, _ensure_manifest_defaults() 新增默认值 | 中 — 核心基础设施, 需仔细测试 schema 兼容性 |
| `tools/pipeline/produce.py` | _pick_source_video_path() 新增 watermark_removal candidate (最高优先级) | 低 — 仅增加一个 candidate, 不影响现有逻辑 |
| `config.json` | enhance_enabled 列表新增 watermark_removal 选项, 新增 watermark_removal_strategy | 低 — 新增字段, 默认不含该选项 |
| `tools/enhance/inpaint.py` | 无变更 (watermark_removal 是独立模块, 不复用 inpaint) | 无 |

### 8.8 新建文件

| 文件 | 用途 |
|------|------|
| `tools/enhance/watermark_removal.py` | 水印去除工具主文件 (CLI + 流水线入口) |
| `tools/enhance/wm_detect.py` | 水印检测与定位逻辑 (被 watermark_removal.py 调用) |
| `tools/enhance/wm_cover.py` | Cover 策略执行 (ffmpeg 滤镜封装) |
| `tools/enhance/wm_subtract.py` | Subtract 策略执行 (基于原型改进, 流式处理) |

---

## 9. 验收标准

> 所有验收命令均可自动执行, 不依赖人工肉眼判断。

### 9.1 功能验收

**测试 A: 无水印视频应静默跳过**
```bash
# 用一段已知无水印的视频
cd ~/git/project/video-factory && uv run python3 tools/enhance/watermark_removal.py \
  --input tests/fixtures/no_watermark.mp4 \
  --output /tmp/test_a_output.mp4 \
  --strategy auto

# 验证: output 文件存在且与 input 内容相同 (复制)
# 退出码 = 0, 日志包含 "no watermark detected"
```

**测试 B: 有水印视频 — cover 策略**
```bash
cd ~/git/project/video-factory && uv run python3 tools/enhance/watermark_removal.py \
  --input tests/fixtures/with_watermark.mp4 \
  --output /tmp/test_b_output.mp4 \
  --strategy cover

# 验证:
# 1. 输出文件存在, 大小 > 0
# 2. 时长偏差 <= 0.5%: ffprobe 比较 input 和 output duration
# 3. 分辨率不变: ffprobe 比较 width/height
# 4. 水印区域已被处理: 采样帧对比 MSE > 10
```

**测试 C: 有水印视频 — subtract 策略**
```bash
cd ~/git/project/video-factory && uv run python3 tools/enhance/watermark_removal.py \
  --input tests/fixtures/with_watermark.mp4 \
  --output /tmp/test_c_output.mp4 \
  --strategy subtract

# 验证: 同测试 B 的 1-4 项
# 额外: 质量评分 >= 0.6 (直方图相似度)
```

**测试 D: subtract 降级到 cover**
```bash
# 用一段极短视频 (< 30 帧)
cd ~/git/project/video-factory && uv run python3 tools/enhance/watermark_removal.py \
  --input tests/fixtures/short_with_watermark.mp4 \
  --output /tmp/test_d_output.mp4 \
  --strategy subtract

# 验证:
# 1. 输出文件存在 (降级后 cover 仍应成功)
# 2. 日志包含 "fallback to cover" 和降级原因
```

**测试 E: 流水线集成**
```bash
# 在一个已有 job 的目录中运行
cd ~/git/project/video-factory && uv run python3 tools/enhance/watermark_removal.py \
  --job-dir "<JOB_DIR>"

# 验证:
# 1. job.json 中 stages.watermark_removal.status == "done"
# 2. job.json 中 watermark_removal.has_watermark 有值
# 3. 若检测到水印: artifacts.watermark_removal.output_video 非空
# 4. gates.metrics.g7_watermark_removal 有完整指标
```

### 9.2 性能验收

```bash
# 准备 5 分钟测试视频
time cd ~/git/project/video-factory && uv run python3 tools/enhance/watermark_removal.py \
  --input tests/fixtures/5min_with_watermark.mp4 \
  --output /tmp/perf_test.mp4 \
  --strategy cover

# 验证: real time < 60s

time cd ~/git/project/video-factory && uv run python3 tools/enhance/watermark_removal.py \
  --input tests/fixtures/5min_with_watermark.mp4 \
  --output /tmp/perf_test_sub.mp4 \
  --strategy subtract

# 验证: real time < 60s
```

### 9.3 兼容性验收

```bash
# 现有流水线在 watermark_removal_enabled=false 时行为不变
# 1. 创建 job, 不启用 watermark_removal
# 2. 执行完整 factory 流水线
# 3. 验证 produce 输出与启用前完全一致
# 4. 验证 stages.watermark_removal.status == "skipped"
```

### 9.4 Gate 验收清单

| Gate | 验证命令 | 预期结果 |
|------|---------|---------|
| G7.1 | `ls -la {output}` | 文件存在, 大小 > 0 |
| G7.2 | `ffprobe -v 0 -show_entries format=duration` 对比 input/output | 偏差 <= 0.5% |
| G7.3 | `ffprobe -v 0 -show_entries stream=width,height` 对比 input/output | 完全相同 |
| G7.4 | Python: 采样帧水印区域 MSE 计算 | MSE > 10.0 |
| G7.5 | Python: 采样帧非水印区域 PSNR 计算 | PSNR > 40 dB |
| G7.6 | Python: 直方图 Bhattacharyya 系数 (仅 subtract) | > 0.6 |

---

## 附录 A: 与现有 inpaint.py 的关系

`tools/enhance/inpaint.py` 是一个通用的遮挡物擦除占位工具, 与本模块**独立**:

| 维度 | inpaint.py | wm_inpaint.py (本模块) |
|------|-----------|---------------------|
| 用途 | 通用遮挡物擦除 (需手动指定 mask) | 固定水印自动检测 + 去除 |
| 方法 | LaMa 全帧推理 | LaMa 关键帧聚类 + 纹理注入 |
| 流水线位置 | enhance 阶段内 | 独立 stage, scene_assemble 后 |
| 配置命名空间 | `enhancement.lama_inpaint` | `watermark_removal` |

**共存时的 produce 输入优先链**: `wm_removal_output > inpainted_video > ...`

## 附录 B: 方案验证记录与问题汇总

### B.1 测试环境

- 视频来源: YouTube 动漫 (https://www.youtube.com/watch?v=0R5yV9QHdhQ)
- 测试片段: 10s, 1920x1080, 25fps, AV1→H.264
- 水印: "白鲸号" logo + 文字, 左上角, 不透明度 ~70-85%
- 检测结果: region (76, 59, 148x186), confidence 1.0

### B.2 各方案测试结果

| 方案 | 全帧评分 | 裁剪评分 | 关键问题 | 结论 |
|------|---------|---------|---------|------|
| boxblur 覆盖 | 5/10 | — | 明显矩形色块, 一眼可见 | ❌ 废弃 |
| boxblur + 30px 羽化 | 5.5/10 | — | 色块略柔和但仍不可接受 | ❌ 废弃 |
| subtract (数学反算) | — | — | alpha p95=0.982 > 0.95 阈值, 被拒绝降级 | ❌ 不适用 (alpha 太高) |
| **ffmpeg delogo** | **8/10** | 3/10 | 边缘有轻微纵向条纹/马赛克感 | ✅ 作为兜底 |
| delogo + bilateral 滤波 | 4/10 | 2/10 | 反而更差, 过度平滑产生塑料感 | ❌ 废弃 |
| **LaMa 单帧** | **8.5/10** | 7/10 | 底部边缘轻微残留 (mask 偏小) | ✅ 验证可行 |
| **LaMa 关键帧聚类** | **9/10** | 6.8/10 | 正常观看几乎不可见, 放大才有轻微平滑 | ✅✅ 最终采用 |
| LaMa 聚类 + 纹理噪点 | **9/10** | ~7/10 | 纹理注入减少平滑感 | ✅✅ 生产版本 |

### B.3 关键发现

1. **boxblur 根本不适合做水印去除** — 无论怎么调参数 (羽化、模糊半径), 都会产生可见的矩形区域
2. **ffmpeg delogo 远优于 boxblur** — 使用边缘像素插值而非模糊, 无矩形 patch 痕迹
3. **bilateral 滤波后处理使 delogo 效果更差** — 与预期相反, 动漫线条被过度平滑
4. **Alpha 0.6-0.9 是 "死区"** — 大多数真实水印的透明度在此区间, 数学反算 (subtract) 在此区间噪声放大严重, 效果不如 delogo/LaMa
5. **LaMa 对小裁剪区域推理很快** — 188x226 crop: 0.71s/帧 CPU, 关键帧聚类后 10s 视频只需处理 ~97 帧
6. **LaMa 会将输入 pad 到 8 的倍数** — 258px → 264px, 必须在推理后 resize 回原始尺寸
7. **泊松融合 (seamlessClone) 在此场景有害** — 将修复结果混合回原图时, 水印从 dst 泄漏回 src
8. **纹理噪点注入能减少 LaMa 的 "过平滑" 感** — 从水印下方区域采样高频噪点, 以 0.3 强度叠加

### B.4 性能数据

| 指标 | 10s 测试视频 | 估算 5min 视频 |
|------|------------|---------------|
| 总帧数 | 250 | ~7500 |
| 聚类数 (MSE=50) | 97 (39%) | ~2900 (动作场景) / ~500 (对话场景) |
| LaMa 推理时间 | 37s (0.38s/帧) | ~18min (动作) / ~3min (对话) |
| 帧提取 + 合成 | ~8s | ~2min |
| **总耗时** | **~45s** | **~5-20min** |

> 注: 长视频性能超出 60s 预算, 后续可通过 MPS/GPU 加速 (3-5x) 或提高聚类阈值优化

### B.5 文件清单

| 文件 | 用途 | 状态 |
|------|------|------|
| `tools/enhance/wm_detect.py` | 水印检测 (时域统计) | 未改动 |
| `tools/enhance/wm_cover.py` | Cover 策略 (delogo, 替换了 boxblur) | v2 已改动 |
| `tools/enhance/wm_inpaint.py` | Inpaint 策略 (LaMa 关键帧聚类) | v2 新建 |
| `tools/enhance/wm_subtract.py` | Subtract 策略 (alpha 反算) | 未改动 |
| `tools/enhance/watermark_removal.py` | 主入口 + 策略调度 | v2 已改动 |
