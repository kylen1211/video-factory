#!/usr/bin/env python3
"""chart_generator — 动态图表生成器 (Matplotlib)
Author: Jimi
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

import argparse
import importlib
import json
import logging
import uuid
from pathlib import Path
from typing import Any

from tools.common import JobManifest

from tools.core.log_setup import setup_logging

LOGGER = logging.getLogger(__name__)
_mpl: Any = None
_plt: Any = None
_animation: Any = None
_font_manager: Any = None
_mpl_ready = False


class ChartType:
    BAR: str = "bar"
    LINE: str = "line"
    PIE: str = "pie"
    HORIZONTAL_BAR: str = "horizontal_bar"


CHART_SPEC_SCHEMA_EXAMPLE = {
    "chart_type": "bar",
    "title": "2024年各季度收入",
    "data": [{"label": "Q1", "value": 120}, {"label": "Q2", "value": 150}],
    "unit": "亿美元",
    "timestamp_s": 45.0,
    "duration_s": 5.0,
    "animation": "grow",
}


def _ensure_matplotlib() -> None:
    global _mpl, _plt, _animation, _font_manager, _mpl_ready
    if _mpl_ready:
        return
    try:
        _mpl = importlib.import_module("matplotlib")
        _mpl.use("Agg", force=True)
        _plt = importlib.import_module("matplotlib.pyplot")
        _animation = importlib.import_module("matplotlib.animation")
        _font_manager = importlib.import_module("matplotlib.font_manager")
    except Exception as exc:
        raise RuntimeError(f"matplotlib import failed: {exc}") from exc
    _mpl.rcParams["animation.ffmpeg_path"] = "/opt/homebrew/bin/ffmpeg"
    _configure_matplotlib_fonts()
    _mpl_ready = True


def _configure_matplotlib_fonts() -> None:
    """Configure matplotlib to use CJK fonts."""
    if _mpl is None or _font_manager is None:
        return
    candidates = [
        "PingFang SC",
        "Heiti SC",
        "STHeiti",
        "Hiragino Sans GB",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
        "SimHei",
    ]
    installed = {font.name for font in _font_manager.FontManager().ttflist}
    _mpl.rcParams["font.sans-serif"] = [
        x for x in candidates if x in installed
    ] or candidates
    _mpl.rcParams["axes.unicode_minus"] = False


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        if isinstance(value, bool):
            return float(value)
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            return float(value.strip())
    except (TypeError, ValueError):
        return default
    return default


def _to_str(value: Any, default: str = "") -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return default
    return str(value)


def _normalize_data(data: Any) -> list[dict[str, Any]]:
    if not isinstance(data, list):
        return []
    out: list[dict[str, Any]] = []
    for row in data:
        if isinstance(row, dict):
            out.append({str(k): v for k, v in row.items()})
    return out


def _labels_values(data: list[dict[str, Any]]) -> tuple[list[str], list[float]]:
    labels: list[str] = []
    values: list[float] = []
    for i, row in enumerate(data, start=1):
        labels.append(_to_str(row.get("label"), f"Item{i}"))
        values.append(_to_float(row.get("value"), 0.0))
    if not labels:
        return ["N/A"], [0.0]
    return labels, values


def _format_num(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _clamp_duration(duration_s: float) -> float:
    return max(3.0, min(8.0, duration_s))


def _figsize(width: int, height: int) -> tuple[float, float]:
    return max(3.2, width / 100.0), max(2.4, height / 100.0)


def _palette(values: list[float]) -> list[str]:
    pos, neg = (
        ["#4DA3FF", "#60A5FA", "#34D399", "#2DD4BF"],
        ["#FB7185", "#F87171", "#EF4444", "#DC2626"],
    )
    colors: list[str] = []
    p, n = 0, 0
    for v in values:
        if v < 0:
            colors.append(neg[n % len(neg)])
            n += 1
        else:
            colors.append(pos[p % len(pos)])
            p += 1
    return colors


def _apply_style(style: str) -> bool:
    if _plt is None:
        return False
    if style == "transparent":
        _plt.style.use("dark_background")
        return True
    try:
        _plt.style.use(style or "dark_background")
    except Exception:
        LOGGER.warning("unknown style=%s, fallback dark_background", style)
        _plt.style.use("dark_background")
    return False


def _writer(output_path: str, fps: int, transparent: bool) -> Any:
    if transparent or Path(output_path).suffix.lower() == ".webm":
        return _animation.FFMpegWriter(
            fps=fps,
            codec="libvpx-vp9",
            extra_args=["-pix_fmt", "yuva420p", "-b:v", "2M"],
        )
    return _animation.FFMpegWriter(
        fps=fps,
        codec="libx264",
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )


def _save(fig: Any, anim: Any, output_path: str, fps: int, transparent: bool) -> None:
    savefig_kwargs: dict[str, Any] = {"transparent": transparent}
    if transparent:
        savefig_kwargs["facecolor"] = "none"
    anim.save(
        output_path,
        writer=_writer(output_path, fps, transparent),
        fps=fps,
        savefig_kwargs=savefig_kwargs,
    )
    _plt.close(fig)


def generate_bar_chart(
    title: str,
    data: list[dict[str, Any]],
    unit: str = "",
    duration_s: float = 5.0,
    fps: int = 30,
    width: int = 640,
    height: int = 480,
    style: str = "dark_background",
    output_path: str | None = None,
) -> str:
    """Generate animated bar chart as video clip.
    Animation: Bars grow from 0 to final value over first 60% of duration, hold for 40%.
    Returns: path to output video clip (MP4).
    """
    _ensure_matplotlib()
    transparent = _apply_style(style)
    labels, values = _labels_values(data)
    duration_s = _clamp_duration(duration_s)
    out = output_path or f"/tmp/chart_{uuid.uuid4().hex}.mp4"
    Path(out).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = _plt.subplots(figsize=_figsize(width, height), dpi=100)
    fig.patch.set_alpha(0 if transparent else 1)
    if transparent:
        ax.set_facecolor((0, 0, 0, 0))
    frames = max(2, int(round(duration_s * fps)))
    grow_frames = max(1, int(frames * 0.6))
    x = list(range(len(labels)))
    bars = ax.bar(x, [0.0] * len(values), color=_palette(values), alpha=0.92)
    texts = [ax.text(i, 0, "", ha="center", va="bottom", fontsize=9) for i in x]

    ax.set_title(title, fontsize=16, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    if unit:
        ax.set_ylabel(unit)
    ax.grid(axis="y", alpha=0.3)
    max_abs = max(max(abs(v) for v in values), 1.0)
    ax.set_ylim(
        min(0.0, min(values) - 0.2 * max_abs), max(0.0, max(values) + 0.2 * max_abs)
    )

    def _update(frame: int) -> list[Any]:
        progress = 1.0 if frame >= grow_frames else frame / float(grow_frames)
        artists: list[Any] = []
        for i, bar in enumerate(bars):
            value_now = values[i] * progress
            bar.set_height(value_now)
            texts[i].set_position(
                (i, value_now + (0.03 * max_abs if value_now >= 0 else -0.08 * max_abs))
            )
            texts[i].set_text(f"{_format_num(value_now)}{unit}")
            artists.extend([bar, texts[i]])
        return artists

    anim = _animation.FuncAnimation(
        fig, _update, frames=frames, interval=1000 / fps, blit=False, repeat=False
    )
    _save(fig, anim, out, fps, transparent)
    return out


def generate_line_chart(
    title: str,
    data: list[dict[str, Any]],
    unit: str = "",
    duration_s: float = 5.0,
    fps: int = 30,
    width: int = 640,
    height: int = 480,
    style: str = "dark_background",
    output_path: str | None = None,
) -> str:
    """Generate animated line chart. Line draws progressively left to right."""
    _ensure_matplotlib()
    transparent = _apply_style(style)
    labels, values = _labels_values(data)
    duration_s = _clamp_duration(duration_s)
    out = output_path or f"/tmp/chart_{uuid.uuid4().hex}.mp4"
    Path(out).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = _plt.subplots(figsize=_figsize(width, height), dpi=100)
    fig.patch.set_alpha(0 if transparent else 1)
    if transparent:
        ax.set_facecolor((0, 0, 0, 0))
    x = list(range(len(labels)))
    color = _palette(values)[0]
    (line,) = ax.plot([], [], color=color, linewidth=2.8, marker="o", markersize=6)
    area = ax.fill_between([], [], [], color=color, alpha=0.2)
    tag = ax.text(0, 0, "", fontsize=10)

    ax.set_title(title, fontsize=16, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    if unit:
        ax.set_ylabel(unit)
    ax.grid(alpha=0.3)
    max_abs = max(max(abs(v) for v in values), 1.0)
    ax.set_xlim(0, max(1, len(x) - 1))
    ax.set_ylim(min(values) - 0.2 * max_abs, max(values) + 0.2 * max_abs)
    frames = max(2, int(round(duration_s * fps)))
    draw_frames = max(1, int(frames * 0.6))

    def _update(frame: int) -> list[Any]:
        nonlocal area
        progress = 1.0 if frame >= draw_frames else frame / float(draw_frames)
        count = (
            1
            if len(values) == 1
            else max(1, int(round(progress * (len(values) - 1))) + 1)
        )
        xv, yv = x[:count], values[:count]
        line.set_data(xv, yv)
        try:
            area.remove()
        except Exception:
            pass
        area = ax.fill_between(xv, yv, [0] * len(yv), color=color, alpha=0.2)
        tag.set_position((xv[-1], yv[-1] + 0.05 * max_abs))
        tag.set_text(f"{_format_num(yv[-1])}{unit}")
        return [line, area, tag]

    anim = _animation.FuncAnimation(
        fig, _update, frames=frames, interval=1000 / fps, blit=False, repeat=False
    )
    _save(fig, anim, out, fps, transparent)
    return out


def generate_pie_chart(
    title: str,
    data: list[dict[str, Any]],
    unit: str = "",
    duration_s: float = 5.0,
    fps: int = 30,
    width: int = 640,
    height: int = 480,
    style: str = "dark_background",
    output_path: str | None = None,
) -> str:
    """Generate animated pie chart. Segments appear one by one."""
    _ensure_matplotlib()
    transparent = _apply_style(style)
    labels, values_raw = _labels_values(data)
    values = [abs(v) for v in values_raw]
    duration_s = _clamp_duration(duration_s)
    out = output_path or f"/tmp/chart_{uuid.uuid4().hex}.mp4"
    Path(out).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = _plt.subplots(figsize=_figsize(width, height), dpi=100)
    fig.patch.set_alpha(0 if transparent else 1)
    if transparent:
        ax.set_facecolor((0, 0, 0, 0))
    colors = _palette(values)
    frames = max(2, int(round(duration_s * fps)))
    reveal_frames = max(1, int(frames * 0.6))

    def _update(frame: int) -> list[Any]:
        ax.clear()
        ax.set_title(title, fontsize=16, pad=12)
        progress = 1.0 if frame >= reveal_frames else frame / float(reveal_frames)
        n = len(values)
        cur = [v * min(max(progress * n - i, 0.0), 1.0) for i, v in enumerate(values)]
        if sum(cur) <= 0:
            cur = [1.0] + [0.0] * (len(values) - 1)
        wedges, txts, pcts = ax.pie(
            cur,
            labels=labels,
            colors=colors,
            startangle=90,
            autopct=lambda pct: f"{pct:.1f}%" if pct > 0 else "",
            wedgeprops={"linewidth": 1.2, "edgecolor": "#111111"},
            textprops={"fontsize": 10},
        )
        ax.text(
            0,
            0,
            f"总计: {_format_num(sum(values))}{unit}",
            ha="center",
            va="center",
            fontsize=11,
        )
        ax.axis("equal")
        return [*wedges, *txts, *pcts]

    anim = _animation.FuncAnimation(
        fig, _update, frames=frames, interval=1000 / fps, blit=False, repeat=False
    )
    _save(fig, anim, out, fps, transparent)
    return out


def generate_horizontal_bar(
    title: str,
    data: list[dict[str, Any]],
    unit: str = "",
    duration_s: float = 5.0,
    fps: int = 30,
    width: int = 640,
    height: int = 480,
    style: str = "dark_background",
    output_path: str | None = None,
) -> str:
    """Generate animated horizontal bar chart."""
    _ensure_matplotlib()
    transparent = _apply_style(style)
    labels, values = _labels_values(data)
    duration_s = _clamp_duration(duration_s)
    out = output_path or f"/tmp/chart_{uuid.uuid4().hex}.mp4"
    Path(out).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = _plt.subplots(figsize=_figsize(width, height), dpi=100)
    fig.patch.set_alpha(0 if transparent else 1)
    if transparent:
        ax.set_facecolor((0, 0, 0, 0))
    frames = max(2, int(round(duration_s * fps)))
    grow_frames = max(1, int(frames * 0.6))
    y = list(range(len(labels)))
    bars = ax.barh(y, [0.0] * len(values), color=_palette(values), alpha=0.92)
    texts = [ax.text(0, i, "", va="center", ha="left", fontsize=9) for i in y]

    ax.set_title(title, fontsize=16, pad=12)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    if unit:
        ax.set_xlabel(unit)
    ax.grid(axis="x", alpha=0.3)
    max_abs = max(max(abs(v) for v in values), 1.0)
    ax.set_xlim(
        min(0.0, min(values) - 0.2 * max_abs), max(0.0, max(values) + 0.2 * max_abs)
    )

    def _update(frame: int) -> list[Any]:
        progress = 1.0 if frame >= grow_frames else frame / float(grow_frames)
        artists: list[Any] = []
        for i, bar in enumerate(bars):
            value_now = values[i] * progress
            bar.set_width(value_now)
            texts[i].set_position(
                (value_now + (0.03 * max_abs if value_now >= 0 else -0.18 * max_abs), i)
            )
            texts[i].set_text(f"{_format_num(value_now)}{unit}")
            artists.extend([bar, texts[i]])
        return artists

    anim = _animation.FuncAnimation(
        fig, _update, frames=frames, interval=1000 / fps, blit=False, repeat=False
    )
    _save(fig, anim, out, fps, transparent)
    return out


def generate_charts(
    chart_specs: list[dict[str, Any]], output_dir: str
) -> list[dict[str, Any]]:
    """Generate all chart video clips from specifications.

    Args:
        chart_specs: List of chart spec dicts from LLM
        output_dir: directory to save chart clips

    Returns: [{"chart_path": str, "timestamp_s": float, "duration_s": float, "width": int, "height": int}]
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    overlays: list[dict[str, Any]] = []
    for idx, spec in enumerate(chart_specs, start=1):
        if not isinstance(spec, dict):
            LOGGER.warning("skip invalid chart spec index=%d", idx)
            continue
        ctype = _to_str(spec.get("chart_type"), ChartType.BAR).lower().strip()
        title = _to_str(spec.get("title"), f"Chart {idx}")
        data = _normalize_data(spec.get("data"))
        unit = _to_str(spec.get("unit"), "")
        timestamp_s = max(0.0, _to_float(spec.get("timestamp_s"), 0.0))
        duration_s = _clamp_duration(_to_float(spec.get("duration_s"), 5.0))
        fps = max(12, int(_to_float(spec.get("fps"), 30)))
        width = max(320, int(_to_float(spec.get("width"), 640)))
        height = max(240, int(_to_float(spec.get("height"), 480)))
        style = _to_str(spec.get("style"), "dark_background")
        transparent = bool(spec.get("transparent", False)) or style == "transparent"
        out = out_dir / f"chart_{idx:03d}{'.webm' if transparent else '.mp4'}"

        try:
            style_resolved = "transparent" if transparent else style
            if ctype == ChartType.LINE:
                chart_path = generate_line_chart(
                    title,
                    data,
                    unit,
                    duration_s,
                    fps,
                    width,
                    height,
                    style_resolved,
                    str(out),
                )
            elif ctype == ChartType.PIE:
                chart_path = generate_pie_chart(
                    title,
                    data,
                    unit,
                    duration_s,
                    fps,
                    width,
                    height,
                    style_resolved,
                    str(out),
                )
            elif ctype == ChartType.HORIZONTAL_BAR:
                chart_path = generate_horizontal_bar(
                    title,
                    data,
                    unit,
                    duration_s,
                    fps,
                    width,
                    height,
                    style_resolved,
                    str(out),
                )
            else:
                chart_path = generate_bar_chart(
                    title,
                    data,
                    unit,
                    duration_s,
                    fps,
                    width,
                    height,
                    style_resolved,
                    str(out),
                )
        except Exception:
            LOGGER.exception("chart generation failed index=%d type=%s", idx, ctype)
            continue

        overlays.append(
            {
                "chart_path": chart_path,
                "timestamp_s": round(timestamp_s, 3),
                "duration_s": round(duration_s, 3),
                "width": int(width),
                "height": int(height),
            }
        )
    LOGGER.info("generated chart overlays=%d", len(overlays))
    return overlays


def run_chart_generator(job_dir: str) -> dict[str, Any]:
    job = JobManifest(job_dir)
    manifest = job.load()
    raw_artifacts = manifest.get("artifacts")
    artifacts = raw_artifacts if isinstance(raw_artifacts, dict) else {}
    raw_chart_specs = artifacts.get("chart_specs")
    chart_specs = raw_chart_specs if isinstance(raw_chart_specs, list) else []
    if not chart_specs:
        LOGGER.info("no artifacts.chart_specs found, chart generation skipped")
        return {
            "status": "ok",
            "job_dir": str(job_dir),
            "charts_dir": str(Path(job_dir) / "charts"),
            "charts_count": 0,
        }

    charts_dir = Path(job_dir) / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    overlays = generate_charts(chart_specs=chart_specs, output_dir=str(charts_dir))
    job.update_field("artifacts.chart_overlays", overlays)
    result = {
        "status": "ok",
        "job_dir": str(job_dir),
        "charts_dir": str(charts_dir),
        "charts_count": len(overlays),
    }
    LOGGER.info("chart generator completed: %s", json.dumps(result, ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Video Factory Chart Generator")
    parser.add_argument("--job-dir", required=True)
    args = parser.parse_args()
    setup_logging(job_dir=args.job_dir)
    try:
        run_chart_generator(args.job_dir)
    except Exception:
        LOGGER.exception("Chart generator failed")
        raise SystemExit(1)
