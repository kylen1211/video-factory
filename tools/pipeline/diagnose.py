#!/usr/bin/env python3
"""
流水线诊断脚本 - 一次性输出所有中间产物的关键数据
用法: uv run python3 tools/pipeline/diagnose.py <job_dir>
Author: Jimi
"""

import json
import subprocess
import sys
from pathlib import Path


def probe_streams(filepath: str) -> list[dict]:
    """用 ffprobe 获取每条 stream 的详细信息"""
    args = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        filepath,
    ]
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        return []
    data = json.loads(r.stdout or "{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})
    for s in streams:
        s["_format_duration"] = fmt.get("duration", "N/A")
    return streams


def fmt_dur(val) -> str:
    try:
        f = float(val)
        return f"{f:.3f}s"
    except (TypeError, ValueError):
        return str(val)


def diagnose_file(filepath: Path, label: str) -> dict | None:
    if not filepath.exists():
        print(f"  [{label}] NOT FOUND: {filepath.name}")
        return None

    size_mb = filepath.stat().st_size / 1024 / 1024
    streams = probe_streams(str(filepath))
    if not streams:
        print(f"  [{label}] PROBE FAILED: {filepath.name}")
        return None

    fmt_dur_val = streams[0].get("_format_duration", "N/A")
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    v_dur = v_stream.get("duration", "N/A") if v_stream else "NO_VIDEO"
    a_dur = a_stream.get("duration", "N/A") if a_stream else "NO_AUDIO"
    v_codec = v_stream.get("codec_name", "?") if v_stream else "-"
    a_codec = a_stream.get("codec_name", "?") if a_stream else "-"
    width = v_stream.get("width", "?") if v_stream else "-"
    height = v_stream.get("height", "?") if v_stream else "-"
    fps = v_stream.get("r_frame_rate", "?") if v_stream else "-"
    nb_frames = v_stream.get("nb_frames", "?") if v_stream else "-"

    # 检测音视频时长偏差
    mismatch = ""
    try:
        vd = float(v_dur) if v_dur not in ("N/A", "NO_VIDEO") else None
        ad = float(a_dur) if a_dur not in ("N/A", "NO_AUDIO") else None
        if vd is not None and ad is not None:
            diff = abs(vd - ad)
            if diff > 0.5:
                mismatch = f" ⚠️  A/V MISMATCH: {diff:.3f}s"
    except (TypeError, ValueError):
        pass

    print(
        f"  [{label}] {filepath.name}  ({size_mb:.1f}MB)\n"
        f"    format_dur={fmt_dur(fmt_dur_val)}  "
        f"video_dur={fmt_dur(v_dur)}  audio_dur={fmt_dur(a_dur)}{mismatch}\n"
        f"    video: {v_codec} {width}x{height} fps={fps} frames={nb_frames}\n"
        f"    audio: {a_codec}"
    )

    return {
        "label": label,
        "file": filepath.name,
        "format_dur": fmt_dur_val,
        "video_dur": v_dur,
        "audio_dur": a_dur,
        "v_codec": v_codec,
        "resolution": f"{width}x{height}",
        "fps": fps,
        "mismatch": mismatch,
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: uv run python3 tools/pipeline/diagnose.py <job_dir>")
        sys.exit(1)

    job_dir = Path(sys.argv[1]).resolve()
    if not job_dir.is_dir():
        print(f"ERROR: {job_dir} is not a directory")
        sys.exit(1)

    job_json = job_dir / "job.json"
    if job_json.exists():
        with open(job_json) as f:
            job = json.load(f)
        print(f"=== Job: {job.get('id', '?')} | status: {job.get('status', '?')} ===")
        prod = job.get("production", {})
        if prod:
            print(f"  production keys: {list(prod.keys())}")
            ci = prod.get("creative_inserts", [])
            if ci:
                for i, ins in enumerate(ci):
                    print(f"    insert[{i}]: timestamp_s={ins.get('timestamp_s')}")
    else:
        print(f"=== Job dir: {job_dir.name} (no job.json) ===")

    print()

    # ── Stage 1: Source ──
    print("━━━ STAGE 1: SOURCE ━━━")
    source_candidates = list(job_dir.glob("*.mp4"))
    source_candidates = [
        f
        for f in source_candidates
        if not any(
            k in f.name
            for k in [
                "segment_",
                "bumper_",
                "video_",
                "logo_",
                "cfr",
                "_final",
                "watermark",
                "normalized",
                "with_bumpers",
            ]
        )
    ]
    for f in source_candidates:
        diagnose_file(f, "SOURCE")

    # ── Stage 2: CFR conversion ──
    print("\n━━━ STAGE 2: CFR CONVERSION ━━━")
    diagnose_file(job_dir / "video_cfr.mp4", "CFR")

    # ── Stage 3: Logo replacement ──
    print("\n━━━ STAGE 3: LOGO REPLACEMENT ━━━")
    diagnose_file(job_dir / "logo_replace.png", "LOGO_IMG") if (
        job_dir / "logo_replace.png"
    ).exists() else None
    diagnose_file(job_dir / "video_logo_replaced.mp4", "LOGO_REPLACED")

    # ── Stage 4: Watermark ──
    print("\n━━━ STAGE 4: WATERMARK ━━━")
    diagnose_file(job_dir / "video_watermarked.mp4", "WATERMARKED")

    # ── Stage 5: Bumper generation ──
    print("\n━━━ STAGE 5: BUMPER GENERATION ━━━")
    for f in sorted(job_dir.glob("bumper_*.mp4")):
        diagnose_file(f, "BUMPER")

    # ── Stage 6: Video split ──
    print("\n━━━ STAGE 6: VIDEO SPLIT ━━━")
    segments = sorted(job_dir.glob("segment_*.mp4"))
    seg_results = []
    for f in segments:
        r = diagnose_file(f, "SEGMENT")
        if r:
            seg_results.append(r)

    if seg_results:
        try:
            total_v = sum(float(r["video_dur"]) for r in seg_results)
            print(f"  [SUM] segments video total = {total_v:.3f}s")
        except (TypeError, ValueError):
            pass

    # ── Stage 7: Crossfade concat ──
    print("\n━━━ STAGE 7: CROSSFADE CONCAT ━━━")
    concat_result = diagnose_file(job_dir / "video_with_bumpers.mp4", "CONCAT")

    # 计算期望时长
    bumper_files = sorted(job_dir.glob("bumper_*.mp4"))
    if bumper_files and segments and concat_result:
        print("\n  [EXPECTED DURATION CALC]")
        all_inputs = []
        # 按拼接顺序: intro, segment_0, insert_0, segment_1, ..., outro
        intro = job_dir / "bumper_intro.mp4"
        outro = job_dir / "bumper_outro.mp4"
        inserts = sorted(job_dir.glob("bumper_insert_*.mp4"))

        ordered = []
        if intro.exists():
            ordered.append(intro)
        for i, seg in enumerate(segments):
            ordered.append(seg)
            if i < len(inserts):
                ordered.append(inserts[i])
        if outro.exists():
            ordered.append(outro)

        print(f"    concat order: {[f.name for f in ordered]}")
        v_durs = []
        a_durs = []
        for f in ordered:
            ss = probe_streams(str(f))
            vs = next((s for s in ss if s.get("codec_type") == "video"), {})
            aus = next((s for s in ss if s.get("codec_type") == "audio"), {})
            vd = float(vs.get("duration", 0))
            ad = float(aus.get("duration", 0))
            fd = float(vs.get("_format_duration", 0))
            v_durs.append(vd)
            a_durs.append(ad)
            print(f"      {f.name}: v={vd:.3f}s  a={ad:.3f}s  fmt={fd:.3f}s")

        fade = 0.5
        n = len(ordered)
        expected_v = sum(v_durs) - (n - 1) * fade
        expected_a = sum(a_durs) - (n - 1) * fade
        print(f"    fade_duration = {fade}s, num_transitions = {n - 1}")
        print(
            f"    expected video total = {sum(v_durs):.3f} - {(n - 1) * fade:.1f} = {expected_v:.3f}s"
        )
        print(
            f"    expected audio total = {sum(a_durs):.3f} - {(n - 1) * fade:.1f} = {expected_a:.3f}s"
        )

        try:
            actual_v = float(concat_result["video_dur"])
            actual_a = float(concat_result["audio_dur"])
            print(
                f"    actual  video = {actual_v:.3f}s  (delta = {actual_v - expected_v:+.3f}s)"
            )
            print(
                f"    actual  audio = {actual_a:.3f}s  (delta = {actual_a - expected_a:+.3f}s)"
            )
        except (TypeError, ValueError):
            pass

        # xfade offset 回放
        print("\n  [XFADE OFFSET TRACE]")
        cum = v_durs[0] if v_durs else 0
        # 同时用 format duration 模拟 get_media_info 的行为
        fmt_durs = []
        for f in ordered:
            ss = probe_streams(str(f))
            fd = float(ss[0].get("_format_duration", 0)) if ss else 0
            fmt_durs.append(fd)

        cum_fmt = fmt_durs[0] if fmt_durs else 0
        for i in range(1, n):
            offset_v = cum - fade
            offset_fmt = cum_fmt - fade
            print(
                f"    xfade[{i}]: "
                f"offset_if_video_dur={offset_v:.3f}  "
                f"offset_if_format_dur={offset_fmt:.3f}  "
                f"(diff={offset_fmt - offset_v:+.3f})"
            )
            cum += v_durs[i]
            cum_fmt += fmt_durs[i]

    # ── Stage 8: Loudness normalization ──
    print("\n━━━ STAGE 8: LOUDNESS NORMALIZATION ━━━")
    diagnose_file(job_dir / "produce_audio_raw.wav", "AUDIO_RAW")
    diagnose_file(job_dir / "produce_audio_normalized.wav", "AUDIO_NORM")
    diagnose_file(job_dir / "video_normalized.mp4", "VIDEO_NORM")

    # ── Stage 9: Final output ──
    print("\n━━━ STAGE 9: FINAL OUTPUT ━━━")
    output_dir = job_dir.parent.parent / "output"
    if output_dir.is_dir():
        for f in sorted(output_dir.glob("*_final.mp4")):
            diagnose_file(f, "FINAL")
    else:
        print("  output/ directory not found")

    # ── Summary ──
    print("\n" + "=" * 60)
    print("DIAGNOSIS SUMMARY")
    print("=" * 60)


if __name__ == "__main__":
    main()
