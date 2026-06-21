#!/usr/bin/env python3
"""
Kubernetes worker ("muscle") for the split pipeline:
  1) scout full video (local path, direct URL, or YouTube URL via yt-dlp)
  2) trim candidate accident clips
  3) call remote KServe classifier per clip
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import Request, urlopen, urlretrieve

import cv2
import yaml

from index import main as trim_main
from scout import scan_video


def _scout_deviation_stats(
    timeline: list[dict],
    start: float,
    end: float,
    sustained_threshold: float = 0.35,
) -> tuple[float, float, float]:
    """
    Mirror the run.py scout stats logic exactly for clip-level metadata.
    """
    entries = sorted(
        [
            e
            for e in timeline
            if start <= e["timestamp"] <= end and not e.get("broadcast_overlay", False)
        ],
        key=lambda e: e["timestamp"],
    )
    if not entries:
        return 0.0, 0.0, 0.0

    scores = [e["deviation"] for e in entries]
    peak = max(scores)
    sustained = sum(1 for s in scores if s >= sustained_threshold) / len(scores)
    n_start = max(1, len(scores) // 5)
    start_dev = sum(scores[:n_start]) / n_start
    return peak, sustained, start_dev


def _is_url(path_or_url: str) -> bool:
    parsed = urlparse(path_or_url)
    return parsed.scheme in {"http", "https", "file"}


def _normalize_video_ref(video_ref: str) -> str:
    """
    Normalize accidentally shell-escaped URL characters.

    Some callers pass URLs like `https://.../watch\\?v\\=...` as literal env values.
    Those backslashes are not needed here and can break downstream tools.
    """
    if "\\" not in video_ref:
        return video_ref
    normalized = (
        video_ref.replace("\\?", "?")
        .replace("\\=", "=")
        .replace("\\&", "&")
    )
    if normalized != video_ref:
        print(f"[worker] Normalized escaped URL chars: {video_ref!r} -> {normalized!r}")
    return normalized


def _resolve_ffmpeg_exe() -> str:
    """System ffmpeg on PATH, else bundled binary from imageio-ffmpeg."""
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    raise RuntimeError(
        "ffmpeg not found. Install ffmpeg and add it to PATH, or run "
        "`pip install imageio-ffmpeg` so the worker can use a bundled ffmpeg binary."
    )


def _ytdlp_ffmpeg_location_arg(ffmpeg_exe: str) -> str:
    """
    Path for yt-dlp --ffmpeg-location.

    yt-dlp accepts either the directory containing `ffmpeg` / `ffmpeg.exe` OR the
    full path to the binary. imageio-ffmpeg ships a versioned name like
    `ffmpeg-win-x86_64-….exe` (not `ffmpeg.exe`), so passing only the directory
    fails merge and yt-dlp falls back to audio-only (e.g. f251.webm).
    """
    return os.path.abspath(ffmpeg_exe)


def _is_youtube_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if host == "youtu.be":
        return True
    if host in ("youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "www.youtube-nocookie.com"):
        return True
    return host.endswith(".youtube.com")


def _resolve_ytdlp_output_path(proc_stdout: str, working_dir: str) -> str | None:
    """
    Resolve yt-dlp's final media path from command output.

    We ask yt-dlp to print `after_move:filepath`, which is robust even when extra
    args (e.g. --paths/-P) override the output directory and break our template-based
    file search.
    """
    lines = [ln.strip() for ln in (proc_stdout or "").splitlines() if ln.strip()]
    for line in reversed(lines):
        expanded = os.path.abspath(os.path.expanduser(line))
        if os.path.isfile(expanded):
            return expanded
        candidate = os.path.join(working_dir, line)
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    return None


def _find_downloaded_video_fallback(working_dir: str) -> str | None:
    exts = (".mp4", ".mkv", ".webm", ".mov")
    files: list[str] = []
    for name in os.listdir(working_dir):
        full = os.path.join(working_dir, name)
        if not os.path.isfile(full):
            continue
        if name.lower().endswith(exts) and os.path.getsize(full) > 0:
            files.append(full)
    if not files:
        return None
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return files[0]


def _download_youtube_video(url: str, working_dir: str) -> str:
    """
    Download a YouTube (or youtu.be) URL to a local file using yt-dlp.
    Requires `yt-dlp` on PATH and ffmpeg for merging video+audio DASH streams.
    Without ffmpeg, yt-dlp may save audio-only (e.g. f251.webm).
    """
    ytdlp = shutil.which("yt-dlp")
    if not ytdlp:
        raise RuntimeError(
            "YouTube URL provided but `yt-dlp` was not found on PATH. "
            "Install yt-dlp (and ffmpeg for muxing), e.g. `pip install yt-dlp` "
            "and ensure ffmpeg is installed."
        )
    ffmpeg_exe = _resolve_ffmpeg_exe()
    ff_loc = _ytdlp_ffmpeg_location_arg(ffmpeg_exe)
    # Prefer explicit --paths over embedding directories in -o so yt-dlp has a single
    # canonical output root (and so we can keep output detection simple).
    out_template = "youtube_source.%(ext)s"
    cmd = [
        ytdlp,
        "--ignore-config",
        "--ffmpeg-location",
        ff_loc,
        "--paths",
        working_dir,
    ]
    # Only allow extra args when explicitly enabled, otherwise it is too easy for
    # a stray setting (e.g. --skip-download / --simulate / -P) to make the worker
    # "succeed" without producing an output file.
    allow_extra = os.environ.get("ALLOW_YT_DLP_EXTRA_ARGS", "").strip().lower() in ("1", "true", "yes")
    extra = os.environ.get("YT_DLP_EXTRA_ARGS", "").strip()
    if allow_extra and extra:
        cmd.extend(shlex.split(extra, posix=os.name != "nt"))
    cmd.extend(
        [
            "--no-playlist",
            "--print",
            "after_move:filepath",
            "-f",
            "bv*+ba/bestvideo+bestaudio/best",
            "--merge-output-format",
            "mp4",
            "-o",
            out_template,
            url,
        ]
    )
    print(f"[worker] Downloading YouTube source with yt-dlp (ffmpeg: {ff_loc})…")
    proc = subprocess.run(
        cmd,
        cwd=working_dir,
        capture_output=True,
        text=True,
        timeout=float(os.environ.get("YT_DLP_TIMEOUT_SECONDS", "7200")),
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-4000:]
        raise RuntimeError(f"yt-dlp failed (exit {proc.returncode}): {tail}")

    path = _resolve_ytdlp_output_path(proc.stdout or "", working_dir)
    if not path:
        candidates = sorted(
        f
        for f in os.listdir(working_dir)
        if f.startswith("youtube_source.") and os.path.isfile(os.path.join(working_dir, f))
        )
        if candidates:
            path = os.path.join(working_dir, candidates[0])
    if not path:
        path = _find_downloaded_video_fallback(working_dir)
    if not path:
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        tail = combined[-12000:]
        try:
            listing = "\n".join(sorted(os.listdir(working_dir)))
        except Exception as e:
            listing = f"(failed to list working_dir: {e})"

        # Persist full logs somewhere durable if the worker has a shared output path.
        debug_root = os.environ.get("OUTPUT_PATH_OVERRIDE", "").strip()
        if debug_root:
            try:
                os.makedirs(debug_root, exist_ok=True)
                debug_path = os.path.join(debug_root, "yt_dlp_debug.log")
                with open(debug_path, "w", encoding="utf-8") as f:
                    f.write("=== cmd ===\n")
                    f.write(" ".join(shlex.quote(c) for c in cmd) + "\n\n")
                    f.write("=== stdout+stderr ===\n")
                    f.write(combined)
                    f.write("\n\n=== working_dir listing ===\n")
                    f.write(listing + "\n")
                print(f"[worker] yt-dlp debug log saved: {debug_path}")
            except Exception as e:
                print(f"[worker] Failed to save yt-dlp debug log: {e}")

        raise RuntimeError(
            "yt-dlp finished but no output video was detected. "
            "If you need custom yt-dlp flags, set ALLOW_YT_DLP_EXTRA_ARGS=1 and "
            "then YT_DLP_EXTRA_ARGS, but avoid flags like --skip-download/--simulate. "
            f"working_dir={working_dir!r}. "
            f"working_dir listing: {listing}. "
            f"yt-dlp output tail: {tail}"
        )
    print(f"[worker] YouTube download complete: {path}")
    probe = cv2.VideoCapture(path)
    try:
        w = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    finally:
        probe.release()
    if w <= 0:
        raise RuntimeError(
            f"No video stream readable from {path!r} (OpenCV width={w}). "
            "This often happens when yt-dlp saves audio-only because ffmpeg was not "
            "used for DASH merge. Ensure ffmpeg works (PATH or `pip install imageio-ffmpeg`)."
        )
    if os.environ.get("SKIP_SCOUT_INPUT_TRANSCODE", "").strip().lower() in ("1", "true", "yes"):
        return path
    return _ffmpeg_reencode_for_scout(path, working_dir)


def _ffmpeg_reencode_for_scout(input_path: str, working_dir: str) -> str:
    """
    Re-mux/re-encode to H.264 + yuv420p MP4 without audio.

    YouTube merges often yield VP9/AV1 or odd MP4 layouts that OpenCV cannot
    probe reliably (0×0 frames), which breaks PySceneDetect. A conservative
    H.264 intermediate matches what scout.py / OpenCV expect.
    """
    ffmpeg = _resolve_ffmpeg_exe()
    out_path = os.path.join(working_dir, "scout_input_h264.mp4")
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        input_path,
        "-map",
        "0:v:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        os.environ.get("SCOUT_TRANSCODE_PRESET", "fast"),
        "-crf",
        os.environ.get("SCOUT_TRANSCODE_CRF", "23"),
        "-an",
        "-movflags",
        "+faststart",
        out_path,
    ]
    print("[worker] Re-encoding source for OpenCV/scenedetect (H.264, no audio)…")
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=float(os.environ.get("SCOUT_TRANSCODE_TIMEOUT_SECONDS", "7200")),
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip() or "(no stderr)"
        raise RuntimeError(f"ffmpeg re-encode failed (exit {proc.returncode}): {err[-4000:]}")
    if not os.path.isfile(out_path) or os.path.getsize(out_path) < 1024:
        raise RuntimeError("ffmpeg re-encode produced no usable output file.")
    print(f"[worker] Re-encode complete: {out_path}")
    return out_path


def _materialize_video(video_ref: str, working_dir: str) -> str:
    """
    Ensure video is available as a local file path.
    Supports: local paths, file:// URLs, direct http(s) file URLs, and YouTube watch URLs.
    """
    video_ref = _normalize_video_ref(video_ref)
    if _is_url(video_ref):
        parsed = urlparse(video_ref)
        if parsed.scheme == "file":
            src = parsed.path
            if os.name == "nt" and src.startswith("/"):
                src = src.lstrip("/")
            name = os.path.basename(src) or "input_video.mp4"
            dst = os.path.join(working_dir, name)
            shutil.copy2(src, dst)
            return dst
        if _is_youtube_url(video_ref):
            return _download_youtube_video(video_ref, working_dir)
        name = os.path.basename(parsed.path) or "input_video.mp4"
        dst = os.path.join(working_dir, name)
        urlretrieve(video_ref, dst)
        return dst

    abs_path = os.path.abspath(video_ref)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"Video not found: {video_ref}")
    return abs_path


def _build_clip_url(clip_path: str, clip_url_base: str | None) -> str:
    clip_abs = os.path.abspath(clip_path)
    if clip_url_base:
        return f"{clip_url_base.rstrip('/')}/{os.path.basename(clip_abs)}"
    return Path(clip_abs).as_uri()


def _post_json(url: str, payload: dict[str, Any], timeout_sec: float) -> dict[str, Any]:
    req = Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read().decode("utf-8")
        parsed = json.loads(raw) if raw else {}

    if isinstance(parsed, dict) and isinstance(parsed.get("predictions"), list):
        if parsed["predictions"]:
            first = parsed["predictions"][0]
            if isinstance(first, dict):
                return first
    if isinstance(parsed, dict):
        return parsed
    return {"raw_response": parsed}


def run_worker(config_path: str, video_override: str | None, classifier_url: str) -> str:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    output_path_override = os.environ.get("OUTPUT_PATH_OVERRIDE")
    if output_path_override:
        config["output_path"] = output_path_override

    output_path = config.get("output_path", "output/")
    os.makedirs(output_path, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="worker-video-") as tmpdir:
        video_ref = video_override or config.get("video_path")
        if not video_ref:
            raise ValueError("No video_path configured and no --video-path provided.")
        local_video = _materialize_video(video_ref, tmpdir)
        config["video_path"] = local_video

        trim_cfg = config.get("trim", {})
        timeline_path = trim_cfg.get(
            "scout_timeline_path", os.path.join(output_path, "scout_timeline.json")
        )
        if output_path_override:
            default_timeline = "output/scout_timeline.json"
            if timeline_path == default_timeline:
                timeline_path = os.path.join(output_path, "scout_timeline.json")
                trim_cfg["scout_timeline_path"] = timeline_path
                config["trim"] = trim_cfg
        os.makedirs(os.path.dirname(timeline_path) or ".", exist_ok=True)

        print(f"[worker] Scout: {local_video}")
        timeline = scan_video(local_video, config)
        with open(timeline_path, "w", encoding="utf-8") as f:
            json.dump(timeline, f, indent=2)
        print(f"[worker] Timeline saved: {timeline_path}")

        print("[worker] Trim: accident clips")
        trim_main(config)

    accidents_dir = os.path.join(
        output_path,
        config.get("trim", {}).get("accidents_subdir", "accidents"),
    )
    clip_paths = sorted(glob.glob(os.path.join(accidents_dir, "accident_*.mp4")))
    meta_path = os.path.join(accidents_dir, "clips_metadata.json")

    hr_cfg = config.get("high_risk", {})
    default_threshold = float(hr_cfg.get("off_track_scout_threshold", 0.35))
    clip_times: dict[str, tuple[float, float, float]] = {}
    if os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            for entry in json.load(f):
                clip_times[entry["file"]] = (
                    float(entry["start"]),
                    float(entry["end"]),
                    float(entry.get("deviation_threshold", default_threshold)),
                )

    clip_url_base = os.environ.get("CLIP_URL_BASE")
    request_timeout = float(os.environ.get("CLASSIFIER_TIMEOUT_SECONDS", "180"))
    print(f"[worker] Classify remotely: {len(clip_paths)} clip(s)")

    results: list[dict[str, Any]] = []
    for clip_path in clip_paths:
        fname = os.path.basename(clip_path)
        start, end, adaptive_threshold = clip_times.get(
            fname, (0.0, float("inf"), default_threshold)
        )
        peak_dev, sustained_frac, start_dev = _scout_deviation_stats(
            timeline,
            start,
            end,
            sustained_threshold=adaptive_threshold,
        )

        payload = {
            "clip_url": _build_clip_url(clip_path, clip_url_base),
            "clip_name": fname,
            "peak_scout_deviation": peak_dev,
            "sustained_scout_fraction": sustained_frac,
            "start_scout_deviation": start_dev,
            "adaptive_threshold": adaptive_threshold,
        }
        inference = _post_json(classifier_url, payload, request_timeout)
        inference["clip"] = clip_path
        inference["adaptive_threshold"] = round(adaptive_threshold, 4)
        inference["peak_scout_deviation"] = round(peak_dev, 4)
        inference["sustained_scout_fraction"] = round(sustained_frac, 4)
        inference["start_scout_deviation"] = round(start_dev, 4)
        results.append(inference)

        label = inference.get("label", "unknown")
        confidence = inference.get("confidence", "n/a")
        print(f"  {fname} -> {label} (conf={confidence})")

    results_path = os.path.join(output_path, "results.json")
    os.makedirs(os.path.dirname(results_path) or ".", exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[worker] Results saved: {results_path}")
    return results_path


def _video_from_env() -> str | None:
    for key in ("VIDEO_URL", "WORKER_VIDEO_URL"):
        v = os.environ.get(key, "").strip()
        if v:
            return v
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run split-architecture worker pipeline.")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML.")
    parser.add_argument(
        "--video-path",
        default=None,
        help="Optional input: local path, file://, direct http(s) video URL, or YouTube watch URL (requires yt-dlp + ffmpeg). Overrides VIDEO_URL / WORKER_VIDEO_URL when set.",
    )
    parser.add_argument(
        "--classifier-url",
        default=os.environ.get("CLASSIFIER_URL", ""),
        help="KServe endpoint URL for classification POST requests.",
    )
    args = parser.parse_args()

    if not args.classifier_url:
        raise ValueError("Classifier URL is required (set --classifier-url or CLASSIFIER_URL).")

    video_path = args.video_path or _video_from_env()
    run_worker(args.config, video_path, args.classifier_url)


if __name__ == "__main__":
    main()
