#!/usr/bin/env python3
"""
One-shot pipeline: scout → save timeline → trim accident clips → classify clips.

  python3 run.py              # uses video_path from config.yaml
  python3 run.py video2.mp4   # overrides video_path for this run only
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
for _p in (_ROOT / "worker", _ROOT / "kserve"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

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
    For frames in [start, end] return:
      peak          — highest non-broadcast deviation score
      sustained     — fraction of frames with deviation >= sustained_threshold
      start_dev     — mean deviation of the first 20% of frames in the clip

    start_dev is the key false-positive filter: a genuine off-track event begins
    with the car on track (low start_dev) and deviation rises as the incident
    develops. If start_dev is already high, the scout's baseline was miscalibrated
    for this section of track (lighting change, different environment) and the
    entire clip looks anomalous without any actual incident occurring.
    """
    entries = sorted(
        [
            e for e in timeline
            if start <= e["timestamp"] <= end
            and not e.get("broadcast_overlay", False)
        ],
        key=lambda e: e["timestamp"],
    )
    if not entries:
        return 0.0, 0.0, 0.0

    scores = [e["deviation"] for e in entries]
    peak = max(scores)
    sustained = sum(1 for s in scores if s >= sustained_threshold) / len(scores)

    # Mean deviation of the first 20% of frames (minimum 1 frame).
    n_start = max(1, len(scores) // 5)
    start_dev = sum(scores[:n_start]) / n_start

    return peak, sustained, start_dev


def _classify_clips(config: dict, timeline: list[dict]) -> list[dict]:
    """
    Run YOLO classification on every exported accident clip.
    Loads clip time ranges from clips_metadata.json (written by index.py) to look up
    the peak scout deviation for each clip — used to distinguish off-track from instability.
    Returns a list of result dicts (one per clip), sorted by clip name.
    """
    from pipelines.high_risk import classify_clip, LABEL_FALSE_POSITIVE

    trim_cfg = config.get("trim", {})
    out_dir = os.path.join(
        config.get("output_path", "output/"),
        trim_cfg.get("accidents_subdir", "accidents"),
    )
    hr_cfg = config.get("high_risk", {})
    sustained_threshold = float(hr_cfg.get("off_track_scout_threshold", 0.35))

    clip_paths = sorted(glob.glob(os.path.join(out_dir, "accident_*.mp4")))
    if not clip_paths:
        print("[classify] No accident clips found — nothing to classify.")
        return []

    # Load clip time ranges saved by index.py so we can look up scout deviation per clip.
    meta_path = os.path.join(out_dir, "clips_metadata.json")
    clip_times: dict[str, tuple[float, float, float]] = {}
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            for entry in json.load(f):
                clip_times[entry["file"]] = (
                    entry["start"],
                    entry["end"],
                    entry.get("deviation_threshold", sustained_threshold),
                )

    print(f"[classify] Classifying {len(clip_paths)} clip(s)...")
    results = []

    for path in clip_paths:
        fname = os.path.basename(path)
        start, end, adaptive_threshold = clip_times.get(
            fname, (0.0, float("inf"), sustained_threshold)
        )
        peak_dev, sustained_frac, start_dev = _scout_deviation_stats(
            timeline, start, end, sustained_threshold=adaptive_threshold
        )

        result = classify_clip(
            path, cfg=hr_cfg,
            peak_scout_deviation=peak_dev,
            sustained_scout_fraction=sustained_frac,
            start_scout_deviation=start_dev,
            adaptive_threshold=adaptive_threshold,
        )
        result["clip"] = path
        result["adaptive_threshold"] = round(adaptive_threshold, 4)
        result["peak_scout_deviation"] = round(peak_dev, 4)
        result["sustained_scout_fraction"] = round(sustained_frac, 4)
        result["start_scout_deviation"] = round(start_dev, 4)

        # Only keep labels we are fully confident about.
        # Anything below 1.00 is demoted to false-positive.
        min_conf = float(hr_cfg.get("min_label_confidence", 1.00))
        if result["confidence"] < min_conf and result["label"] != LABEL_FALSE_POSITIVE:
            result["label"] = LABEL_FALSE_POSITIVE
            result["confidence"] = 0.80

        label = result["label"]
        conf  = result["confidence"]
        ms    = result["processing_time_ms"]

        # Copy clip into a label subfolder so clips are grouped by classification.
        label_dir = os.path.join(out_dir, label)
        os.makedirs(label_dir, exist_ok=True)
        dest = os.path.join(label_dir, fname)
        shutil.copy2(path, dest)
        result["labelled_clip"] = dest

        print(f"  {fname}  peak_dev={peak_dev:.3f}  →  {label}  (conf={conf:.2f}, {ms}ms)")
        results.append(result)

    return results


def main():
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    if len(sys.argv) > 1:
        config["video_path"] = sys.argv[1]

    video_path = config["video_path"]
    if not os.path.isfile(video_path):
        sys.exit(f"[run] Video not found: {video_path}")

    trim_cfg = config.get("trim", {})
    out_path = trim_cfg.get("scout_timeline_path", "output/scout_timeline.json")

    # Step 1: scout
    print(f"[run] Scout: {video_path}")
    timeline = scan_video(video_path, config)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(timeline, f, indent=2)
    print(f"[run] Timeline saved to {out_path}")

    # Step 2: trim clips
    print("[run] Trim: accident clips")
    trim_main(config)

    # Step 3: classify clips with YOLO
    print("[run] Classify: YOLO")
    results = _classify_clips(config, timeline)

    results_path = os.path.join(config.get("output_path", "output/"), "results.json")
    os.makedirs(os.path.dirname(results_path) or ".", exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[run] Results saved to {results_path}")


if __name__ == "__main__":
    main()
