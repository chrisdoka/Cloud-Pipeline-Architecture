import cv2
import numpy as np
from scenedetect import detect, ContentDetector


# ── Helpers ───────────────────────────────────────────────────────────────────

def _extract_roi(frame, top_fraction=0.45):
    """Return the top portion of the frame (the road ahead)."""
    h = frame.shape[0]
    return frame[0:int(h * top_fraction), :]


def compute_texture(roi):
    """
    Measure surface roughness via Laplacian variance.
    Smooth tarmac → low value. Rough grass/gravel → high value.
    """
    grey = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(grey, cv2.CV_64F)
    return float(np.var(laplacian))


def _mean_hsv(roi):
    """Return the mean HSV colour of a ROI as a 3-element array."""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    pixels = hsv.reshape(-1, 3).astype(np.float32)
    return np.mean(pixels, axis=0)


# ── Core functions ────────────────────────────────────────────────────────────

def calibrate_baseline(
    frames,
    top_fraction=0.45,
    max_texture_guard=500.0,
    max_colour_outlier_dist=40.0,
):
    """
    Learn what 'normal on-track' looks like from a list of frames.

    Pass 1: skip frames with very high texture (car likely off-track already).
    Pass 2: compute the median colour of the surviving frames, then discard frames
            whose colour is far from that median (guards against the video starting
            on a broadcast graphic, title card, or mid-incident).

    Returns a baseline dict with mean colour and mean texture.
    """
    colours = []
    textures = []

    for frame in frames:
        roi = _extract_roi(frame, top_fraction)
        texture = compute_texture(roi)

        if texture > max_texture_guard:
            continue  # skip — likely not on track

        colours.append(_mean_hsv(roi))
        textures.append(texture)

    if not colours:
        # fallback: use all frames even if noisy
        colours = [_mean_hsv(_extract_roi(f, top_fraction)) for f in frames]
        textures = [compute_texture(_extract_roi(f, top_fraction)) for f in frames]

    # Pass 2: discard colour outliers relative to the group median.
    # Keeps the baseline anchored to what most calibration frames agree on.
    if len(colours) >= 4 and max_colour_outlier_dist > 0:
        median_colour = np.median(np.stack(colours), axis=0)
        consistent = [
            (c, t) for c, t in zip(colours, textures)
            if float(np.linalg.norm(c - median_colour)) <= max_colour_outlier_dist
        ]
        if consistent:
            colours, textures = zip(*consistent)
            colours = list(colours)
            textures = list(textures)

    return {
        "mean_colour": np.mean(colours, axis=0),
        "mean_texture": float(np.mean(textures)),
    }


def compute_flow_deviation(grey, prev_grey, flow_threshold=8.0, max_flow_variance=40.0):
    """
    Measure optical flow variance between two consecutive sampled frames.

    Returns 0.0 for smooth/steady motion (normal racing), approaching 1.0 for a
    sudden motion burst — a collision impact, violent spin, or abrupt camera jolt —
    that produces a large, chaotic spread of per-pixel motion vectors.

    grey / prev_grey should be downscaled grayscale images (e.g. 320×180) for speed.
    flow_threshold: variance below this is treated as normal; the signal is 0.
    max_flow_variance: variance at or above this maps to 1.0.
    """
    if prev_grey is None:
        return 0.0
    flow = cv2.calcOpticalFlowFarneback(
        prev_grey, grey, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    var = float(np.var(mag))
    if var <= flow_threshold:
        return 0.0
    span = max(max_flow_variance - flow_threshold, 1.0)
    return float(min((var - flow_threshold) / span, 1.0))


def compute_deviation(frame, baseline, top_fraction=0.45,
                      colour_weight=0.5, texture_weight=0.5,
                      max_colour_dist=80.0, max_texture_ratio=10.0,
                      max_texture_baseline_cap=200.0):
    """
    Score how different this frame looks from the calibrated baseline.
    Returns a combined deviation score between 0.0 (safe) and 1.0 (very different).

    max_texture_baseline_cap: clamps the baseline texture used in the ratio so that
    a noisy/high-detail calibration does not suppress the texture signal entirely.
    """
    roi = _extract_roi(frame, top_fraction)

    # Colour deviation
    frame_colour = _mean_hsv(roi)
    colour_dist = float(np.linalg.norm(frame_colour - baseline["mean_colour"]))
    colour_dev = min(colour_dist / max_colour_dist, 1.0)

    # Texture deviation — cap the baseline to keep ratio sensitivity intact
    frame_texture = compute_texture(roi)
    baseline_texture = min(baseline["mean_texture"], max_texture_baseline_cap)
    if baseline_texture > 0:
        texture_ratio = frame_texture / baseline_texture
    else:
        texture_ratio = 1.0
    texture_dev = min((texture_ratio - 1.0) / max_texture_ratio, 1.0)
    texture_dev = max(texture_dev, 0.0)

    combined = colour_weight * colour_dev + texture_weight * texture_dev

    return {
        "colour_deviation": round(colour_dev, 4),
        "texture_deviation": round(texture_dev, 4),
        "combined_deviation": round(min(combined, 1.0), 4),
        # Raw mean HSV of road ROI (for broadcast detection); not written to timeline JSON.
        "mean_hsv": np.asarray(frame_colour, dtype=np.float64).copy(),
    }


def is_broadcast_by_mean_hsv_outlier(
    mean_hsv,
    baseline_mean_hsv,
    accident_hsv_sum,
    accident_n,
    scout_cfg,
):
    """
    Broadcast / graphics: mean colour is far from the shot baseline *and* far from the
    running mean of high-deviation frames we've accepted as incident-like in this shot.

    Real off-track events tend to stay closer to the accident colour cluster than
    full-screen UI (subscribe, slates) once a few incidents have been seen.
    """
    mean_hsv = np.asarray(mean_hsv, dtype=np.float64).reshape(3)
    b0 = np.asarray(baseline_mean_hsv, dtype=np.float64).reshape(3)

    d_base = float(np.linalg.norm(mean_hsv - b0))
    min_base = float(scout_cfg.get("broadcast_min_baseline_hsv_dist", 32.0))
    if d_base < min_base:
        return False

    min_samp = int(scout_cfg.get("broadcast_min_accident_samples", 5))
    if accident_n < min_samp:
        return False

    mu_acc = accident_hsv_sum / float(accident_n)
    d_acc = float(np.linalg.norm(mean_hsv - mu_acc))
    min_acc = float(scout_cfg.get("broadcast_min_accident_hsv_dist", 22.0))
    return d_acc >= min_acc


def _format_mm_ss(seconds: float) -> str:
    """Format time as m:ss.ss (minutes and seconds)."""
    m = int(seconds // 60)
    s = seconds - m * 60
    return f"{m}:{s:05.2f}"


def _fold_brief_spikes_into_previous(ranges, spike_max_duration=0.05):
    """
    Merge very short windows into the previous range (or into the next if there is no prior).
    """
    if not ranges:
        return []
    out = []
    for (a, b) in ranges:
        if (b - a) < spike_max_duration and out:
            pa, pb = out[-1]
            out[-1] = (pa, max(pb, a, b))
        else:
            out.append((a, b))
    while len(out) >= 2 and (out[0][1] - out[0][0]) < spike_max_duration:
        a0, b0 = out[0]
        a1, b1 = out[1]
        out[0] = (min(a0, a1), b1)
        out.pop(1)
    return out


def merge_adjacent_windows(ranges, max_gap_sec):
    """
    Merge separate high-deviation windows if the *gap between* them is small
    (same incident dipping below threshold between spikes, or replay cuts).
    """
    if not ranges or max_gap_sec <= 0:
        return list(ranges) if ranges else []
    ordered = sorted(ranges, key=lambda x: (x[0], x[1]))
    out = [ordered[0]]
    for a, b in ordered[1:]:
        la, lb = out[-1]
        if a - lb <= max_gap_sec:
            out[-1] = (la, max(lb, b))
        else:
            out.append((a, b))
    return out


def expand_ranges_min_duration(ranges, min_dur, t_max):
    """Ensure each window is at least min_dur seconds (centered, clamped to [0, t_max])."""
    if not ranges or min_dur <= 0 or t_max <= 0:
        return ranges
    out = []
    for a, b in ranges:
        a, b = float(a), float(b)
        dur = b - a
        if dur >= min_dur:
            out.append((a, b))
            continue
        need = min_dur - dur
        half = need / 2.0
        na = max(0.0, a - half)
        nb = min(t_max, b + half)
        if nb - na < min_dur:
            nb = min(t_max, na + min_dur)
        if nb - na < min_dur:
            na = max(0.0, nb - min_dur)
        out.append((na, nb))
    return out


def potential_accident_ranges(
    timeline,
    deviation_threshold=0.5,
    merge_gap_seconds=1.0,
    skip_broadcast_overlay=True,
    between_windows_merge_seconds=0.0,
):
    """
    Build merged (start_sec, end_sec) windows from a scout timeline — same logic as
    the terminal summary, without printing. Returns [] if nothing qualifies.
    """
    if not timeline:
        return []

    rows = [
        e
        for e in timeline
        if e.get("deviation", 0) >= deviation_threshold
        and (not skip_broadcast_overlay or not e.get("broadcast_overlay", False))
    ]
    if not rows:
        return []

    rows.sort(key=lambda e: e["timestamp"])
    ranges = []
    start = end = rows[0]["timestamp"]
    for e in rows[1:]:
        ts = e["timestamp"]
        if ts - end <= merge_gap_seconds:
            end = ts
        else:
            ranges.append((start, end))
            start = end = ts
    ranges.append((start, end))

    ranges = _fold_brief_spikes_into_previous(ranges)
    if between_windows_merge_seconds and between_windows_merge_seconds > 0:
        ranges = merge_adjacent_windows(ranges, between_windows_merge_seconds)
    return ranges


def summarize_potential_incidents(
    timeline,
    deviation_threshold=0.5,
    merge_gap_seconds=1.0,
    skip_broadcast_overlay=True,
    between_windows_merge_seconds=0.0,
):
    """
    Cluster high-deviation samples into time ranges and print them on the terminal.

    Returns a list of (start_sec, end_sec) tuples (one per merged window).
    """
    if not timeline:
        print("[scout] No potential incident ranges (empty timeline).")
        return []

    ranges = potential_accident_ranges(
        timeline,
        deviation_threshold=deviation_threshold,
        merge_gap_seconds=merge_gap_seconds,
        skip_broadcast_overlay=skip_broadcast_overlay,
        between_windows_merge_seconds=between_windows_merge_seconds,
    )
    if not ranges:
        print(
            f"[scout] No potential accident windows "
            f"(no samples ≥ deviation threshold {deviation_threshold})."
        )
        return []

    hdr = (
        f"\n[scout] Potential accident windows "
        f"(deviation ≥ {deviation_threshold}, sample merge gap ≤ {merge_gap_seconds}s"
    )
    if between_windows_merge_seconds and between_windows_merge_seconds > 0:
        hdr += f", between-window merge ≤ {between_windows_merge_seconds}s"
    hdr += "):"
    print(hdr)
    for a, b in ranges:
        if b - a < 0.05:
            print(f"  Potential accident ~{_format_mm_ss(a)} (brief spike)")
        else:
            print(
                f"  Potential accident from {_format_mm_ss(a)} to {_format_mm_ss(b)}"
            )
    print(f"  Total: {len(ranges)} window(s)\n")
    return ranges


# ── Main scan ─────────────────────────────────────────────────────────────────

def scan_video(video_path, config):
    """
    Fast first pass over the full video.
    Returns a timeline — one entry per sampled frame — with deviation scores.
    """
    seg_cfg = config.get("segmentation", {})
    scout_cfg = config.get("scout", {})

    top_fraction = scout_cfg.get("roi_top_fraction", 0.45)
    calibration_frames_count = scout_cfg.get("calibration_frames", 12)
    colour_weight = scout_cfg.get("colour_weight", 0.5)
    texture_weight = scout_cfg.get("texture_weight", 0.5)
    # Smaller = more sensitive: same raw HSV / texture change maps to higher deviation.
    max_colour_dist = float(scout_cfg.get("max_colour_dist", 80.0))
    max_texture_ratio = float(scout_cfg.get("max_texture_ratio", 10.0))
    max_texture_baseline_cap = float(scout_cfg.get("max_texture_baseline_cap", 200.0))
    max_calib_colour_outlier_dist = float(scout_cfg.get("max_calib_colour_outlier_dist", 40.0))
    flow_variance_threshold = float(scout_cfg.get("flow_variance_threshold", 8.0))
    max_flow_variance = float(scout_cfg.get("max_flow_variance", 40.0))
    sample_every = seg_cfg.get("sample_every_n_frames", 5)
    deviation_threshold = seg_cfg.get("deviation_threshold", 0.5)
    incident_merge_gap = seg_cfg.get("incident_merge_gap_seconds", 1.0)
    between_windows_merge = float(
        seg_cfg.get("incident_between_windows_merge_seconds", 0.0)
    )

    # ── Detect camera cuts ────────────────────────────────────────────────────
    print("[scout] Detecting camera cuts...")
    scenes = detect(video_path, ContentDetector())
    cut_times = set(round(s[0].get_seconds(), 2) for s in scenes)
    print(f"[scout] Found {len(cut_times)} camera cut(s).")

    # ── Scan frames ──────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    timeline = []
    baseline = None
    calibration_buffer = []
    frame_index = 0
    last_cut_time = -999.0
    accident_hsv_sum = np.zeros(3, dtype=np.float64)
    accident_n = 0
    prev_grey_small = None

    print("[scout] Scanning video...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = round(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, 3)
        is_cut = any(abs(timestamp - ct) < (1.0 / fps) for ct in cut_times)

        if is_cut:
            # Reset calibration for the new shot
            baseline = None
            calibration_buffer = []
            last_cut_time = timestamp
            accident_hsv_sum = np.zeros(3, dtype=np.float64)
            accident_n = 0
            prev_grey_small = None

        # Collect calibration frames at the start of each shot
        if baseline is None:
            calibration_buffer.append(frame)
            if len(calibration_buffer) >= calibration_frames_count:
                baseline = calibrate_baseline(
                    calibration_buffer,
                    top_fraction=top_fraction,
                    max_colour_outlier_dist=max_calib_colour_outlier_dist,
                )
                print(f"[scout] Baseline calibrated at t={timestamp:.2f}s — "
                      f"texture={baseline['mean_texture']:.1f}")

        # Sample every N frames
        if frame_index % sample_every == 0 and baseline is not None:
            deviation = compute_deviation(
                frame, baseline,
                top_fraction=top_fraction,
                colour_weight=colour_weight,
                texture_weight=texture_weight,
                max_colour_dist=max_colour_dist,
                max_texture_ratio=max_texture_ratio,
                max_texture_baseline_cap=max_texture_baseline_cap,
            )
            mean_hsv = deviation.pop("mean_hsv")

            # Optical flow — downscale to 320×180 so Farneback stays fast on CPU.
            grey_small = cv2.resize(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 180)
            )
            flow_dev = compute_flow_deviation(
                grey_small, prev_grey_small,
                flow_threshold=flow_variance_threshold,
                max_flow_variance=max_flow_variance,
            )
            prev_grey_small = grey_small

            is_broadcast = is_broadcast_by_mean_hsv_outlier(
                mean_hsv,
                baseline["mean_colour"],
                accident_hsv_sum,
                accident_n,
                scout_cfg,
            )
            accum_threshold = float(scout_cfg.get(
                "broadcast_accumulation_threshold",
                deviation_threshold * 0.6,
            ))
            if (
                deviation["combined_deviation"] >= accum_threshold
                and not is_broadcast
            ):
                accident_hsv_sum += mean_hsv
                accident_n += 1

            combined_dev = round(max(deviation["combined_deviation"], flow_dev), 4)
            entry = {
                "timestamp": timestamp,
                "deviation": combined_dev,
                "colour_deviation": deviation["colour_deviation"],
                "texture_deviation": deviation["texture_deviation"],
                "flow_deviation": round(flow_dev, 4),
                "camera_cut": is_cut,
                "broadcast_overlay": is_broadcast,
            }
            timeline.append(entry)

            flow_tag = f"  flow={flow_dev:.3f}" if flow_dev > 0 else ""
            if combined_dev >= deviation_threshold:
                print(f"  t={timestamp:.2f}s  deviation={combined_dev:.3f}{flow_tag}  ⚠")
            else:
                print(f"  t={timestamp:.2f}s  deviation={combined_dev:.3f}{flow_tag}")

        frame_index += 1

    cap.release()
    print(f"[scout] Done. {len(timeline)} timeline entries produced.")
    summarize_potential_incidents(
        timeline,
        deviation_threshold=deviation_threshold,
        merge_gap_seconds=incident_merge_gap,
        between_windows_merge_seconds=between_windows_merge,
    )
    return timeline


# ── Streaming generator ───────────────────────────────────────────────────────

def stream_frames(video_path: str, config: dict):
    """
    Generator version of scan_video.

    Yields one timeline-entry dict per sampled frame in real time, instead of
    accumulating a full list and returning it.  Camera-cut detection
    (scenedetect) still runs upfront — it is fast and needed for accurate
    per-shot baseline calibration.

    Callers iterate this and feed each entry to a WindowManager to detect
    incident windows as they close, without waiting for the full video scan.
    """
    seg_cfg   = config.get("segmentation", {})
    scout_cfg = config.get("scout", {})

    top_fraction             = scout_cfg.get("roi_top_fraction", 0.45)
    calibration_frames_count = scout_cfg.get("calibration_frames", 12)
    colour_weight            = scout_cfg.get("colour_weight", 0.5)
    texture_weight           = scout_cfg.get("texture_weight", 0.5)
    max_colour_dist          = float(scout_cfg.get("max_colour_dist", 80.0))
    max_texture_ratio        = float(scout_cfg.get("max_texture_ratio", 10.0))
    max_texture_baseline_cap = float(scout_cfg.get("max_texture_baseline_cap", 200.0))
    max_calib_outlier        = float(scout_cfg.get("max_calib_colour_outlier_dist", 40.0))
    flow_variance_threshold  = float(scout_cfg.get("flow_variance_threshold", 8.0))
    max_flow_variance        = float(scout_cfg.get("max_flow_variance", 40.0))
    sample_every             = seg_cfg.get("sample_every_n_frames", 5)
    accum_threshold          = float(scout_cfg.get("broadcast_accumulation_threshold", 0.40))

    print("[stream] Detecting camera cuts …")
    scenes    = detect(video_path, ContentDetector())
    cut_times = set(round(s[0].get_seconds(), 2) for s in scenes)
    print(f"[stream] Found {len(cut_times)} camera cut(s). Starting scan …")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    baseline           = None
    calib_buf          = []
    frame_idx          = 0
    accident_hsv_sum   = np.zeros(3, dtype=np.float64)
    accident_n         = 0
    prev_grey_small    = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = round(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, 3)
        is_cut    = any(abs(timestamp - ct) < (1.0 / fps) for ct in cut_times)

        if is_cut:
            baseline         = None
            calib_buf        = []
            accident_hsv_sum = np.zeros(3, dtype=np.float64)
            accident_n       = 0
            prev_grey_small  = None

        if baseline is None:
            calib_buf.append(frame)
            if len(calib_buf) >= calibration_frames_count:
                baseline = calibrate_baseline(
                    calib_buf,
                    top_fraction=top_fraction,
                    max_colour_outlier_dist=max_calib_outlier,
                )

        if frame_idx % sample_every == 0 and baseline is not None:
            dev      = compute_deviation(
                frame, baseline,
                top_fraction=top_fraction,
                colour_weight=colour_weight,
                texture_weight=texture_weight,
                max_colour_dist=max_colour_dist,
                max_texture_ratio=max_texture_ratio,
                max_texture_baseline_cap=max_texture_baseline_cap,
            )
            mean_hsv = dev.pop("mean_hsv")

            grey_small = cv2.resize(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 180)
            )
            flow_dev = compute_flow_deviation(
                grey_small, prev_grey_small,
                flow_threshold=flow_variance_threshold,
                max_flow_variance=max_flow_variance,
            )
            prev_grey_small = grey_small

            is_broadcast = is_broadcast_by_mean_hsv_outlier(
                mean_hsv,
                baseline["mean_colour"],
                accident_hsv_sum,
                accident_n,
                scout_cfg,
            )

            if dev["combined_deviation"] >= accum_threshold and not is_broadcast:
                accident_hsv_sum += mean_hsv
                accident_n       += 1

            combined = round(max(dev["combined_deviation"], flow_dev), 4)
            yield {
                "timestamp":         timestamp,
                "deviation":         combined,
                "colour_deviation":  dev["colour_deviation"],
                "texture_deviation": dev["texture_deviation"],
                "flow_deviation":    round(flow_dev, 4),
                "camera_cut":        is_cut,
                "broadcast_overlay": is_broadcast,
            }

        frame_idx += 1

    cap.release()


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    # If called with no arguments, run the deviation test on the two debug frames
    if len(sys.argv) == 1:
        print("=== Testing compute_texture() ===")
        safe_frame = cv2.imread("frame_safe.png")
        danger_frame = cv2.imread("frame_danger.png")

        if safe_frame is None or danger_frame is None:
            print("ERROR: frame_safe.png or frame_danger.png not found.")
            print("Run: ffmpeg -i video.mp4 -vframes 1 -ss 00:00:01 frame_safe.png -y")
            print("     ffmpeg -i video.mp4 -vframes 1 -ss 00:00:05 frame_danger.png -y")
            sys.exit(1)

        safe_roi = _extract_roi(safe_frame)
        danger_roi = _extract_roi(danger_frame)

        safe_texture = compute_texture(safe_roi)
        danger_texture = compute_texture(danger_roi)

        print(f"  Safe frame texture:   {safe_texture:.2f}")
        print(f"  Danger frame texture: {danger_texture:.2f}")
        print()

        if danger_texture > safe_texture:
            print("✓ Texture signal is working — danger frame scores higher.")
        else:
            print("✗ Something looks wrong — safe frame scored higher than danger.")
            print("  Check that frame_safe.png is on-track and frame_danger.png is off-track.")

        print()
        print("=== Testing calibrate_baseline() + compute_deviation() ===")
        baseline = calibrate_baseline([safe_frame] * 5)
        print(f"  Baseline colour (HSV): {baseline['mean_colour'].round(1)}")
        print(f"  Baseline texture:      {baseline['mean_texture']:.2f}")
        print()

        safe_dev = compute_deviation(safe_frame, baseline)
        safe_dev.pop("mean_hsv", None)
        danger_dev = compute_deviation(danger_frame, baseline)
        danger_dev.pop("mean_hsv", None)

        print(f"  Safe frame   → deviation: {safe_dev['combined_deviation']:.3f}  "
              f"(colour={safe_dev['colour_deviation']:.3f}, texture={safe_dev['texture_deviation']:.3f})")
        print(f"  Danger frame → deviation: {danger_dev['combined_deviation']:.3f}  "
              f"(colour={danger_dev['colour_deviation']:.3f}, texture={danger_dev['texture_deviation']:.3f})")
        print()

        if danger_dev["combined_deviation"] > safe_dev["combined_deviation"]:
            print("✓ Deviation signal is working — danger frame scores higher.")
        else:
            print("✗ Deviation signal needs tuning — check ROI and baseline frames.")

        # Save ROI debug images so you can visually inspect what the scout sees
        cv2.imwrite("debug_roi_safe.png", _extract_roi(safe_frame))
        cv2.imwrite("debug_roi_danger.png", _extract_roi(danger_frame))
        print()
        print("Debug ROI images saved: debug_roi_safe.png, debug_roi_danger.png")
        print("Open them to confirm the ROI is showing the road ahead (not the car body).")

    # If called with a video path, run the full scan
    elif len(sys.argv) == 2:
        import yaml, json

        with open("config.yaml") as f:
            config = yaml.safe_load(f)

        video_path = sys.argv[1]
        timeline = scan_video(video_path, config)

        out_path = "output/scout_timeline.json"
        import os
        os.makedirs("output", exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(timeline, f, indent=2)
        print(f"\nTimeline saved to {out_path}")
