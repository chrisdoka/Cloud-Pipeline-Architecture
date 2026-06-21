import json
import os

import yaml
from moviepy.video.io.VideoFileClip import VideoFileClip

from scout import (
    expand_ranges_min_duration,
    merge_adjacent_windows,
    potential_accident_ranges,
)


def _timeline_rows_in_range(timeline, a, b, skip_overlay=True):
    """Timeline samples with timestamp in [a, b]."""
    rows = []
    for e in timeline:
        t = float(e["timestamp"])
        if t < a - 1e-6 or t > b + 1e-6:
            continue
        if skip_overlay and e.get("broadcast_overlay"):
            continue
        rows.append(e)
    rows.sort(key=lambda e: e["timestamp"])
    return rows


def _subdivide_range_at_splits(a, b, split_ts):
    """Split [a,b] at interior timestamps in split_ts."""
    cuts = sorted({float(x) for x in split_ts if a + 1e-4 < x < b - 1e-4})
    if not cuts:
        return [(a, b)]
    bounds = [a] + cuts + [b]
    out = []
    for i in range(len(bounds) - 1):
        lo, hi = bounds[i], bounds[i + 1]
        if hi - lo > 1e-4:
            out.append((lo, hi))
    return out if out else [(a, b)]


def subdivide_ranges_on_timeline(
    timeline,
    ranges,
    deviation_threshold,
    trim_cfg,
):
    """
    Break wide merged accident spans where a new shot starts, deviation dips (two
    incidents in one continuous alert), or left/right road diversity jumps sharply.
    """
    if not ranges:
        return ranges

    split_cuts = trim_cfg.get("split_at_camera_cuts", True)
    split_valley = trim_cfg.get("split_on_deviation_valley", True)
    valley_frac = float(trim_cfg.get("split_valley_max_fraction", 0.55))
    valley_min_s = float(trim_cfg.get("split_min_valley_seconds", 0.4))
    split_lateral = trim_cfg.get("split_on_lateral_change", True)
    lateral_delta = float(trim_cfg.get("lateral_change_min_delta", 0.18))
    max_pair_dt = float(trim_cfg.get("split_lateral_max_pair_seconds", 0.12))

    valley_max_dev = deviation_threshold * valley_frac
    out = []

    for a, b in ranges:
        a, b = float(a), float(b)
        rows = _timeline_rows_in_range(timeline, a, b, skip_overlay=True)
        if len(rows) < 2:
            out.append((a, b))
            continue

        split_ts = []

        if split_cuts:
            for e in rows:
                if e.get("camera_cut") and a + 1e-3 < float(e["timestamp"]) < b - 1e-3:
                    split_ts.append(float(e["timestamp"]))

        if split_valley:
            i = 0
            while i < len(rows):
                if float(rows[i].get("deviation", 1)) >= valley_max_dev:
                    i += 1
                    continue
                j = i
                while j < len(rows) and float(rows[j].get("deviation", 1)) < valley_max_dev:
                    j += 1
                t0 = float(rows[i]["timestamp"])
                t1 = float(rows[j - 1]["timestamp"])
                dur = t1 - t0
                if (
                    dur >= valley_min_s
                    and t0 > a + 0.05
                    and t1 < b - 0.05
                ):
                    split_ts.append((t0 + t1) / 2.0)
                i = j

        if split_lateral:
            for k in range(1, len(rows)):
                dt = float(rows[k]["timestamp"]) - float(rows[k - 1]["timestamp"])
                if dt > max_pair_dt:
                    continue
                la0 = rows[k - 1].get("lateral_diversity")
                la1 = rows[k].get("lateral_diversity")
                if la0 is None or la1 is None:
                    continue
                if abs(float(la1) - float(la0)) >= lateral_delta:
                    d0 = float(rows[k - 1].get("deviation", 0))
                    d1 = float(rows[k].get("deviation", 0))
                    if max(d0, d1) >= deviation_threshold * 0.85:
                        mid = (float(rows[k - 1]["timestamp"]) + float(rows[k]["timestamp"])) / 2.0
                        if a + 1e-3 < mid < b - 1e-3:
                            split_ts.append(mid)

        sub = _subdivide_range_at_splits(a, b, split_ts)
        out.extend(sub)

    return out


def _merge_overlapping_intervals(ranges):
    """
    Union overlapping [start, end] intervals (sorted by start).
    Used after min_clip_seconds expansion: nearby scout bursts can expand into the same
    ~3s slice and would otherwise export duplicate footage.
    """
    if not ranges:
        return []
    ordered = sorted(((float(a), float(b)) for a, b in ranges), key=lambda x: (x[0], x[1]))
    out = [ordered[0]]
    for a, b in ordered[1:]:
        la, lb = out[-1]
        if a <= lb:
            out[-1] = (la, max(lb, b))
        else:
            out.append((a, b))
    return out


def _allocate_padded_export_times(spans, padding, duration, prevent_overlap):
    """
    Turn sorted core incident spans (a, b) into [start, end] export times.

    Symmetric padding alone makes neighbour clips both claim the gap between incidents;
    we cap each clip at the midpoint between adjacent cores so footage is not repeated.
    """
    spans = sorted(((float(x[0]), float(x[1])) for x in spans), key=lambda t: (t[0], t[1]))
    # Drop exact duplicates (can happen after merges).
    deduped = []
    for s in spans:
        if deduped and abs(s[0] - deduped[-1][0]) < 1e-6 and abs(s[1] - deduped[-1][1]) < 1e-6:
            continue
        deduped.append(s)
    spans = deduped
    if not spans:
        return []

    if not prevent_overlap:
        return [
            (max(0.0, a - padding), min(duration, b + padding))
            for a, b in spans
        ]

    n = len(spans)
    out = []
    for i, (a, b) in enumerate(spans):
        lo = max(0.0, a - padding)
        hi = min(duration, b + padding)
        if i > 0:
            aprev, bprev = spans[i - 1]
            mid = (bprev + a) * 0.5
            lo = max(lo, mid)
        if i < n - 1:
            a2, b2 = spans[i + 1]
            mid2 = (b + a2) * 0.5
            hi = min(hi, mid2)
        if hi > lo + 1e-5:
            out.append((lo, hi))
    return out


def _merge_short_export_spans(spans, min_dur, duration):
    """
    Drop sub-minimum exports by merging into the previous span (or the next for a
    short leading span). Keeps padding/midpoint logic from producing 1s files.
    """
    if min_dur <= 0 or not spans:
        return list(spans)
    spans = sorted(((float(a), float(b)) for a, b in spans), key=lambda t: (t[0], t[1]))
    out = []
    for lo, hi in spans:
        if hi <= lo + 1e-9:
            continue
        d = hi - lo
        if d >= min_dur - 1e-6:
            out.append((lo, hi))
            continue
        if out:
            plo, phi = out[-1]
            out[-1] = (plo, max(phi, hi))
        else:
            out.append((lo, hi))

    if len(out) >= 2 and (out[0][1] - out[0][0]) < min_dur - 1e-6:
        lo0, hi0 = out[0]
        lo1, hi1 = out[1]
        out = [(lo0, hi1)] + out[2:]

    if len(out) == 1 and (out[0][1] - out[0][0]) < min_dur - 1e-6:
        lo, hi = out[0]
        mid = 0.5 * (lo + hi)
        half = 0.5 * min_dur
        out = [(max(0.0, mid - half), min(duration, mid + half))]
    return out


def _split_span_by_max_len(start, end, max_len):
    """
    Turn [start, end] into contiguous sub-spans each at most max_len seconds.
    Used so long merged scout windows become multiple exports instead of one centered snippet.
    """
    if max_len <= 0 or end <= start:
        return [(start, end)]
    out = []
    t = float(start)
    end = float(end)
    while t < end - 1e-9:
        t_end = min(t + max_len, end)
        out.append((t, t_end))
        t = t_end
    return out if out else [(start, end)]


def main(config=None):
    if config is None:
        with open("config.yaml") as f:
            config = yaml.safe_load(f)

    trim_cfg = config.get("trim", {})
    seg_cfg = config.get("segmentation", {})

    timeline_path = trim_cfg.get("scout_timeline_path", "output/scout_timeline.json")
    if not os.path.isfile(timeline_path):
        raise FileNotFoundError(
            f"Scout timeline not found: {timeline_path}\n"
            "Run: python worker/scout.py <video.mp4> (from repo root)"
        )

    with open(timeline_path) as f:
        timeline = json.load(f)

    threshold_mode = seg_cfg.get("deviation_threshold_mode", "fixed")
    deviation_threshold = seg_cfg.get("deviation_threshold", 0.5)

    if threshold_mode == "adaptive":
        devs = [
            e["deviation"]
            for e in timeline
            if not e.get("broadcast_overlay", False)
        ]
        if devs:
            import statistics
            k = float(seg_cfg.get("deviation_threshold_adaptive_k", 1.5))
            adaptive_min = float(seg_cfg.get("deviation_threshold_adaptive_min", 0.25))
            mean = statistics.mean(devs)
            stdev = statistics.stdev(devs) if len(devs) > 1 else 0.0
            deviation_threshold = max(mean + k * stdev, adaptive_min)
            print(f"[trim] Adaptive threshold: mean={mean:.3f} std={stdev:.3f} → {deviation_threshold:.3f}")

    merge_gap = seg_cfg.get("incident_merge_gap_seconds", 1.0)
    between_win = float(seg_cfg.get("incident_between_windows_merge_seconds", 0.0))
    padding = float(trim_cfg.get("padding_seconds", 0.25))
    min_clip = float(trim_cfg.get("min_clip_seconds", 0.0))
    # After min_clip expansion, merge windows whose spans overlap or are within this gap
    # (stops two exports for one scene that only separated before expansion).
    post_expand_merge = float(trim_cfg.get("post_expand_merge_seconds", 2.0))
    max_clip = float(trim_cfg.get("max_clip_seconds", 0.0))
    # False = legacy behaviour (one centered max_clip slice from long spans — drops most footage).
    split_long_windows = trim_cfg.get("split_long_windows", True)
    merge_overlapping = trim_cfg.get("merge_overlapping_exports", True)

    ranges = potential_accident_ranges(
        timeline,
        deviation_threshold=deviation_threshold,
        merge_gap_seconds=merge_gap,
        between_windows_merge_seconds=between_win,
    )
    if not ranges:
        print("[trim] No potential accident windows in timeline — nothing to export.")
        return

    n_before_sub = len(ranges)
    ranges = subdivide_ranges_on_timeline(
        timeline, ranges, deviation_threshold, trim_cfg
    )
    if len(ranges) > n_before_sub:
        print(
            f"[trim] Subdivided {n_before_sub} → {len(ranges)} span(s) "
            f"(cuts / deviation valleys / lateral change)"
        )

    output_path = config["output_path"]
    subdir = trim_cfg.get("accidents_subdir", "accidents")
    out_dir = os.path.join(output_path, subdir)
    os.makedirs(out_dir, exist_ok=True)

    video = VideoFileClip(config["video_path"])
    try:
        duration = video.duration
        ranges = expand_ranges_min_duration(ranges, min_clip, duration)
        if post_expand_merge > 0:
            n_before = len(ranges)
            ranges = merge_adjacent_windows(ranges, post_expand_merge)
            if len(ranges) < n_before:
                print(
                    f"[trim] Merged {n_before} → {len(ranges)} clip(s) after expansion "
                    f"(post_expand_merge_seconds={post_expand_merge})"
                )

        if merge_overlapping:
            n_before = len(ranges)
            ranges = _merge_overlapping_intervals(ranges)
            if len(ranges) < n_before:
                print(
                    f"[trim] Merged {n_before} → {len(ranges)} overlapping span(s) "
                    f"(same footage was expanded into multiple windows)"
                )

        export_spans = []
        for a, b in ranges:
            a, b = float(a), float(b)
            if max_clip > 0 and split_long_windows and (b - a) > max_clip:
                export_spans.extend(_split_span_by_max_len(a, b, max_clip))
            elif max_clip > 0 and (not split_long_windows) and (b - a) > max_clip:
                # Legacy: single centered window (may discard most of a long merge).
                mid = (a + b) / 2.0
                half = max_clip / 2.0
                ca = max(0.0, mid - half)
                cb = min(duration, mid + half)
                if cb - ca < max_clip:
                    cb = min(duration, ca + max_clip)
                if cb - ca < max_clip:
                    ca = max(0.0, cb - max_clip)
                export_spans.append((ca, cb))
            else:
                export_spans.append((a, b))

        export_spans.sort(key=lambda x: (float(x[0]), float(x[1])))
        prevent_overlap = trim_cfg.get("prevent_adjacent_export_overlap", True)
        allocated = _allocate_padded_export_times(
            export_spans, padding, duration, prevent_overlap
        )

        min_export = trim_cfg.get("min_export_seconds")
        if min_export is None:
            min_export = min_clip if min_clip > 0 else 0.0
        else:
            min_export = float(min_export)

        n_before_min = len(allocated)
        allocated = _merge_short_export_spans(allocated, min_export, duration)
        if max_clip > 0 and split_long_windows:
            split_again = []
            for lo, hi in allocated:
                if hi - lo > max_clip:
                    split_again.extend(_split_span_by_max_len(lo, hi, max_clip))
                else:
                    split_again.append((lo, hi))
            allocated = split_again
            allocated = _merge_short_export_spans(allocated, min_export, duration)

        if min_export > 0 and len(allocated) != n_before_min:
            print(
                f"[trim] Adjusted for min_export_seconds={min_export:g}: "
                f"{n_before_min} → {len(allocated)} clip(s)"
            )

        print(f"[trim] Exporting {len(allocated)} clip(s) to {out_dir}/")
        clips_metadata = []
        for i, (start, end) in enumerate(allocated):
            clip = video.subclipped(start, end)
            out_file = os.path.join(out_dir, f"accident_{i:03d}.mp4")
            clip.write_videofile(out_file, audio=False)
            print(f"  {out_file}  ({start:.2f}s – {end:.2f}s)")
            clips_metadata.append({
                "file": f"accident_{i:03d}.mp4",
                "start": round(float(start), 3),
                "end": round(float(end), 3),
                # Per-video adaptive threshold — used by classifier to normalise
                # deviation scores relative to this video's own noise level.
                "deviation_threshold": round(float(deviation_threshold), 4),
            })

        meta_path = os.path.join(out_dir, "clips_metadata.json")
        with open(meta_path, "w") as f:
            json.dump(clips_metadata, f, indent=2)
        print(f"[trim] Clip metadata saved to {meta_path}")
    finally:
        video.close()


if __name__ == "__main__":
    main()
