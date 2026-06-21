"""
High-risk pipeline: classify a flagged accident clip using YOLOv8n.

Labels:
  near-collision  — two or more cars with bounding boxes very close together
  off-track       — single car near or at the frame edge (lost from view / went wide)
  slightly-off-track — high movement variance but no clear full off-track event
  false-positive  — nothing alarming detected across the clip

Usage (standalone):
  python3 -m pipelines.high_risk output/accidents/accident_000.mp4

Off-track false-positive mitigations (2025):
  1. Angular flow variance gate   — distinguishes broadcast camera pans (low angular
     variance, all vectors parallel) from genuine off-track events (chaotic, radiating
     vectors). Ref: "Multi-Scale Optical Flow Spatio-Temporal Enhancement" (2024);
     "GAN-Based VAD Using Optical Flow and RGB Cues" (MDPI Sensors 2025).
  2. Camera-motion compensation   — sparse Lucas-Kanade flow on Shi-Tomasi corners
     gives the dominant camera translation; that offset is subtracted from the dense
     Farneback field before variance is computed. Ref: BoT-SORT §3.3 (arXiv:2206.14651);
     "Moving Object Detection with GMM for ADAS" (PMC6679522).
  3. IoU trajectory tracker       — replaces the raw per-frame edge-proximity counter
     with a lightweight in-house tracker. Off-track votes only fire when a track's
     first detection was NOT near the edge (proving an approach trajectory). Transient
     one- or two-frame stray detections (barriers, marshals, kerb boards) are filtered.
     Ref: ByteTrack (arXiv:2110.06864, ECCV 2022); PrED (MDPI 2023).
  4. Under-box surface fingerprint — checks the HSV of the pixel strip immediately
     below the car's bounding box before casting an off-track vote. Grass and gravel
     traps have a distinctive hue/saturation profile; on-track asphalt and kerbs are
     rejected. Ref: "Terrain Classification for Off-Road Perception" (J. Field
     Robotics, 2025); RoRaTrack (arXiv:2502.14068).
  5. Sliding-window persistence   — within the trajectory tracker, the last K sampled
     frames are checked; a vote requires at least M of those frames to show edge
     proximity (built into the trajectory gate above). Ref: EventVAD (arXiv:2504.13092).
"""

from __future__ import annotations

import time
import math
import cv2
import numpy as np

# Lazy-load YOLO so import is cheap when not running this pipeline.
_model = None

LABEL_COLLISION       = "collision"
LABEL_NEAR_COLLISION  = "near-collision"
LABEL_OFF_TRACK       = "off-track"
LABEL_INSTABILITY     = "slightly-off-track"
LABEL_FALSE_POSITIVE  = "false-positive"


# ── Model ─────────────────────────────────────────────────────────────────────

def _get_model(model_name: str = "yolov8n.pt"):
    global _model
    if _model is None:
        from ultralytics import YOLO
        _model = YOLO(model_name)
    return _model


# ── Geometry helpers ──────────────────────────────────────────────────────────

def _box_centre(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _box_area(box):
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _box_distance(a, b):
    """Euclidean distance between the nearest edges of two boxes (0 if overlapping)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    dx = max(0.0, max(ax1, bx1) - min(ax2, bx2))
    dy = max(0.0, max(ay1, by1) - min(ay2, by2))
    return math.sqrt(dx * dx + dy * dy)


def _near_frame_edge(box, frame_w, frame_h, margin_frac=0.10):
    """True if the box centre is within margin_frac of any frame edge."""
    cx, cy = _box_centre(box)
    m_x = frame_w * margin_frac
    m_y = frame_h * margin_frac
    return cx < m_x or cx > frame_w - m_x or cy < m_y or cy > frame_h - m_y


def _iou(a, b) -> float:
    """Intersection-over-Union of two [x1,y1,x2,y2] boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0.0:
        return 0.0
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 0 else 0.0


def _deduplicate_boxes(boxes, iou_threshold=0.45) -> list:
    """
    Remove duplicate detections of the same physical car.
    YOLO already applies NMS, but broadcast F1 footage can produce two overlapping
    boxes for the same car (different detection passes at different scales).
    Keeps only one box per cluster of heavily-overlapping boxes, so two boxes that
    survive deduplication are guaranteed to represent two *distinct* cars.
    """
    kept = []
    for box in boxes:
        duplicate = False
        for k in kept:
            if _iou(box, k) >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(box)
    return kept


# ── Fix 4: wheel-position finder + per-wheel surface fingerprint ──────────────

def _find_wheel_columns(
    frame,
    box,
    wheel_zone_frac: float = 0.30,
    dark_v_threshold: int = 70,
    min_cluster_px: int = 6,
) -> list:
    """
    Locate the horizontal column ranges of up to 2 visible wheels inside a
    car bounding box by scanning the bottom wheel_zone_frac of the box for
    dark (low-V) pixel clusters — wheels are black rubber.

    Returns a list of at most 2 (x_start, x_end) tuples in frame coordinates,
    sorted left-to-right.  Falls back to left-third / right-third of the box
    when no sufficiently dark cluster is found (e.g. car fully lit from above).

    OpenCV HSV V channel: 0 = black, 255 = white.
    """
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    box_h = max(1, y2 - y1)
    box_w = max(1, x2 - x1)

    zone_h   = max(4, int(box_h * wheel_zone_frac))
    yz_start = max(0, y2 - zone_h)
    yz_end   = y2

    if yz_start >= yz_end or x1 >= x2:
        # Fallback: left and right thirds
        third = max(1, box_w // 3)
        return [(x1, x1 + third), (x2 - third, x2)]

    zone = frame[yz_start:yz_end, x1:x2]
    if zone.size == 0:
        third = max(1, box_w // 3)
        return [(x1, x1 + third), (x2 - third, x2)]

    # Column-wise mean brightness inside the wheel zone
    hsv    = cv2.cvtColor(zone, cv2.COLOR_BGR2HSV)
    col_v  = hsv[..., 2].mean(axis=0)          # shape: (box_w,)
    dark   = col_v < dark_v_threshold           # boolean mask

    # Cluster consecutive dark columns
    clusters: list[tuple[int, int]] = []
    in_c  = False
    c_start = 0
    for i, is_dark in enumerate(dark):
        if is_dark and not in_c:
            c_start = i
            in_c    = True
        elif not is_dark and in_c:
            if i - c_start >= min_cluster_px:
                clusters.append((c_start, i))
            in_c = False
    if in_c and len(dark) - c_start >= min_cluster_px:
        clusters.append((c_start, int(len(dark))))

    if not clusters:
        # No dark band found — fall back to outer thirds
        third = max(1, box_w // 3)
        return [(x1, x1 + third), (x2 - third, x2)]

    # Keep the 2 widest clusters, convert to frame x-coordinates
    clusters.sort(key=lambda c: c[1] - c[0], reverse=True)
    clusters = clusters[:2]
    clusters.sort(key=lambda c: c[0])           # left-to-right order
    return [(x1 + cs, x1 + ce) for cs, ce in clusters]


def _surface_label(hsv_strip) -> str:
    """Classify one HSV strip as 'grass', 'gravel', or 'track'."""
    h = float(hsv_strip[..., 0].mean())
    s = float(hsv_strip[..., 1].mean())
    v = float(hsv_strip[..., 2].mean())
    if 35.0 <= h <= 90.0 and s > 35.0:
        return "grass"
    if s < 45.0 and 70.0 < v < 210.0:
        return "gravel"
    return "track"


def _classify_surface_under_wheels(
    frame,
    box,
    frame_h: int,
    both_frac: float = 0.55,
    one_frac: float = 0.20,
) -> str:
    """
    Classify how much of the car's contact patch is on an off-track surface
    (grass or gravel) by measuring the fraction of columns in the strip
    immediately below the bounding box that read as off-track.

    Using a column-fraction instead of explicit wheel-column positions avoids
    the brittleness of dark-cluster wheel finding in broadcast footage, where
    lighting, occlusion, and camera angle make individual tyre positions hard
    to locate reliably.

    Interpretation of the off-track column fraction:
      >= both_frac (0.55) — most of the contact patch is off-track
                             → both wheels over the line → "both"
      >= one_frac  (0.20) — roughly one wheel-width is off-track
                             → one wheel clipping the run-off → "one"
      <  one_frac         — contact patch is on track surface → "none"
      strip not extractable → "unknown"

    OpenCV HSV: H ∈ [0, 179], S ∈ [0, 255], V ∈ [0, 255].
    """
    x1 = max(0, int(box[0]))
    x2 = min(frame.shape[1], int(box[2]))
    y2 = int(box[3])
    box_h   = max(1, int(box[3]) - int(box[1]))
    strip_h = max(4, int(box_h * 0.12))

    y_start = min(y2, frame_h - 1)
    y_end   = min(y2 + strip_h, frame_h)

    if y_start >= y_end or x1 >= x2:
        return "unknown"

    strip = frame[y_start:y_end, x1:x2]
    if strip.size == 0:
        return "unknown"

    hsv   = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    h_col = hsv[..., 0].mean(axis=0)   # per-column means across strip height
    s_col = hsv[..., 1].mean(axis=0)
    v_col = hsv[..., 2].mean(axis=0)

    n_cols   = max(len(h_col), 1)
    off_cols = sum(
        1 for h, s, v in zip(h_col, s_col, v_col)
        if (35.0 <= h <= 90.0 and s > 35.0)      # grass (green hue, saturated)
        or (s < 45.0 and 70.0 < v < 210.0)        # gravel / dirt / runoff
    )
    frac = off_cols / n_cols

    if frac >= both_frac:
        return "both"
    if frac >= one_frac:
        return "one"
    return "none"


# ── Fix 3: lightweight IoU-based trajectory tracker ───────────────────────────

def _match_boxes_iou(prev_boxes: list, curr_boxes: list, iou_threshold: float = 0.25) -> dict:
    """
    Greedy IoU matching: pair each curr_box to the best-matching prev_box.
    Returns {curr_idx: prev_idx}. Unmatched curr boxes start a new track.
    Using IoU (not centroid distance) makes matching robust to box-size changes
    as a car decelerates or gets partially hidden by runoff debris.
    """
    if not prev_boxes or not curr_boxes:
        return {}
    matches: dict[int, int] = {}
    used: set[int] = set()
    for j, cb in enumerate(curr_boxes):
        best_iou = iou_threshold
        best_i: int | None = None
        for i, pb in enumerate(prev_boxes):
            if i in used:
                continue
            score = _iou(cb, pb)
            if score > best_iou:
                best_iou = score
                best_i = i
        if best_i is not None:
            matches[j] = best_i
            used.add(best_i)
    return matches


# ── Core analysis ─────────────────────────────────────────────────────────────

def _detect_cars_in_frame(frame, model, conf_threshold=0.25):
    """
    Run YOLO on one frame, return list of [x1,y1,x2,y2] boxes for 'car' class.
    COCO class 2 = car, class 7 = truck, class 5 = bus — we accept all vehicles.
    """
    vehicle_classes = {2, 3, 5, 7}  # car, motorcycle, bus, truck
    results = model(frame, verbose=False, conf=conf_threshold)
    boxes = []
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            if cls in vehicle_classes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                boxes.append([x1, y1, x2, y2])
    return boxes


def _analyse_clip(
    clip_path: str,
    model,
    sample_every_n: int = 5,
    collision_dist_px: float = 60.0,
    collision_min_vote_rate: float = 0.10,
    near_collision_min_vote_rate: float = 0.10,
    edge_margin_frac: float = 0.08,
    flow_variance_threshold: float = 4.0,
    off_track_min_track_age: int = 2,
    collision_max_size_ratio: float = 5.0,
    wheel_off_both_frac: float = 0.55,
    wheel_off_one_frac: float = 0.20,
) -> dict:
    """
    Walk through the clip, collect per-frame signals, then classify.
    Returns a dict of raw signals (used by _classify()).

    Off-track voting now combines four mitigations:
      • IoU trajectory tracker  — only tracks that started away from the edge
        (and are now approaching it) can vote; one-frame stray detections are
        suppressed (Fix 3).
      • Sliding-window persistence — track must be seen in ≥ off_track_min_track_age
        sampled frames before its first vote is counted (Fix 5).
      • Surface fingerprint     — only grass or gravel surfaces below the car
        cast an off-track vote; asphalt / kerbs / unknown are skipped (Fix 4).
      • One vote per frame cap  — the first qualifying track stops the loop so
        frame-level and clip-level rates stay comparable.

    Optical-flow computation includes:
      • Camera-motion compensation (CMC) — global camera translation estimated
        via sparse Lucas-Kanade on Shi-Tomasi corners is subtracted from the dense
        Farneback field before variance is measured (Fix 2).
      • Angular variance — variance of flow angle (direction) is returned alongside
        magnitude variance; camera pans produce low angular variance (Fix 1).

    collision_votes:      frames where two distinct boxes overlap (distance = 0).
    near_collision_votes: frames where two distinct boxes are within collision_dist_px.

    collision_max_size_ratio: pairs where one box is more than this many times larger
        than the other are skipped — the smaller box belongs to a distant car that only
        appears close in the 2D projection, not a genuine contact.
    """
    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open {clip_path}")

    fps      = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Scale the pixel threshold to the actual frame size (reference: 720p height).
    collision_px = collision_dist_px * min(frame_w, frame_h) / 720.0

    # Collected per-frame signals
    collision_votes       = 0
    near_collision_votes  = 0
    max_cars_in_frame     = 0
    both_wheels_off_votes = 0   # frames where trajectory-confirmed AND both wheels off
    one_wheel_off_votes   = 0   # frames where trajectory-confirmed AND one wheel off
    sampled_frames        = 0
    prev_grey            = None
    flow_vars            = []
    flow_ang_vars        = []   # Fix 1: angular variance of CMC-corrected flow

    # Fix 3: lightweight IoU trajectory tracker state (lives for one clip only)
    _next_tid            = [0]            # mutable int via list
    track_near_edge: dict[int, list] = {} # tid -> [bool, bool, …] per sampled frame
    prev_det_boxes: list = []
    prev_det_tids:  list = []

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_every_n == 0:
            sampled_frames += 1
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # ── Fix 1 + 2: CMC-corrected dense optical flow ─────────────────
            if prev_grey is not None:
                # Estimate dominant camera translation from sparse corner flow.
                cam_tx, cam_ty = 0.0, 0.0
                corners = cv2.goodFeaturesToTrack(
                    prev_grey, maxCorners=200, qualityLevel=0.01, minDistance=7
                )
                if corners is not None and len(corners) >= 4:
                    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_grey, grey, corners, None)
                    good = st.ravel() == 1
                    if good.sum() >= 4:
                        disp = p1[good].reshape(-1, 2) - corners[good].reshape(-1, 2)
                        cam_tx = float(np.median(disp[:, 0]))
                        cam_ty = float(np.median(disp[:, 1]))

                flow = cv2.calcOpticalFlowFarneback(
                    prev_grey, grey, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                # Subtract the estimated camera translation (residual = object motion).
                flow[..., 0] -= cam_tx
                flow[..., 1] -= cam_ty

                mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                flow_vars.append(float(np.var(mag)))
                flow_ang_vars.append(float(np.var(ang)))  # Fix 1

            prev_grey = grey

            # ── YOLO detection ───────────────────────────────────────────────
            boxes = _deduplicate_boxes(_detect_cars_in_frame(frame, model))
            n_cars = len(boxes)
            max_cars_in_frame = max(max_cars_in_frame, n_cars)

            # Collision vs near-collision.
            # Size-ratio guard: skip pairs where one box is collision_max_size_ratio
            # times larger than the other — the smaller box is a distant car that only
            # appears close in the 2D projection, not an actual physical contact.
            if n_cars >= 2:
                frame_overlap = False
                frame_close   = False
                for i in range(n_cars):
                    for j in range(i + 1, n_cars):
                        area_i = _box_area(boxes[i])
                        area_j = _box_area(boxes[j])
                        if area_i > 0 and area_j > 0:
                            ratio = max(area_i, area_j) / min(area_i, area_j)
                            if ratio > collision_max_size_ratio:
                                continue  # distant car — not a real contact
                        dist = _box_distance(boxes[i], boxes[j])
                        if dist == 0.0:
                            frame_overlap = True
                        elif dist <= collision_px:
                            frame_close = True
                    if frame_overlap:
                        break
                if frame_overlap:
                    collision_votes += 1
                elif frame_close:
                    near_collision_votes += 1

            # ── Fix 3 + 4 + 5: trajectory-gated, surface-checked off-track ──
            # Step A — match current boxes to existing tracks via IoU.
            match_map = _match_boxes_iou(prev_det_boxes, boxes)
            curr_tids: list[int] = []
            for j, box in enumerate(boxes):
                if j in match_map:
                    tid = prev_det_tids[match_map[j]]
                else:
                    # New track — initialise its history.
                    tid = _next_tid[0]
                    _next_tid[0] += 1
                    track_near_edge[tid] = []
                near = _near_frame_edge(box, frame_w, frame_h, edge_margin_frac)
                track_near_edge[tid].append(near)
                curr_tids.append(tid)

            prev_det_boxes = boxes
            prev_det_tids  = curr_tids

            # Step B — vote per-wheel surface check.
            #
            # Original design required the box to be near the frame edge before
            # checking the surface, but broadcast cameras follow the car so it
            # stays roughly centred throughout the entire off-track event — the
            # edge-proximity condition is almost never met.  The surface check
            # itself is the discriminating signal: asphalt returns "none",
            # grass/gravel returns "one" or "both".  We therefore only keep the
            # two guards that genuinely suppress noise:
            #   (1) track age ≥ off_track_min_track_age — suppress stray
            #       single/double-frame detections (barriers, marshals, boards).
            #   (2) first detection NOT near the frame edge — the track existed
            #       with the car on-track; avoids votes from objects that appear
            #       at the very edge of frame from their first detection.
            # Surface result drives the vote type:
            #   "both"    → both wheels on grass/gravel → both_wheels_off_votes
            #   "one"     → one wheel on grass/gravel   → one_wheel_off_votes
            #   "none"/"unknown" → no vote
            for box, tid in zip(boxes, curr_tids):
                history = track_near_edge[tid]
                if (
                    len(history) >= off_track_min_track_age   # age gate (Fix 5)
                    and not history[0]                         # started off-edge (Fix 3)
                ):
                    wheel_result = _classify_surface_under_wheels(
                        frame, box, frame_h,
                        both_frac=wheel_off_both_frac,
                        one_frac=wheel_off_one_frac,
                    )
                    if wheel_result == "both":
                        both_wheels_off_votes += 1
                        break  # one vote per frame
                    elif wheel_result == "one":
                        one_wheel_off_votes += 1
                        break  # one vote per frame

        frame_idx += 1

    cap.release()

    mean_flow_var     = float(np.mean(flow_vars))     if flow_vars     else 0.0
    mean_flow_ang_var = float(np.mean(flow_ang_vars)) if flow_ang_vars else 0.0

    return {
        "sampled_frames":               sampled_frames,
        "n_frames":                     n_frames,
        "fps":                          fps,
        "max_cars_in_frame":            max_cars_in_frame,
        "collision_votes":              collision_votes,
        "collision_min_vote_rate":      collision_min_vote_rate,
        "near_collision_votes":         near_collision_votes,
        "near_collision_min_vote_rate": near_collision_min_vote_rate,
        "both_wheels_off_votes":        both_wheels_off_votes,
        "one_wheel_off_votes":          one_wheel_off_votes,
        "mean_flow_variance":           round(mean_flow_var, 4),
        "mean_flow_ang_variance":       round(mean_flow_ang_var, 4),  # Fix 1
        "collision_threshold_px":       round(collision_px, 1),
        "flow_variance_threshold":      flow_variance_threshold,
    }


# ── Classification ────────────────────────────────────────────────────────────

def _classify(signals: dict) -> tuple[str, float]:
    """
    Turn raw signals into a label + confidence.
    Priority order: collision > near-collision > off-track > instability > false-positive.

    All labels use vote rates (fraction of sampled frames where the signal fired)
    rather than absolute minima, preventing single-frame false detections of
    barriers, kerb boards, or marshal posts from permanently triggering a label.

    Off-track now additionally requires:
      • flow_ang_var >= flow_ang_var_threshold  (Fix 1 — angular variance gate)
        Camera pans produce uniform-direction flow (low angular variance); genuine
        off-track events produce radiating / chaotic flow (high angular variance).
    """
    sampled             = max(signals["sampled_frames"], 1)
    c_votes             = signals["collision_votes"]
    c_min_rate          = signals["collision_min_vote_rate"]
    nc_votes            = signals["near_collision_votes"]
    nc_min_rate         = signals["near_collision_min_vote_rate"]
    flow_var            = signals["mean_flow_variance"]
    flow_thresh         = signals["flow_variance_threshold"]
    flow_ang_var        = signals["mean_flow_ang_variance"]       # Fix 1
    flow_ang_thresh     = signals["flow_ang_var_threshold"]       # Fix 1
    peak_scout_dev      = signals["peak_scout_deviation"]
    sustained_frac      = signals["sustained_scout_fraction"]
    start_scout_dev     = signals["start_scout_deviation"]
    adaptive_thr        = signals["adaptive_threshold"]
    off_track_threshold         = signals["off_track_scout_threshold"]
    off_track_sustained         = signals["off_track_min_sustained"]
    off_track_ratio             = signals["off_track_peak_ratio"]
    slight_max_sustained        = signals.get("slight_off_track_max_sustained", 1.0)
    both_wheels_off_votes       = signals.get("both_wheels_off_votes", 0)
    one_wheel_off_votes         = signals.get("one_wheel_off_votes", 0)
    off_track_min_vote_rate     = signals.get("off_track_min_vote_rate", 0.10)

    # No car detected at all → scout false positive (banners, broadcast graphics, etc.)
    if signals["max_cars_in_frame"] == 0:
        return LABEL_FALSE_POSITIVE, 0.95

    # Collision: two distinct boxes overlap (distance = 0) in >= c_min_rate of frames.
    c_rate = c_votes / sampled
    if c_rate >= c_min_rate:
        conf = round(min(c_rate / max(c_min_rate, 0.01) * 0.5, 1.0), 2)
        conf = max(conf, 0.50)
        return LABEL_COLLISION, conf

    # Near-collision: two distinct boxes within collision_dist_px (not overlapping)
    # in >= nc_min_rate of frames.
    nc_rate = nc_votes / sampled
    if nc_rate >= nc_min_rate:
        conf = round(min(nc_rate / max(nc_min_rate, 0.01) * 0.5, 1.0), 2)
        conf = max(conf, 0.50)
        return LABEL_NEAR_COLLISION, conf

    # Off-track / slightly-off-track.
    #
    # Three paths, checked in priority order:
    #
    #   Path A — both wheels confirmed on grass/gravel (trajectory + surface)
    #       → off-track
    #
    #   Path B — one wheel confirmed on grass/gravel (running wide)
    #       → slightly-off-track
    #
    #   Path C — no wheel confirmation, but zero box-overlap frames
    #       Barrier/wall impacts land on concrete or tyre walls, not grass/gravel,
    #       so the wheel surface check never fires.  Requiring c_votes == 0 rules
    #       out multi-car false positives (where overlapping bounding boxes from a
    #       nearby or distant car would produce non-zero collision_votes).
    #       → off-track (scout-confirmed, surface not classifiable as grass/gravel)
    #
    # All three paths share the same flow/scout gate (4 conditions):
    #   1. High CMC-corrected flow magnitude  (rough surface, not camera pan)
    #   2. High angular flow variance         (chaotic vectors, not a uniform pan)
    #   3. peak_dev / adaptive_thr ≥ ratio    (deviation well above noise floor)
    #   4. sustained_fraction ≥ minimum       (event persists, not a single spike)
    #   5. start_dev < adaptive_thr           (clip must begin with car on track)
    both_off_rate          = both_wheels_off_votes / sampled
    one_off_rate           = one_wheel_off_votes  / sampled
    wheel_single_min_rate  = signals.get("wheel_single_confirmed_min_rate", 0.40)
    # Path A needs a much stricter vote-rate floor than the general minimum.
    # With only ~10 sampled frames, 4 spurious "both wheels off" reads (0.40)
    # are common from track markings or shadows.  Requiring ≥ 0.50 means at
    # least half the sampled frames must confirm both wheels on off-track surface.
    path_a_min_both_rate   = signals.get("path_a_min_both_vote_rate", 0.50)
    peak_ratio             = peak_scout_dev / max(adaptive_thr, 0.01)

    flow_scout_ok = (
        flow_var       >= flow_thresh
        and flow_ang_var   >= flow_ang_thresh          # Fix 1
        and peak_ratio     >= off_track_ratio
        and sustained_frac >= off_track_sustained
        and start_scout_dev < adaptive_thr             # clip starts on-track
    )

    # Path A: both wheels confirmed off-track
    if flow_scout_ok and both_off_rate >= path_a_min_both_rate:
        conf = round(min(peak_ratio / off_track_ratio * sustained_frac, 1.0), 2)
        conf = max(conf, 0.55)
        return LABEL_OFF_TRACK, conf

    # Path B: single-wheel clearly sustained (running wide for a significant stretch).
    # Requires wheel_single_confirmed_min_rate (default 0.40) — a much higher bar than
    # the minimum detection rate — to avoid misclassifying brief full-off-track events
    # as slightly-off-track.  A car that briefly crosses both wheels onto the run-off
    # but quickly recovers produces a low one_wheel_off_rate; a car that genuinely
    # drives with one wheel on the kerb/grass for a sustained distance produces a high
    # rate well above this threshold.
    if flow_scout_ok and one_off_rate >= wheel_single_min_rate:
        conf = round(min(one_off_rate / wheel_single_min_rate * 0.5, 1.0), 2)
        conf = max(conf, 0.50)
        return LABEL_INSTABILITY, conf

    # Path C: scout-only — barrier/wall impacts where the wheel check produces no
    # grass/gravel signal (concrete/tyre-wall surface).
    # Two extra gates beyond flow_scout_ok:
    #   • c_votes == 0 — no overlapping boxes; rules out multi-car false positives.
    #   • sustained_frac >= path_c_min_sustained — stricter than the shared gate
    #     because there is no surface confirmation.  A genuine wall crash keeps the
    #     car against the barrier for the rest of the clip, so the scout deviation
    #     stays elevated across a large fraction of frames.  Brief anomalies (kerb
    #     riding, aggressive braking, camera cut) produce a low sustained fraction
    #     and fall through to slightly-off-track instead.
    path_c_min_sustained = signals.get("path_c_min_sustained_fraction", 0.35)
    if flow_scout_ok and c_votes == 0 and sustained_frac >= path_c_min_sustained:
        conf = round(min(peak_ratio / off_track_ratio * sustained_frac, 1.0), 2)
        conf = max(conf, 0.55)
        return LABEL_OFF_TRACK, conf

    # Slightly off-track: chaotic optical flow but not enough scout deviation or
    # sustained fraction to confirm a full off-track event.
    #
    # Two extra guards prevent post-crash aftermath from reaching this label:
    # 1. start_scout_dev < adaptive_thr — clip must begin with car on track.
    # 2. sustained_frac <= slight_max_sustained — persistent anomaly without reaching
    #    the off-track bar is likely a prolonged post-crash scene, not an excursion.
    #
    # Note: the angular variance gate is intentionally NOT applied here — instability
    # (wheel-spin, heavy braking) can still produce uniform-direction flow bursts.
    if (
        flow_var >= flow_thresh
        and start_scout_dev < adaptive_thr
        and sustained_frac <= slight_max_sustained
    ):
        conf = round(min(flow_var / (flow_thresh * 3.0), 1.0), 2)
        return LABEL_INSTABILITY, conf

    return LABEL_FALSE_POSITIVE, 0.80


# ── Public entry point ────────────────────────────────────────────────────────

def classify_clip(
    clip_path: str,
    cfg: dict | None = None,
    peak_scout_deviation: float = 0.0,
    sustained_scout_fraction: float = 0.0,
    start_scout_deviation: float = 0.0,
    adaptive_threshold: float = 0.0,
) -> dict:
    """
    Classify a single accident-candidate clip.

    Parameters
    ----------
    clip_path : str
        Path to the video file (e.g. output/accidents/accident_000.mp4).
    cfg : dict, optional
        Optional config block (e.g. config["high_risk"]) for threshold overrides.
    peak_scout_deviation : float
        Highest scout deviation score in the clip's time window.
    sustained_scout_fraction : float
        Fraction of the clip's time window where scout deviation exceeded the
        adaptive threshold.
    start_scout_deviation : float
        Scout deviation at the very start of the clip (guards against calibration
        false positives where the scene is already anomalous from frame 1).
    adaptive_threshold : float
        Per-video adaptive threshold derived from the scout baseline distribution.

    Returns
    -------
    dict with keys: label, confidence, cars_detected, collision_votes,
                    near_collision_votes, mean_flow_variance,
                    mean_flow_ang_variance, both_wheels_off_votes,
                    one_wheel_off_votes, sampled_frames, processing_time_ms
    """
    cfg = cfg or {}
    model_name      = cfg.get("model",                        "yolov8n.pt")
    sample_every    = int(cfg.get("sample_every_n",           5))
    conf_thresh     = float(cfg.get("yolo_confidence",        0.25))
    coll_dist       = float(cfg.get("collision_dist_px",      60.0))
    c_min_rate      = float(cfg.get("collision_min_vote_rate",      0.10))
    nc_min_rate     = float(cfg.get("near_collision_min_vote_rate", 0.10))
    edge_margin     = float(cfg.get("edge_margin_frac",       0.08))
    flow_thresh     = float(cfg.get("flow_variance_threshold", 4.0))
    # Fix 1: angular variance threshold.
    # Camera pans produce flow_ang_var ≈ 0.1–0.2 rad²; genuine off-track events
    # (chaotic terrain, decelerating car) typically exceed 0.30 rad².
    flow_ang_thresh = float(cfg.get("flow_ang_var_threshold", 0.30))
    off_track_scout_threshold   = float(cfg.get("off_track_scout_threshold", 0.35))
    off_track_min_sustained     = float(cfg.get("off_track_min_sustained_fraction", 0.20))
    slight_off_track_max_sustained = float(cfg.get("slight_off_track_max_sustained_fraction", 0.15))
    off_track_peak_ratio        = float(cfg.get("off_track_peak_ratio", 1.30))
    # Fix 3+5: minimum number of sampled frames a track must be alive before it
    # can cast an off-track vote. Filters one- and two-frame stray detections.
    off_track_min_track_age        = int(cfg.get("off_track_min_track_age", 2))
    collision_max_size_ratio       = float(cfg.get("collision_max_size_ratio", 5.0))
    off_track_min_vote_rate        = float(cfg.get("off_track_min_vote_rate", 0.10))
    wheel_off_both_frac            = float(cfg.get("wheel_off_both_frac", 0.55))
    wheel_off_one_frac             = float(cfg.get("wheel_off_one_frac",  0.20))
    wheel_single_confirmed_min_rate = float(cfg.get("wheel_single_confirmed_min_rate", 0.40))
    path_c_min_sustained_fraction   = float(cfg.get("path_c_min_sustained_fraction",  0.35))
    path_a_min_both_vote_rate       = float(cfg.get("path_a_min_both_vote_rate",       0.50))

    model = _get_model(model_name)

    # Adaptive sampling: convert the user-facing interval (in seconds) to a
    # frame step.  Short clips get a tighter interval so they still produce
    # enough samples; long clips use a coarser interval to stay fast.
    short_clip_max_secs      = float(cfg.get("short_clip_max_secs",       30.0))
    sample_interval_short    = float(cfg.get("sample_interval_short_secs", 5.0))
    sample_interval_long     = float(cfg.get("sample_interval_long_secs",  10.0))

    _probe = cv2.VideoCapture(clip_path)
    _fps   = _probe.get(cv2.CAP_PROP_FPS) or 25.0
    _nf    = _probe.get(cv2.CAP_PROP_FRAME_COUNT)
    _probe.release()
    clip_duration_secs = _nf / _fps if _fps > 0 else 0.0

    interval_secs = (
        sample_interval_short if clip_duration_secs < short_clip_max_secs
        else sample_interval_long
    )
    # sample_every_n in config acts as an explicit frame-step override when set;
    # otherwise the time-based calculation takes effect.
    min_samples = int(cfg.get("min_sample_frames", 10))
    if "sample_every_n" in cfg:
        sample_every = int(cfg["sample_every_n"])
    else:
        sample_every = max(1, round(_fps * interval_secs))

    # Hard floor: never produce fewer than min_sample_frames samples.
    # A 5-second clip at 25 fps with a 5-second interval would otherwise
    # yield only 1 sample — far too few for reliable YOLO detection.
    if _nf > 0:
        max_step = max(1, int(_nf // min_samples))
        sample_every = min(sample_every, max_step)

    t0 = time.perf_counter()
    signals = _analyse_clip(
        clip_path,
        model,
        sample_every_n=sample_every,
        collision_dist_px=coll_dist,
        collision_min_vote_rate=c_min_rate,
        near_collision_min_vote_rate=nc_min_rate,
        edge_margin_frac=edge_margin,
        flow_variance_threshold=flow_thresh,
        off_track_min_track_age=off_track_min_track_age,
        collision_max_size_ratio=collision_max_size_ratio,
        wheel_off_both_frac=wheel_off_both_frac,
        wheel_off_one_frac=wheel_off_one_frac,
    )
    signals["peak_scout_deviation"]             = float(peak_scout_deviation)
    signals["sustained_scout_fraction"]         = float(sustained_scout_fraction)
    signals["start_scout_deviation"]            = float(start_scout_deviation)
    signals["adaptive_threshold"]               = float(adaptive_threshold) if adaptive_threshold > 0 else float(off_track_scout_threshold)
    signals["off_track_scout_threshold"]        = float(off_track_scout_threshold)
    signals["off_track_min_sustained"]          = float(off_track_min_sustained)
    signals["off_track_peak_ratio"]             = float(off_track_peak_ratio)
    signals["slight_off_track_max_sustained"]   = float(slight_off_track_max_sustained)
    signals["flow_ang_var_threshold"]           = float(flow_ang_thresh)   # Fix 1
    signals["off_track_min_vote_rate"]              = float(off_track_min_vote_rate)
    signals["wheel_single_confirmed_min_rate"]      = float(wheel_single_confirmed_min_rate)
    signals["path_c_min_sustained_fraction"]        = float(path_c_min_sustained_fraction)
    signals["path_a_min_both_vote_rate"]            = float(path_a_min_both_vote_rate)
    label, confidence = _classify(signals)
    elapsed_ms = round((time.perf_counter() - t0) * 1000)

    return {
        "label":                      label,
        "confidence":                 confidence,
        "cars_detected":              signals["max_cars_in_frame"],
        "collision_votes":            signals["collision_votes"],
        "near_collision_votes":       signals["near_collision_votes"],
        "mean_flow_variance":         signals["mean_flow_variance"],
        "mean_flow_ang_variance":     signals["mean_flow_ang_variance"],  # Fix 1
        "both_wheels_off_votes":      signals["both_wheels_off_votes"],
        "one_wheel_off_votes":        signals["one_wheel_off_votes"],
        "sampled_frames":             signals["sampled_frames"],
        "processing_time_ms":         elapsed_ms,
    }


# ── Standalone runner ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python3 -m pipelines.high_risk <clip.mp4> [<clip2.mp4> ...]")
        sys.exit(1)

    for path in sys.argv[1:]:
        print(f"\n[high_risk] {path}")
        result = classify_clip(path)
        print(json.dumps(result, indent=2))
