import csv
import json
import math
import os
import sys
import time

import cv2
import numpy as np


# ==========================================================
# SETTINGS
# ==========================================================

from ptz_roi.paths import ROOT
VIDEO_PATH = os.path.join(ROOT, "frontend", "video.mp4")
GT_PATH = os.path.join(ROOT, "eval", "return_gt.json")
DETAIL_CSV_PATH = os.path.join(ROOT, "eval", "return_ablation_results_v3.csv")
SUMMARY_CSV_PATH = os.path.join(ROOT, "eval", "return_ablation_summary_v3.csv")

DATASET_NAME = "return"
STRIDE = 4

# Number of top signature candidates checked first for an evaluation frame.
RELOCALIZATION_TOP = 32


# ==========================================================
# PROJECT IMPORTS
# ==========================================================


from ptz_roi.backend.sl3_posegraph import PoseGraphSL3
from ptz_roi.frontend.frontend_tracker import FrontEnd


# ==========================================================
# GT HELPERS
# ==========================================================

def load_gt(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"GT not found:\n{path}")

    with open(path, "r", encoding="utf-8") as f:
        gt = json.load(f)

    if not gt.get("points"):
        raise RuntimeError("GT contains no control points")

    coordinate_system = gt.get("coordinate_system", "pixel")
    if coordinate_system not in ("relative_0_1", "pixel"):
        raise RuntimeError(
            f"Unsupported coordinate_system: {coordinate_system}"
        )

    return gt


def coordinate_to_pixel(xy, width, height, coordinate_system):
    if coordinate_system == "relative_0_1":
        return np.array(
            [float(xy[0]) * width, float(xy[1]) * height],
            dtype=np.float64,
        )

    return np.array([float(xy[0]), float(xy[1])], dtype=np.float64)


def pixel_to_relative(xy, width, height):
    return np.array(
        [float(xy[0]) / width, float(xy[1]) / height],
        dtype=np.float64,
    )


def get_phase(frame_no, gt):
    groups = gt.get("frame_groups", {})
    motion = {int(x) for x in groups.get("motion", [])}
    returned = {int(x) for x in groups.get("return", [])}

    if frame_no in motion:
        return "MOTION"
    if frame_no in returned:
        return "RETURN"

    # Return-only dataset fallback.
    if DATASET_NAME == "return" and frame_no != int(gt.get("anchor_frame", 0)):
        return "RETURN"

    return "OTHER"


def phases_for_gt(gt):
    if DATASET_NAME == "return":
        return ["ALL", "RETURN"]
    return ["ALL", "MOTION", "RETURN"]


def annotated_frames(gt):
    result = set()
    for point in gt["points"]:
        for frame_key in point.get("obs", {}):
            result.add(int(frame_key))
    return sorted(result)


# ==========================================================
# LOAD ONLY MANUALLY ANNOTATED VIDEO FRAMES
# ==========================================================

def load_eval_frames(video_path, frame_numbers):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video:\n{video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    result = {}

    for frame_no in frame_numbers:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()
        if ok:
            result[frame_no] = frame
        else:
            print(f"[WARN] cannot read evaluation frame {frame_no}")

    cap.release()
    return result, width, height


# ==========================================================
# BUILD ONE GRAPH CONFIGURATION
# ==========================================================

def build_system(video_path, stride, loops, local_ba, final_opt, stop_frame, use_lines=False,
                 line_mode="always", ba_async=False, kf_async=False):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video:\n{video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    hud_boxes = [
        (int(width * 0.78), int(height * 0.90), width, height)
    ]

    graph = PoseGraphSL3(use_analytic=True)
    frontend = FrontEnd(
        graph,
        hud_boxes=hud_boxes,
        verbose=False,
        local_ba=local_ba,
        use_lines=use_lines,
        **({"line_mode": line_mode} if line_mode != "always" else {}),
        **({"ba_async": True} if ba_async else {}),
        **({"kf_async": True} if kf_async else {}),
    )

    if not loops:
        frontend.loop_min_inliers = 10 ** 9

    frame_no = 0
    processed_frames = 0
    frontend_time = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_no > stop_frame:
            break

        if frame_no % stride == 0:
            t0 = time.perf_counter()
            frontend.process(frame, frame_no)
            frontend_time += time.perf_counter() - t0
            processed_frames += 1

        if frame_no % 300 == 0:
            print(f"  frame {frame_no}/{stop_frame}")

        frame_no += 1

    cap.release()
    if hasattr(frontend, "finish"):
        frontend.finish()

    optimization_time = 0.0

    if final_opt and len(graph.poses) > 2:
        print("  final robust graph optimization...")
        t0 = time.perf_counter()
        graph.optimize_robust(
            plain_iters=80,
            robust_schedule=(8.0, 5.0, 3.0),
            robust_iters=30,
            max_seconds=120.0,
        )
        optimization_time = time.perf_counter() - t0

    diagnostics = {
        "processed_frames": processed_frames,
        "keyframes": len(frontend.keyframes),
        "loops": frontend.n_loops,
        "frontend_ms": 1000.0 * frontend_time / max(processed_frames, 1),
        "optimization_s": optimization_time,
    }

    return frontend, diagnostics


# ==========================================================
# POSE FOR AN ARBITRARY MANUALLY ANNOTATED FRAME
# ==========================================================

def frame_signature(des):
    bits = np.unpackbits(des, axis=1).mean(axis=0)
    return bits.reshape(32, 8).mean(axis=1).astype(np.float32)


def relocalize_eval_frame(frontend, frame, frame_no):
    """
    Estimate world -> evaluation-frame homography from the already built graph.

    Only keyframes with keyframe.frame_no <= frame_no are used, so an
    evaluation frame cannot use information from a future frame.
    The graph itself is not modified.
    """
    pts, des = frontend._orb(frame)
    if pts is None or des is None:
        return None, 0, None, None

    candidates = [
        kf for kf in frontend.keyframes
        if kf.frame_no <= frame_no
    ]
    if not candidates:
        return None, 0, None, None

    sig = frame_signature(des)
    scored = []
    for kf in candidates:
        sim = float(
            np.dot(sig, kf.sig)
            / (np.linalg.norm(sig) * np.linalg.norm(kf.sig) + 1e-9)
        )
        scored.append((sim, kf))

    scored.sort(key=lambda item: -item[0])

    best = None

    def test(candidate_list):
        nonlocal best
        for _, kf in candidate_list:
            result = frontend._rel_homography(
                pts,
                des,
                kf.kp,
                kf.des,
            )
            if result is None:
                continue

            H_cur2kf, n_inliers, residual, _ = result
            candidate = (
                int(n_inliers),
                float(residual),
                kf,
                H_cur2kf,
            )

            if best is None:
                best = candidate
            elif candidate[0] > best[0]:
                best = candidate
            elif candidate[0] == best[0] and candidate[1] < best[1]:
                best = candidate

    # First check the best signature candidates.
    test(scored[:RELOCALIZATION_TOP])

    # If none works geometrically, search all remaining past keyframes.
    if best is None:
        test(scored[RELOCALIZATION_TOP:])

    if best is None:
        return None, 0, None, None

    n_inliers, residual, kf, H_cur2kf = best
    H_world2kf = frontend.g.poses[kf.graph_id]

    try:
        H_world2frame = np.linalg.inv(H_cur2kf) @ H_world2kf
    except np.linalg.LinAlgError:
        return None, 0, None, None

    if abs(H_world2frame[2, 2]) > 1e-12:
        H_world2frame = H_world2frame / H_world2frame[2, 2]

    return H_world2frame, n_inliers, residual, kf.frame_no


def get_eval_pose(
    frontend,
    frame_no,
    frame_image,
):
    """
    Returns exactly 5 values:

        H,
        source,
        n_inliers,
        residual,
        matched_keyframe_frame

    This keeps the interface consistent with evaluate() and
    print_pose_status().
    """

    H = frontend.frame_pose(
        frame_no
    )

    if H is not None:
        return (
            H,
            "tracked",
            None,
            None,
            None,
        )

    if frame_image is None:
        return (
            None,
            "missing",
            0,
            None,
            None,
        )

    # Use the project's own relocalization method.
    result = frontend.pose_for_image(
        frame_image
    )

    if result is None:
        return (
            None,
            "missing",
            0,
            None,
            None,
        )

    # Current FrontEnd.pose_for_image() returns:
    #     (H_world_to_frame, n_inliers)
    H, n_inliers = result

    if H is None:
        return (
            None,
            "missing",
            int(n_inliers),
            None,
            None,
        )

    return (
        H,
        "relocalized",
        int(n_inliers),
        None,
        None,
    )


# ==========================================================
# EVALUATION
# ==========================================================

def new_counter():
    return {
        "requested": 0,
        "valid": 0,
        "missing_pose": 0,
        "invalid_projection": 0,
        "tracked": 0,
        "relocalized": 0,
    }


def evaluate(frontend, gt, eval_frames, width, height):
    anchor_frame = int(gt.get("anchor_frame", 0))
    coordinate_system = gt.get("coordinate_system", "pixel")

    H_anchor, anchor_source, _, _, _ = get_eval_pose(
        frontend,
        anchor_frame,
        eval_frames.get(anchor_frame),
    )
    if H_anchor is None:
        raise RuntimeError("Cannot obtain anchor pose")

    try:
        H_anchor_inv = np.linalg.inv(H_anchor)
    except np.linalg.LinAlgError:
        raise RuntimeError("Anchor homography is singular")

    phase_names = phases_for_gt(gt)
    counters = {phase: new_counter() for phase in phase_names}

    # One pose estimate per frame, not per physical point.
    pose_cache = {
        anchor_frame: (H_anchor, anchor_source, None, None, None)
    }

    errors = []

    for point in gt["points"]:
        point_id = point["id"]
        observations = {
            int(frame_key): coordinate_to_pixel(
                xy,
                width,
                height,
                coordinate_system,
            )
            for frame_key, xy in point.get("obs", {}).items()
        }

        if anchor_frame not in observations:
            continue

        anchor_xy = observations[anchor_frame]
        anchor_h = np.array(
            [anchor_xy[0], anchor_xy[1], 1.0],
            dtype=np.float64,
        )
        world_point = H_anchor_inv @ anchor_h

        if abs(world_point[2]) < 1e-12:
            continue
        world_point = world_point / world_point[2]

        for frame_no, reference_xy in sorted(observations.items()):
            if frame_no == anchor_frame:
                continue

            phase = get_phase(frame_no, gt)
            if phase == "OTHER":
                continue

            counters["ALL"]["requested"] += 1
            if phase in counters:
                counters[phase]["requested"] += 1

            if frame_no not in pose_cache:
                pose_cache[frame_no] = get_eval_pose(
                    frontend,
                    frame_no,
                    eval_frames.get(frame_no),
                )

            (
                H_frame,
                source,
                n_inliers,
                residual,
                matched_kf_frame,
            ) = pose_cache[frame_no]

            if H_frame is None:
                counters["ALL"]["missing_pose"] += 1
                if phase in counters:
                    counters[phase]["missing_pose"] += 1
                continue

            source_key = "relocalized" if source == "relocalized" else "tracked"
            counters["ALL"][source_key] += 1
            if phase in counters:
                counters[phase][source_key] += 1

            projected_h = H_frame @ world_point
            if abs(projected_h[2]) < 1e-12:
                counters["ALL"]["invalid_projection"] += 1
                if phase in counters:
                    counters[phase]["invalid_projection"] += 1
                continue

            predicted_xy = projected_h[:2] / projected_h[2]
            if not np.all(np.isfinite(predicted_xy)):
                counters["ALL"]["invalid_projection"] += 1
                if phase in counters:
                    counters[phase]["invalid_projection"] += 1
                continue

            error_px = float(np.linalg.norm(predicted_xy - reference_xy))
            ref_rel = pixel_to_relative(reference_xy, width, height)
            pred_rel = pixel_to_relative(predicted_xy, width, height)
            error_relative = float(np.linalg.norm(pred_rel - ref_rel))
            error_diag_percent = 100.0 * error_px / math.hypot(width, height)

            counters["ALL"]["valid"] += 1
            if phase in counters:
                counters[phase]["valid"] += 1

            errors.append(
                {
                    "point": point_id,
                    "frame": frame_no,
                    "phase": phase,
                    "pose_source": source,
                    "matched_keyframe": matched_kf_frame,
                    "relocalization_inliers": n_inliers,
                    "relocalization_residual": residual,
                    "reference_x_px": float(reference_xy[0]),
                    "reference_y_px": float(reference_xy[1]),
                    "predicted_x_px": float(predicted_xy[0]),
                    "predicted_y_px": float(predicted_xy[1]),
                    "error_px": error_px,
                    "error_relative": error_relative,
                    "error_diag_percent": error_diag_percent,
                }
            )

    return errors, counters, pose_cache


# ==========================================================
# STATISTICS
# ==========================================================

def stats_for_phase(errors, phase):
    if phase == "ALL":
        selected = errors
    else:
        selected = [row for row in errors if row["phase"] == phase]

    if not selected:
        return None

    px = np.array([row["error_px"] for row in selected], dtype=np.float64)
    rel = np.array(
        [row["error_relative"] for row in selected],
        dtype=np.float64,
    )
    diag = np.array(
        [row["error_diag_percent"] for row in selected],
        dtype=np.float64,
    )

    return {
        "n": int(len(px)),
        "mean_px": float(np.mean(px)),
        "median_px": float(np.median(px)),
        "p90_px": float(np.percentile(px, 90)),
        "max_px": float(np.max(px)),
        "mean_relative": float(np.mean(rel)),
        "mean_diag_percent": float(np.mean(diag)),
    }


def print_stats(phase, stats, counter):
    requested = counter["requested"]
    valid = counter["valid"]
    coverage = valid / requested if requested else 0.0

    print()
    print(phase)
    print("-" * 65)
    print("requested:", requested)
    print("valid:", valid)
    print(f"coverage: {100.0 * coverage:.2f}%")
    print("missing pose:", counter["missing_pose"])
    print("tracked observations:", counter["tracked"])
    print("relocalized observations:", counter["relocalized"])

    if stats is None:
        print("No valid measurements")
        return

    print(f"mean   = {stats['mean_px']:.2f} px")
    print(f"median = {stats['median_px']:.2f} px")
    print(f"p90    = {stats['p90_px']:.2f} px")
    print(f"max    = {stats['max_px']:.2f} px")
    print(f"mean relative = {stats['mean_relative']:.6f}")
    print(f"mean diagonal = {stats['mean_diag_percent']:.4f}%")
    print(f"n      = {stats['n']}")


def print_pose_status(pose_cache, anchor_frame):
    print()
    print("POSE STATUS BY EVALUATION FRAME")
    print("-" * 80)

    for frame_no in sorted(pose_cache):
        if frame_no == anchor_frame:
            continue

        H, source, n_inliers, residual, matched_kf_frame = pose_cache[frame_no]

        if H is None:
            print(f"frame {frame_no:>4}: MISSING")
        elif source == "tracked":
            print(f"frame {frame_no:>4}: tracked")
        else:
            residual_text = "-" if residual is None else f"{residual:.2f}"
            print(
                f"frame {frame_no:>4}: relocalized | "
                f"kf={matched_kf_frame} | "
                f"inliers={n_inliers} | resid={residual_text}"
            )


# ==========================================================
# MAIN
# ==========================================================

def main():
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(VIDEO_PATH)

    gt = load_gt(GT_PATH)
    gt_frames = annotated_frames(gt)
    eval_frames, width, height = load_eval_frames(VIDEO_PATH, gt_frames)
    stop_frame = max(gt_frames)
    phase_names = phases_for_gt(gt)

    print()
    print("=" * 90)
    print(f"{DATASET_NAME.upper()} ABLATION — FIXED EVALUATION POSE")
    print("=" * 90)
    print("VIDEO:", VIDEO_PATH)
    print("GT:", GT_PATH)
    print("coordinate system:", gt.get("coordinate_system", "pixel"))
    print("video size:", width, "x", height)
    print("points:", len(gt["points"]))
    print("annotated frames:", gt_frames)

    modes = [
        {
            "name": "SEQUENTIAL",
            "loops": False,
            "local_ba": False,
            "final_opt": False,
        },
        {
            "name": "SEQUENTIAL_LINES",
            "loops": False,
            "local_ba": False,
            "final_opt": False,
            "use_lines": True,
        },
        {
            "name": "GRAPH_NO_LOOP",
            "loops": False,
            "local_ba": True,
            "final_opt": True,
        },
        {
            "name": "LOOP_GLOBAL",
            "loops": True,
            "local_ba": False,
            "final_opt": True,
        },
        {
            "name": "FULL",
            "loops": True,
            "local_ba": True,
            "final_opt": True,
        },
        {
            "name": "FULL_LINES",
            "loops": True,
            "local_ba": True,
            "final_opt": True,
            "use_lines": True,
        },
    ]

    detail_rows = []
    summary_rows = []

    for mode in modes:
        print()
        print()
        print("=" * 90)
        print(mode["name"])
        print("=" * 90)

        frontend, diagnostics = build_system(
            VIDEO_PATH,
            STRIDE,
            mode["loops"],
            mode["local_ba"],
            mode["final_opt"],
            stop_frame,
            mode.get("use_lines", False),
        )

        errors, counters, pose_cache = evaluate(
            frontend,
            gt,
            eval_frames,
            width,
            height,
        )

        print()
        print("GRAPH DIAGNOSTICS")
        print("-" * 65)
        print("processed frames:", diagnostics["processed_frames"])
        print("keyframes:", diagnostics["keyframes"])
        print("loop closures:", diagnostics["loops"])
        print(
            f"frontend: {diagnostics['frontend_ms']:.2f} "
            f"ms/processed frame"
        )
        print(
            f"final optimization: {diagnostics['optimization_s']:.2f} s"
        )

        for phase in phase_names:
            stats = stats_for_phase(errors, phase)
            print_stats(phase, stats, counters[phase])

            requested = counters[phase]["requested"]
            valid = counters[phase]["valid"]
            coverage = valid / requested if requested else 0.0

            summary_rows.append(
                {
                    "mode": mode["name"],
                    "phase": phase,
                    "n": stats["n"] if stats else 0,
                    "mean_px": stats["mean_px"] if stats else None,
                    "median_px": stats["median_px"] if stats else None,
                    "p90_px": stats["p90_px"] if stats else None,
                    "max_px": stats["max_px"] if stats else None,
                    "mean_relative": stats["mean_relative"] if stats else None,
                    "mean_diag_percent": (
                        stats["mean_diag_percent"] if stats else None
                    ),
                    "coverage": coverage,
                    "keyframes": diagnostics["keyframes"],
                    "loops": diagnostics["loops"],
                    "tracked": counters[phase]["tracked"],
                    "relocalized": counters[phase]["relocalized"],
                }
            )

        print_pose_status(pose_cache, int(gt.get("anchor_frame", 0)))

        for row in errors:
            detail_rows.append({"mode": mode["name"], **row})

    with open(DETAIL_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "mode",
            "point",
            "frame",
            "phase",
            "pose_source",
            "matched_keyframe",
            "relocalization_inliers",
            "relocalization_residual",
            "reference_x_px",
            "reference_y_px",
            "predicted_x_px",
            "predicted_y_px",
            "error_px",
            "error_relative",
            "error_diag_percent",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(detail_rows)

    with open(SUMMARY_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "mode",
            "phase",
            "n",
            "mean_px",
            "median_px",
            "p90_px",
            "max_px",
            "mean_relative",
            "mean_diag_percent",
            "coverage",
            "keyframes",
            "loops",
            "tracked",
            "relocalized",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print()
    print()
    print("=" * 122)
    print("FINAL SUMMARY")
    print("=" * 122)
    print(
        f"{'MODE':<18}"
        f"{'PHASE':<10}"
        f"{'N':>6}"
        f"{'MEAN':>12}"
        f"{'MEDIAN':>12}"
        f"{'P90':>12}"
        f"{'MAX':>12}"
        f"{'COVER':>10}"
        f"{'RELOC':>9}"
    )
    print("-" * 122)

    for row in summary_rows:
        if row["mean_px"] is None:
            mean = median = p90 = maximum = "-"
        else:
            mean = f"{row['mean_px']:.2f}"
            median = f"{row['median_px']:.2f}"
            p90 = f"{row['p90_px']:.2f}"
            maximum = f"{row['max_px']:.2f}"

        print(
            f"{row['mode']:<18}"
            f"{row['phase']:<10}"
            f"{row['n']:>6}"
            f"{mean:>12}"
            f"{median:>12}"
            f"{p90:>12}"
            f"{maximum:>12}"
            f"{100.0 * row['coverage']:>9.1f}%"
            f"{row['relocalized']:>9}"
        )

    print()
    print("Detailed CSV:")
    print(DETAIL_CSV_PATH)
    print()
    print("Summary CSV:")
    print(SUMMARY_CSV_PATH)


if __name__ == "__main__":
    main()
