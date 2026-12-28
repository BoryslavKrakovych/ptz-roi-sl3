"""
metrics.py
==========
Протокол похибки: для ROI, заданої в пікселях кадру d,
  прогноз у кадрі t:  T_t · T_d^-1 · ROI_d
  еталон:             H_t · H_d^-1 · ROI_d
Кадр оцінюється лише при t > d і видимості еталонної ROI >= min_visible_frac.
"""

import math

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 4.1  Проєкція та видимість
# ---------------------------------------------------------------------------
def project(H, poly):
    """Полігон (N,2) через H. None, якщо хоч одна вершина має w <= 0 (за камерою)."""
    P = np.hstack([np.asarray(poly, np.float64), np.ones((len(poly), 1))])
    q = (H @ P.T).T
    if np.any(q[:, 2] <= 0) or not np.all(np.isfinite(q)):
        return None
    return q[:, :2] / q[:, 2:3]


def _frame_rect(out_size):
    ow, oh = out_size
    return np.array([[-0.5, -0.5], [ow - 0.5, -0.5], [ow - 0.5, oh - 0.5], [-0.5, oh - 0.5]],
                    np.float32)


def _ccw(poly):
    return cv2.convexHull(np.asarray(poly, np.float32).reshape(-1, 1, 2)).reshape(-1, 2)


def _area(poly):
    return float(abs(cv2.contourArea(np.asarray(poly, np.float32).reshape(-1, 1, 2))))


def clip_to_frame(poly, out_size):
    area, inter = cv2.intersectConvexConvex(_ccw(poly), _frame_rect(out_size))
    if inter is None or area <= 0:
        return None, 0.0
    return inter.reshape(-1, 2), float(area)


def visible_fraction(poly, out_size):
    a = _area(poly)
    if a <= 0:
        return 0.0
    _, inside = clip_to_frame(poly, out_size)
    return inside / a


def iou_in_frame(pred, gt, out_size):
    cp, ap = clip_to_frame(pred, out_size)
    cg, ag = clip_to_frame(gt, out_size)
    if cp is None or cg is None:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(_ccw(cp), _ccw(cg))
    union = ap + ag - inter
    return float(inter / union) if union > 0 else 0.0


# ---------------------------------------------------------------------------
# 4.2  Метрики одного кадру × ROI
# ---------------------------------------------------------------------------
def gt_relative(H_all, t, d):
    return H_all[t] @ np.linalg.inv(H_all[d])


def frame_metrics(roi_d, d, t, rel_pred, rel_gt, cfg):
    """
    rel_pred — прогнозоване відносне перетворення кадр d -> кадр t (T_t·T_d^-1 або готове
    від прямої прив'язки) або None; rel_gt — H_t·H_d^-1.
    Повертає None, якщо кадр не оцінюється; інакше dict з valid та метриками.
    """
    if t <= d:
        return None
    gt = project(rel_gt, roi_d)
    if gt is None or visible_fraction(gt, cfg.out_size) < cfg.min_visible_frac:
        return None
    pred = project(rel_pred, roi_d) if rel_pred is not None else None
    if pred is None or not cv2.isContourConvex(pred.astype(np.float32).reshape(-1, 1, 2)):
        return {"valid": False}
    err = float(np.mean(np.linalg.norm(pred - gt, axis=1)))
    diag = math.hypot(*cfg.out_size)
    return {
        "valid": True,
        "corner_err_px": err,
        "corner_err_diag_pct": 100.0 * err / diag,
        "iou": iou_in_frame(pred, gt, cfg.out_size),
    }


# ---------------------------------------------------------------------------
# 4.3  Покриття
# ---------------------------------------------------------------------------
def coverage(rows):
    """rows — оцінювані кадри однієї одиниці (dict з 'valid'). Частка valid."""
    return sum(1 for r in rows if r["valid"]) / len(rows) if rows else float("nan")


# ---------------------------------------------------------------------------
# 4.4  Хибні цикли
# ---------------------------------------------------------------------------
def loop_is_false(Z, i_frame, j_frame, H_all, cfg):
    """Z мапить кадр i -> кадр j. Хибний, якщо кути кадру зміщені > false_loop_px."""
    ref = H_all[j_frame] @ np.linalg.inv(H_all[i_frame])
    c = _frame_rect(cfg.out_size).astype(np.float64)
    a, b = project(Z, c), project(ref, c)
    if a is None or b is None:
        return True
    return float(np.max(np.linalg.norm(a - b, axis=1))) > cfg.false_loop_px


def view_overlap(H_a, H_b, cfg):
    """Перекриття ракурсів на площині джерела: площа перетину прообразів рамок кадрів,
    поділена на площу меншого з них (H мапить джерело -> кадр)."""
    c = _frame_rect(cfg.out_size).astype(np.float64)
    pa, pb = project(np.linalg.inv(H_a), c), project(np.linalg.inv(H_b), c)
    if pa is None or pb is None:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(_ccw(pa), _ccw(pb))
    m = min(_area(pa), _area(pb))
    return float(inter / m) if m > 0 and inter > 0 else 0.0


def false_loop_rate(loops, H_all, cfg):
    """loops — список (i_frame, j_frame, Z). Повертає (частка, кількість хибних)."""
    if not loops:
        return float("nan"), 0
    n_false = sum(1 for i, j, Z in loops if loop_is_false(Z, i, j, H_all, cfg))
    return n_false / len(loops), n_false
