"""
line_features.py
================
Відрізки прямих як другий тип відповідностей для відносної гомографії.

  * detect_segments  — LSD у межах маски землі, лише довгі відрізки;
  * match_segments   — зіставлення за початковою гомографією H0 (кут, відстань, перекриття,
                       взаємна однозначність), без дескрипторів;
  * refine_homography — Гаусс–Ньютон на SL(3): Ĥ <- Ĥ·Exp(ξ^), ξ ∈ R^8, у нормалізованих
                       координатах Гартлі; нев'язки «точка -> точка» та «кінець відрізка ->
                       пряма», ядро Коші (IRLS).

Конвенція: H мапить кадр A -> кадр B; відрізок — рядок (x1, y1, x2, y2).
"""

import os
import sys

import numpy as np
import threading

import cv2

from ptz_roi.backend.sl3_posegraph import _G, sl3_exp, normalize_sl3  # noqa: E402

_TLS = threading.local()   # окремий детектор для кожного потоку (об'єкти OpenCV не потокобезпечні)


def detect_segments(gray, mask=None, min_len=30.0, max_segs=200):
    """LSD-відрізки (N×4 float32), довші за min_len і з кінцями та серединою в масці."""
    lsd = getattr(_TLS, "lsd", None)
    if lsd is None:
        lsd = _TLS.lsd = cv2.createLineSegmentDetector()
    lines = lsd.detect(gray)[0]
    if lines is None:
        return np.zeros((0, 4), np.float32)
    segs = lines.reshape(-1, 4).astype(np.float32)
    lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    keep = lens >= min_len
    if mask is not None and keep.any():
        h, w = mask.shape[:2]
        for (x, y) in ((segs[:, 0], segs[:, 1]), (segs[:, 2], segs[:, 3]),
                       ((segs[:, 0] + segs[:, 2]) / 2, (segs[:, 1] + segs[:, 3]) / 2)):
            xi = np.clip(np.round(x).astype(int), 0, w - 1)
            yi = np.clip(np.round(y).astype(int), 0, h - 1)
            keep &= mask[yi, xi] > 0
    segs, lens = segs[keep], lens[keep]
    order = np.argsort(-lens)[:max_segs]
    return segs[order]


def seg_to_line(seg):
    """Пряма (a, b, c) через кінці відрізка, a²+b²=1. Приймає (4,) або (N, 4)."""
    seg = np.asarray(seg, np.float64)
    p = np.stack([seg[..., 0], seg[..., 1], np.ones(seg.shape[:-1])], -1)
    q = np.stack([seg[..., 2], seg[..., 3], np.ones(seg.shape[:-1])], -1)
    l = np.cross(p, q)
    return l / np.linalg.norm(l[..., :2], axis=-1, keepdims=True)


def _apply(H, xy):
    xh = np.hstack([xy, np.ones((len(xy), 1))]) @ H.T
    w = xh[:, 2:3].copy(); w[np.abs(w) < 1e-12] = 1e-12
    return xh[:, :2] / w


def transfer_segs(H, segs):
    """Перенесення кінців відрізків через H (з діленням на w)."""
    segs = np.asarray(segs, np.float64)
    if len(segs) == 0:
        return segs.reshape(0, 4)
    return np.hstack([_apply(H, segs[:, :2]), _apply(H, segs[:, 2:])])


def match_segments(segs_a, segs_b, H0, max_angle_deg=3.0, max_dist=4.0, min_overlap=0.5):
    """
    Пари (i, j): відрізок i кадру A, перенесений через H0, лежить на відрізку j кадру B.
    Пара береться, лише якщо j — єдиний кандидат для i, що проходить пороги, а i — єдиний
    для j (взаємна однозначність).
    """
    if len(segs_a) == 0 or len(segs_b) == 0:
        return []
    ta = transfer_segs(H0, segs_a)                                   # N×4 у кадрі B
    sb = np.asarray(segs_b, np.float64)
    lb = seg_to_line(sb)                                             # M×3
    da = ta[:, 2:] - ta[:, :2]
    db = sb[:, 2:] - sb[:, :2]
    len_a = np.linalg.norm(da, axis=1)
    len_b = np.linalg.norm(db, axis=1)
    ua = da / np.maximum(len_a, 1e-9)[:, None]
    ub = db / np.maximum(len_b, 1e-9)[:, None]
    cos = np.abs(ua @ ub.T)                                          # N×M
    ang_ok = cos >= np.cos(np.deg2rad(max_angle_deg))
    # середня відстань перенесених кінців до прямої j
    pa = np.hstack([ta[:, :2], np.ones((len(ta), 1))])
    qa = np.hstack([ta[:, 2:], np.ones((len(ta), 1))])
    dist = 0.5 * (np.abs(pa @ lb.T) + np.abs(qa @ lb.T))
    # перекриття проєкцій на напрямок j
    t1 = np.einsum("nmk,mk->nm", ta[:, None, :2] - sb[None, :, :2], ub)
    t2 = np.einsum("nmk,mk->nm", ta[:, None, 2:] - sb[None, :, :2], ub)
    lo = np.maximum(np.minimum(t1, t2), 0.0)
    hi = np.minimum(np.maximum(t1, t2), len_b[None, :])
    ov = np.maximum(hi - lo, 0.0) / np.maximum(np.minimum(len_a[:, None], len_b[None, :]), 1e-9)
    ok = ang_ok & (dist <= max_dist) & (ov >= min_overlap)
    pairs = []
    rows = ok.sum(axis=1)
    cols = ok.sum(axis=0)
    for i in np.where(rows == 1)[0]:
        j = int(np.argmax(ok[i]))
        if cols[j] == 1:
            pairs.append((int(i), j))
    return pairs


def _hartley(xy):
    c = xy.mean(axis=0)
    s = np.sqrt(2.0) / max(np.mean(np.linalg.norm(xy - c, axis=1)), 1e-9)
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def _proj_jac(H, xh):
    """π(H x) і ∂π(H·Exp(ξ^) x)/∂ξ у ξ=0 для рядків xh (N×3). Повертає (N×2, N×2×8)."""
    y = xh @ H.T                                                     # N×3
    w = y[:, 2].copy(); w[np.abs(w) < 1e-12] = 1e-12
    u = y[:, :2] / w[:, None]
    Jp = np.zeros((len(y), 2, 3))
    Jp[:, 0, 0] = 1 / w; Jp[:, 0, 2] = -y[:, 0] / w**2
    Jp[:, 1, 1] = 1 / w; Jp[:, 1, 2] = -y[:, 1] / w**2
    HG = np.einsum("ij,kjl->kil", H, _G)                             # 8×3×3: H·G_k
    dy = np.einsum("kil,nl->nik", HG, xh)                            # N×3×8
    return u, np.einsum("nij,njk->nik", Jp, dy)


def refine_homography(H0, src, dst, segs_a, segs_b, pairs, iters=5, cauchy=2.0,
                      line_weight=1.0):
    """
    Спільне уточнення H (A -> B) за точками-inlier'ами (src -> dst) і парами відрізків
    pairs [(i, j)]. Нев'язки в пікселях після нормалізації Гартлі; ядро Коші з порогом
    cauchy (пкс). У разі NaN / виродженої системи повертає H0.
    """
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    ia = np.array([p[0] for p in pairs], int)
    jb = np.array([p[1] for p in pairs], int)
    sa = np.asarray(segs_a, np.float64)[ia] if len(pairs) else np.zeros((0, 4))
    sb = np.asarray(segs_b, np.float64)[jb] if len(pairs) else np.zeros((0, 4))

    Ta = _hartley(np.vstack([src, sa[:, :2], sa[:, 2:]]))
    Tb = _hartley(np.vstack([dst, sb[:, :2], sb[:, 2:]]))
    sc = Tb[0, 0]                                                    # пкс -> нормалізовані
    c = cauchy * sc

    def hom(xy, T):
        return np.hstack([xy, np.ones((len(xy), 1))]) @ T.T

    xs = hom(src, Ta)
    yd = hom(dst, Tb)[:, :2]
    ends = np.vstack([hom(sa[:, :2], Ta), hom(sa[:, 2:], Ta)])       # 2K×3
    lb = seg_to_line(sb) @ np.linalg.inv(Tb) if len(sb) else np.zeros((0, 3))
    lb = lb / np.maximum(np.linalg.norm(lb[:, :2], axis=1, keepdims=True), 1e-12)
    lb2 = np.vstack([lb, lb])                                        # пряма для кожного кінця

    Hh = normalize_sl3(Tb @ H0 @ np.linalg.inv(Ta))
    try:
        for _ in range(iters):
            u, J = _proj_jac(Hh, xs)
            rp = u - yd                                              # N×2
            wp = 1.0 / (1.0 + (np.linalg.norm(rp, axis=1) / c) ** 2)
            A = np.einsum("n,nik,nil->kl", wp, J, J)
            b = np.einsum("n,nik,ni->k", wp, J, rp)
            if len(ends):
                ue, Je = _proj_jac(Hh, ends)
                rl = np.einsum("nk,nk->n", lb2[:, :2], ue) + lb2[:, 2]
                Jl = np.einsum("nk,nkm->nm", lb2[:, :2], Je)
                wl = line_weight / (1.0 + (rl / c) ** 2)
                A += np.einsum("n,nk,nl->kl", wl, Jl, Jl)
                b += np.einsum("n,nk,n->k", wl, Jl, rl)
            xi = -np.linalg.solve(A, b)
            if not np.all(np.isfinite(xi)):
                return H0
            Hh = Hh @ sl3_exp(xi)
            if np.linalg.norm(xi) < 1e-10:
                break
        H = normalize_sl3(np.linalg.inv(Tb) @ Hh @ Ta)
    except (np.linalg.LinAlgError, ValueError):
        return H0
    return H if np.all(np.isfinite(H)) else H0
