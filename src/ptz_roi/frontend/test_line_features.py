"""Ізольовані тести line_features (без відео): python -m pytest src/ptz_roi/frontend/test_line_features.py"""

import os
import sys

import numpy as np
import cv2


from ptz_roi.frontend import line_features as LF  # noqa: E402
from ptz_roi.backend.sl3_posegraph import sl3_exp, normalize_sl3  # noqa: E402

W, H = 640, 480


def _h_gt(rng):
    xi = np.array([rng.uniform(-20, 20), rng.uniform(-15, 15), rng.uniform(-0.03, 0.03),
                   rng.uniform(-0.03, 0.03), rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04),
                   rng.uniform(-2e-4, 2e-4), rng.uniform(-2e-4, 2e-4)])
    return normalize_sl3(sl3_exp(xi))


def _segments(rng, n):
    c = rng.uniform([60, 60], [W - 60, H - 60], size=(n, 2))
    th = rng.uniform(0, np.pi, n)
    L = rng.uniform(60, 200, n)
    d = np.stack([np.cos(th), np.sin(th)], 1) * (L / 2)[:, None]
    return np.hstack([c - d, c + d])


def _corner_err(Ha, Hb):
    roi = np.array([[220, 140], [420, 140], [420, 340], [220, 340]], float)
    return float(np.mean(np.linalg.norm(LF._apply(Ha, roi) - LF._apply(Hb, roi), axis=1)))


def test_detect_segments_drops_short_and_masked():
    img = np.zeros((H, W), np.uint8)
    for y in (100, 200, 300):                       # 3 довгі краї
        img[y:y + 40, 100:500] = 255
    for k in range(5):                              # 5 коротких
        img[400:410, 20 + 40 * k:35 + 40 * k] = 255
    segs = LF.detect_segments(img, None, min_len=30.0)
    assert len(segs) >= 3
    lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    assert np.all(lens >= 30.0)
    mask = np.zeros((H, W), np.uint8)               # замаскувати все -> нічого
    assert len(LF.detect_segments(img, mask, min_len=30.0)) == 0


def test_match_rejects_ambiguous_parallel():
    a = np.array([[100, 100, 300, 100]], float)
    b = np.array([[100, 101.5, 300, 101.5], [100, 98.5, 300, 98.5]], float)   # 3 пкс між ними
    assert LF.match_segments(a, b, np.eye(3)) == []
    assert LF.match_segments(a, b[:1], np.eye(3)) == [(0, 0)]


def test_analytic_jacobian_matches_numeric():
    rng = np.random.default_rng(0)
    Hh = _h_gt(rng)
    xs = np.hstack([rng.uniform(-1, 1, (10, 2)), np.ones((10, 1))])
    u0, J = LF._proj_jac(Hh, xs)
    eps = 1e-6
    Jn = np.zeros_like(J)
    for k in range(8):
        e = np.zeros(8); e[k] = eps
        up, _ = LF._proj_jac(Hh @ sl3_exp(e), xs)
        um, _ = LF._proj_jac(Hh @ sl3_exp(-e), xs)
        Jn[:, :, k] = (up - um) / (2 * eps)
    assert np.max(np.abs(J - Jn)) < 1e-6


def test_lines_improve_noisy_points():
    for seed in range(5):
        rng = np.random.default_rng(seed)
        Hg = _h_gt(rng)
        src = rng.uniform([0, 0], [W, H], size=(40, 2))
        dst = LF._apply(Hg, src) + rng.normal(0, 1.5, (40, 2))
        H0, _ = cv2.findHomography(src.astype(np.float32), dst.astype(np.float32), 0)
        sa = _segments(rng, 15)
        sb = LF.transfer_segs(Hg, sa)
        pairs = LF.match_segments(sa, sb, H0)
        assert len(pairs) >= 6, (seed, len(pairs))
        Hr = LF.refine_homography(H0, src, dst, sa, sb, pairs)
        assert _corner_err(Hr, Hg) <= _corner_err(H0, Hg), seed


def test_refine_without_pairs_matches_points_only():
    for seed in range(5):
        rng = np.random.default_rng(seed)
        Hg = _h_gt(rng)
        src = rng.uniform([0, 0], [W, H], size=(40, 2))
        dst = LF._apply(Hg, src) + rng.normal(0, 1.5, (40, 2))
        H0, _ = cv2.findHomography(src.astype(np.float32), dst.astype(np.float32), 0)
        Hr = LF.refine_homography(H0, src, dst, np.zeros((0, 4)), np.zeros((0, 4)), [])
        assert _corner_err(Hr, H0) < 0.5, seed


def test_rel_homography_skips_refine_without_pairs():
    from ptz_roi.frontend import frontend_tracker as FT
    calls = []
    orig = FT.refine_homography
    FT.refine_homography = lambda *a, **k: calls.append(1) or a[0]
    rng = np.random.default_rng(1)
    Hg = _h_gt(rng)
    pts_a = rng.uniform([0, 0], [W, H], size=(80, 2)).astype(np.float32)
    pts_b = LF._apply(Hg, pts_a).astype(np.float32)
    des = rng.integers(0, 256, (80, 32), dtype=np.uint8)
    fe = FT.FrontEnd(None, verbose=False, use_lines=True)
    res = fe._rel_homography(pts_a, des, pts_b, des, np.zeros((0, 4), np.float32),
                             np.zeros((0, 4), np.float32))
    FT.refine_homography = orig
    assert res is not None and calls == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK:", name)
