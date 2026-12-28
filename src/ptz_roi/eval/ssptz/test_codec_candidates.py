import os
import sys

import cv2
import numpy as np

from ptz_roi.frontend.frontend_tracker import FrontEnd  # noqa: E402
from ptz_roi.backend.sl3_posegraph import PoseGraphSL3  # noqa: E402


def _scene():
    rng = np.random.default_rng(1)
    img = cv2.GaussianBlur((rng.random((700, 1100)) * 255).astype(np.uint8), (0, 0), 2)
    return cv2.cvtColor(cv2.equalizeHist(img), cv2.COLOR_GRAY2BGR)


def _run(codec_ratio, keys, n=24, only=False):
    scene = _scene()
    fe = FrontEnd(PoseGraphSL3(use_analytic=True), verbose=False, local_ba=False, kf_codec_ratio=codec_ratio,
                  kf_codec_only=only)
    for t in range(n):
        x = 40 + 6 * t
        fe.process(np.ascontiguousarray(scene[100:460, x:x + 640]), t, codec_key=t in keys)
    return [kf.frame_no for kf in fe.keyframes], fe.n_codec_kf


def test_off_is_unchanged():
    assert _run(None, {6, 12, 18}) == _run(None, set())


def test_codec_frame_adds_keyframe():
    base, _ = _run(None, set())
    kfs, n_codec = _run(1.01, {6, 12, 18})          # м'який поріг вище за будь-яку частку -> вставка на позначках
    assert n_codec > 0
    assert set(kfs) - set(base) <= {6, 12, 18} | set(range(7, 24))
    assert {6, 12, 18} & set(kfs)


def test_ordinary_frames_unaffected():
    kfs, n_codec = _run(1.01, set())
    assert n_codec == 0 and kfs == _run(None, set())[0]


def test_codec_only_keyframes_are_codec_frames():
    kfs, n_codec = _run(None, {6, 12, 18}, only=True)
    assert kfs == [0, 6, 12, 18] and n_codec == 3
