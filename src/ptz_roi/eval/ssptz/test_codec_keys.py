import numpy as np

from ptz_roi.eval.ssptz.codec_keys import codec_keys_from_frames


def _frames(n=90, cut=50):
    rng = np.random.default_rng(0)
    a = (rng.random((96, 128, 3)) * 255).astype(np.uint8)
    b = (rng.random((96, 128, 3)) * 255).astype(np.uint8)
    for t in range(n):
        base = a if t < cut else b
        yield np.roll(base, t, axis=1)


def test_gop30_fixed_interval():
    assert sorted(codec_keys_from_frames(_frames(), "gop30")) == [0, 30, 60]


def test_scenecut_detects_cut():
    keys = codec_keys_from_frames(_frames(), "scenecut")
    assert 0 in keys and 50 in keys
