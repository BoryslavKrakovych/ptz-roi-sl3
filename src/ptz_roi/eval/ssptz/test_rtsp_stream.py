import os

import cv2
import numpy as np
import pytest

from ptz_roi.eval.ssptz import rtsp_stream
from ptz_roi.paths import ROOT


def _frames(n=60, cut=30):
    # два віддалені відрізки справжнього відео: на стику - зміна сцени
    cap = cv2.VideoCapture(os.path.join(ROOT, "frontend", "video.mp4"))
    fr = []
    for i in range(1200):
        ok, f = cap.read()
        if i < cut or i >= 1200 - (n - cut):
            fr.append(cv2.resize(f, (320, 180)))
    for t, f in enumerate(fr):
        yield t, f, np.eye(3) * t


@pytest.mark.parametrize("codec", ["h264", "h265", "h264-gop30", "h265-gop30"])
def test_stream_case_lossless_and_iframes(tmp_path, codec):
    try:
        mtx = rtsp_stream.find_mediamtx(ROOT)
    except FileNotFoundError:
        pytest.skip("no mediamtx")
    if not os.path.isfile(os.path.join(ROOT, "frontend", "video.mp4")):
        pytest.skip("no video")
    srv = rtsp_stream.Server(mtx, str(tmp_path))
    try:
        items, keys, info = rtsp_stream.stream_case(srv, "t_" + codec, codec, _frames())
        items = list(items)
    finally:
        srv.close()
    assert [t for t, _, _ in items] == list(range(60))
    assert items[45][2][0, 0] == 45
    assert {0, 30} <= keys                        # перший кадр і зміна сцени (або сталий інтервал 30)
    assert info["frames"] == 60 and info["frames_received"] >= 120
    assert not os.path.exists(os.path.join(srv.dir, f"t_{codec}.mkv"))
