"""Tests that render the virtual camera need the source video; skip them when it is absent."""
import os

import pytest

VIDEO = os.path.join(os.path.dirname(__file__), "frontend", "video.mp4")
NEED_VIDEO = ("test_degrade.py", "test_loop_trace.py", "test_online_snapshot.py")


def pytest_collection_modifyitems(items):
    if os.path.exists(VIDEO):
        return
    for item in items:
        if os.path.basename(str(item.fspath)) in NEED_VIDEO:
            item.add_marker(pytest.mark.skip(reason="frontend/video.mp4 not found"))
