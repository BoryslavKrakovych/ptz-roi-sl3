"""
test_loop_recall.py — перекриття ракурсів, події повернення, зіставлення й причини пропусків
(tasks 3.2, 4.1–4.3).

    python -m pytest src/ptz_roi/eval/ssptz/test_loop_recall.py -q
"""

import numpy as np
import pandas as pd

from .config import BenchConfig
from . import generator as G
from .metrics import view_overlap
from .loop_recall import match_events, miss_reason, previous_observation, reference_events

CFG = BenchConfig.smoke()


def _H(pan, tilt=0.0, zoom=2.0):
    return G.H_of(pan, tilt, zoom, CFG)


def test_view_overlap():
    assert abs(view_overlap(_H(0), _H(0), CFG) - 1.0) < 1e-6
    assert view_overlap(_H(-60), _H(60), CFG) == 0.0


def test_first_visit_is_not_event():
    # 0..9 у A, 10..59 далеко, 60..69 у B (перший візит), 70..129 далеко, 130.. знову в A
    pans = [0] * 10 + [40] * 50 + [-40] * 10 + [40] * 60 + [0] * 10
    H_all = [_H(p) for p in pans]
    assert previous_observation(H_all, 60, CFG) is None
    assert previous_observation(H_all, 130, CFG) == 9

    class T:
        events = {"visits": [(1, 60), (0, 130)]}
    case = G.Case("S5", 0, T(), H_all, 0, [])
    ev = reference_events(case, CFG, N=50)
    assert [e["event_t"] for e in ev] == [130]


def _loops(rows):
    return pd.DataFrame(rows, columns=["new_frame", "old_frame", "stage", "is_false"])


def test_one_edge_two_events():
    ev = [{"event_t": 100}, {"event_t": 110}]
    loops = _loops([(115, 10, "accepted", 0)])
    m = match_events(ev, loops, M=25, N=50)
    assert m[100] == (115, 10) and m[110] is None


def test_miss_reasons():
    e = {"event_t": 100}
    ins = lambda rank: pd.DataFrame({"new_frame": [105], "gt_best_rank": [rank]})
    empty = _loops([])
    assert miss_reason(e, pd.DataFrame({"new_frame": [10], "gt_best_rank": [0]}), empty) == "no_insertion"
    assert miss_reason(e, ins(12), empty) == "gt_not_in_candidates"
    assert miss_reason(e, ins(0), _loops([(105, 10, "few_inliers", np.nan)])) == "geometric_reject"
    assert miss_reason(e, ins(0), _loops([(105, 10, "accepted", 1)])) == "only_false"
    assert miss_reason(e, ins(0), _loops([(105, 10, "accepted", 0)])) == "edge_taken"
