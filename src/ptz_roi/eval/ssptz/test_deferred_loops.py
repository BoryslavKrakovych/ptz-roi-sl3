"""
test_deferred_loops.py
======================
Відкладені цикли (FrontEnd.loop_defer): граф зі штучним зсувом останніх ключових кадрів.

    python -m ptz_roi.eval.ssptz.test_deferred_loops
"""

import numpy as np

from ptz_roi.backend.sl3_posegraph import PoseGraphSL3
from ptz_roi.frontend.frontend_tracker import OMEGA_ODO, FrontEnd, normalize_sl3


def _shift(x, y=0.0):
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], dtype=np.float64)


def _drifted(defer=True):
    """12 ключових кадрів: камера відходить і повертається; від кадру 6 граф зміщено на 30 пкс."""
    true = [_shift(-40.0 * min(k, 11 - k)) for k in range(12)]
    fe = FrontEnd(PoseGraphSL3(), verbose=False, loop_defer=defer)
    fe.img_wh = (960, 540)
    for k, H in enumerate(true):
        fe.g.add_pose(_shift(30.0) @ H if k >= 6 else H)
        if k:
            fe.g.add_edge(k - 1, k, normalize_sl3(fe.g.poses[k] @ np.linalg.inv(fe.g.poses[k - 1])), omega=OMEGA_ODO)
    return fe, true


def _offer(fe, i, j, Z):
    assert not fe._loop_consistent(i, j, Z, 50)
    fe._deferred.append((i, j, Z, None))


def _loops(fe):
    return sorted((e.i, e.j) for e in fe.g.edges if e.is_loop)


def _rel(true, i, j):
    return true[j] @ np.linalg.inv(true[i])


def test_agreeing_group_is_accepted_and_corrects_graph():
    fe, true = _drifted()
    good = [(1, 10), (0, 11), (1, 11)]
    for i, j in good:
        _offer(fe, i, j, _rel(true, i, j))
    _offer(fe, 2, 11, _shift(200, 90) @ _rel(true, 2, 11))      # хибний: ні з ким не узгоджений
    fe._accept_deferred()
    assert _loops(fe) == sorted(good) and len(fe._deferred) == 1
    before = fe._corner_dist(fe._graph_rel(0, 11), _rel(true, 0, 11))
    fe.g.optimize_local(set(range(12)) - {0}, iters=20, lm_lambda=1e-2)
    after = fe._corner_dist(fe._graph_rel(0, 11), _rel(true, 0, 11))
    assert before > 25 and after < 5, (before, after)


def test_scattered_or_single_frame_loops_stay_deferred():
    fe, true = _drifted()
    for n, (i, j) in enumerate([(1, 9), (1, 10), (0, 11)]):     # три хибні з різними зсувами
        _offer(fe, i, j, _shift(150 * (n + 1), -80 * n) @ _rel(true, i, j))
    fe._accept_deferred()
    assert _loops(fe) == []
    fe, true = _drifted()
    for i in (0, 1, 2):                                         # узгоджені, але всі від одного кадру
        _offer(fe, i, 11, _rel(true, i, 11))
    fe._accept_deferred()
    assert _loops(fe) == [] and len(fe._deferred) == 3


def test_recheck_after_graph_is_corrected_and_expiry():
    fe, true = _drifted()
    _offer(fe, 0, 11, _rel(true, 0, 11))
    _offer(fe, 0, 6, _shift(200) @ _rel(true, 0, 6))
    _offer(fe, 0, 5, _shift(200) @ _rel(true, 0, 5))            # поза вікном останніх ключових кадрів
    for k in range(6, 12):
        fe.g.poses[k] = true[k]
    fe._accept_deferred()
    assert _loops(fe) == [(0, 11)] and [d[1] for d in fe._deferred] == [6]


if __name__ == "__main__":
    for f in [v for k, v in list(globals().items()) if k.startswith("test_")]:
        f()
        print("OK", f.__name__)
