"""
test_loop_trace.py
==================
Журнал кандидатів-циклів (FrontEnd.loop_trace) не змінює метод: з журналом і без
нього однакові ребра-цикли й пози (онлайн-знімки та після глобальної оптимізації).

    python -m ptz_roi.eval.ssptz.test_loop_trace
"""

import itertools
import os

import numpy as np

from .config import BenchConfig
from . import generator as G
from .schemes import run_case

N_FRAMES = int(os.environ.get("LOOP_TRACE_TEST_FRAMES", "200"))


def _run(case, src, cfg, trace):
    frames = itertools.islice(G.iter_frames(case, src, cfg), N_FRAMES)
    sch, _ = run_case(case, frames, ["FULL_ONLINE", "FULL_OFFLINE"], trace_loops=trace)
    on, off = sch["FULL_ONLINE"], sch["FULL_OFFLINE"]
    loops = sorted((e.i, e.j) for e in on.fe.g.edges if e.is_loop)
    return on, off, loops


def test_loop_trace_is_passive(scenario="S5", traj_id=0):
    cfg = BenchConfig.smoke()
    src = G.SourceFrames(cfg)
    case = G.build_case(scenario, traj_id, cfg)
    on0, off0, loops0 = _run(case, src, cfg, trace=False)
    on1, off1, loops1 = _run(case, src, cfg, trace=True)
    assert loops0 == loops1
    assert len(loops0) > 0, "no loops in the test window: test would not detect interference"
    for t in on0.poses:
        a, b = on0.poses[t].T, on1.poses[t].T
        assert (a is None and b is None) or np.array_equal(a, b), f"online pose differs at t={t}"
        a, b = off0.poses[t].T, off1.poses[t].T
        assert (a is None and b is None) or np.array_equal(a, b), f"offline pose differs at t={t}"
    tr = on1.fe.loop_trace
    n_acc = sum(c["stage"] == "accepted" for r in tr for c in r["cands"])
    assert n_acc == len(loops1)
    assert on0.fe.loop_trace is None
    return len(on0.poses), len(loops0), len(tr)


if __name__ == "__main__":
    n, nl, ni = test_loop_trace_is_passive()
    print(f"OK: frames={n}, loop edges={nl}, logged insertions={ni}; edges and poses identical")
