"""
test_online_snapshot.py
=======================
Ізольований тест причинності FULL_ONLINE: поза кадру t, збережена одразу після
process(t), не змінюється до кінця послідовності, хоча граф (local BA) пізніше змінює
fe.frame_pose(t) принаймні для частини кадрів.

Запуск з кореня репозиторію:
    python -m ptz_roi.eval.ssptz.test_online_snapshot
"""

import numpy as np

from .config import BenchConfig
from . import generator as G
from .schemes import FullOnline


def test_online_snapshot(scenario="S1", traj_id=0):
    cfg = BenchConfig.smoke()
    src = G.SourceFrames(cfg)
    case = G.build_case(scenario, traj_id, cfg)
    full = FullOnline()
    witness = {}
    for t, frame, H_t in G.iter_frames(case, src, cfg):
        full.step(t, frame, H_t)
        rec = full.poses[t]
        witness[t] = None if rec.T is None else rec.T.copy()

    unchanged = all(
        (witness[t] is None and full.poses[t].T is None)
        or np.array_equal(witness[t], full.poses[t].T)
        for t in witness
    )
    assert unchanged, "stored FULL_ONLINE pose changed after it was recorded"

    changed_later = []
    for t, W in witness.items():
        P = full.fe.frame_pose(t)
        if W is None or P is None:
            continue
        c = np.array([[0, 0, 1], [959, 0, 1], [959, 539, 1], [0, 539, 1]], float).T
        a, b = W @ c, P @ c
        shift = np.max(np.linalg.norm(a[:2] / a[2] - b[:2] / b[2], axis=0))
        if shift > 1e-6:
            changed_later.append((t, float(shift)))
    assert changed_later, "graph never changed a past pose (test would not detect offline leakage)"
    return len(witness), len(changed_later), max(s for _, s in changed_later), full.counters


if __name__ == "__main__":
    n, n_changed, max_shift, counters = test_online_snapshot()
    print(f"OK: frames={n}, frames whose pose the graph later changed={n_changed}, "
          f"max later shift={max_shift:.2f} px; stored snapshots unchanged; {counters}")
