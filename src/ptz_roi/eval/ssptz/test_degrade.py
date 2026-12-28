"""
test_degrade.py
===============
Перевірка погіршень: еталон не змінюється, кадри змінюються, прогін детермінований.

    python -m ptz_roi.eval.ssptz.test_degrade
"""

import dataclasses

import numpy as np

from .config import BenchConfig
from . import generator as G


def test_degrade(scenario="S1", traj_id=0, n=40):
    cfg = BenchConfig.smoke()
    clean = dataclasses.replace(cfg, degrade=False)
    src = G.SourceFrames(cfg)
    case = G.build_case(scenario, traj_id, cfg)
    a = [x for _, x in zip(range(n), G.iter_frames(case, src, cfg))]
    b = [x for _, x in zip(range(n), G.iter_frames(case, src, cfg))]
    c = [x for _, x in zip(range(n), G.iter_frames(G.build_case(scenario, traj_id, clean), src, clean))]
    assert all(np.array_equal(x[2], z[2]) for x, z in zip(a, c)), "H_t changed by degradation"
    assert all(not np.array_equal(x[1], z[1]) for x, z in zip(a, c)), "frame not degraded"
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b)), "degradation not deterministic"
    diff = np.mean([np.abs(x[1].astype(float) - z[1].astype(float)).mean() for x, z in zip(a, c)])
    return diff


if __name__ == "__main__":
    print(f"OK: H_t identical, frames degraded (mean |diff| = {test_degrade():.2f}), deterministic")
