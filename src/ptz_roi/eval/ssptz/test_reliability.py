"""
test_reliability.py — серії зривів і частки (tasks 1.1–1.3).

    python -m pytest src/ptz_roi/eval/ssptz/test_reliability.py -q
"""

import numpy as np
import pandas as pd

from .reliability import error_cdf, k_curve, max_runs, reliability_table


def _pf(errs_by_unit, scheme="X"):
    rows = []
    for u, errs in enumerate(errs_by_unit):
        for t, e in enumerate(errs):
            rows.append({"scenario": "S1", "traj": u, "roi": 0, "d": 0, "t": t, "scheme": scheme,
                         "valid": 1, "corner_err_px": e, "corner_err_diag_pct": e / 10})
    return pd.DataFrame(rows)


def test_run_broken_by_one_good_frame():
    e = [6] * 20 + [1] + [6] * 20
    assert max_runs(e) == [20, 20]
    pf = _pf([e])
    assert reliability_table(pf, K=25, n_boot=50)["frac_units_run_ge_K"].iloc[0] == 0.0
    assert reliability_table(pf, K=20, n_boot=50)["frac_units_run_ge_K"].iloc[0] == 1.0


def test_fractions_and_curve():
    pf = _pf([[6] * 30, [1] * 30])
    t = reliability_table(pf, K=25, n_boot=50)
    row = t[t.scenario == "ALL"].iloc[0]
    assert row.frac_frames_gt_thr == 0.5 and row.frac_units_run_ge_K == 0.5 and row.n_units == 2
    kc = k_curve(pf, Ks=(1, 31), n_boot=50)
    kc = kc[kc.scenario == "ALL"].set_index("K")["frac_units"]
    assert kc[1] == 0.5 and kc[31] == 0.0


def test_cdf_monotone():
    c = error_cdf(_pf([list(np.linspace(0, 10, 50))]), max_px=20, n_points=50)
    c = c[c.scenario == "ALL"]["cdf"].to_numpy()
    assert np.all(np.diff(c) >= 0) and c[-1] == 1.0
