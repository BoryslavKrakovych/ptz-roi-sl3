"""
reliability.py
==============
Метрики надійності перенесення ROI з per_frame.csv (без перепрогону):
CDF похибки кутів, частки кадрів > thr_px і > diag_pct % діагоналі, частка одиниць
(scenario, traj, roi, d) із серією підряд кадрів > thr_px довжиною >= K, крива від K.
ДІ — бутстреп по одиницях.

    python -m ptz_roi.eval.ssptz.reliability <per_frame.csv> --out <dir>
"""

import argparse
import os
import zlib

import numpy as np
import pandas as pd

UNIT = ["scenario", "traj", "roi", "d"]
DEFAULT_SCHEMES = ("B1", "SIFT_CHAIN", "ECC_CHAIN", "B2", "B3", "FULL_ONLINE", "FULL_OFFLINE",
                   "FULL_ONLINE_LINES", "FULL_OFFLINE_LINES")
ALL = "ALL"


def max_runs(err, thr_px=5.0):
    """Довжини серій підряд кадрів err > thr_px."""
    runs, c = [], 0
    for b in np.asarray(err) > thr_px:
        if b:
            c += 1
        elif c:
            runs.append(c)
            c = 0
    if c:
        runs.append(c)
    return runs


def load(path, schemes=None):
    df = pd.read_csv(path)
    df = df[df["valid"] == 1]
    if schemes:
        df = df[df["scheme"].isin(schemes)]
    return df.sort_values(UNIT + ["scheme", "t"])


def unit_stats(per_frame, thr_px=5.0, diag_pct=1.0):
    """Рядок на (одиниця, схема): n кадрів, кількість кадрів > порогів, найдовша серія."""
    rows = []
    for key, g in per_frame.groupby(UNIT + ["scheme"], sort=False):
        e = g["corner_err_px"].to_numpy()
        runs = max_runs(e, thr_px)
        rows.append(dict(zip(UNIT + ["scheme"], key),
                         n=len(e), n_gt_thr=int((e > thr_px).sum()),
                         n_gt_diag=int((g["corner_err_diag_pct"].to_numpy() > diag_pct).sum()),
                         max_run=max(runs) if runs else 0))
    return pd.DataFrame(rows)


def _rng(seed, *key):
    """Окремий генератор для кожної групи: ДІ не залежать від того, які ще групи рахуються."""
    return np.random.default_rng([seed, zlib.crc32("|".join(map(str, key)).encode())])


def _boot_ci(num, den, n_boot, rng):
    """95 % ДІ для sum(num)/sum(den) з бутстрепом по одиницях."""
    m = len(num)
    if m == 0:
        return np.nan, np.nan
    idx = rng.integers(0, m, (n_boot, m))
    r = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1)
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def _groups(df, by_scenario=True):
    yield from ((sc, g) for sc, g in df.groupby("scenario")) if by_scenario else ()
    yield ALL, df


def reliability_table(per_frame, schemes=None, K=25, thr_px=5.0, diag_pct=1.0, n_boot=10000, seed=0):
    us = unit_stats(per_frame, thr_px, diag_pct)
    med = {}
    for sc, g in _groups(per_frame):
        for sch, h in g.groupby("scheme"):
            med[(sc, sch)] = float(h["corner_err_px"].median())
    rows = []
    for sc, g in _groups(us):
        for sch, u in g.groupby("scheme"):
            if schemes and sch not in schemes:
                continue
            n = u["n"].to_numpy(float)
            gt, gd = u["n_gt_thr"].to_numpy(float), u["n_gt_diag"].to_numpy(float)
            fail = (u["max_run"].to_numpy() >= K).astype(float)
            ones = np.ones_like(fail)
            rng = _rng(seed, sc, sch, K)
            r = {"scenario": sc, "scheme": sch, "n_units": len(u), "n_frames": int(n.sum()),
                 "median_err_px": med[(sc, sch)]}
            for name, a, b in (("frac_frames_gt_thr", gt, n), ("frac_frames_gt_diag", gd, n),
                               ("frac_units_run_ge_K", fail, ones)):
                r[name] = a.sum() / b.sum()
                r[name + "_lo"], r[name + "_hi"] = _boot_ci(a, b, n_boot, rng)
            rows.append(r)
    t = pd.DataFrame(rows)
    t.attrs.update(K=K, thr_px=thr_px, diag_pct=diag_pct)
    return t


def k_curve(per_frame, schemes=None, Ks=(1, 5, 10, 25, 50, 100), thr_px=5.0, n_boot=10000, seed=0):
    us = unit_stats(per_frame, thr_px)
    rows = []
    for sc, g in _groups(us):
        for sch, u in g.groupby("scheme"):
            if schemes and sch not in schemes:
                continue
            mr = u["max_run"].to_numpy()
            for K in Ks:
                f = (mr >= K).astype(float)
                rng = _rng(seed, sc, sch, K)
                lo, hi = _boot_ci(f, np.ones_like(f), n_boot, rng)
                rows.append({"scenario": sc, "scheme": sch, "K": K, "frac_units": f.mean(),
                             "lo": lo, "hi": hi, "n_units": len(f)})
    return pd.DataFrame(rows)


def error_cdf(per_frame, schemes=None, max_px=20.0, n_points=400):
    xs = np.linspace(0.0, max_px, n_points)
    rows = []
    for sc, g in _groups(per_frame):
        for sch, h in g.groupby("scheme"):
            if schemes and sch not in schemes:
                continue
            e = np.sort(h["corner_err_px"].to_numpy())
            F = np.searchsorted(e, xs, side="right") / len(e)
            rows += [{"scenario": sc, "scheme": sch, "err_px": x, "cdf": f} for x, f in zip(xs, F)]
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("per_frame")
    ap.add_argument("--out", required=True)
    ap.add_argument("--schemes", nargs="*")
    ap.add_argument("--K", type=int, default=25)
    ap.add_argument("--thr-px", type=float, default=5.0)
    ap.add_argument("--diag-pct", type=float, default=1.0)
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    pf = load(a.per_frame, a.schemes)
    reliability_table(pf, None, a.K, a.thr_px, a.diag_pct, a.n_boot).to_csv(
        os.path.join(a.out, "reliability.csv"), index=False)
    k_curve(pf, None, thr_px=a.thr_px, n_boot=a.n_boot).to_csv(
        os.path.join(a.out, "k_curve.csv"), index=False)
    error_cdf(pf).to_csv(os.path.join(a.out, "cdf.csv"), index=False)
    print(f"-> {a.out}: reliability.csv, k_curve.csv, cdf.csv")


if __name__ == "__main__":
    main()
