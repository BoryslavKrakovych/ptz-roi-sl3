"""
loop_recall.py
==============
Подієвий recall і precision детектора циклів (S4/S5) з журналу --trace-loops.

Подія — прихід камери на ракурс (S4: events["return"]; S5: кожен visit і фінальне
повернення), який уже спостерігався раніше, причому від попереднього спостереження минуло
>= N кадрів. Попереднє спостереження: йдемо назад від події, поки ракурс перекривається з
поточним (підхід), далі — поки не перекривається (камера була деінде); перший кадр, що знову
перекривається, — попереднє спостереження t_prev. Немає такого -> перший візит, не подія.

Виявлена подія: прийнято правильне ребро-цикл з event_t <= new_frame <= event_t + M і
old_frame <= event_t - N; кожне ребро зараховується щонайбільше одній (найранішій) події.

    python -m ptz_roi.eval.ssptz.loop_recall <run_dir> --N 50 --M 25 --out <dir>
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from .config import BenchConfig
from . import generator as G
from .metrics import view_overlap
from .reliability import UNIT, max_runs

SCENARIOS = ("S4", "S5")
FAMILY = {"FULL_ONLINE": "FULL", "FULL_OFFLINE": "FULL",
          "FULL_ONLINE_LINES": "FULL_LINES", "FULL_OFFLINE_LINES": "FULL_LINES"}
REASONS = ("no_insertion", "gt_not_in_candidates", "geometric_reject", "only_false", "edge_taken")
OVERLAP = 0.5


def arrivals(events):
    out = [int(events["return"])] if "return" in events else []
    out += [int(i) for _, i in events.get("visits", [])]
    return sorted(set(out))


def previous_observation(H_all, t_e, cfg, overlap=OVERLAP):
    ov = lambda t: view_overlap(H_all[t], H_all[t_e], cfg) >= overlap
    t = t_e
    while t > 0 and ov(t - 1):
        t -= 1
    while t > 0 and not ov(t - 1):
        t -= 1
    return t - 1 if t > 0 else None


def reference_events(case, cfg, N=50, overlap=OVERLAP):
    ev = []
    for t_e in arrivals(case.traj.events):
        t_p = previous_observation(case.H_all, t_e, cfg, overlap)
        if t_p is not None and t_e - t_p >= N:
            ev.append({"scenario": case.scenario, "traj": case.traj_id, "event_t": t_e,
                       "prev_t": t_p})
    return ev


def _correct(loops):
    return loops[(loops["stage"] == "accepted") & (loops["is_false"] == 0)]


def match_events(events, loops, M=25, N=50):
    """events — список dict одного (scenario, traj, scheme); loops — рядки loops.csv тієї ж
    траєкторії й схеми. Повертає {event_t: (new_frame, old_frame) | None}."""
    ok = _correct(loops).sort_values(["new_frame", "old_frame"])
    used, res = set(), {}
    for e in sorted(events, key=lambda e: e["event_t"]):
        t = e["event_t"]
        hit = None
        for r in ok.itertuples():
            key = (r.new_frame, r.old_frame)
            if key not in used and t <= r.new_frame <= t + M and r.old_frame <= t - N:
                hit = key
                break
        if hit:
            used.add(hit)
        res[t] = hit
    return res


def miss_reason(event, insertions, loops, M=25, N=50, max_cand=8):
    t = event["event_t"]
    ins = insertions[(insertions["new_frame"] >= t) & (insertions["new_frame"] <= t + M)]
    if ins.empty:
        return "no_insertion"
    rank = pd.to_numeric(ins["gt_best_rank"], errors="coerce")
    if not (rank < max_cand).any():
        return "gt_not_in_candidates"
    win = loops[(loops["new_frame"] >= t) & (loops["new_frame"] <= t + M) & (loops["old_frame"] <= t - N)]
    acc = win[win["stage"] == "accepted"]
    if acc.empty:
        return "geometric_reject"
    if _correct(acc).empty:
        return "only_false"
    return "edge_taken"


def _unit_runs(per_frame, scheme, K, thr_px=5.0):
    """{(scenario, traj): [(t_start, t_end), ...]} серій > thr_px довжиною >= K."""
    out = {}
    pf = per_frame[(per_frame["scheme"] == scheme) & (per_frame["valid"] == 1)]
    for key, g in pf.sort_values("t").groupby(UNIT):
        t = g["t"].to_numpy()
        bad = g["corner_err_px"].to_numpy() > thr_px
        i = 0
        while i < len(bad):
            if bad[i]:
                j = i
                while j + 1 < len(bad) and bad[j + 1]:
                    j += 1
                if j - i + 1 >= K:
                    out.setdefault(key[:2], []).append((int(t[i]), int(t[j])))
                i = j + 1
            else:
                i += 1
    return out


def runs_vs_events(per_frame, events_by_traj, matches, schemes=("FULL_OFFLINE", "FULL_OFFLINE_LINES"),
                   K=25, M=25):
    """Частка кадрів серій >= K, що перетинаються з вікном пропущеної / виявленої події або ні з
    чим (пропущена має пріоритет)."""
    rows = []
    for sch in schemes:
        fam = FAMILY[sch]
        for sc in SCENARIOS:
            n = {"missed": 0, "detected": 0, "none": 0}
            for key, runs in _unit_runs(per_frame[per_frame["scenario"] == sc], sch, K).items():
                evs = events_by_traj.get(key, [])
                m = matches.get((fam,) + key, {})
                for a, b in runs:
                    hit = [e for e in evs if a <= e["event_t"] + M and e["event_t"] <= b]
                    cat = ("missed" if any(m.get(e["event_t"]) is None for e in hit)
                           else "detected" if hit else "none")
                    n[cat] += b - a + 1
            tot = sum(n.values())
            rows.append({"scenario": sc, "scheme": sch, "K": K, "run_frames": tot,
                         **{f"frac_{k}": (v / tot if tot else np.nan) for k, v in n.items()}})
    return pd.DataFrame(rows)


def _cfg(run_dir):
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
        c = json.load(f)
    return BenchConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in c.items()})


def analyze(run_dir, N=50, M=25, K=25, max_cand=8):
    cfg = _cfg(run_dir)
    loops = pd.read_csv(os.path.join(run_dir, "loops.csv"))
    ins = pd.read_csv(os.path.join(run_dir, "insertions.csv"))
    loops, ins = (d[d["scenario"].isin(SCENARIOS)] for d in (loops, ins))
    events_by_traj = {}
    for sc, tr in ins[["scenario", "traj"]].drop_duplicates().itertuples(index=False):
        events_by_traj[(sc, tr)] = reference_events(G.build_case(sc, int(tr), cfg), cfg, N)
    rows, matches = [], {}
    for (sc, fam), g in ins.groupby(["scenario", "scheme"]):
        r = {"scenario": sc, "scheme": fam, "N": N, "M": M, "n_events": 0, "n_detected": 0,
             **{k: 0 for k in REASONS}}
        lg = loops[(loops["scenario"] == sc) & (loops["scheme"] == fam)]
        acc = lg[lg["stage"] == "accepted"]
        r["n_accepted"] = len(acc)
        r["precision"] = float((acc["is_false"] == 0).mean()) if len(acc) else np.nan
        for tr, gi in g.groupby("traj"):
            evs = events_by_traj[(sc, tr)]
            lt = lg[lg["traj"] == tr]
            m = match_events(evs, lt, M, N)
            matches[(fam, sc, tr)] = m
            r["n_events"] += len(evs)
            for e in evs:
                if m[e["event_t"]] is not None:
                    r["n_detected"] += 1
                else:
                    r[miss_reason(e, gi, lt, M, N, max_cand)] += 1
        r["recall"] = r["n_detected"] / r["n_events"] if r["n_events"] else np.nan
        rows.append(r)
    pf = pd.read_csv(os.path.join(run_dir, "per_frame.csv"))
    pf = pf[pf["scenario"].isin(SCENARIOS)]
    rve = runs_vs_events(pf, events_by_traj, matches, K=K, M=M)
    return pd.DataFrame(rows), rve


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--N", type=int, default=50)
    ap.add_argument("--M", type=int, default=25)
    ap.add_argument("--K", type=int, default=25)
    ap.add_argument("--N-sweep", type=int, nargs="*")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rec, rve = analyze(a.run_dir, a.N, a.M, a.K)
    rec.to_csv(os.path.join(a.out, "loop_recall.csv"), index=False)
    rve.to_csv(os.path.join(a.out, "runs_vs_events.csv"), index=False)
    if a.N_sweep:
        pd.concat([analyze(a.run_dir, n, a.M, a.K)[0] for n in a.N_sweep]).to_csv(
            os.path.join(a.out, "loop_recall_N_sweep.csv"), index=False)
    print(rec.to_string(index=False))
    print(rve.to_string(index=False))


if __name__ == "__main__":
    main()
