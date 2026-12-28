"""
merge_ssptz_shards.py
=====================
Зливає результати частин (--shard K/N) напівсинтетичного експерименту в один каталог і
запускає аналіз.

    python -m ptz_roi.eval.merge_ssptz_shards OUT_DIR SHARD_DIR [SHARD_DIR ...]

Режим дописування: рядки схем із RUN_DIR, яких ще немає в наявному MERGED_DIR (ті самі
траєкторії й параметри генератора, відрізняється лише список схем). Наявні рядки не змінюються.

    python -m ptz_roi.eval.merge_ssptz_shards MERGED_DIR --append RUN_DIR
"""

import json
import os
import shutil
import sys

import pandas as pd


from ptz_roi.eval.ssptz.config import BenchConfig  # noqa: E402

IGNORED_CFG = {"cache_dir", "results_dir"}


def load_cfg(d):
    with open(os.path.join(d, "config.json"), encoding="utf-8") as f:
        c = json.load(f)
    return {k: v for k, v in c.items() if k not in IGNORED_CFG}, c


def run_analysis(out, cfg_full):
    from ptz_roi.eval.ssptz import analysis
    cfg = BenchConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg_full.items()})
    analysis.run(out, cfg)
    print("done:", out)


UNIT = ["scenario", "traj", "roi", "d"]


def append(merged, run):
    (c_m, full_m), (c_r, _) = load_cfg(merged), load_cfg(run)
    diff = sorted(k for k in set(c_m) | set(c_r) if k != "schemes" and c_m.get(k) != c_r.get(k))
    if diff:
        raise SystemExit(f"config mismatch between {merged} and {run}: {diff}")
    fps = [os.path.join(d, "frontend_params.json") for d in (merged, run)]
    if all(os.path.exists(p) for p in fps):
        import inspect
        from ptz_roi.eval.ssptz.schemes import FrontEnd
        defaults = {k: p.default for k, p in inspect.signature(FrontEnd).parameters.items()}
        pm, pr = (json.load(open(p)) for p in fps)
        for k in set(pm) ^ set(pr):  # старіші прогони не записували частину параметрів
            pm.setdefault(k, defaults.get(k))
            pr.setdefault(k, defaults.get(k))
        if pm != pr:
            raise SystemExit(f"frontend params differ: {sorted(k for k in pm if pm[k] != pr.get(k))}")

    tm = pd.read_csv(os.path.join(merged, "per_traj.csv"))
    tr = pd.read_csv(os.path.join(run, "per_traj.csv"))
    new = sorted(set(tr.scheme) - set(tm.scheme))
    skipped = sorted(set(tr.scheme) & set(tm.scheme))
    if not new:
        raise SystemExit(f"nothing to append: all schemes of {run} already in {merged}")
    units_m = set(map(tuple, tm[UNIT].drop_duplicates().values.tolist()))
    for s in new:
        units_r = set(map(tuple, tr.loc[tr.scheme == s, UNIT].drop_duplicates().values.tolist()))
        if units_r != units_m:
            raise SystemExit(f"{s}: units differ from {merged} "
                             f"(missing {len(units_m - units_r)}, extra {len(units_r - units_m)})")

    fm = pd.read_csv(os.path.join(merged, "per_frame.csv"))
    fr = pd.read_csv(os.path.join(run, "per_frame.csv"))
    per_traj = pd.concat([tm, tr[tr.scheme.isin(new)]], ignore_index=True)
    per_frame = pd.concat([fm, fr[fr.scheme.isin(new)]], ignore_index=True)
    per_frame.sort_values(["scenario", "traj", "roi", "scheme", "t"]).to_csv(
        os.path.join(merged, "per_frame.csv"), index=False)
    per_traj.sort_values(["scenario", "traj", "roi", "scheme"]).to_csv(
        os.path.join(merged, "per_traj.csv"), index=False)
    full_m["schemes"] = list(full_m["schemes"]) + new
    with open(os.path.join(merged, "config.json"), "w", encoding="utf-8") as f:
        json.dump(full_m, f, indent=2, ensure_ascii=False)
    sp = os.path.join(merged, "shards.json")
    meta = json.load(open(sp)) if os.path.exists(sp) else {}
    meta.setdefault("appended", []).append({"run": os.path.abspath(run), "schemes": new})
    with open(sp, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"appended {new} from {run} ({len(per_traj) - len(tm)} unit rows); "
          f"kept existing {skipped}")
    run_analysis(merged, full_m)


def main():
    if len(sys.argv) == 4 and sys.argv[2] == "--append":
        return append(sys.argv[1], sys.argv[3])
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    out, shards = sys.argv[1], sys.argv[2:]
    cfgs = [load_cfg(d) for d in shards]
    for d, (c, _) in zip(shards[1:], cfgs[1:]):
        if c != cfgs[0][0]:
            diff = {k for k in c if c[k] != cfgs[0][0].get(k)}
            raise SystemExit(f"config mismatch in {d}: {sorted(diff)}")
    cfg_full = cfgs[0][1]

    frames = [pd.read_csv(os.path.join(d, "per_frame.csv")) for d in shards]
    trajs = [pd.read_csv(os.path.join(d, "per_traj.csv")) for d in shards]
    per_traj = pd.concat(trajs, ignore_index=True)
    per_frame = pd.concat(frames, ignore_index=True)

    seen = {}
    for d, t in zip(shards, trajs):
        for key in set(zip(t.scenario, t.traj)):
            if key in seen:
                raise SystemExit(f"trajectory {key} in both {seen[key]} and {d}")
            seen[key] = d
    by_scn = cfg_full.get("n_traj_by_scenario", {})
    expected = {(s, k) for s in cfg_full["scenarios"]
                for k in range(int(by_scn.get(s, cfg_full["n_traj"])))}
    missing = sorted(expected - set(seen))
    if missing:
        raise SystemExit(f"missing trajectories: {missing}")

    os.makedirs(out, exist_ok=True)
    per_frame.sort_values(["scenario", "traj", "roi", "scheme", "t"]).to_csv(
        os.path.join(out, "per_frame.csv"), index=False)
    per_traj.sort_values(["scenario", "traj", "roi", "scheme"]).to_csv(
        os.path.join(out, "per_traj.csv"), index=False)
    for name in ("loops.csv", "insertions.csv"):     # журнал циклів (--trace-loops), якщо є
        parts = [os.path.join(d, name) for d in shards if os.path.exists(os.path.join(d, name))]
        if parts:
            pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).sort_values(
                ["scenario", "traj", "scheme", "new_frame"], kind="stable").to_csv(
                os.path.join(out, name), index=False)
    shutil.copy(os.path.join(shards[0], "config.json"), os.path.join(out, "config.json"))
    fp = os.path.join(shards[0], "frontend_params.json")
    if os.path.exists(fp):
        shutil.copy(fp, os.path.join(out, "frontend_params.json"))
    with open(os.path.join(out, "shards.json"), "w") as f:
        json.dump({"shards": [os.path.abspath(d) for d in shards]}, f, indent=2)
    print(f"merged {len(shards)} shards: {len(per_traj)} unit rows, {len(per_frame)} frame rows")

    run_analysis(out, cfg_full)


if __name__ == "__main__":
    main()
