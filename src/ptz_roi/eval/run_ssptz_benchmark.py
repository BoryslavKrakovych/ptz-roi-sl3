"""
run_ssptz_benchmark.py
======================
Напівсинтетичний експеримент PTZ-ROI.

Запуск з кореня репозиторію:
    python -m ptz_roi.eval.run_ssptz_benchmark --preset smoke
    python -m ptz_roi.eval.run_ssptz_benchmark --preset mvp --workers 6

Порядок: контрольна перевірка (ORACLE на всіх траєкторіях + усі схеми на нерухомій камері)
-> основний прогін -> per_frame.csv / per_traj.csv -> аналіз (analysis.py).
"""

import argparse
import csv
import json
import os
import sys
import tempfile
import time
from types import SimpleNamespace
import multiprocessing as mp

import numpy as np


from ptz_roi.eval.ssptz.config import BenchConfig  # noqa: E402
from ptz_roi.eval.ssptz import generator as G  # noqa: E402
from ptz_roi.eval.ssptz import metrics as M  # noqa: E402
from ptz_roi.eval.ssptz.schemes import KF_PARAMS, FullOffline, FullOnline, codec_modes_needed, run_case  # noqa: E402
from ptz_roi.eval.ssptz.codec_keys import codec_keys_from_frames  # noqa: E402
from ptz_roi.eval.ssptz import rtsp_stream  # noqa: E402
from ptz_roi.paths import ROOT  # noqa: E402

FRAME_FIELDS = ["scenario", "traj", "roi", "d", "t", "scheme", "valid", "corner_err_px",
                "corner_err_diag_pct", "iou", "source", "n_inliers", "ms"]
TRAJ_FIELDS = ["scenario", "traj", "roi", "scheme", "target_len", "n_eval", "n_valid", "coverage",
               "median_err_px", "median_err_diag_pct", "mean_iou", "success_iou", "success_err",
               "n_frames", "b1_failures", "b2_relocs", "b3_anchor_frac", "n_loops",
               "n_false_loops", "false_loop_rate", "total_ms", "traj_len", "d",
               "n_line_pairs_med", "line_used_frac", "n_keyframes", "t_lines_ms", "t_refine_ms", "n_codec_kf"]
LOOP_FIELDS = ["scenario", "traj", "scheme", "new_frame", "old_frame", "rank", "sim", "stage",
               "n_inliers", "resid", "is_false"]
INS_FIELDS = ["scenario", "traj", "scheme", "new_frame", "gt_best_old_frame", "gt_best_rank",
              "gt_best_overlap"]


# ---------------------------------------------------------------------------
# Оцінювання однієї траєкторії
# ---------------------------------------------------------------------------
def evaluate_case(case, schemes, cfg):
    frame_rows, traj_rows = [], []
    T = len(case.traj)
    for name, sch in schemes.items():
        extra = dict(sch.counters)
        loops = getattr(sch, "loops", [])
        flr, n_false = M.false_loop_rate(loops, case.H_all, cfg) if loops else (float("nan"), 0)
        total_ms = sum(r.ms for r in sch.poses.values()) + extra.get("opt_ms", 0.0)
        for k, roi in enumerate(case.rois):
            rows = []
            for t in range(case.d + 1, T):
                m = M.frame_metrics(roi, case.d, t, sch.rel(t, case.d),
                                    M.gt_relative(case.H_all, t, case.d), cfg)
                if m is None:
                    continue
                rec = sch.poses.get(t)
                row = {"scenario": case.scenario, "traj": case.traj_id, "roi": k, "d": case.d,
                       "t": t, "scheme": name, "valid": int(m["valid"]),
                       "corner_err_px": m.get("corner_err_px", ""),
                       "corner_err_diag_pct": m.get("corner_err_diag_pct", ""),
                       "iou": m.get("iou", ""), "source": sch.source(t, case.d),
                       "n_inliers": "" if rec is None or rec.n_inliers is None else rec.n_inliers,
                       "ms": "" if rec is None else round(rec.ms, 2)}
                rows.append(row)
            valid = [r for r in rows if r["valid"]]
            errs = np.array([r["corner_err_px"] for r in valid], float)
            diags = np.array([r["corner_err_diag_pct"] for r in valid], float)
            ious = np.array([r["iou"] for r in valid], float)
            n_eval = len(rows)
            traj_rows.append({
                "scenario": case.scenario, "traj": case.traj_id, "roi": k, "scheme": name,
                "target_len": case.traj.events.get("target_len", ""), "n_eval": n_eval, "n_valid": len(valid),
                "coverage": M.coverage(rows),
                "median_err_px": float(np.median(errs)) if len(errs) else float("nan"),
                "median_err_diag_pct": float(np.median(diags)) if len(diags) else float("nan"),
                "mean_iou": float(np.mean(ious)) if len(ious) else float("nan"),
                "success_iou": float(np.sum(ious > cfg.success_iou) / n_eval) if n_eval else float("nan"),
                "success_err": float(np.sum(diags < cfg.success_err_diag_pct) / n_eval) if n_eval else float("nan"),
                "n_frames": len(sch.poses),
                "b1_failures": extra.get("b1_failures", ""),
                "b2_relocs": extra.get("b2_relocs", ""),
                "b3_anchor_frac": (extra["b3_anchor_frames"] / extra["b3_frames"]
                                   if extra.get("b3_frames") else ""),
                "n_loops": extra.get("n_loops", ""),
                "n_false_loops": n_false if loops else "",
                "false_loop_rate": flr if loops else "",
                "total_ms": round(total_ms, 1), "traj_len": T, "d": case.d,
                "n_line_pairs_med": extra.get("n_line_pairs_med", ""),
                "line_used_frac": extra.get("line_used_frac", ""),
                "n_keyframes": extra.get("n_keyframes", ""),
                "t_lines_ms": extra.get("t_lines_ms", ""),
                "t_refine_ms": extra.get("t_refine_ms", ""),
                "n_codec_kf": extra.get("n_codec_kf", ""),
            })
            frame_rows.extend(rows)
    return frame_rows, traj_rows


def loop_trace_rows(case, schemes, cfg):
    """Журнал кандидатів-циклів -> рядки loops.csv / insertions.csv. scheme = FULL | FULL_LINES
    (онлайн і глобальна схеми ділять один FrontEnd). Журнал звільняється після обробки."""
    onlines = {}
    for s in schemes.values():
        on = s if isinstance(s, FullOnline) else s.online if isinstance(s, FullOffline) else None
        if on is not None and on.fe.loop_trace is not None:
            onlines[id(on)] = on
    loop_rows, ins_rows = [], []
    base = {"scenario": case.scenario, "traj": case.traj_id}
    for on in onlines.values():
        Z_of = {(i, j): Z for i, j, Z in on.loops}
        for rec in on.fe.loop_trace:
            j = rec["new_frame"]
            for c in rec["cands"]:
                i = c["old_frame"]
                acc = c["stage"] in ("accepted", "deferred_ok")
                loop_rows.append({**base, "scheme": on.family, "new_frame": j, "old_frame": i,
                                  "rank": c["rank"], "sim": round(float(c["sim"]), 5),
                                  "stage": c["stage"],
                                  "n_inliers": "" if c["n_inliers"] is None else c["n_inliers"],
                                  "resid": "" if c["resid"] is None else round(c["resid"], 4),
                                  "is_false": int(M.loop_is_false(Z_of[(i, j)], i, j, case.H_all, cfg))
                                  if acc else ""})
            best = (None, "", 0.0)
            for r, (i, _) in enumerate(rec["ranked"]):
                ov = M.view_overlap(case.H_all[j], case.H_all[i], cfg)
                if ov > best[2]:
                    best = (i, r, ov)
            ins_rows.append({**base, "scheme": on.family, "new_frame": j,
                             "gt_best_old_frame": "" if best[0] is None else best[0],
                             "gt_best_rank": best[1], "gt_best_overlap": round(best[2], 4)})
        on.fe.loop_trace = None
    return loop_rows, ins_rows


def _worker_init():
    import cv2
    cv2.setNumThreads(1)


def _run_job(args):
    scenario, traj_id, cfg_dict, names, trace, rtsp_dir = args
    cfg = BenchConfig(**cfg_dict)
    t0 = time.time()
    src = G.SourceFrames(cfg)
    case = G.build_case(scenario, traj_id, cfg)
    # базові кадри кодека: попередній прохід тих самих (детермінованих) кадрів через x264
    codec_keys = {m: codec_keys_from_frames((fr for _, fr, _ in G.iter_frames(case, src, cfg)), m)
                  for m in codec_modes_needed(names)}
    frames, rtsp_info = G.iter_frames(case, src, cfg), None
    if cfg.rtsp_codec:
        # кадри через RTSP, як від камери: метод бачить стиснені кадри, базові кадри - з потоку
        frames, codec_keys["rtsp"], rtsp_info = rtsp_stream.stream_case(
            SimpleNamespace(dir=rtsp_dir), f"{scenario}_{traj_id}", cfg.rtsp_codec, frames)
        rtsp_info.update(scenario=scenario, traj=traj_id)
    schemes, params = run_case(case, frames, names,
                                 {k: getattr(cfg, k) for k in KF_PARAMS}, trace_loops=trace,
                                 codec_keys=codec_keys)
    lr, ir = loop_trace_rows(case, schemes, cfg) if trace else ([], [])
    fr, tr = evaluate_case(case, schemes, cfg)
    return scenario, traj_id, fr, tr, lr, ir, params, time.time() - t0, rtsp_info


# ---------------------------------------------------------------------------
# 5.2  Контрольна перевірка
# ---------------------------------------------------------------------------
def sanity_gate(cfg, names, jobs):
    print("[gate] ORACLE on all trajectories ...")
    for scenario, traj_id in jobs:
        case = G.build_case(scenario, traj_id, cfg)
        frames = ((t, None, H) for t, H in enumerate(case.H_all))
        schemes, _ = run_case(case, frames, ["ORACLE"])
        _, tr = evaluate_case(case, schemes, cfg)
        for r in tr:
            if r["n_valid"] != r["n_eval"] or r["n_eval"] == 0:
                raise SystemExit(f"[gate] FAIL ORACLE coverage {scenario}/{traj_id}/roi{r['roi']}: {r}")
        fr, _ = evaluate_case(case, schemes, cfg)
        worst = max(float(r["corner_err_px"]) for r in fr)
        min_iou = min(float(r["iou"]) for r in fr)
        if worst > 1e-6 or min_iou < 1 - 1e-9:
            raise SystemExit(f"[gate] FAIL ORACLE {scenario}/{traj_id}: max err={worst:.3g} px, "
                             f"min IoU={min_iou:.12f}")
    print(f"[gate] ORACLE OK on {len(jobs)} trajectories")

    print(f"[gate] static camera ({cfg.static_len} frames), schemes {names} ...")
    src = G.SourceFrames(cfg)
    case = G.build_case("STATIC", 0, cfg)
    schemes, _ = run_case(case, G.iter_frames(case, src, cfg), names)
    _, tr = evaluate_case(case, schemes, cfg)
    for name in schemes:
        med = [r["median_err_px"] for r in tr if r["scheme"] == name]
        m = float(np.nanmedian(med)) if med else float("nan")
        if not np.isfinite(m) or m > 1.0:
            raise SystemExit(f"[gate] FAIL static: {name} median error {m:.3f} px > 1 px")
        print(f"[gate]   {name}: median {m:.3f} px")
    print("[gate] static OK")


# ---------------------------------------------------------------------------
# 5.1 / 5.3  CLI і вихід
# ---------------------------------------------------------------------------
def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def append_csv(path, fields, rows):
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fields).writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="smoke", choices=["smoke", "mvp"])
    ap.add_argument("--scenarios", nargs="*")
    ap.add_argument("--schemes", nargs="*")
    ap.add_argument("--n-traj", type=int)
    ap.add_argument("--seed", type=int, help="інші випадкові траєкторії (напр. для підбору порогів); типово 0")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--skip-gate", action="store_true")
    ap.add_argument("--shard", default="0/1", help="K/N: лише траєкторії jobs[K::N]")
    ap.add_argument("--out", help="каталог результатів (за замовчуванням results_dir/<час>_<preset>)")
    ap.add_argument("--cache-dir", help="каталог кешу джерельних кадрів")
    ap.add_argument("--no-analysis", action="store_true")
    ap.add_argument("--kf-inlier-ratio", type=float, help="поріг частки узгоджених точок ключового кадру")
    ap.add_argument("--kf-min-inliers", type=int, help="мінімум узгоджених точок до активного ключового кадру")
    ap.add_argument("--kf-max-gap", type=int, help="максимум кадрів між ключовими кадрами")
    ap.add_argument("--kf-min-parallax", type=float, help="поріг медіанного зсуву точок, пкс")
    ap.add_argument("--loop-min-inliers", type=int, help="мінімум узгоджених точок циклу")
    ap.add_argument("--loop-gate-px", type=float, help="перевірка узгодженості циклу з графом, пкс (0 — вимкнено)")
    ap.add_argument("--loop-gate-max-inliers", type=int, help="перевіряти лише цикли з меншою кількістю узгоджених точок")
    ap.add_argument("--kf-return", action="store_const", const=True, help="ключовий кадр при поверненні до давнього ракурсу")
    ap.add_argument("--rtsp", choices=sorted(rtsp_stream.CAMERA_ENC),
                    help="кадри через RTSP (mediamtx): кодек камери; базові кадри за зміною сцени або кожні 30 кадрів (-gop30)")
    ap.add_argument("--trace-loops", action="store_true",
                    help="журнал кандидатів-циклів -> loops.csv, insertions.csv")
    args = ap.parse_args()
    shard_k, shard_n = (int(x) for x in args.shard.split("/"))

    kw = {}
    if args.scenarios:
        kw["scenarios"] = tuple(args.scenarios)
    if args.schemes:
        kw["schemes"] = tuple(args.schemes)
    if args.n_traj:
        kw["n_traj"] = args.n_traj
        kw["n_traj_by_scenario"] = {}
    if args.seed is not None:
        kw["seed"] = args.seed
    if args.cache_dir:
        kw["cache_dir"] = args.cache_dir
    if args.rtsp:
        kw["rtsp_codec"] = args.rtsp
    for k in KF_PARAMS:
        if getattr(args, k) is not None:
            kw[k] = getattr(args, k)
    cfg = BenchConfig.preset(args.preset, **kw)
    names = list(cfg.schemes)

    out = args.out or os.path.join(cfg.path(cfg.results_dir),
                                   time.strftime("%Y%m%d_%H%M%S") + f"_{args.preset}")
    os.makedirs(out, exist_ok=True)
    cfg.save(os.path.join(out, "config.json"))
    print("output:", out)

    G.SourceFrames(cfg)                                  # побудувати кеш один раз до воркерів
    jobs = cfg.jobs()[shard_k::shard_n]
    with open(os.path.join(out, "shard.json"), "w") as f:
        json.dump({"shard": [shard_k, shard_n], "jobs": jobs}, f)
    print(f"shard {shard_k}/{shard_n}: {len(jobs)} trajectories")
    if not args.skip_gate:
        sanity_gate(cfg, names, jobs)

    server = rtsp_stream.Server(rtsp_stream.find_mediamtx(ROOT), tempfile.mkdtemp(prefix="ssptz_rtsp_")) if cfg.rtsp_codec else None
    rtsp_dir = server.dir if server else ""
    tasks = [(s, k, cfg.to_dict(), names, args.trace_loops, rtsp_dir) for s, k in jobs]
    frame_rows, traj_rows, params = [], [], None
    t0 = time.time()
    pf, pt = os.path.join(out, "per_frame.csv"), os.path.join(out, "per_traj.csv")
    pl, pi = os.path.join(out, "loops.csv"), os.path.join(out, "insertions.csv")
    outs = [(pf, FRAME_FIELDS), (pt, TRAJ_FIELDS)]
    if args.trace_loops:
        outs += [(pl, LOOP_FIELDS), (pi, INS_FIELDS)]
    for path, fields in outs:
        write_csv(path, fields, [])

    def collect(fr, tr, lr, ir, p, info=None):
        nonlocal params
        if info:
            with open(os.path.join(out, "rtsp.jsonl"), "a") as f:
                f.write(json.dumps(info) + "\n")
        frame_rows.extend(fr); traj_rows.extend(tr); params = params or p
        append_csv(pf, FRAME_FIELDS, fr)             # частковий результат переживає таймаут
        append_csv(pt, TRAJ_FIELDS, tr)
        if args.trace_loops:
            append_csv(pl, LOOP_FIELDS, lr)
            append_csv(pi, INS_FIELDS, ir)
    if args.workers > 1:
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = "1"                    # успадковується spawn-процесами
        with mp.get_context("spawn").Pool(args.workers, initializer=_worker_init) as pool:
            results = pool.imap_unordered(_run_job, tasks)
            for i, (s, k, fr, tr, lr, ir, p, dt, info) in enumerate(results, 1):
                collect(fr, tr, lr, ir, p, info)
                print(f"  [{i}/{len(tasks)}] {s}/{k} {dt:.0f}s")
    else:
        for i, task in enumerate(tasks, 1):
            s, k, fr, tr, lr, ir, p, dt, info = _run_job(task)
            collect(fr, tr, lr, ir, p, info)
            print(f"  [{i}/{len(tasks)}] {s}/{k} {dt:.0f}s")
    print(f"main run: {time.time() - t0:.0f}s")
    if server:
        server.close()

    key = lambda r: (r["scenario"], r["traj"], r["roi"], r["scheme"], r.get("t", 0))
    write_csv(os.path.join(out, "per_frame.csv"), FRAME_FIELDS, sorted(frame_rows, key=key))
    write_csv(os.path.join(out, "per_traj.csv"), TRAJ_FIELDS, sorted(traj_rows, key=key))
    with open(os.path.join(out, "frontend_params.json"), "w") as f:
        json.dump(params, f, indent=2)

    if not args.no_analysis:
        from ptz_roi.eval.ssptz import analysis
        analysis.run(out, cfg)
    print("done:", out)


if __name__ == "__main__":
    main()
