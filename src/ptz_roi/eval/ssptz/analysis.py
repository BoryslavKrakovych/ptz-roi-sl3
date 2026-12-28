"""
analysis.py
===========
Агрегація та статистика і підписи схем.

Одиниця порівняння — траєкторія × ROI (медіана похибки по кадрах). FULL_ONLINE
порівнюється з B1/B2/B3 парним тестом Вілкоксона; 95 % ДІ — bootstrap по одиницях.
У режимі labels="uk" таблиці й графіки НЕ містять англомовних ідентифікаторів.
"""

import math
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

MAIN = "FULL_OFFLINE"
TABLE_SCHEMES = ("B1", "SIFT_CHAIN", "ECC_CHAIN", "B2", "B3", "FULL_ONLINE", "FULL_OFFLINE",
                 "FULL_ONLINE_LINES", "FULL_OFFLINE_LINES")
LINE_SCHEMES = ("FULL_ONLINE", "FULL_OFFLINE", "FULL_ONLINE_LINES", "FULL_OFFLINE_LINES")
BASELINES = tuple(s for s in TABLE_SCHEMES if s != MAIN)

LABELS_UK = {
    "B1": "послідовні гомографії (ознаки ОРБ)",
    "SIFT_CHAIN": "послідовні гомографії (ознаки СІФТ)",
    "ECC_CHAIN": "пряме вирівнювання за яскравістю",
    "B2": "ланцюжок ключових кадрів без повторних зв'язків",
    "B3": "повторна прив'язка до опорного кадру",
    "FULL_ONLINE": "граф із повторними зв'язками в реальному часі (локальне уточнення)",
    "FULL_OFFLINE": "граф із повторними зв'язками (запропонований метод)",
    "FULL_ONLINE_LINES": "граф із повторними зв'язками, точки й прямі (в реальному часі)",
    "FULL_OFFLINE_LINES": "граф із повторними зв'язками, точки й прямі",
    "FULL_ONLINE_LINES_IONLY": "граф, ключові кадри - лише базові кадри потоку (в реальному часі)",
    "FULL_OFFLINE_LINES_IONLY": "граф, ключові кадри - лише базові кадри потоку",
    "ORACLE": "контрольна перевірка еталоном",
    "S1": "повернення на опорний ракурс",
    "S2": "повернення до віддаленої зони",
    "S3": "повернення з іншим масштабом",
    "S4": "довжина відходу камери",
    "S5": "багаторазові проходи",
    "S6": "погіршення зображення",
    "STATIC": "нерухома камера",
}

COLS = {
    "id": {
        "scheme": "scheme", "median": "median err, px", "ci": "95% CI",
        "succ_iou": "success IoU>0.8", "succ_err": "success err<1% diag", "cov": "coverage",
        "n": "n units", "p": f"p vs {MAIN}", "fl": "false loop rate",
        "len": "trajectory length, frames",
        "title": "Scenario", "ylabel": "median corner error per unit, px",
        "curve_y": "corner error, px", "curve_x": "frame", "curve_title": "trajectory",
        "lines": "Line segments", "pairs": "median segment pairs", "used": "refined fraction",
        "ms": "mean ms per frame", "kf": "median keyframes",
    },
    "uk": {
        "scheme": "Схема", "median": "Медіана похибки, пкс", "ci": "95 % ДІ",
        "succ_iou": "Частка кадрів з перекриттям > 0,8",
        "succ_err": "Частка кадрів з похибкою < 1 % діагоналі", "cov": "Покриття",
        "n": "Кількість одиниць", "p": "p (порівняно із запропонованим методом)",
        "len": "довжина траєкторії, кадрів",
        "fl": "Частка хибних повторних зв'язків",
        "title": "Сценарій", "ylabel": "медіана похибки кутів зони, пкс",
        "curve_y": "похибка кутів зони, пкс", "curve_x": "номер кадру",
        "curve_title": "траєкторія",
        "lines": "Відрізки прямих", "pairs": "Медіана пар відрізків",
        "used": "Частка уточнених гомографій", "ms": "Середній час на кадр, мс",
        "kf": "Медіана ключових кадрів",
    },
}

ID_PATTERN = re.compile(r"CHAIN|SEQUENTIAL|RE-?ANCHOR|FULL|ORACLE|IoU|SIFT|ECC|ORB|\bS[1-6]\b|\bB[1-3]\b")


def label(key, mode):
    return LABELS_UK.get(key, key) if mode == "uk" else key


def _fmt(x, nd=2):
    return "—" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def _fmt_p(p):
    if p is None or not math.isfinite(p):
        return "—"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


# ---------------------------------------------------------------------------
# 6.1  Одиниці та тест Вілкоксона
# ---------------------------------------------------------------------------
def units(per_traj, scenario, scheme):
    u = per_traj[(per_traj.scenario == scenario) & (per_traj.scheme == scheme)]
    return u.set_index(["traj", "roi"])


def paired_wilcoxon(per_traj, scenario, a, b):
    ua = units(per_traj, scenario, a)["median_err_px"]
    ub = units(per_traj, scenario, b)["median_err_px"]
    j = pd.concat([ua, ub], axis=1, keys=["a", "b"]).dropna()
    if len(j) < 2 or np.allclose(j.a.values, j.b.values):
        return float("nan"), len(j)
    return float(wilcoxon(j.a.values, j.b.values).pvalue), len(j)


# ---------------------------------------------------------------------------
# 6.2  Bootstrap
# ---------------------------------------------------------------------------
def bootstrap(u, n_boot, rng):
    """u — DataFrame одиниць однієї схеми. Повертає точкові оцінки та 95 % ДІ."""
    med = u["median_err_px"].values
    n_eval = u["n_eval"].values.astype(float)
    s_iou = (u["success_iou"].values * n_eval)
    s_err = (u["success_err"].values * n_eval)
    n_valid = u["n_valid"].values.astype(float)
    m = len(u)

    def stats(idx):
        mm = med[idx]
        mm = mm[np.isfinite(mm)]
        ne = n_eval[idx].sum()
        return (np.median(mm) if len(mm) else np.nan,
                s_iou[idx].sum() / ne if ne else np.nan,
                s_err[idx].sum() / ne if ne else np.nan)

    point = stats(np.arange(m))
    boots = np.array([stats(rng.integers(0, m, m)) for _ in range(n_boot)])
    lo = np.nanpercentile(boots, 2.5, axis=0)
    hi = np.nanpercentile(boots, 97.5, axis=0)
    cov = n_valid.sum() / n_eval.sum() if n_eval.sum() else np.nan
    return point, lo, hi, cov


# ---------------------------------------------------------------------------
# 6.3  Таблиці
# ---------------------------------------------------------------------------
def false_loops(per_traj, scenario, scheme):
    u = per_traj[(per_traj.scenario == scenario) & (per_traj.scheme == scheme)]
    u = u.drop_duplicates("traj")
    nl = pd.to_numeric(u["n_loops"], errors="coerce").sum()
    nf = pd.to_numeric(u["n_false_loops"], errors="coerce").sum()
    return (nf / nl if nl else float("nan")), int(nl), int(nf)


def summarize(per_traj, cfg):
    rng = np.random.default_rng(12345)
    rows = []
    for scenario in sorted(per_traj.scenario.unique()):
        present = [s for s in TABLE_SCHEMES if s in set(per_traj.scheme)]
        for scheme in present:
            u = units(per_traj, scenario, scheme)
            if u.empty:
                continue
            (med, siou, serr), lo, hi, cov = bootstrap(u, cfg.n_bootstrap, rng)
            p, n_pair = (paired_wilcoxon(per_traj, scenario, MAIN, scheme)
                         if scheme in BASELINES and MAIN in present else (float("nan"), 0))
            fl, nl, nf = false_loops(per_traj, scenario, scheme)
            rows.append({
                "scenario": scenario, "scheme": scheme, "n_units": len(u),
                "median_err_px": med, "median_ci_lo": lo[0], "median_ci_hi": hi[0],
                "success_iou": siou, "success_iou_ci_lo": lo[1], "success_iou_ci_hi": hi[1],
                "success_err": serr, "success_err_ci_lo": lo[2], "success_err_ci_hi": hi[2],
                "coverage": cov, "p_vs_main": p, "n_pairs": n_pair,
                "n_loops": nl if scheme.startswith("FULL") else "",
                "false_loop_rate": fl if scheme.startswith("FULL") else "",
            })
    return pd.DataFrame(rows)


def lines_markdown(per_traj, scenario, mode):
    """Блок «прямі» для сценарію: пари відрізків, частка уточнень, час (лише якщо є схеми з прямими)."""
    c = COLS[mode]
    u = per_traj[(per_traj.scenario == scenario) & per_traj.scheme.isin(LINE_SCHEMES)]
    if not u.scheme.str.endswith("_LINES").any():
        return []
    u = u.drop_duplicates(["traj", "scheme"])
    out = [f"### {c['lines']}\n",
           f"| {c['scheme']} | {c['pairs']} | {c['used']} | {c['ms']} | {c['kf']} |",
           "|" + "---|" * 5]
    for s in LINE_SCHEMES:
        g = u[u.scheme == s]
        if g.empty:
            continue
        num = {k: pd.to_numeric(g.get(k), errors="coerce") for k in
               ("n_line_pairs_med", "line_used_frac", "n_keyframes", "total_ms", "n_frames")}
        lined = s.endswith("_LINES")
        out.append(f"| {label(s, mode)} | {_fmt(num['n_line_pairs_med'].median(), 1) if lined else '—'} | "
                   f"{_fmt(num['line_used_frac'].mean(), 3) if lined else '—'} | "
                   f"{_fmt((num['total_ms'] / num['n_frames']).mean(), 1)} | "
                   f"{_fmt(num['n_keyframes'].median(), 0)} |")
    return out + [""]


def summary_markdown(summary, mode, per_traj=None):
    c = COLS[mode]
    out = []
    for scenario, g in summary.groupby("scenario", sort=True):
        out.append(f"## {c['title']}: {label(scenario, mode)}\n")
        out.append(f"| {c['scheme']} | {c['median']} | {c['ci']} | {c['succ_iou']} | "
                   f"{c['succ_err']} | {c['cov']} | {c['n']} | {c['p']} | {c['fl']} |")
        out.append("|" + "---|" * 9)
        for _, r in g.iterrows():
            fl = r["false_loop_rate"]
            fl = _fmt(float(fl), 3) if fl != "" and fl is not None else "—"
            name = label(r["scheme"], mode)
            out.append(
                f"| {name} | {_fmt(r.median_err_px)} | [{_fmt(r.median_ci_lo)}; {_fmt(r.median_ci_hi)}] | "
                f"{_fmt(r.success_iou, 3)} [{_fmt(r.success_iou_ci_lo, 3)}; {_fmt(r.success_iou_ci_hi, 3)}] | "
                f"{_fmt(r.success_err, 3)} [{_fmt(r.success_err_ci_lo, 3)}; {_fmt(r.success_err_ci_hi, 3)}] | "
                f"{_fmt(r.coverage, 3)} | {int(r.n_units)} | {_fmt_p(r.p_vs_main)} | {fl} |")
        out.append("")
        if per_traj is not None:
            out += lines_markdown(per_traj, scenario, mode)
    text = "\n".join(out)
    if mode == "uk":
        text = text.replace(".", ",").replace("[—; —]", "—")
    return text


# ---------------------------------------------------------------------------
# 6.4  Графіки
# ---------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["font.family"] = "DejaVu Sans"
    return plt


def plot_boxplots(per_traj, out, mode):
    plt = _plt()
    c = COLS[mode]
    paths = []
    for scenario in sorted(per_traj.scenario.unique()):
        schemes = [s for s in TABLE_SCHEMES if s in set(per_traj.scheme)]
        data, names = [], []
        for s in schemes:
            v = units(per_traj, scenario, s)["median_err_px"].dropna().values
            if len(v):
                data.append(v)
                names.append(label(s, mode))
        if not data:
            continue
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.boxplot(data, vert=False, showfliers=True)
        ax.set_yticks(range(1, len(names) + 1))
        ax.set_yticklabels(names)
        ax.set_xscale("log")
        ax.set_xlabel(c["ylabel"])
        ax.set_title(f"{c['title']}: {label(scenario, mode)}")
        ax.grid(True, axis="x", alpha=0.3)
        fig.tight_layout()
        for ext in ("png", "svg"):
            p = os.path.join(out, f"box_{scenario}.{ext}")
            fig.savefig(p, dpi=150)
            paths.append(p)
        plt.close(fig)
    return paths


def plot_curves(per_frame, out, mode):
    plt = _plt()
    c = COLS[mode]
    paths = []
    for scenario in ("S1", "S2"):
        f = per_frame[(per_frame.scenario == scenario) & (per_frame.valid == 1)]
        if f.empty:
            continue
        traj = int(sorted(f.traj.unique())[0])
        f = f[(f.traj == traj) & (f.roi == 0)]
        fig, ax = plt.subplots(figsize=(8, 4))
        for s in TABLE_SCHEMES:
            g = f[f.scheme == s].sort_values("t")
            if not g.empty:
                ax.plot(g.t, g.corner_err_px, marker=".", ms=3, lw=1, label=label(s, mode))
        ax.set_yscale("log")
        ax.set_xlabel(c["curve_x"])
        ax.set_ylabel(c["curve_y"])
        ax.set_title(f"{label(scenario, mode)} — {c['curve_title']} {traj}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        for ext in ("png", "svg"):
            p = os.path.join(out, f"curve_{scenario}.{ext}")
            fig.savefig(p, dpi=150)
            paths.append(p)
        plt.close(fig)
    return paths


def plot_length_sweep(per_traj, out, mode, scenario="S4"):
    """S4: медіана похибки по одиницях від цільової довжини траєкторії."""
    plt = _plt()
    c = COLS[mode]
    u = per_traj[per_traj.scenario == scenario].copy()
    u["target_len"] = pd.to_numeric(u["target_len"], errors="coerce")
    u = u.dropna(subset=["target_len"])
    if u.empty:
        return []
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for s in TABLE_SCHEMES:
        g = u[u.scheme == s].groupby("target_len")["median_err_px"].median()
        if not g.empty:
            ax.plot(g.index, g.values, marker="o", lw=1.5, label=label(s, mode))
    ax.set_yscale("log")
    ax.set_xlabel(c["len"])
    ax.set_ylabel(c["ylabel"])
    ax.set_title(f"{c['title']}: {label(scenario, mode)}")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    paths = []
    for ext in ("png", "svg"):
        p = os.path.join(out, f"sweep_{scenario}.{ext}")
        fig.savefig(p, dpi=150)
        paths.append(p)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# 6.5  Перевірка українського режиму
# ---------------------------------------------------------------------------
def check_uk(paths):
    bad = []
    for p in paths:
        if not (p.endswith(".md") or p.endswith(".svg")):
            continue
        with open(p, encoding="utf-8") as f:
            txt = f.read()
        if p.endswith(".svg"):
            nodes = re.findall(r"<text[^>]*>(.*?)</text>", txt, re.S)
            txt = " ".join(re.sub(r"<[^>]+>", " ", n) for n in nodes)
        m = ID_PATTERN.findall(txt)
        if m:
            bad.append((os.path.basename(p), sorted(set(m))))
    if bad:
        raise RuntimeError(f"English identifiers in Ukrainian-labelled output: {bad}")


def run(out, cfg):
    per_traj = pd.read_csv(os.path.join(out, "per_traj.csv"))
    per_frame = pd.read_csv(os.path.join(out, "per_frame.csv"))
    summary = summarize(per_traj, cfg)
    summary.to_csv(os.path.join(out, "summary.csv"), index=False)
    paths = []
    for mode in ("id", "uk"):
        d = out if mode == cfg.labels else os.path.join(out, f"labels_{mode}")
        os.makedirs(d, exist_ok=True)
        md = os.path.join(d, "summary.md")
        with open(md, "w", encoding="utf-8") as f:
            f.write(summary_markdown(summary, mode, per_traj))
        figs = (plot_boxplots(per_traj, d, mode) + plot_curves(per_frame, d, mode)
                + plot_length_sweep(per_traj, d, mode))
        if mode == "uk":
            check_uk([md] + figs)
        paths += [md] + figs
    print(summary_markdown(summary, "id", per_traj))
    return summary
