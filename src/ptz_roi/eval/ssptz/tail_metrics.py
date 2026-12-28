"""
tail_metrics.py
===============
Хвостові метрики: частка кадрів з похибкою кутів зони > thr_px по сценаріях
і об'єднана медіана. Агрегація — по кадрах (valid == 1), без усереднення по траєкторіях.
Лише стандартна бібліотека, щоб запускалося без pandas.

  python -m ptz_roi.eval.ssptz.tail_metrics <run_dir>/per_frame.csv
"""

import csv
import statistics
import sys
from collections import defaultdict

# Той самий порядок, що й TABLE_SCHEMES в analysis.py (імпорт тягне pandas/scipy).
TABLE_SCHEMES = ("B1", "SIFT_CHAIN", "ECC_CHAIN", "B2", "B3", "FULL_ONLINE", "FULL_OFFLINE")
SCENARIOS = ("S1", "S2", "S3", "S4", "S5", "S6")

LABELS_SLIDE = {
    "B1": "Послідовні гомографії (ознаки ORB)",
    "SIFT_CHAIN": "Послідовні гомографії (ознаки SIFT)",
    "ECC_CHAIN": "Пряме вирівнювання за яскравістю",
    "B2": "Ключові кадри без повторних зв'язків",
    "B3": "Пряма прив'язка до кадру із зоною",
    "FULL_ONLINE": "Граф у реальному часі (локальне уточнення)",
    "FULL_OFFLINE": "Граф із повторними зв'язками",
}


def tail_table(per_frame_csv, thr_px=5.0):
    err = defaultdict(list)
    with open(per_frame_csv, newline="") as f:
        for r in csv.DictReader(f):
            if r["valid"] == "1" and r["scheme"] in TABLE_SCHEMES:
                err[(r["scheme"], r["scenario"])].append(float(r["corner_err_px"]))

    def frac(a):
        return 100.0 * sum(x > thr_px for x in a) / len(a)

    out = {}
    for s in TABLE_SCHEMES:
        pooled = [x for c in SCENARIOS for x in err[(s, c)]]
        out[s] = {
            "frac": {c: frac(err[(s, c)]) for c in SCENARIOS},
            "frac_all": frac(pooled),
            "median_all": statistics.median(pooled),
        }
    return out


def main(argv):
    t = tail_table(argv[1], float(argv[2]) if len(argv) > 2 else 5.0)
    best = {c: min(t[s]["frac"][c] for s in TABLE_SCHEMES) for c in SCENARIOS}

    print("| Схема | " + " | ".join(SCENARIOS) + " | усі | медіана, px |")
    print("|---" * (len(SCENARIOS) + 3) + "|")
    for s in TABLE_SCHEMES:
        row = [f"{t[s]['frac'][c]:.1f}" for c in SCENARIOS]
        print(f"| {s} | " + " | ".join(row) + f" | {t[s]['frac_all']:.1f} | {t[s]['median_all']:.2f} |")

    print()
    for s in TABLE_SCHEMES:
        cells = []
        for c in SCENARIOS:
            v = f"{t[s]['frac'][c]:.1f}"
            cells.append(rf"\textbf{{{v}}}" if t[s]["frac"][c] == best[c] else v)
        print(f"{LABELS_SLIDE[s]} & " + " & ".join(cells) + f" & {t[s]['median_all']:.2f} \\\\")


if __name__ == "__main__":
    main(sys.argv)
