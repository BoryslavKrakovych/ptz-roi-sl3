"""
schemes.py
==========
Порівнювані схеми. Канонічні ідентифікатори — лише в коді та CSV;
українські назви — в analysis.LABELS_UK.

  ORACLE       — еталонна H_t (контрольна перевірка протоколу)
  B1           — покадровий ланцюжок: t зіставляється з t-1, без keyframe і релокалізації
  B2           — FrontEnd без циклів і без local BA (keyframe + релокалізація)
  B3           — B2 + пряма прив'язка до кадру визначення ROI
  SIFT_CHAIN   — як B1, але ознаки SIFT (Lowe 2004)
  ECC_CHAIN    — послідовне пряме вирівнювання за яскравістю (Lucas–Kanade / ECC)
  FULL_ONLINE  — FrontEnd з циклами та local BA; поза кадру t фіксується одразу після
                 process(t) і більше не перераховується (причинний режим)
  FULL_OFFLINE — той самий граф після глобальної робастної оптимізації
                 (Гаусс–Ньютон, ядро Коші, нев'язка Log у SL(3)) по всьому відео
  FULL_ONLINE_LINES / FULL_OFFLINE_LINES — те саме, але FrontEnd(use_lines=True): точкову
                 гомографію уточнюють за точками й відрізками прямих (line_features)

Усі схеми, що зіставляють кадри, використовують FrontEnd з однаковими параметрами;
FrontEnd і PoseGraphSL3 лише викликаються, НЕ змінюються.
"""

import json
import os
import sys
import time

import cv2
import numpy as np

from .config import ROOT


from ptz_roi.backend.sl3_posegraph import PoseGraphSL3  # noqa: E402
from ptz_roi.frontend.frontend_tracker import FrontEnd, build_ground_mask  # noqa: E402

MATCH_PARAMS = ("ratio", "ransac_thr", "geom_min_inliers", "track_max_resid",
                "grid_cols", "grid_rows", "per_cell", "detect_scale")


# ---------------------------------------------------------------------------
# 3.1  Спільне
# ---------------------------------------------------------------------------
def make_frontend(graph, **mode_kwargs):
    """Єдина фабрика FrontEnd: дефолти конструктора + hud_boxes=None (HUD вирізано з текстури).
    SSPTZ_FEATURES=sift — ознаки SIFT замість ORB у всіх схемах прогону (порівняння ознак);
    disk — нейромережеві ознаки DISK і зіставлення LightGlue; orb1 — ORB, але одна точка дає щонайбільше одну пару. SSPTZ_FE — JSON з іншими порогами FrontEnd
    (підбір порогів); режим самої схеми має перевагу."""
    mode_kwargs = {**json.loads(os.environ.get("SSPTZ_FE") or "{}"), **mode_kwargs}
    feat = os.environ.get("SSPTZ_FEATURES", "orb")
    if feat == "disk":
        from .neural_frontend import NeuralFrontEnd
        return NeuralFrontEnd(graph, hud_boxes=None, verbose=False, **mode_kwargs)
    if feat != "orb":
        from .sift_frontend import OneToOneFrontEnd, SiftFrontEnd
        cls = {"sift": SiftFrontEnd, "orb1": OneToOneFrontEnd}[feat]
        return cls(graph, hud_boxes=None, verbose=False, **mode_kwargs)
    return FrontEnd(graph, hud_boxes=None, verbose=False, **mode_kwargs)


KF_PARAMS = ("kf_inlier_ratio", "kf_min_inliers", "kf_max_gap", "kf_min_parallax", "loop_min_inliers", "loop_gate_px", "kf_return", "loop_gate_max_inliers")


def frontend_params(fe):
    p = {k: getattr(fe, k) for k in MATCH_PARAMS}
    p["orb_nfeatures"] = fe.orb.getMaxFeatures()
    p["orb_nlevels"] = fe.orb.getNLevels()
    for k in KF_PARAMS:
        p[k] = getattr(fe, k)
    return p


FE_COUNTERS = ("n_line_pairs_med", "line_used_frac", "n_keyframes", "t_lines_ms", "t_refine_ms", "n_codec_kf")


def fe_counters(fe):
    """Лічильники FrontEnd після прогону: прямі (NaN/0 без use_lines) і кількість keyframes."""
    return {"n_line_pairs_med": float(np.median(fe.n_line_pairs)) if fe.n_line_pairs else float("nan"),
            "line_used_frac": fe.line_used / fe.line_calls if fe.line_calls else 0.0,
            "n_keyframes": len(fe.keyframes),
            "t_lines_ms": round(getattr(fe, "t_lines_ms", 0.0), 1),
            "t_refine_ms": round(getattr(fe, "t_refine_ms", 0.0), 1),
            "n_codec_kf": getattr(fe, "n_codec_kf", 0)}


class PoseRec:
    __slots__ = ("T", "source", "n_inliers", "ms")

    def __init__(self, T, source, n_inliers=None, ms=0.0):
        self.T = None if T is None else np.array(T, dtype=np.float64, copy=True)
        self.source = source
        self.n_inliers = n_inliers
        self.ms = ms


def _rel_from_poses(Tt, Td):
    if Tt is None or Td is None:
        return None
    try:
        return Tt @ np.linalg.inv(Td)
    except np.linalg.LinAlgError:
        return None


class Scheme:
    name = ""

    def __init__(self):
        self.poses = {}
        self.counters = {}

    def step(self, t, frame, H_t):
        raise NotImplementedError

    def rel(self, t, d):
        """Прогнозоване перетворення кадр d -> кадр t (або None)."""
        a, b = self.poses.get(t), self.poses.get(d)
        return _rel_from_poses(a.T if a else None, b.T if b else None)

    def source(self, t, d):
        r = self.poses.get(t)
        return r.source if r else "missing"


# ---------------------------------------------------------------------------
# 3.2  ORACLE
# ---------------------------------------------------------------------------
class Oracle(Scheme):
    name = "ORACLE"

    def step(self, t, frame, H_t):
        self.poses[t] = PoseRec(H_t, "oracle")


# ---------------------------------------------------------------------------
# 3.3  B1 — покадровий ланцюжок
# ---------------------------------------------------------------------------
class ChainB1(Scheme):
    name = "B1"

    def __init__(self):
        super().__init__()
        self.fe = make_frontend(PoseGraphSL3())      # лише _orb / _rel_homography; process НЕ викликається
        self.prev = None                              # (pts, des) кадру t-1
        self.counters = {"b1_failures": 0}

    def step(self, t, frame, H_t):
        t0 = time.perf_counter()
        pts, des = self.fe._orb(frame)
        if t == 0 or not self.poses:
            T, src, n = np.eye(3), "tracked", None
        else:
            T_prev = self.poses[t - 1].T
            res = None
            if pts is not None and self.prev is not None and self.prev[0] is not None:
                res = self.fe._rel_homography(pts, des, self.prev[0], self.prev[1])
            if res is not None and res[2] <= self.fe.track_max_resid:
                H_cur2prev, n, _, _ = res
                T, src = np.linalg.inv(H_cur2prev) @ T_prev, "tracked"
            else:
                T, src, n = T_prev, "held", None
                self.counters["b1_failures"] += 1
        self.prev = (pts, des)
        self.poses[t] = PoseRec(T, src, n, 1000 * (time.perf_counter() - t0))


# ---------------------------------------------------------------------------
# 3.4  B2 — ланцюжок ключових кадрів (без циклів, без local BA)
# ---------------------------------------------------------------------------
def _fe_step(fe, t, frame, codec_key=False):
    """process(t) + класифікація джерела пози. Повертає (T_t | None, source, ms)."""
    n_kf = len(fe.keyframes)
    prev_active = fe.active.idx if fe.active is not None else None
    t0 = time.perf_counter()
    fe.process(frame, t, codec_key)
    ms = 1000 * (time.perf_counter() - t0)
    rec = fe.frame_track.get(t)
    T = fe.frame_pose(t)
    if rec is None or rec[1] is None or T is None:
        return None, "missing", ms
    if len(fe.keyframes) > n_kf or rec[0] == prev_active or prev_active is None:
        return T, "tracked", ms
    return T, "relocalized", ms


class SequentialB2(Scheme):
    name = "B2"

    def __init__(self):
        super().__init__()
        self.fe = make_frontend(PoseGraphSL3(use_analytic=True), local_ba=False)
        self.fe.loop_min_inliers = 10 ** 9
        self.counters = {"b2_relocs": 0}

    def step(self, t, frame, H_t):
        T, src, ms = _fe_step(self.fe, t, frame)
        if src == "relocalized":
            self.counters["b2_relocs"] += 1
        self.poses[t] = PoseRec(T, src, None, ms)


# ---------------------------------------------------------------------------
# 3.5  B3 — повторна прив'язка до кадру визначення ROI (поверх B2)
# ---------------------------------------------------------------------------
class ReanchorB3(Scheme):
    name = "B3"

    def __init__(self, b2, d):
        super().__init__()
        self.b2 = b2
        self.d = d
        self.anchor = None
        self.direct = {}                             # t -> inv(H_cur->anchor)
        self.counters = {"b3_anchor_frames": 0, "b3_frames": 0}

    def step(self, t, frame, H_t):
        fe = self.b2.fe
        t0 = time.perf_counter()
        n = None
        if t == self.d:
            self.anchor = fe._orb(frame)
        elif t > self.d and self.anchor is not None and self.anchor[0] is not None:
            self.counters["b3_frames"] += 1
            pts, des = fe._orb(frame)
            res = None
            if pts is not None:
                res = fe._rel_homography(pts, des, self.anchor[0], self.anchor[1])
            if res is not None and res[1] >= fe.geom_min_inliers and res[2] <= fe.track_max_resid:
                self.direct[t] = np.linalg.inv(res[0])
                self.counters["b3_anchor_frames"] += 1
                n = int(res[1])
        b2rec = self.b2.poses[t]
        src = "anchor" if t in self.direct else b2rec.source
        self.poses[t] = PoseRec(b2rec.T, src, n, b2rec.ms + 1000 * (time.perf_counter() - t0))

    def rel(self, t, d):
        if d == self.d and t in self.direct:
            return self.direct[t]
        return self.b2.rel(t, d)


# ---------------------------------------------------------------------------
# 3.6 / 3.7  FULL_ONLINE — причинний знімок пози + журнал циклів
# ---------------------------------------------------------------------------
class FullOnline(Scheme):
    name = "FULL_ONLINE"

    def __init__(self, use_lines=False, trace_loops=False, line_mode="always", codec_ratio=None, codec_keys=None,
                 codec_only=False):
        super().__init__()
        kw = {"use_lines": use_lines}
        if line_mode != "always":
            kw["line_mode"] = line_mode
        if codec_ratio is not None:
            kw["kf_codec_ratio"] = codec_ratio       # базові кадри кодека -> додаткові кандидати в keyframe
        if codec_only:
            kw["kf_codec_only"] = True               # ключові кадри - лише базові кадри потоку
        self.codec_keys = codec_keys or set()
        self.fe = make_frontend(PoseGraphSL3(use_analytic=True), **kw)
        self.family = ("FULL_LINES_KF" if line_mode == "keyframes" else "FULL_LINES") if use_lines else "FULL"
        if trace_loops:
            self.fe.loop_trace = []                  # журнал кандидатів-циклів, рішення не змінює
        self.loops = []                              # (i_frame, j_frame, Z)
        self.counters = {"n_loops": 0}

    def step(self, t, frame, H_t):
        n_edges = len(self.fe.g.edges)
        T, src, ms = _fe_step(self.fe, t, frame, t in self.codec_keys)
        # знімок фіксується ТУТ і більше не перераховується; optimize_robust НЕ викликається
        self.poses[t] = PoseRec(T, src, None, ms)
        new = self.fe.g.edges[n_edges:]
        if any(e.is_loop for e in new):
            gid2frame = {kf.graph_id: kf.frame_no for kf in self.fe.keyframes}
            for e in new:
                if e.is_loop:
                    self.loops.append((gid2frame[e.i], gid2frame[e.j], e.Z.copy()))
                    self.counters["n_loops"] += 1


# ---------------------------------------------------------------------------
# 11.1  SIFT_CHAIN — послідовні гомографії на ознаках SIFT (Lowe 2004)
# ---------------------------------------------------------------------------
class ChainSIFT(Scheme):
    name = "SIFT_CHAIN"

    def __init__(self):
        super().__init__()
        self.fe = make_frontend(PoseGraphSL3())      # лише пороги зіставлення (ті самі, що в ORB-схемах)
        self.sift = cv2.SIFT_create(nfeatures=1500)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.prev = None
        self.counters = {"sift_failures": 0}

    def _features(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = self.sift.detectAndCompute(gray, build_ground_mask(frame))
        if des is None or len(kp) < 8:
            return None, None
        return np.array([k.pt for k in kp], np.float32), des

    def _rel(self, pa, da, pb, db):
        fe = self.fe
        raw = self.bf.knnMatch(da, db, k=2)
        good = [(m[0].queryIdx, m[0].trainIdx) for m in raw
                if len(m) == 2 and m[0].distance < fe.ratio * m[1].distance]
        if len(good) < fe.geom_min_inliers:
            return None
        src = np.array([pa[i] for i, _ in good], np.float32)
        dst = np.array([pb[j] for _, j in good], np.float32)
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, fe.ransac_thr)
        if H is None or inl is None:
            return None
        inl = inl.reshape(-1).astype(bool)
        if inl.sum() < fe.geom_min_inliers:
            return None
        if fe._median_resid(H, src[inl], dst[inl]) > fe.track_max_resid:
            return None
        return H, int(inl.sum())

    def step(self, t, frame, H_t):
        t0 = time.perf_counter()
        pts, des = self._features(frame)
        if t == 0 or not self.poses:
            T, src, n = np.eye(3), "tracked", None
        else:
            T_prev = self.poses[t - 1].T
            res = None
            if pts is not None and self.prev is not None and self.prev[0] is not None:
                res = self._rel(pts, des, self.prev[0], self.prev[1])
            if res is not None:
                T, src, n = np.linalg.inv(res[0]) @ T_prev, "tracked", res[1]
            else:
                T, src, n = T_prev, "held", None
                self.counters["sift_failures"] += 1
        self.prev = (pts, des)
        self.poses[t] = PoseRec(T, src, n, 1000 * (time.perf_counter() - t0))


# ---------------------------------------------------------------------------
# 11.2  ECC_CHAIN — пряме вирівнювання за яскравістю (Lucas–Kanade / ECC)
# ---------------------------------------------------------------------------
class ChainECC(Scheme):
    name = "ECC_CHAIN"
    LEVELS = (0.25, 0.5, 1.0)

    def __init__(self):
        super().__init__()
        self.prev = None                              # сірий кадр t-1 (float32)
        self.last_W = np.eye(3, dtype=np.float32)     # останній рух (теплий старт)
        self.crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5)
        self.counters = {"ecc_failures": 0}

    def _align(self, cur, prev):
        """W: координати cur -> координати prev (H_{t->t-1})."""
        W = self.last_W.copy()
        s0 = self.LEVELS[0]
        S = np.diag([s0, s0, 1.0]).astype(np.float32)
        W = S @ W @ np.linalg.inv(S)
        for i, s in enumerate(self.LEVELS):
            if i > 0:
                r = s / self.LEVELS[i - 1]
                R = np.diag([r, r, 1.0]).astype(np.float32)
                W = R @ W @ np.linalg.inv(R)
            a = cv2.resize(cur, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1 else cur
            b = cv2.resize(prev, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1 else prev
            _, W = cv2.findTransformECC(a, b, W.astype(np.float32), cv2.MOTION_HOMOGRAPHY,
                                        self.crit, None, 5)
        return W.astype(np.float64)

    @staticmethod
    def _sane(W, shape):
        h, w = shape
        c = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], np.float64).T
        q = W @ c
        if np.any(q[2] <= 0):
            return False
        shift = np.linalg.norm(q[:2] / q[2] - c[:2], axis=0)
        return bool(np.all(np.isfinite(shift)) and shift.max() < 0.5 * w)

    def step(self, t, frame, H_t):
        t0 = time.perf_counter()
        cur = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if t == 0 or not self.poses:
            T, src = np.eye(3), "tracked"
        else:
            T_prev = self.poses[t - 1].T
            try:
                W = self._align(cur, self.prev)
                ok = self._sane(W, cur.shape)
            except cv2.error:
                ok = False
            if ok:
                T, src = np.linalg.inv(W) @ T_prev, "tracked"
                self.last_W = W.astype(np.float32)
            else:
                T, src = T_prev, "held"
                self.last_W = np.eye(3, dtype=np.float32)
                self.counters["ecc_failures"] += 1
        self.prev = cur
        self.poses[t] = PoseRec(T, src, None, 1000 * (time.perf_counter() - t0))


# ---------------------------------------------------------------------------
# 11.3  FULL_OFFLINE — глобальна робастна оптимізація всього графа
# ---------------------------------------------------------------------------
class FullOffline(Scheme):
    name = "FULL_OFFLINE"

    def __init__(self, online):
        super().__init__()
        self.online = online
        self.loops = online.loops
        self.counters = {"n_loops": 0, "opt_ms": 0.0}

    def step(self, t, frame, H_t):
        pass                                          # усе робиться у finalize()

    def finalize(self):
        fe = self.online.fe
        t0 = time.perf_counter()
        if len(fe.g.poses) > 2:
            fe.g.optimize_robust(plain_iters=80, robust_schedule=(8.0, 5.0, 3.0),
                                 robust_iters=30, max_seconds=120.0)
        self.counters["opt_ms"] = 1000 * (time.perf_counter() - t0)
        self.counters["n_loops"] = self.online.counters["n_loops"]
        for k in FE_COUNTERS:
            self.counters[k] = self.online.counters[k]
        for t, rec in self.online.poses.items():
            T = fe.frame_pose(t)
            self.poses[t] = PoseRec(T, "optimized" if T is not None else "missing", None, rec.ms)


# ---------------------------------------------------------------------------
# Прогін однієї траєкторії
# ---------------------------------------------------------------------------
CODEC_RATIO = 0.7                                    # м'який поріг частки узгоджених точок на базовому кадрі
CODEC_MODES = {"CODEC30": "gop30", "CODECSC": "scenecut"}


def codec_modes_needed(names):
    return sorted({m for n in names for k, m in CODEC_MODES.items() if n.endswith("_LINES_" + k)})


def build_schemes(names, d, trace_loops=False, codec_keys=None):
    out = {}
    b2 = None
    for n in names:
        if n == "ORACLE":
            out[n] = Oracle()
        elif n == "B1":
            out[n] = ChainB1()
        elif n == "SIFT_CHAIN":
            out[n] = ChainSIFT()
        elif n == "ECC_CHAIN":
            out[n] = ChainECC()
        elif n in ("B2", "B3"):
            if b2 is None:
                b2 = SequentialB2()
            out["B2"] = b2
        elif n in ("FULL_ONLINE", "FULL_OFFLINE"):
            if "FULL_ONLINE" not in out and "_FULL" not in out:
                out["FULL_ONLINE" if "FULL_ONLINE" in names else "_FULL"] = FullOnline(
                    trace_loops=trace_loops)
        elif n in ("FULL_ONLINE_LINES", "FULL_OFFLINE_LINES"):
            if "FULL_ONLINE_LINES" not in out and "_FULL_LINES" not in out:
                out["FULL_ONLINE_LINES" if "FULL_ONLINE_LINES" in names else "_FULL_LINES"] = \
                    FullOnline(use_lines=True, trace_loops=trace_loops)
        elif n in ("FULL_ONLINE_LINES_KF", "FULL_OFFLINE_LINES_KF"):
            # прямі лише коли кадр стає ключовим (варіант для роботи в реальному часі)
            if "FULL_ONLINE_LINES_KF" not in out and "_FULL_LINES_KF" not in out:
                out["FULL_ONLINE_LINES_KF" if "FULL_ONLINE_LINES_KF" in names else "_FULL_LINES_KF"] = \
                    FullOnline(use_lines=True, trace_loops=trace_loops, line_mode="keyframes")
        elif any(n in (f"FULL_ONLINE_LINES_{k}", f"FULL_OFFLINE_LINES_{k}") for k in CODEC_MODES):
            k = n.rsplit("_", 1)[1]
            on, internal = f"FULL_ONLINE_LINES_{k}", f"_FULL_LINES_{k}"
            if on not in out and internal not in out:
                out[on if on in names else internal] = FullOnline(
                    use_lines=True, trace_loops=trace_loops, codec_ratio=CODEC_RATIO,
                    codec_keys=(codec_keys or {}).get(CODEC_MODES[k], set()))
        elif n in ("FULL_ONLINE_LINES_IONLY", "FULL_OFFLINE_LINES_IONLY"):
            if "FULL_ONLINE_LINES_IONLY" not in out and "_FULL_LINES_IONLY" not in out:
                out["FULL_ONLINE_LINES_IONLY" if "FULL_ONLINE_LINES_IONLY" in names else "_FULL_LINES_IONLY"] = \
                    FullOnline(use_lines=True, trace_loops=trace_loops, codec_only=True,
                               codec_keys=(codec_keys or {}).get("rtsp", set()))
        elif n in ("FULL_ONLINE_LINES_NOGATE", "FULL_OFFLINE_LINES_NOGATE"):
            if "FULL_ONLINE_LINES_NOGATE" not in out and "_FULL_LINES_NOGATE" not in out:
                fo = FullOnline(use_lines=True, trace_loops=trace_loops)
                fo.fe.loop_gate_px = 0.0                 # попередній метод: без перевірки слабких циклів
                fo.family = "FULL_LINES_NOGATE"
                out["FULL_ONLINE_LINES_NOGATE" if "FULL_ONLINE_LINES_NOGATE" in names else "_FULL_LINES_NOGATE"] = fo
        elif n in ("FULL_ONLINE_LINES_DEFER", "FULL_OFFLINE_LINES_DEFER"):
            if "FULL_ONLINE_LINES_DEFER" not in out and "_FULL_LINES_DEFER" not in out:
                fo = FullOnline(use_lines=True, trace_loops=trace_loops)
                fo.fe.loop_defer = True                  # неузгоджені цикли відкладаються, а не відкидаються
                fo.family = "FULL_LINES_DEFER"
                out["FULL_ONLINE_LINES_DEFER" if "FULL_ONLINE_LINES_DEFER" in names else "_FULL_LINES_DEFER"] = fo
        else:
            raise ValueError(f"unknown scheme {n}")
    if "B3" in names:
        out["B3"] = ReanchorB3(b2, d)
    if "B2" not in names:
        out.pop("B2", None)
        if b2 is not None:
            out["_B2"] = b2                           # внутрішній постачальник для B3
    if "FULL_OFFLINE" in names:
        out["FULL_OFFLINE"] = FullOffline(out.get("FULL_ONLINE") or out["_FULL"])
    if "FULL_OFFLINE_LINES" in names:
        out["FULL_OFFLINE_LINES"] = FullOffline(out.get("FULL_ONLINE_LINES") or out["_FULL_LINES"])
    if "FULL_OFFLINE_LINES_KF" in names:
        out["FULL_OFFLINE_LINES_KF"] = FullOffline(out.get("FULL_ONLINE_LINES_KF") or out["_FULL_LINES_KF"])
    for k in CODEC_MODES:
        if f"FULL_OFFLINE_LINES_{k}" in names:
            out[f"FULL_OFFLINE_LINES_{k}"] = FullOffline(out.get(f"FULL_ONLINE_LINES_{k}") or out[f"_FULL_LINES_{k}"])
    if "FULL_OFFLINE_LINES_IONLY" in names:
        out["FULL_OFFLINE_LINES_IONLY"] = FullOffline(out.get("FULL_ONLINE_LINES_IONLY") or out["_FULL_LINES_IONLY"])
    if "FULL_OFFLINE_LINES_NOGATE" in names:
        out["FULL_OFFLINE_LINES_NOGATE"] = FullOffline(out.get("FULL_ONLINE_LINES_NOGATE") or out["_FULL_LINES_NOGATE"])
    if "FULL_OFFLINE_LINES_DEFER" in names:
        out["FULL_OFFLINE_LINES_DEFER"] = FullOffline(out.get("FULL_ONLINE_LINES_DEFER") or out["_FULL_LINES_DEFER"])
    return out


def check_same_match_params(schemes):
    fes = [s.fe for s in schemes.values() if s is not None and hasattr(s, "fe")]
    # *_NOGATE навмисно відрізняється лише перевіркою циклів, B2 — вимкненим пошуком циклів
    gate = ("loop_gate_px", "loop_gate_max_inliers", "loop_min_inliers")
    ps = [{k: v for k, v in frontend_params(fe).items() if k not in gate} for fe in fes]
    for p in ps[1:]:
        if p != ps[0]:
            raise RuntimeError(f"front-end params differ: {ps[0]} vs {p}")
    return ps[0] if ps else {}


ORDER = ("ORACLE", "B1", "SIFT_CHAIN", "ECC_CHAIN", "_B2", "B2", "B3", "_FULL", "FULL_ONLINE",
         "FULL_OFFLINE", "_FULL_LINES", "FULL_ONLINE_LINES", "FULL_OFFLINE_LINES",
         "_FULL_LINES_KF", "FULL_ONLINE_LINES_KF", "FULL_OFFLINE_LINES_KF",
         "_FULL_LINES_CODEC30", "FULL_ONLINE_LINES_CODEC30", "FULL_OFFLINE_LINES_CODEC30",
         "_FULL_LINES_CODECSC", "FULL_ONLINE_LINES_CODECSC", "FULL_OFFLINE_LINES_CODECSC",
         "_FULL_LINES_IONLY", "FULL_ONLINE_LINES_IONLY", "FULL_OFFLINE_LINES_IONLY",
         "_FULL_LINES_NOGATE", "FULL_ONLINE_LINES_NOGATE", "FULL_OFFLINE_LINES_NOGATE",
         "_FULL_LINES_DEFER", "FULL_ONLINE_LINES_DEFER", "FULL_OFFLINE_LINES_DEFER")


def run_case(case, frames_iter, names, kf_params=None, trace_loops=False, codec_keys=None):
    """Один рендер кожного кадру -> усі схеми. Повертає dict name -> Scheme.
    kf_params: {назва з KF_PARAMS: значення}; None-значення — дефолт FrontEnd."""
    schemes = build_schemes(names, case.d, trace_loops, codec_keys)
    for k, v in (kf_params or {}).items():
        if v is None:
            continue
        for s in schemes.values():
            # схема без циклів (B2) лишає вимкнений пошук циклів
            if hasattr(s, "fe") and not (k == "loop_min_inliers" and s.fe.loop_min_inliers >= 10 ** 9):
                setattr(s.fe, k, v)
    params = check_same_match_params(schemes)
    order = [n for n in ORDER if n in schemes]
    for t, frame, H_t in frames_iter:
        for n in order:
            schemes[n].step(t, frame, H_t)
    for s in schemes.values():
        if isinstance(s, (SequentialB2, FullOnline)):
            s.counters.update(fe_counters(s.fe))     # до finalize: граф ще не оптимізовано
    for n in ("FULL_OFFLINE", "FULL_OFFLINE_LINES", "FULL_OFFLINE_LINES_KF",
              "FULL_OFFLINE_LINES_CODEC30", "FULL_OFFLINE_LINES_CODECSC", "FULL_OFFLINE_LINES_IONLY",
              "FULL_OFFLINE_LINES_NOGATE", "FULL_OFFLINE_LINES_DEFER"):
        if n in schemes:
            schemes[n].finalize()                    # після того, як онлайн-знімки вже зроблено
    schemes.pop("_B2", None)
    schemes.pop("_FULL", None)
    schemes.pop("_FULL_LINES", None)
    schemes.pop("_FULL_LINES_KF", None)
    schemes.pop("_FULL_LINES_CODEC30", None)
    schemes.pop("_FULL_LINES_CODECSC", None)
    schemes.pop("_FULL_LINES_IONLY", None)
    schemes.pop("_FULL_LINES_NOGATE", None)
    schemes.pop("_FULL_LINES_DEFER", None)
    return schemes, params
