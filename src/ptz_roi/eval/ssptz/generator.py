"""
generator.py
============
Віртуальна PTZ-камера поверх реальних кадрів нерухомого відрізка відео.

Еталон кадру t:  H_t = K_out(z_t) · R(pan_t, tilt_t) · K_src^-1   (піксель джерела -> піксель
віртуального кадру). Для камери, що обертається навколо оптичного центру, це точне
перетворення для всіх точок сцени, тому H_t — точний еталон без ручної розмітки.

Кадр t рендериться з джерельного кадру s0 + src_step·t (ping-pong у межах відрізка), тож рухомі
авто, шум сенсора та стиск — справжні, а геометрія відома.
"""

import json
import math
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

from .metrics import visible_fraction, project

SRC_SIZE = (1920, 1080)
SCENARIO_INDEX = {"STATIC": 0, "S1": 1, "S2": 2, "S3": 3, "S4": 4, "S5": 5, "S6": 6}
S4_LENGTHS = (60, 120, 200, 300, 450)


# ---------------------------------------------------------------------------
# 2.1  Інтринсики та гомографія віртуальної камери
# ---------------------------------------------------------------------------
def K_src(cfg):
    W, H = SRC_SIZE
    f = (W / 2.0) / math.tan(math.radians(cfg.src_hfov_deg) / 2.0)
    return np.array([[f, 0, (W - 1) / 2.0], [0, f, (H - 1) / 2.0], [0, 0, 1]], np.float64)


def K_out(zoom, cfg):
    W, _ = SRC_SIZE
    ow, oh = cfg.out_size
    f = zoom * K_src(cfg)[0, 0] * (ow / W)
    return np.array([[f, 0, (ow - 1) / 2.0], [0, f, (oh - 1) / 2.0], [0, 0, 1]], np.float64)


def rotation(pan_deg, tilt_deg):
    p, t = math.radians(pan_deg), math.radians(tilt_deg)
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
    return Rx @ Ry


def H_of(pan, tilt, zoom, cfg):
    """Піксель джерела -> піксель віртуального кадру."""
    return K_out(zoom, cfg) @ rotation(pan, tilt) @ np.linalg.inv(K_src(cfg))


# ---------------------------------------------------------------------------
# 2.2  Валідна текстура та покриття
# ---------------------------------------------------------------------------
def hud_box_px(cfg):
    W, H = SRC_SIZE
    x1, y1, x2, y2 = cfg.hud_box_rel
    return int(W * x1), int(H * y1), int(W * x2), int(H * y2)


def texture_valid_mask(cfg):
    W, H = SRC_SIZE
    m = np.full((H, W), 255, np.uint8)
    x1, y1, x2, y2 = hud_box_px(cfg)
    m[y1:y2, x1:x2] = 0
    return m


def _out_grid(cfg, nx=32, ny=18):
    ow, oh = cfg.out_size
    xs = (np.arange(nx) + 0.5) * ow / nx - 0.5
    ys = (np.arange(ny) + 0.5) * oh / ny - 0.5
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)])


def _to_src(H, pts_h):
    q = np.linalg.inv(H) @ pts_h
    w = q[2]
    ok = w > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        x, y = q[0] / w, q[1] / w
    return x, y, ok


def cover_fraction(H, cfg):
    """Частка пікселів виходу, прообраз яких лежить у валідній текстурі (поза HUD)."""
    W, Hs = SRC_SIZE
    x, y, ok = _to_src(H, _out_grid(cfg))
    inside = ok & (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= Hs - 1)
    hx1, hy1, hx2, hy2 = hud_box_px(cfg)
    hud = (x >= hx1) & (x < hx2) & (y >= hy1) & (y < hy2)
    return float(np.mean(inside & ~hud))


def corners_inside_source(H, cfg):
    """Усі 4 кути виходу мапляться всередину джерела (гарантія: без чорних країв)."""
    W, Hs = SRC_SIZE
    ow, oh = cfg.out_size
    c = np.array([[-0.5, -0.5, 1], [ow - 0.5, -0.5, 1], [ow - 0.5, oh - 0.5, 1], [-0.5, oh - 0.5, 1]]).T
    x, y, ok = _to_src(H, c)
    return bool(np.all(ok) and np.all((x >= 0) & (x <= W - 1) & (y >= 0) & (y <= Hs - 1)))


def view_center_y_rel(H, cfg):
    ow, oh = cfg.out_size
    x, y, _ = _to_src(H, np.array([[(ow - 1) / 2.0], [(oh - 1) / 2.0], [1.0]]))
    return float(y[0] / SRC_SIZE[1])


def pose_feasible(pan, tilt, zoom, cfg, min_center_y=0.4):
    if zoom > cfg.zoom_max + 1e-9 or zoom < cfg.zoom_min - 1e-9:
        return False
    H = H_of(pan, tilt, zoom, cfg)
    return (corners_inside_source(H, cfg) and cover_fraction(H, cfg) >= cfg.min_texture_cover
            and view_center_y_rel(H, cfg) >= min_center_y)


# ---------------------------------------------------------------------------
# 2.3  Траєкторії
# ---------------------------------------------------------------------------
@dataclass
class Trajectory:
    pan: np.ndarray
    tilt: np.ndarray
    zoom: np.ndarray
    events: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.pan)

    def H(self, t, cfg):
        return H_of(self.pan[t], self.tilt[t], self.zoom[t], cfg)

    def all_H(self, cfg):
        return [self.H(t, cfg) for t in range(len(self))]


def _seg_frames(a, b, cfg):
    """Кількість кадрів сегмента a -> b за обмежень швидкості."""
    p0, t0, z0 = a
    p1, t1, z1 = b
    d_ang = max(abs(p1 - p0), abs(t1 - t0))
    d_logz = abs(math.log(z1) - math.log(z0))
    # зсув зображення в пікселях при найбільшому zoom сегмента («пропорційна швидкість» PTZ)
    d_px = math.radians(d_ang) * K_out(max(z0, z1), cfg)[0, 0]
    # smoothstep має пікову похідну 1.5 -> ділимо на ліміт з цим запасом
    return max(2, math.ceil(max(1.5 * d_ang / cfg.max_deg_per_frame,
                                1.5 * d_px / cfg.max_px_per_frame,
                                1.5 * d_logz / cfg.max_logzoom_per_frame)))


class _Builder:
    def __init__(self, cfg, start):
        self.cfg = cfg
        self.poses = [tuple(start)]

    @property
    def last(self):
        return self.poses[-1]

    def dwell(self, n):
        self.poses.extend([self.last] * int(n))

    def move_to(self, target):
        cfg = self.cfg
        p0, t0, z0 = self.last
        p1, t1, z1 = target
        n = _seg_frames(self.last, target, cfg)
        for k in range(1, n + 1):
            s = k / n
            s = s * s * (3 - 2 * s)
            self.poses.append((p0 + (p1 - p0) * s, t0 + (t1 - t0) * s,
                               math.exp(math.log(z0) + (math.log(z1) - math.log(z0)) * s)))

    def index(self):
        return len(self.poses) - 1

    def build(self, events):
        a = np.array(self.poses, np.float64)
        return Trajectory(a[:, 0].copy(), a[:, 1].copy(), a[:, 2].copy(), events)


def _sample_pose(rng, cfg, zoom_range, pan_range=(-20, 20), tilt_range=(-15, 15), tries=4000):
    for _ in range(tries):
        z = rng.uniform(*zoom_range)
        p = rng.uniform(*pan_range)
        t = rng.uniform(*tilt_range)
        if pose_feasible(p, t, z, cfg):
            return (p, t, z)
    raise RuntimeError(f"no feasible pose in zoom={zoom_range} pan={pan_range} tilt={tilt_range}")


def _far_pose(rng, cfg, ref, min_deg, zoom_range, **kw):
    for _ in range(200):
        q = _sample_pose(rng, cfg, zoom_range, **kw)
        if max(abs(q[0] - ref[0]), abs(q[1] - ref[1])) >= min_deg:
            return q
    raise RuntimeError("no far pose")


def _dwell(rng, cfg):
    return int(rng.integers(cfg.dwell_frames[0], cfg.dwell_frames[1] + 1))


def _excursion(b, rng, cfg, prev, z_rng, min_n, until_len):
    """Не менше min_n проміжних точок; далі — нові точки, доки довжина < until_len."""
    k = 0
    while k < min_n or len(b.poses) < until_len:
        w = _far_pose(rng, cfg, prev, 6.0, z_rng)
        b.move_to(w)
        b.dwell(_dwell(rng, cfg))
        prev = w
        k += 1
    return prev


def _n_waypoints(rng, cfg):
    return int(rng.integers(cfg.excursion_waypoints[0], cfg.excursion_waypoints[1] + 1))


def _traj_s1(rng, cfg):
    z_rng = (1.5, cfg.zoom_max)
    P0 = _sample_pose(rng, cfg, z_rng)
    b = _Builder(cfg, P0)
    b.dwell(_dwell(rng, cfg))
    _excursion(b, rng, cfg, P0, z_rng, _n_waypoints(rng, cfg), cfg.min_traj_len)
    b.move_to(P0)
    ret = b.index()
    b.dwell(10)
    return b.build({"d": 0, "return": ret})


def _traj_s2(rng, cfg):
    """
    P0 — вузький вид (великий zoom) з одного боку; зона B — широкий вид біля центру.
    ROI задається при першому візиті в B (кадр d); повторний візит — іншим шляхом і з
    zoom ×2–3 відносно d.
    """
    z_hi = (1.5, cfg.zoom_max)
    B = _sample_pose(rng, cfg, (cfg.zoom_min, 1.6))
    for _ in range(200):
        P0 = _sample_pose(rng, cfg, (2.5, cfg.zoom_max))
        if abs(P0[0] - B[0]) >= 12.0:
            break
    else:
        raise RuntimeError("zone B too close to P0")
    b = _Builder(cfg, P0)
    b.dwell(_dwell(rng, cfg))
    n = _n_waypoints(rng, cfg)
    w1 = _excursion(b, rng, cfg, P0, z_hi, n // 2, 0)
    b.move_to(B)
    d = b.index()
    b.dwell(8)
    _excursion(b, rng, cfg, B, z_hi, n - n // 2, cfg.min_traj_len - 60)
    b.move_to(P0)
    b.dwell(_dwell(rng, cfg))
    for _ in range(200):
        w2 = _sample_pose(rng, cfg, z_hi)
        if abs(w2[1] - w1[1]) >= 4.0:
            break
    else:
        raise RuntimeError("no distinct second path")
    b.move_to(w2)
    ratio = rng.uniform(2.0, min(3.0, cfg.zoom_max / B[2]))
    b.move_to((B[0], B[1], B[2] * ratio))
    rev = b.index()
    b.dwell(10)
    return b.build({"d": d, "revisit": rev, "zoom_ratio": float(ratio)})


def _traj_s3(rng, cfg):
    z0 = rng.uniform(cfg.zoom_min, 1.33)
    P0 = _sample_pose(rng, cfg, (z0, z0), pan_range=(-4, 4), tilt_range=(-3, 3))
    b = _Builder(cfg, P0)
    b.dwell(_dwell(rng, cfg))
    _excursion(b, rng, cfg, P0, (1.5, cfg.zoom_max), _n_waypoints(rng, cfg), cfg.min_traj_len - 40)
    ratio = rng.uniform(2.5, cfg.zoom_max / z0)
    b.move_to((P0[0], P0[1], z0 * ratio))
    ret = b.index()
    b.dwell(10)
    return b.build({"d": 0, "return": ret, "zoom_ratio": float(ratio)})


def _traj_s4(rng, cfg, target_len):
    """Як S1, але відхід закінчується, щойно разом із поверненням довжина досягне target_len."""
    z_rng = (1.5, cfg.zoom_max)
    P0 = _sample_pose(rng, cfg, z_rng)
    b = _Builder(cfg, P0)
    b.dwell(_dwell(rng, cfg))
    prev = P0
    while True:
        w = _far_pose(rng, cfg, prev, 6.0, z_rng)
        b.move_to(w)
        b.dwell(_dwell(rng, cfg))
        prev = w
        if len(b.poses) + _seg_frames(prev, P0, cfg) + 10 >= target_len:
            break
    b.move_to(P0)
    ret = b.index()
    b.dwell(10)
    return b.build({"d": 0, "return": ret, "target_len": int(target_len)})


def _traj_s5(rng, cfg):
    """3 проходи через ті самі опорні ракурси P0, A, B у випадковому порядку."""
    z_rng = (1.5, cfg.zoom_max)
    P0 = _sample_pose(rng, cfg, z_rng)
    A = _far_pose(rng, cfg, P0, 8.0, z_rng)
    for _ in range(200):
        B = _far_pose(rng, cfg, P0, 8.0, z_rng)
        if max(abs(B[0] - A[0]), abs(B[1] - A[1])) >= 8.0:
            break
    else:
        raise RuntimeError("no third anchor view")
    b = _Builder(cfg, P0)
    b.dwell(_dwell(rng, cfg))
    n_pass = 3
    visits = []
    for _ in range(n_pass):
        for k in rng.permutation(3):
            target = (P0, A, B)[k]
            b.move_to(_sample_pose(rng, cfg, z_rng))
            b.move_to(target)
            visits.append((int(k), b.index()))
            b.dwell(_dwell(rng, cfg))
    b.move_to(P0)
    ret = b.index()
    b.dwell(10)
    return b.build({"d": 0, "return": ret, "n_pass": n_pass, "visits": visits})


def base_kind(scenario, traj_id):
    """S6 — траєкторії S1 (парні id) і S2 (непарні) з посиленими погіршеннями."""
    if scenario == "S6":
        return "S1" if traj_id % 2 == 0 else "S2"
    return scenario


def _make(scenario, rng, cfg, traj_id):
    kind = base_kind(scenario, traj_id)
    if kind == "S4":
        return _traj_s4(rng, cfg, S4_LENGTHS[traj_id % len(S4_LENGTHS)])
    return {"S1": _traj_s1, "S2": _traj_s2, "S3": _traj_s3, "S5": _traj_s5}[kind](rng, cfg)


def trajectory_feasible(traj, cfg):
    return all(corners_inside_source(traj.H(t, cfg), cfg)
               and cover_fraction(traj.H(t, cfg), cfg) >= cfg.min_texture_cover
               for t in range(len(traj)))


def make_trajectory(scenario, rng, cfg, max_tries=50, traj_id=0):
    last_err = None
    min_len = (S4_LENGTHS[traj_id % len(S4_LENGTHS)] if base_kind(scenario, traj_id) == "S4"
               else cfg.min_traj_len)
    for _ in range(max_tries):
        try:
            traj = _make(scenario, rng, cfg, traj_id)
        except RuntimeError as e:
            last_err = e
            continue
        if len(traj) < min_len:
            last_err = RuntimeError(f"trajectory too short ({len(traj)})")
            continue
        if trajectory_feasible(traj, cfg):
            return traj
        last_err = RuntimeError("trajectory leaves texture")
    raise RuntimeError(f"cannot build {scenario} trajectory: {last_err}")


def static_trajectory(n, cfg, pose=(0.0, 0.0, 1.6)):
    """Нерухома камера: H_t однакова для всіх t (відносне H_t·H_d^-1 = I)."""
    a = np.array([pose] * int(n), np.float64)
    return Trajectory(a[:, 0].copy(), a[:, 1].copy(), a[:, 2].copy(), {"d": 0})


# ---------------------------------------------------------------------------
# 2.4  Джерельні кадри та рендер
# ---------------------------------------------------------------------------
class SourceFrames:
    """
    Кадри static_range з кроком src_step у memmap-кеші (спільний для процесів через
    page cache). HUD зафарбовується inpaint'ом один раз при створенні кешу.
    """

    def __init__(self, cfg):
        s0, s1 = cfg.static_range
        self.idx = list(range(s0, s1 + 1, cfg.src_step))
        W, H = SRC_SIZE
        cache_dir = (cfg.path(cfg.cache_dir) if cfg.cache_dir
                     else os.path.join(cfg.path(cfg.results_dir), "_cache"))
        os.makedirs(cache_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(cfg.source_video))[0]
        base = os.path.join(cache_dir, f"{stem}_{s0}_{s1}_{cfg.src_step}")
        shape = (len(self.idx), H, W, 3)
        if not os.path.exists(base + ".json"):
            self._build(cfg, base + ".u8", shape)
            with open(base + ".json", "w") as f:
                json.dump({"shape": shape, "frames": self.idx}, f)
        self.frames = np.memmap(base + ".u8", dtype=np.uint8, mode="r", shape=shape)

    def _build(self, cfg, path, shape):
        cap = cv2.VideoCapture(cfg.path(cfg.source_video))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open {cfg.source_video}")
        mm = np.memmap(path, dtype=np.uint8, mode="w+", shape=shape)
        x1, y1, x2, y2 = hud_box_px(cfg)
        pad = 12
        cap.set(cv2.CAP_PROP_POS_FRAMES, self.idx[0])
        want = set(self.idx)
        k = 0
        fno = self.idx[0]
        while k < len(self.idx):
            ok, fr = cap.read()
            if not ok:
                raise RuntimeError(f"cannot read frame {fno}")
            if fno in want:
                if fr.shape[1] != SRC_SIZE[0] or fr.shape[0] != SRC_SIZE[1]:
                    raise RuntimeError(f"unexpected source size {fr.shape}")
                ya, xa = max(0, y1 - pad), max(0, x1 - pad)
                crop = fr[ya:, xa:].copy()
                m = np.zeros(crop.shape[:2], np.uint8)
                m[y1 - ya:y2 - ya, x1 - xa:x2 - xa] = 255
                fr[ya:, xa:] = cv2.inpaint(crop, m, 5, cv2.INPAINT_TELEA)
                mm[k] = fr
                k += 1
            fno += 1
        mm.flush()
        cap.release()

    def __len__(self):
        return len(self.idx)

    def index_for(self, t):
        n = len(self.idx)
        period = 2 * (n - 1)
        i = t % period
        return i if i < n else period - i

    def frame_for(self, t):
        return self.frames[self.index_for(t)]


def render(src, t, H, cfg):
    """
    Рендер з 2× суперсемплінгом: warp у сітку 2·out_size, потім INTER_AREA до out_size.
    A мапить піксель виходу u у центр його 2×2 блоку (2u + 0.5), тож геометрія точно = H.
    """
    ow, oh = cfg.out_size
    A = np.array([[2.0, 0, 0.5], [0, 2.0, 0.5], [0, 0, 1]])
    big = cv2.warpPerspective(np.asarray(src.frame_for(t)), A @ H, (2 * ow, 2 * oh),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return cv2.resize(big, (ow, oh), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# 2.5  ROI
# ---------------------------------------------------------------------------
def _random_quad(rng, cfg):
    ow, oh = cfg.out_size
    for _ in range(100):
        cx = rng.uniform(0.15 * ow, 0.85 * ow)
        cy = rng.uniform(0.15 * oh, 0.85 * oh)
        w = rng.uniform(60, 140)
        h = rng.uniform(30, 70)
        base = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
        q = base + rng.uniform(-0.15 * h, 0.15 * h, size=(4, 2)) + [cx, cy]
        if cv2.isContourConvex(q.astype(np.float32).reshape(-1, 1, 2)):
            return q
    raise RuntimeError("cannot build convex quad")


def gt_roi(roi_d, t, d, H_all):
    return project(H_all[t] @ np.linalg.inv(H_all[d]), roi_d)


def make_rois(traj, scenario, rng, cfg, H_all=None, min_eval_frames=5):
    H_all = traj.all_H(cfg) if H_all is None else H_all
    d = int(traj.events["d"])
    rois = []
    for _ in range(cfg.n_rois):
        for _ in range(200):
            q = _random_quad(rng, cfg)
            if scenario == "S2":
                g0 = gt_roi(q, 0, d, H_all)
                if g0 is not None and visible_fraction(g0, cfg.out_size) >= cfg.min_visible_frac:
                    continue
            if scenario in ("S2", "S3"):
                gl = gt_roi(q, len(traj) - 1, d, H_all)
                if gl is None or visible_fraction(gl, cfg.out_size) < cfg.min_visible_frac:
                    continue
            n_eval = 0
            for t in range(d + 1, len(traj)):
                g = gt_roi(q, t, d, H_all)
                if g is not None and visible_fraction(g, cfg.out_size) >= cfg.min_visible_frac:
                    n_eval += 1
            if n_eval >= min_eval_frames:
                rois.append(q)
                break
        else:
            raise RuntimeError(f"cannot place ROI for {scenario}")
    return d, rois


# ---------------------------------------------------------------------------
# 2.6  Детермінована послідовність
# ---------------------------------------------------------------------------
@dataclass
class Case:
    scenario: str
    traj_id: int
    traj: Trajectory
    H_all: list
    d: int
    rois: list


def case_rng(cfg, scenario, traj_id):
    return np.random.default_rng([cfg.seed, SCENARIO_INDEX[scenario], traj_id])


def build_case(scenario, traj_id, cfg, max_tries=20):
    rng = case_rng(cfg, scenario, traj_id)
    if scenario == "STATIC":
        traj = static_trajectory(cfg.static_len, cfg)
        H_all = traj.all_H(cfg)
        d, rois = make_rois(traj, "STATIC", rng, cfg, H_all)
        return Case(scenario, traj_id, traj, H_all, d, rois)
    last = None
    for _ in range(max_tries):
        traj = make_trajectory(scenario, rng, cfg, traj_id=traj_id)
        H_all = traj.all_H(cfg)
        try:
            d, rois = make_rois(traj, base_kind(scenario, traj_id), rng, cfg, H_all)
        except RuntimeError as e:
            last = e
            continue
        return Case(scenario, traj_id, traj, H_all, d, rois)
    raise RuntimeError(f"cannot build case {scenario}/{traj_id}: {last}")


def iter_frames(case, src, cfg):
    from .degrade import degrade
    for t in range(len(case.traj)):
        fr = render(src, t, case.H_all[t], cfg)
        if cfg.degrade:
            fr = degrade(fr, t, case, cfg)
        yield t, fr, case.H_all[t]


def iter_sequence(scenario, traj_id, cfg, src=None):
    src = SourceFrames(cfg) if src is None else src
    case = build_case(scenario, traj_id, cfg)
    yield from iter_frames(case, src, cfg)
