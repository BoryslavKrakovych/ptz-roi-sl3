"""
frontend_tracker.py
===================
Front-end PTZ-ROI (adaptive geometric validity / keyframe thresholds): з відеопотоку будує опорні кадри (keyframes)
та ВІДНОСНІ ребра Z_ij для графа поз на SL(3).

Конвеєр на кадр:
  1. маска ЗЕМЛІ (HSV: прибрати небо/зелень) + опційно вирізати HUD/об'єкти;
  2. ORB по фону;
  3. зіставлення з активним keyframe -> відносна гомографія + RANSAC + гейт похибки;
  4. рішення про новий keyframe (мало inliers / великий паралакс / N кадрів);
  5. при створенні keyframe — пошук ЦИКЛІВ (loop closure) проти попередніх keyframes
     (поки що повний перебір + геометрична верифікація; DBoW — наступний крок).

Виходи:
  * keyframes: ORB+дескриптори+(індекс пози у графі);
  * ребра одометрії (сусідні keyframes) та ребра-цикли -> у PoseGraphSL3;
  * для КОЖНОГО кадру кешуємо (індекс активного keyframe, H_frame->activeKF),
    щоб після оптимізації відновити позу кадру й перенести ROI без повторних обчислень.

Конвенції гомографій узгоджені з бекендом:
  поза H_i: світова площина -> зображення кадру i;
  ребро (i, j, Z): Z мапить зображення_i -> зображення_j;  прогноз P_ij = H_j · H_i^{-1}.
"""

import collections
import queue
import threading
import time

import numpy as np
import cv2

from ptz_roi.frontend.line_features import detect_segments, match_segments, refine_homography

# покомпонентний шум ребра (sl(3)) і відповідні інформаційні матриці (як у демо бекенду)
SIGMA_ODO = np.array([0.6, 0.6, 9e-4, 9e-4, 9e-4, 9e-4, 9e-7, 9e-7])
OMEGA_ODO = np.diag(1.0 / SIGMA_ODO**2)
OMEGA_LOOP = np.diag(1.0 / (SIGMA_ODO * 0.6)**2)   # цикли трохи «жорсткіші»


def build_ground_mask(frame_bgr, sky_v=170, v_min=20,
                      green_h=(25, 95), green_s=35, hud_boxes=None):
    """Маска площини землі: прибрати небо (яскраве), зелень (дерева/трава), HUD."""
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (H >= green_h[0]) & (H <= green_h[1]) & (S > green_s)
    mask = ((V < sky_v) & (V > v_min) & (~green)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    if hud_boxes:
        for (x1, y1, x2, y2) in hud_boxes:
            cv2.rectangle(mask, (int(x1), int(y1)), (int(x2), int(y2)), 0, -1)
    return mask


def normalize_sl3(H):
    d = np.linalg.det(H)
    if abs(d) < 1e-300:
        raise ValueError("singular homography")
    return H / np.sign(d) / (abs(d) ** (1.0 / 3.0))


class Keyframe:
    __slots__ = ("idx", "kp", "des", "graph_id", "frame_no", "sig", "segs")

    def __init__(self, idx, kp, des, graph_id, frame_no, segs=None):
        self.idx = idx              # порядковий у списку keyframes
        self.kp = kp                # Nx2 float32
        self.des = des              # NxD uint8
        self.graph_id = graph_id    # індекс пози у PoseGraphSL3
        self.frame_no = frame_no
        self.segs = segs            # Mx4 відрізки прямих (лише при use_lines)


class FrontEnd:
    """
    Будує карту keyframes і ребра для графа поз. Викликати process(frame, graph)
    щокадрово; наприкінці graph містить усі пози й ребра, готові до optimize().
    """

    def __init__(self, graph,
                 n_features=1500, n_levels=12,
                 ratio=0.75, ransac_thr=3.0,
                 geom_min_inliers=25, track_max_resid=4.0,
                 kf_inlier_ratio=0.55, kf_min_inliers=40,
                 kf_max_gap=20, kf_min_parallax=18.0,
                 loop_min_inliers=45, loop_max_resid=4.0,
                 loop_skip_recent=6, loop_max_candidates=8,
                 hud_boxes=None, verbose=True,
                 local_ba=True, ba_window=6, ba_iters=8, ba_every=3, ba_async=False,
                 kf_async=False,
                 detect_scale=1.0,
                 use_lines=False, line_min_len=30.0, line_max_segs=200,
                 line_min_pairs=6, line_weight=1.0, line_mode="always",
                 kf_codec_ratio=None, kf_codec_only=False, loop_gate_px=10.0,
                 kf_return=False, loop_gate_max_inliers=80, loop_defer=False):
        self.g = graph
        self.orb = cv2.ORB_create(nfeatures=n_features, scaleFactor=1.2,
                                  nlevels=n_levels, edgeThreshold=31, fastThreshold=10)
        # рівномірний розподіл фіч по сітці (бореться з поганою обумовленістю гомографії)
        self.grid_cols = 8
        self.grid_rows = 6
        self.per_cell = max(4, n_features // (self.grid_cols * self.grid_rows))
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.ratio = ratio
        self.ransac_thr = ransac_thr
        # Separate geometric-validity threshold from the keyframe trigger.
        # 25 <= n_in < 40: accept H, but create a new keyframe immediately.
        self.geom_min_inliers = geom_min_inliers
        self.track_max_resid = track_max_resid
        self.kf_inlier_ratio = kf_inlier_ratio
        self.kf_min_inliers = kf_min_inliers
        self.kf_max_gap = kf_max_gap
        self.kf_min_parallax = kf_min_parallax
        # базовий (I-) кадр потоку -> додатковий кандидат у keyframe за м'якшого порогу; None = вимкнено
        self.kf_codec_ratio = kf_codec_ratio
        self._codec_pending = False
        self.n_codec_kf = 0
        # True: ключовим стає лише базовий кадр потоку, власні критерії вставки вимкнено
        self.kf_codec_only = kf_codec_only
        self.loop_min_inliers = loop_min_inliers
        self.loop_max_resid = loop_max_resid
        self.loop_skip_recent = loop_skip_recent
        self.loop_max_candidates = loop_max_candidates
        # перевірка узгодженості циклу з поточним станом графа: середня відстань кутів кадру між
        # перенесенням за виміряним Z і за прогнозом графа, пкс; 0 — вимкнено
        self.loop_gate_px = loop_gate_px
        # перевіряти лише слабкі цикли (менше за цю кількість узгоджених точок); 0 — усі
        self.loop_gate_max_inliers = loop_gate_max_inliers
        self.img_wh = None
        self.n_loops_gated = 0
        # неузгоджений з графом цикл не відкидати, а відкласти: зміщеним може бути сам граф.
        # Відкладені цикли приймають разом, якщо вони узгоджені між собою
        self.loop_defer = loop_defer
        self.loop_defer_min = 3         # найменша кількість узгоджених між собою циклів
        self._deferred = []             # (i, j, Z, запис журналу або None)
        self.n_loops_deferred_ok = 0
        # ключовий кадр при поверненні: камера знову дивиться на ділянку давнього ключового кадру,
        # з яким активний ключовий кадр ще не має повторного зв'язку -> новий ключовий кадр і пошук циклів
        self.kf_return = kf_return
        self.n_kf_return = 0
        self.hud_boxes = hud_boxes
        self.verbose = verbose
        self.local_ba = local_ba
        self.ba_window = ba_window
        self.ba_iters = ba_iters
        self.ba_every = ba_every
        # уточнення вікна у фоновому потоці: кадри не чекають на нього,
        # результат підставляється на першому кадрі після завершення
        self.ba_async = ba_async
        self._ba_thread = None
        self._ba_result = None
        self._ba_pending = False
        # ключові кадри у фоновому потоці: прямі, уточнення ребра і повторні зв'язки
        # рахуються по черзі в окремому потоці; кадр одразу отримує вершину за точками
        self.kf_async = kf_async
        self._kf_queue = None
        self._kf_done = collections.deque()
        self._kf_thread = None
        self._kf_inflight = 0
        self.kf_lag_frames = []
        self._tls = threading.local()
        self.ba_skipped = 0             # відкладено, бо попереднє ще триває
        self.ba_lag_frames = []         # скільки кадрів минуло до підстановки результату
        self.frame_ms = []              # повний час обробки кожного кадру
        self.detect_scale = detect_scale
        # прямі як другий тип відповідностей (уточнення H після RANSAC за точками)
        self.use_lines = use_lines
        self.line_min_len = line_min_len
        self.line_max_segs = line_max_segs
        self.line_min_pairs = line_min_pairs
        self.line_weight = line_weight
        # "always" — прямі на кожному кадрі; "keyframes" — лише коли кадр стає ключовим
        # (уточнення ребра до попереднього ключового кадру і перевірка повторних зв'язків)
        self.line_mode = line_mode
        self.t_lines_ms = 0.0           # час пошуку відрізків
        self.t_refine_ms = 0.0          # час зіставлення відрізків і уточнення H
        self.n_line_pairs = []          # кількість пар відрізків на кожен виклик
        self.loop_trace = None          # list -> журнал кандидатів-циклів (лише для оцінювання)
        self.line_used = 0              # скільки разів уточнену H прийнято
        self.line_calls = 0
        self.t_orb_ms = 0.0
        self.t_track_ms = 0.0
        self.t_reloc_ms = 0.0
        self.n_reloc = 0
        self.t_loop_ms = 0.0
        self.t_ba_ms = 0.0
        self.n_ba = 0
        self.ba_win_sizes = []

        self.keyframes = []
        self.active = None              # активний keyframe
        self.frames_since_kf = 0
        # кеш для рендера: frame_no -> (active_kf_idx, H_frame2active 3x3)
        self.frame_track = {}
        self.n_loops = 0
        self.frame_count = 0

    # --- ORB по масці землі ---
    def _orb(self, frame):
        if self.detect_scale != 1.0:
            small = cv2.resize(frame, None, fx=self.detect_scale, fy=self.detect_scale,
                               interpolation=cv2.INTER_AREA)
        else:
            small = frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mask = build_ground_mask(small, hud_boxes=(
            [(int(x1*self.detect_scale), int(y1*self.detect_scale),
              int(x2*self.detect_scale), int(y2*self.detect_scale))
             for (x1, y1, x2, y2) in self.hud_boxes] if self.hud_boxes else None))
        kp = self.orb.detect(gray, mask)
        if kp is None or len(kp) < 8:
            return None, None
        # --- рівномірний відбір по сітці: у кожній комірці лишаємо найсильніші ---
        h, w = gray.shape[:2]
        self.img_wh = (w, h)
        cw = w / self.grid_cols
        ch = h / self.grid_rows
        buckets = {}
        for k in kp:
            cx = min(int(k.pt[0] / cw), self.grid_cols - 1)
            cy = min(int(k.pt[1] / ch), self.grid_rows - 1)
            buckets.setdefault((cx, cy), []).append(k)
        kept = []
        for cell, items in buckets.items():
            items.sort(key=lambda kp_: kp_.response, reverse=True)
            kept.extend(items[:self.per_cell])
        if len(kept) < 8:
            kept = kp
        kp2, des = self.orb.compute(gray, kept)
        if des is None or len(kp2) < 8:
            return None, None
        pts = np.array([k.pt for k in kp2], dtype=np.float32)
        if self.detect_scale != 1.0:
            pts = pts / self.detect_scale      # назад у координати повного кадру
        return pts, des

    # --- відрізки прямих по тій самій масці землі ---
    def _lines(self, frame):
        _t0 = time.perf_counter()
        if self.detect_scale != 1.0:
            small = cv2.resize(frame, None, fx=self.detect_scale, fy=self.detect_scale,
                               interpolation=cv2.INTER_AREA)
        else:
            small = frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mask = build_ground_mask(small, hud_boxes=(
            [(int(x1*self.detect_scale), int(y1*self.detect_scale),
              int(x2*self.detect_scale), int(y2*self.detect_scale))
             for (x1, y1, x2, y2) in self.hud_boxes] if self.hud_boxes else None))
        segs = detect_segments(gray, mask, min_len=self.line_min_len * self.detect_scale,
                               max_segs=self.line_max_segs)
        self.t_lines_ms += 1000 * (time.perf_counter() - _t0)
        if self.detect_scale != 1.0:
            segs = segs / self.detect_scale    # назад у координати повного кадру
        return segs

    def _match(self, des_a, des_b):
        if des_a is None or des_b is None or len(des_a) < 2 or len(des_b) < 2:
            return []
        if threading.current_thread() is threading.main_thread():
            bf = self.bf
        else:   # об'єкти OpenCV не потокобезпечні -> окремий для фонового потоку
            bf = getattr(self._tls, "bf", None)
            if bf is None:
                bf = self._tls.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        raw = bf.knnMatch(des_a, des_b, k=2)
        good = []
        for m in raw:
            if len(m) == 2 and m[0].distance < self.ratio * m[1].distance:
                good.append((m[0].queryIdx, m[0].trainIdx))
        return good

    @staticmethod
    def _median_resid(H, src, dst):
        sh = np.hstack([src, np.ones((len(src), 1), np.float32)])
        pr = (H @ sh.T).T
        w = pr[:, 2:3]; w[w == 0] = 1e-9
        pr = pr[:, :2] / w
        return float(np.median(np.linalg.norm(pr - dst, axis=1)))

    def _rel_homography(self, pts_a, des_a, pts_b, des_b, segs_a=None, segs_b=None):
        """Гомографія A->B (та inliers). Повертає (H_a2b, n_inliers, resid) або None.
        При use_lines точкову H уточнюють за точками й прямими (лише якщо пар достатньо
        і медіанна похибка точок не перевищує track_max_resid)."""
        good = self._match(des_a, des_b)
        if len(good) < self.geom_min_inliers:
            return None
        src = np.array([pts_a[i] for i, _ in good], dtype=np.float32)
        dst = np.array([pts_b[j] for _, j in good], dtype=np.float32)
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, self.ransac_thr)
        if H is None or inl is None:
            return None
        inl = inl.reshape(-1).astype(bool)
        n = int(inl.sum())
        if n < self.geom_min_inliers:
            return None
        resid = self._median_resid(H, src[inl], dst[inl])
        if self.use_lines and segs_a is not None and segs_b is not None:
            self.line_calls += 1
            _t0 = time.perf_counter()
            pairs = match_segments(segs_a, segs_b, H)
            self.n_line_pairs.append(len(pairs))
            if len(pairs) >= self.line_min_pairs:
                Hr = refine_homography(H, src[inl], dst[inl], segs_a, segs_b, pairs,
                                       line_weight=self.line_weight)
                resid_r = self._median_resid(Hr, src[inl], dst[inl])
                if resid_r <= self.track_max_resid:
                    H, resid = Hr, resid_r
                    self.line_used += 1
            self.t_refine_ms += 1000 * (time.perf_counter() - _t0)
        return normalize_sl3(H), n, resid, src[inl]

    def _add_keyframe(self, pts, des, graph_id, frame_no, segs=None):
        kf = Keyframe(len(self.keyframes), pts, des, graph_id, frame_no, segs)
        # дешева «сигнатура» кадру для швидкого відсіву кандидатів циклів:
        # гістограма середніх бітів ORB-дескрипторів (32 байти -> 256 біт -> 32-вимірний)
        if des is not None and len(des) > 0:
            bits = np.unpackbits(des, axis=1).mean(axis=0)        # 256
            sig = bits.reshape(32, 8).mean(axis=1)                # 32-вимірний підпис
        else:
            sig = np.zeros(32, dtype=np.float64)
        kf.sig = sig.astype(np.float32)
        self.keyframes.append(kf)
        return kf

    def _loop_consistent(self, i, j, Z, n=None):
        """Цикл i -> j узгоджений з графом, якщо кути кадру i, перенесені виміряним Z і прогнозом
        графа P_ij = H_j H_i^{-1}, розходяться в середньому не більше ніж на loop_gate_px пікселів."""
        if self.loop_gate_px <= 0 or self.img_wh is None:
            return True
        if self.loop_gate_max_inliers > 0 and n is not None and n >= self.loop_gate_max_inliers:
            return True
        if self._corner_dist(Z, self._graph_rel(i, j)) <= self.loop_gate_px:
            return True
        self.n_loops_gated += 1
        return False

    def _graph_rel(self, i, j):
        """Прогноз графа P_ij = H_j H_i^{-1}: зображення i -> зображення j."""
        return self.g.poses[j] @ np.linalg.inv(self.g.poses[i])

    def _corner_dist(self, A, B):
        """Середня відстань між кутами кадру, перенесеними гомографіями A і B, пкс."""
        w, h = self.img_wh
        c = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], dtype=np.float64).T
        a, b = A @ c, B @ c
        return np.linalg.norm(a[:2] / a[2] - b[:2] / b[2], axis=0).mean()

    def _accept_deferred(self):
        """Перегляд відкладених циклів після появи нового ключового кадру. Цикл приймають, якщо:
        1) граф тим часом уточнено і цикл уже узгоджений з ним; або
        2) він належить до групи щонайменше з loop_defer_min циклів від двох чи більше нових ключових
           кадрів, узгоджених між собою. Цикл (i2, j2) прогнозує цикл (i1, j1) через відносні пози
           P_{j2 j1} Z_2 P_{i1 i2}: спільний зсув нової ділянки щодо давньої на них не впливає.
        Розглядають лише цикли від останніх ba_window ключових кадрів: давніші вікно уточнення не охоплює."""
        newest = len(self.g.poses) - 1
        self._deferred = [d for d in self._deferred if d[1] > newest - self.ba_window]
        ok = [k for k, (i, j, Z, _) in enumerate(self._deferred)
              if self._corner_dist(Z, self._graph_rel(i, j)) <= self.loop_gate_px]
        best = []
        for i1, j1, Z1, _ in self._deferred:
            group = [k for k, (i2, j2, Z2, _) in enumerate(self._deferred)
                     if self._corner_dist(Z1, self._graph_rel(j2, j1) @ Z2 @ self._graph_rel(i1, i2))
                     <= self.loop_gate_px]
            if len(group) > len(best) and len({self._deferred[k][1] for k in group}) >= 2:
                best = group
        if len(best) >= self.loop_defer_min:
            ok = sorted(set(ok) | set(best))
        for k in ok:
            i, j, Z, rec = self._deferred[k]
            self.g.add_edge(i, j, Z, omega=OMEGA_LOOP, is_loop=True)
            self.n_loops += 1
            self.n_loops_deferred_ok += 1
            if rec is not None:
                rec["stage"] = "deferred_ok"
        taken = set(ok)
        self._deferred = [d for k, d in enumerate(self._deferred) if k not in taken]

    def _return_view(self, H_cur2act):
        """Чи повертається камера до давнього ключового кадру, ще не зв'язаного з активним циклом:
        центр поточного кадру за прогнозом графа потрапляє в центральну половину його зображення."""
        if self.img_wh is None:
            return False
        w, h = self.img_wh
        H_w2cur = np.linalg.inv(H_cur2act) @ self.g.poses[self.active.graph_id]
        c = np.linalg.inv(H_w2cur) @ np.array([w / 2, h / 2, 1.0])
        for kf in self.keyframes[:max(self.active.idx - self.loop_skip_recent, 0)]:
            p = self.g.poses[kf.graph_id] @ c
            if abs(p[2]) < 1e-12:
                continue
            x, y = p[0] / p[2], p[1] / p[2]
            if not (0.25 * w <= x <= 0.75 * w and 0.25 * h <= y <= 0.75 * h):
                continue
            pair = {kf.graph_id, self.active.graph_id}
            if any(e.is_loop and {e.i, e.j} == pair for e in self.g.edges):
                continue
            return True
        return False

    def _detect_loops(self, new_kf, pts, des, segs=None, sink=None):
        """
        Швидкий відсів кандидатів за сигнатурою (косинусна близькість), потім ДОРОГЕ
        дескрипторне зіставлення лише для top-N кандидатів. Так уникаємо O(K²) важких матчів.
        """
        prior = [kf for kf in self.keyframes[:new_kf.idx]
                 if new_kf.idx - kf.idx > self.loop_skip_recent]
        rec = None
        if self.loop_trace is not None:
            rec = {"new_frame": new_kf.frame_no, "ranked": [], "cands": []}
            self.loop_trace.append(rec)
        if not prior:
            return
        # близькість сигнатур
        s = new_kf.sig
        sims = []
        for kf in prior:
            d = float(np.dot(s, kf.sig) /
                      (np.linalg.norm(s) * np.linalg.norm(kf.sig) + 1e-9))
            sims.append((d, kf))
        sims.sort(key=lambda t: -t[0])
        cand = [kf for _, kf in sims[:self.loop_max_candidates]]
        if rec is not None:
            rec["ranked"] = [(kf.frame_no, d) for d, kf in sims]
        for rank, kf in enumerate(cand):
            c = None
            if rec is not None:
                c = {"old_frame": kf.frame_no, "rank": rank, "sim": sims[rank][0],
                     "stage": "no_match", "n_inliers": None, "resid": None}
                rec["cands"].append(c)
            res = self._rel_homography(pts, des, kf.kp, kf.des, segs, kf.segs)  # new -> old
            if res is None:
                continue
            H_new2old, n, resid, _ = res
            if c is not None:
                c.update(n_inliers=int(n), resid=float(resid),
                         stage="few_inliers" if n < self.loop_min_inliers
                         else "high_resid" if resid > self.loop_max_resid else "accepted")
            if n < self.loop_min_inliers or resid > self.loop_max_resid:
                continue
            Z = normalize_sl3(np.linalg.inv(H_new2old))
            if sink is not None:
                sink.append((kf.graph_id, new_kf.graph_id, Z, n))
                continue
            if not self._loop_consistent(kf.graph_id, new_kf.graph_id, Z, n):
                if c is not None:
                    c["stage"] = "gated"
                if self.loop_defer:
                    self._deferred.append((kf.graph_id, new_kf.graph_id, Z, c))
                continue
            self.g.add_edge(kf.graph_id, new_kf.graph_id, Z,
                            omega=OMEGA_LOOP, is_loop=True)
            self.n_loops += 1
            if self.verbose:
                print(f"  [LOOP] kf{new_kf.idx}(f{new_kf.frame_no}) <-> "
                      f"kf{kf.idx}(f{kf.frame_no})  inliers={n} resid={resid:.2f}")
        if self.loop_defer and sink is None and self._deferred:
            self._accept_deferred()

    def _relocalize(self, pts, des, segs=None):
        """
        Шукає БУДЬ-ЯКИЙ keyframe, до якого поточний кадр добре прив'язується
        (відсів за сигнатурою -> геометрична перевірка). Повертає (kf, H_cur2kf)
        або None. Використовується для відновлення після зриву трекінгу.
        """
        if des is None or not self.keyframes:
            return None
        bits = np.unpackbits(des, axis=1).mean(axis=0)
        sig = bits.reshape(32, 8).mean(axis=1).astype(np.float32)
        sims = []
        for kf in self.keyframes:
            d = float(np.dot(sig, kf.sig) /
                      (np.linalg.norm(sig) * np.linalg.norm(kf.sig) + 1e-9))
            sims.append((d, kf))
        sims.sort(key=lambda t: -t[0])
        best = None; best_n = 0
        for _, kf in sims[:max(self.loop_max_candidates, 12)]:
            res = self._rel_homography(pts, des, kf.kp, kf.des, segs, kf.segs)
            if res is None:
                continue
            H_cur2kf, n, resid, _ = res
            if resid > self.track_max_resid:
                continue
            if n > best_n:
                best = (kf, H_cur2kf); best_n = n
        return best

    def process(self, frame, frame_no=None, codec_key=False):
        _t0 = time.perf_counter()
        self._apply_ba_result()
        self._process(frame, frame_no, codec_key)
        self.frame_ms.append(1000 * (time.perf_counter() - _t0))

    def finish(self):
        """Дочекатися фонового уточнення вікна (і відкладеного) і підставити результат."""
        while self._kf_inflight > 0:
            if self._kf_done:
                self._apply_kf_done()
            else:
                time.sleep(0.002)
        while self._ba_thread is not None or self._ba_pending:
            if self._ba_thread is not None:
                self._ba_thread.join()
            self._apply_ba_result()

    def _run_ba_async(self, win):
        snap = [P.copy() for P in self.g.poses]
        g2 = type(self.g)(use_analytic=self.g.use_analytic)
        g2.poses = snap
        g2.edges = [e for e in self.g.edges if e.i in win or e.j in win]
        g2.fixed = set(self.g.fixed)
        ref = len(snap) - 1
        start = self.frame_count

        def work():
            _t0 = time.perf_counter()
            try:
                g2.optimize_local(win, iters=self.ba_iters, lm_lambda=1e-2)
                res = {i: g2.poses[i] for i in win}
            except Exception as ex:
                if self.verbose:
                    print("  [BA] local BA skipped:", ex)
                res = {}
            self.t_ba_ms += 1000 * (time.perf_counter() - _t0)
            self._ba_result = (res, ref, snap[ref].copy(), start)

        self._ba_thread = threading.Thread(target=work, daemon=True)
        self._ba_thread.start()

    def _maybe_local_ba(self, n_kf):
        # --- ІНКРЕМЕНТАЛЬНИЙ LOCAL BA ---
        # уточнюємо вікно останніх keyframes (+ ті, що звʼязані з ними циклами),
        # фіксуючи решту карти. Швидко й тримає дрейф під контролем у міру росту.
        if not (self.local_ba and len(self.g.poses) > 2 and n_kf % self.ba_every == 0):
            return
        win = self._ba_window_set()
        if self.ba_async:
            if self._ba_thread is not None:
                # попереднє ще триває -> запустити одразу після нього зі свіжим вікном
                self._ba_pending = True
                self.ba_skipped += 1
            else:
                self.n_ba += 1
                self.ba_win_sizes.append(len(win))
                self._run_ba_async(win)
        else:
            _t0 = time.perf_counter()
            try:
                self.g.optimize_local(win, iters=self.ba_iters, lm_lambda=1e-2)
            except Exception as ex:
                if self.verbose:
                    print("  [BA] local BA skipped:", ex)
            self.t_ba_ms += 1000 * (time.perf_counter() - _t0)
            self.n_ba += 1
            self.ba_win_sizes.append(len(win))

    # --- ключові кадри у фоновому потоці ---
    def _submit_kf_job(self, frame, pts, des, new_kf, prev_kf, edge_idx):
        if self._kf_thread is None:
            self._kf_queue = queue.Queue()
            self._kf_thread = threading.Thread(target=self._kf_worker, daemon=True)
            self._kf_thread.start()
        self._kf_inflight += 1
        self._kf_queue.put((frame, pts, des, new_kf, prev_kf, edge_idx, self.frame_count))

    def _kf_worker(self):
        while True:
            job = self._kf_queue.get()
            if job is None:
                return
            frame, pts, des, new_kf, prev_kf, edge_idx, start = job
            _t0 = time.perf_counter()
            Z_ref = None
            segs = None
            if self.use_lines and self.line_mode == "keyframes":
                segs = self._lines(frame)
                new_kf.segs = segs          # потрібні наступній задачі (як prev_kf.segs)
                res2 = self._rel_homography(pts, des, prev_kf.kp, prev_kf.des, segs, prev_kf.segs)
                if res2 is not None and res2[2] <= self.track_max_resid:
                    Z_ref = normalize_sl3(np.linalg.inv(res2[0]))
            loops = []
            self._detect_loops(new_kf, pts, des, segs, sink=loops)
            self.t_loop_ms += 1000 * (time.perf_counter() - _t0)
            self._kf_done.append((new_kf, prev_kf, edge_idx, Z_ref, loops, start))

    def _apply_kf_done(self):
        while self._kf_done:
            new_kf, prev_kf, edge_idx, Z_ref, loops, start = self._kf_done.popleft()
            self._kf_inflight -= 1
            if Z_ref is not None:
                self.g.edges[edge_idx].Z = Z_ref
                g = new_kf.graph_id
                old = self.g.poses[g]
                new = normalize_sl3(Z_ref @ self.g.poses[prev_kf.graph_id])
                D = np.linalg.inv(old) @ new
                self.g.poses[g] = new
                # пози, додані пізніше, ланцюгом залежать від старої пози g
                for p in range(g + 1, len(self.g.poses)):
                    self.g.poses[p] = normalize_sl3(self.g.poses[p] @ D)
            for i, j, Z, n in loops:
                if not self._loop_consistent(i, j, Z, n):
                    if self.loop_defer:
                        self._deferred.append((i, j, Z, None))
                    continue
                self.g.add_edge(i, j, Z, omega=OMEGA_LOOP, is_loop=True)
                self.n_loops += 1
            if self.loop_defer and self._deferred:
                self._accept_deferred()
            self.kf_lag_frames.append(self.frame_count - start)
            self._maybe_local_ba(new_kf.idx + 1)

    def _ba_window_set(self):
        win = set()
        for kf in self.keyframes[-self.ba_window:]:
            win.add(kf.graph_id)
        # додати у вікно сусідів за ребрами-циклами (щоб цикл «стягувався»)
        for e in self.g.edges:
            if e.is_loop and (e.i in win or e.j in win):
                win.add(e.i); win.add(e.j)
        return win

    def _apply_ba_result(self):
        self._apply_ba_done()
        if self.kf_async:
            self._apply_kf_done()
        if self._ba_pending and self._ba_thread is None:
            self._ba_pending = False
            win = self._ba_window_set()
            self.n_ba += 1
            self.ba_win_sizes.append(len(win))
            self._run_ba_async(win)

    def _apply_ba_done(self):
        if self._ba_result is None:
            return
        res, ref, H_ref_old, start = self._ba_result
        self._ba_result = None
        self._ba_thread = None
        if not res:
            return
        for i, H in res.items():
            self.g.poses[i] = H
        # пози, додані поки йшло уточнення, ланцюгом залежать від старої пози ref
        if ref in res:
            D = np.linalg.inv(H_ref_old) @ res[ref]
            for p in range(ref + 1, len(self.g.poses)):
                self.g.poses[p] = normalize_sl3(self.g.poses[p] @ D)
        self.ba_lag_frames.append(self.frame_count - start)

    def _process(self, frame, frame_no=None, codec_key=False):
        if codec_key:
            self._codec_pending = True
        if frame_no is None:
            frame_no = self.frame_count
        self.frame_count += 1
        _t0 = time.perf_counter()
        pts, des = self._orb(frame)
        self.t_orb_ms += 1000 * (time.perf_counter() - _t0)
        lines_now = self.use_lines and des is not None and (self.line_mode == "always" or self.active is None)
        segs = self._lines(frame) if lines_now else None

        # перший кадр -> keyframe 0, поза = I
        if self.active is None:
            if des is None:
                return
            gid = self.g.add_pose(np.eye(3))
            self.active = self._add_keyframe(pts, des, gid, frame_no, segs)
            self.frame_track[frame_no] = (0, np.eye(3))
            self.frames_since_kf = 0
            self._codec_pending = False
            if self.verbose:
                print(f"  [KF0] frame {frame_no}, {len(pts)} ORB features")
            return

        if des is None:
            return

        # трекінг до активного keyframe: H мапить поточний кадр -> активний keyframe
        _t0 = time.perf_counter()
        res = self._rel_homography(pts, des, self.active.kp, self.active.des,
                                   segs, self.active.segs)
        self.t_track_ms += 1000 * (time.perf_counter() - _t0)
        # A transform may have enough RANSAC inliers but still be geometrically poor.
        if res is not None and res[2] > self.track_max_resid:
            res = None
        if res is None:
            # ЗРИВ трекінгу -> релокалізація проти всіх keyframes (за сигнатурою),
            # щоб після зуму/повернення камера знову «чіплялась» за карту.
            _t0 = time.perf_counter()
            reloc = self._relocalize(pts, des, segs)
            self.t_reloc_ms += 1000 * (time.perf_counter() - _t0)
            self.n_reloc += 1
            if reloc is not None:
                kf, H_cur2kf = reloc
                self.active = kf
                self.frame_track[frame_no] = (kf.idx, H_cur2kf)
                self.frames_since_kf = 0
                return
            self.frames_since_kf = self.kf_max_gap
            self.frame_track[frame_no] = (self.active.idx, None)
            return
        H_cur2act, n_in, resid, src_in = res
        self.frame_track[frame_no] = (self.active.idx, H_cur2act)

        # критерії вставки нового keyframe
        n_act = len(self.active.kp)
        ratio = n_in / max(n_act, 1)
        # паралакс: медіанний зсув inlier-точок між поточним і активним
        sh = np.hstack([src_in, np.ones((len(src_in), 1), np.float32)])
        pr = (H_cur2act @ sh.T).T; w = pr[:, 2:3]; w[w == 0] = 1e-9
        pr = pr[:, :2] / w
        parallax = float(np.median(np.linalg.norm(pr - src_in, axis=1)))
        self.frames_since_kf += 1

        insert = (ratio < self.kf_inlier_ratio or n_in < self.kf_min_inliers
                  or self.frames_since_kf >= self.kf_max_gap
                  or parallax > self.kf_min_parallax)
        if self.kf_return and not insert and self.frames_since_kf >= 3 and self._return_view(H_cur2act):
            insert = True
            self.n_kf_return += 1
        codec = (self.kf_codec_ratio is not None and self._codec_pending
                 and ratio < self.kf_codec_ratio)
        if self.kf_codec_only:
            insert, codec = False, self._codec_pending
        self._codec_pending = False
        if not (insert or codec):
            return
        if not insert:
            self.n_codec_kf += 1

        # режим «прямі лише коли потрібно»: кадр стає ключовим -> шукаємо відрізки й уточнюємо H
        if (self.use_lines and self.line_mode == "keyframes" and segs is None
                and not self.kf_async):
            segs = self._lines(frame)
            res2 = self._rel_homography(pts, des, self.active.kp, self.active.des,
                                        segs, self.active.segs)
            if res2 is not None and res2[2] <= self.track_max_resid:
                H_cur2act, n_in, resid, src_in = res2
                self.frame_track[frame_no] = (self.active.idx, H_cur2act)

        # --- створення нового keyframe ---
        # ребро (active=i, new=j): Z мапить active->new = inv(cur->active)
        Z = normalize_sl3(np.linalg.inv(H_cur2act))
        H_prev = self.g.poses[self.active.graph_id]
        H_new = normalize_sl3(Z @ H_prev)               # ланцюгова ініціалізація пози
        gid = self.g.add_pose(H_new)
        self.g.add_edge(self.active.graph_id, gid, Z, omega=OMEGA_ODO, is_loop=False)
        new_kf = self._add_keyframe(pts, des, gid, frame_no, segs)
        if self.verbose:
            print(f"  [KF{new_kf.idx}] frame {frame_no}: inliers={n_in} "
                  f"ratio={ratio:.2f} parallax={parallax:.1f}")
        if self.kf_async:
            self._submit_kf_job(frame, pts, des, new_kf, self.active, len(self.g.edges) - 1)
        else:
            # пошук циклів
            _t0 = time.perf_counter()
            self._detect_loops(new_kf, pts, des, segs)
            self.t_loop_ms += 1000 * (time.perf_counter() - _t0)
            self._maybe_local_ba(len(self.keyframes))

        self.active = new_kf
        self.frames_since_kf = 0
        self.frame_track[frame_no] = (new_kf.idx, np.eye(3))

    # --- після оптимізації: поза світова->кадр для довільного кадру ---
    def frame_pose(self, frame_no):
        """world -> frame, використовуючи ОПТИМІЗОВАНІ пози keyframes із графа."""
        rec = self.frame_track.get(frame_no)
        if rec is None:
            return None
        kf_idx, H_cur2act = rec
        kf = self.keyframes[kf_idx]
        H_akf = self.g.poses[kf.graph_id]          # world -> active_kf image
        if H_cur2act is None:
            return None
        # world->frame = (activeKF->frame) @ (world->activeKF) = inv(cur->act) @ H_akf
        Hwf = np.linalg.inv(H_cur2act) @ H_akf
        if abs(Hwf[2, 2]) > 1e-12:
            Hwf = Hwf / Hwf[2, 2]
        return Hwf

    def pose_for_image(self, frame):
        """
        Обчислює позу world->frame для ДОВІЛЬНОГО кадру «на льоту» (рендер 2-го проходу),
        прив'язуючись до НАЙКРАЩОГО keyframe за сигнатурою. Так КОЖЕН кадр отримує свою
        правильну позу (масштаб/форму), а не успадковує стару від попереднього keyframe.
        Повертає (Hwf, n_inliers) або (None, 0), якщо надійно не прив'язались.
        """
        pts, des = self._orb(frame)
        if des is None:
            return None, 0
        # сигнатура кадру для відбору кандидатів
        bits = np.unpackbits(des, axis=1).mean(axis=0)
        sig = bits.reshape(32, 8).mean(axis=1).astype(np.float32)
        sims = []
        for kf in self.keyframes:
            d = float(np.dot(sig, kf.sig) /
                      (np.linalg.norm(sig) * np.linalg.norm(kf.sig) + 1e-9))
            sims.append((d, kf))
        sims.sort(key=lambda t: -t[0])
        best = None; best_n = 0
        for _, kf in sims[:self.loop_max_candidates]:
            res = self._rel_homography(pts, des, kf.kp, kf.des)  # cur -> kf
            if res is None:
                continue
            H_cur2kf, n, resid, _ = res
            if resid > self.track_max_resid:
                continue
            if n > best_n:
                H_akf = self.g.poses[kf.graph_id]
                Hwf = np.linalg.inv(H_cur2kf) @ H_akf
                if abs(Hwf[2, 2]) > 1e-12:
                    Hwf = Hwf / Hwf[2, 2]
                best = Hwf; best_n = n
        return best, best_n
