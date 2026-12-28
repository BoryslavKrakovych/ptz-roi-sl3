"""
sift_frontend.py
================
FrontEnd на ознаках SIFT (Lowe 2004) замість ORB — лише для порівняння в бенчмарку.
Метод (FrontEnd) не змінюється: інші тут тільки ознаки, зіставлення (норма L2, пари один до одного) і сигнатура кадру.
Типові пороги ті самі, що й для ORB (підібрані на ORB); інші значення задає SSPTZ_FE (див. make_frontend).
OneToOneFrontEnd — ORB із тим самим правилом пар, щоб відокремити вплив правила від впливу ознак.
"""

import cv2
import numpy as np

from ptz_roi.frontend.frontend_tracker import FrontEnd, build_ground_mask


class OneToOneFrontEnd(FrontEnd):
    """ORB із суворішим зіставленням: одна точка — щонайбільше одна пара. Решта — як у методі."""

    def _match(self, des_a, des_b):
        """Одна точка кадру b — щонайбільше одна пара (найближча). Без цього десятки точок (SIFT)
        зіставляються з тими самими 2–4 точками, і RANSAC приймає вироджену гомографію."""
        if des_a is None or des_b is None or len(des_a) < 2 or len(des_b) < 2:
            return []
        best = {}
        for m in self.bf.knnMatch(des_a, des_b, k=2):
            if len(m) == 2 and m[0].distance < self.ratio * m[1].distance:
                p = best.get(m[0].trainIdx)
                if p is None or m[0].distance < p.distance:
                    best[m[0].trainIdx] = m[0]
        return sorted((m.queryIdx, m.trainIdx) for m in best.values())

    def _rel_homography(self, *args, **kw):
        """Вироджена (необоротна) гомографія — невдале вимірювання, а не зупинка прогону."""
        try:
            res = super()._rel_homography(*args, **kw)
            if res is not None:
                np.linalg.inv(res[0])
            return res
        except (ValueError, np.linalg.LinAlgError):
            self.n_singular = getattr(self, "n_singular", 0) + 1
            return None


class SiftFrontEnd(OneToOneFrontEnd):
    def __init__(self, graph, **kw):
        super().__init__(graph, **kw)
        if self.kf_async or self.ba_async or self.detect_scale != 1.0:
            raise ValueError("SiftFrontEnd: only the synchronous full-resolution mode")
        self.sift = cv2.SIFT_create(nfeatures=self.orb.getMaxFeatures())
        self.bf = cv2.BFMatcher(cv2.NORM_L2)

    def _orb(self, frame):
        """Ті самі маска землі й відбір по сітці, що у FrontEnd._orb, але ознаки SIFT."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = self.sift.detectAndCompute(gray, build_ground_mask(frame, hud_boxes=self.hud_boxes))
        if des is None or len(kp) < 8:
            return None, None
        h, w = gray.shape[:2]
        self.img_wh = (w, h)
        buckets = {}
        for i, k in enumerate(kp):
            cx = min(int(k.pt[0] / (w / self.grid_cols)), self.grid_cols - 1)
            cy = min(int(k.pt[1] / (h / self.grid_rows)), self.grid_rows - 1)
            buckets.setdefault((cx, cy), []).append(i)
        kept = []
        for items in buckets.values():
            items.sort(key=lambda i: kp[i].response, reverse=True)
            kept.extend(items[:self.per_cell])
        if len(kept) < 8:
            kept = list(range(len(kp)))
        return np.array([kp[i].pt for i in kept], np.float32), des[kept]

    @staticmethod
    def _signature(des):
        """Середній дескриптор кадру (128 чисел) — відповідник середніх бітів ORB."""
        return des.mean(axis=0).astype(np.float32)

    def _add_keyframe(self, pts, des, graph_id, frame_no, segs=None):
        kf = super()._add_keyframe(pts, None, graph_id, frame_no, segs)
        kf.des = des
        kf.sig = self._signature(des) if des is not None and len(des) else np.zeros(128, np.float32)
        return kf

    def _relocalize(self, pts, des, segs=None):
        if des is None or not self.keyframes:
            return None
        s = self._signature(des)
        sims = sorted(((float(np.dot(s, kf.sig) / (np.linalg.norm(s) * np.linalg.norm(kf.sig) + 1e-9)), kf)
                       for kf in self.keyframes), key=lambda t: -t[0])
        best, best_n = None, 0
        for _, kf in sims[:max(self.loop_max_candidates, 12)]:
            res = self._rel_homography(pts, des, kf.kp, kf.des, segs, kf.segs)
            if res is None or res[2] > self.track_max_resid:
                continue
            if res[1] > best_n:
                best, best_n = (kf, res[0]), res[1]
        return best
