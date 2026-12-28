"""
neural_frontend.py
==================
FrontEnd на нейромережевих ознаках DISK (Tyszkiewicz 2020) і нейромережевому зіставленні LightGlue (Lindenberger 2023)
замість ORB — лише для порівняння в бенчмарку. Моделі навчені заздалегідь, на наше відео не донавчаються.
Метод (FrontEnd) не змінюється: маска землі, відбір по сітці, RANSAC і всі пороги ті самі.
LightGlue потребує координат точок, тому вони йдуть двома останніми стовпцями дескриптора.
"""

import cv2
import numpy as np

from ptz_roi.frontend.frontend_tracker import build_ground_mask

from .sift_frontend import SiftFrontEnd

_NETS = {}
_LAST = {"frame": None, "out": None}                  # ознаки останнього кадру: їх ділять усі схеми прогону
CACHE = None                                          # {"feat": {}, "pair": {}} — спільні ознаки й пари для кількох наборів порогів


def nets():
    if not _NETS:
        import os
        import torch
        import kornia.feature as KF
        dev = "cpu"
        if torch.cuda.is_available():
            dev = f"cuda:{os.getpid() % torch.cuda.device_count()}"
        _NETS.update(torch=torch, dev=dev, disk=KF.DISK.from_pretrained("depth").to(dev).eval(),
                     lg=KF.LightGlue("disk").to(dev).eval())
    return _NETS


class NeuralFrontEnd(SiftFrontEnd):
    """match_score — мінімальна впевненість пари LightGlue (0.1 — типова для LightGlue; менші значення не діють)."""
    DIM = 128

    def __init__(self, graph, match_score=0.1, **kw):
        super().__init__(graph, **kw)
        self.match_score = match_score

    def _orb(self, frame):
        h, w = frame.shape[:2]
        self.img_wh = (w, h)
        if CACHE is not None:                         # кадр зберігається разом з ознаками, тож id не повториться
            if id(frame) not in CACHE["feat"]:
                CACHE["feat"][id(frame)] = (frame, self._extract(frame))
            return CACHE["feat"][id(frame)][1]
        if _LAST["frame"] is not frame:
            _LAST.update(frame=frame, out=self._extract(frame))
        return _LAST["out"]

    def _extract(self, frame):
        n = nets()
        torch = n["torch"]
        h, w = frame.shape[:2]
        x = torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).to(n["dev"]).permute(2, 0, 1)[None].float() / 255
        with torch.inference_mode():
            f = n["disk"](x, 4096, pad_if_not_divisible=True)[0]
        pts, des, score = (a.float().cpu().numpy() for a in (f.keypoints, f.descriptors, f.detection_scores))
        mask = build_ground_mask(frame, hud_boxes=self.hud_boxes)
        xi = np.clip(np.round(pts).astype(int), 0, [w - 1, h - 1])
        ok = mask[xi[:, 1], xi[:, 0]] > 0
        pts, des, score = pts[ok], des[ok], score[ok]
        if len(pts) < 8:
            return None, None
        cell = (np.minimum(pts[:, 0] / (w / self.grid_cols), self.grid_cols - 1).astype(int) * self.grid_rows
                + np.minimum(pts[:, 1] / (h / self.grid_rows), self.grid_rows - 1).astype(int))
        order = np.argsort(-score)
        kept = np.concatenate([order[cell[order] == c][:self.per_cell] for c in np.unique(cell)])
        if len(kept) < 8:
            kept = order
        p = pts[kept].astype(np.float32)
        return p, np.hstack([des[kept], p]).astype(np.float32)

    def _match(self, des_a, des_b):
        if des_a is None or des_b is None or len(des_a) < 2 or len(des_b) < 2:
            return []
        key = (id(des_a), id(des_b))
        if CACHE is not None and key in CACHE["pair"]:
            m, score = CACHE["pair"][key][2:]
        else:
            m, score = self._lightglue(des_a, des_b)
            if CACHE is not None:
                CACHE["pair"][key] = (des_a, des_b, m, score)
        return [(int(i), int(j)) for i, j in m[score > self.match_score]]

    def _lightglue(self, des_a, des_b):
        n = nets()
        torch = n["torch"]
        size = torch.tensor([self.img_wh], dtype=torch.float32, device=n["dev"])

        def side(d):
            d = torch.from_numpy(d).to(n["dev"])[None]
            return {"keypoints": d[..., self.DIM:], "descriptors": d[..., :self.DIM], "image_size": size}
        with torch.inference_mode():
            r = n["lg"]({"image0": side(des_a), "image1": side(des_b)})
        return r["matches"][0].cpu().numpy(), r["scores"][0].float().cpu().numpy()

    @staticmethod
    def _signature(des):
        return des[:, :NeuralFrontEnd.DIM].mean(axis=0).astype(np.float32)
