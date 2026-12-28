"""
config.py
=========
Параметри напівсинтетичного експерименту.
"""

import dataclasses
import json
import os
from dataclasses import dataclass, field

from ptz_roi.paths import ROOT


@dataclass
class BenchConfig:
    # --- джерело текстури ---
    source_video: str = "frontend/video.mp4"
    static_range: tuple = (3000, 4800)       # нерухомий відрізок (перевірено: зсув <= 0.65 px)
    src_step: int = 4                        # крок джерела на один віртуальний кадр (= STRIDE)
    hud_box_rel: tuple = (0.78, 0.90, 1.0, 1.0)   # HUD «ID:001» (x1, y1, x2, y2) у частках кадру

    # --- віртуальна камера ---
    out_size: tuple = (960, 540)
    src_hfov_deg: float = 60.0               # припущений горизонтальний кут огляду джерела
    zoom_min: float = 1.2                    # нижче вид виходить за межі джерела
    zoom_max: float = 4.0                    # > 2.0 — апсемплінг (цифровий zoom)
    max_deg_per_frame: float = 2.5           # макс. кутова швидкість pan/tilt
    max_px_per_frame: float = 60.0           # макс. зсув зображення за віртуальний кадр
    max_logzoom_per_frame: float = 0.03      # макс. швидкість зміни zoom (ln z за кадр)
    min_texture_cover: float = 0.98

    # --- траєкторії та ROI ---
    n_traj: int = 20
    seed: int = 0
    n_rois: int = 4
    excursion_waypoints: tuple = (8, 12)     # кількість проміжних точок відходу
    min_traj_len: int = 300
    dwell_frames: tuple = (4, 10)            # затримка камери в опорних точках
    scenarios: tuple = ("S1", "S2", "S3", "S4", "S5", "S6")
    n_traj_by_scenario: dict = field(default_factory=lambda: {"S4": 15, "S5": 10, "S6": 10})
    schemes: tuple = ("ORACLE", "B1", "SIFT_CHAIN", "ECC_CHAIN", "B2", "B3", "FULL_ONLINE",
                      "FULL_OFFLINE")
    kf_inlier_ratio: float = None            # поріг ключового кадру; None — дефолт FrontEnd
    kf_min_inliers: int = None
    kf_max_gap: int = None
    kf_min_parallax: float = None
    loop_min_inliers: int = None             # поріг узгоджених точок циклу; None — дефолт FrontEnd
    loop_gate_px: float = None               # перевірка узгодженості циклу з графом, пкс
    loop_gate_max_inliers: int = None        # перевіряти лише цикли зі слабшою підтримкою
    kf_return: bool = None                   # ключовий кадр при поверненні до давнього ракурсу

    # --- погіршення зображення ---
    degrade: bool = True
    blur_exposure: float = 0.5               # частка кадрового інтервалу
    noise_sigma: tuple = (2.0, 4.0)
    jpeg_quality: tuple = (70, 85)
    brightness_amp: float = 0.05
    rtsp_codec: str = ""                    # "h264"/"h265"[-gop30]: кадри через RTSP, як від камери; "" - напряму

    # --- пороги протоколу ---
    min_visible_frac: float = 0.5
    false_loop_px: float = 8.0
    success_iou: float = 0.8
    success_err_diag_pct: float = 1.0
    static_len: int = 60

    # --- вихід ---
    results_dir: str = "eval/results/ssptz"
    cache_dir: str = ""                      # порожній -> <results_dir>/_cache
    labels: str = "uk"                       # "uk" — українські підписи, "id" — ідентифікатори
    n_bootstrap: int = 10000

    def n_traj_for(self, scenario):
        return int(self.n_traj_by_scenario.get(scenario, self.n_traj))

    def jobs(self):
        return [(s, k) for s in self.scenarios for k in range(self.n_traj_for(s))]

    def path(self, rel):
        return rel if os.path.isabs(rel) else os.path.join(ROOT, rel)

    def to_dict(self):
        return dataclasses.asdict(self)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def smoke(cls, **kw):
        base = dict(n_traj=2, n_traj_by_scenario={"S4": 2, "S5": 2, "S6": 2}, n_bootstrap=1000)
        base.update(kw)
        return cls(**base)

    @classmethod
    def mvp(cls, **kw):
        return cls(**kw)

    @classmethod
    def preset(cls, name, **kw):
        if name == "smoke":
            return cls.smoke(**kw)
        if name == "mvp":
            return cls.mvp(**kw)
        raise ValueError(f"unknown preset: {name}")
