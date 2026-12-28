"""
degrade.py
==========
Реалістичні погіршення віртуального кадру. Еталонна H_t НЕ змінюється.

  * розмиття руху — лінійне ядро вздовж зміщення центру кадру за один реальний кадр
    (v / src_step), помножене на частку витримки blur_exposure;
  * шум сенсора — гаусів, σ сталий на траєкторію;
  * JPEG-стиск — якість випадкова на кожен кадр (крім режиму RTSP: там кадр стискає кодек камери);
  * яскравість/контраст — повільна синусоїда з випадковою фазою.

Усі випадкові величини — від (seed, scenario, traj_id[, t]), тож прогін детермінований.
"""

import math

import cv2
import numpy as np

from .generator import SCENARIO_INDEX


def _case_params(case, cfg):
    rng = np.random.default_rng([cfg.seed, SCENARIO_INDEX.get(case.scenario, 99), case.traj_id, 1007])
    strong = case.scenario == "S6"                   # посилені погіршення
    return {
        "strong": strong,
        "sigma": rng.uniform(*((6.0, 8.0) if strong else cfg.noise_sigma)),
        "phase": rng.uniform(0, 2 * math.pi),
        "period": rng.uniform(60, 160),
    }


def motion_vector(case, t, cfg):
    """Зміщення центру кадру між t-1 і t, у пікселях виходу."""
    if t == 0:
        return np.zeros(2)
    ow, oh = cfg.out_size
    c = np.array([(ow - 1) / 2.0, (oh - 1) / 2.0, 1.0])
    q = case.H_all[t] @ np.linalg.inv(case.H_all[t - 1]) @ c
    return q[:2] / q[2] - c[:2]


def motion_blur(frame, v, length):
    if length < 1.0:
        return frame
    k = int(math.ceil(length)) | 1
    ker = np.zeros((k, k), np.float32)
    ang = math.atan2(v[1], v[0])
    c = k // 2
    dx, dy = math.cos(ang), math.sin(ang)
    for s in np.linspace(-length / 2, length / 2, max(2, int(length * 2))):
        x, y = int(round(c + s * dx)), int(round(c + s * dy))
        if 0 <= x < k and 0 <= y < k:
            ker[y, x] = 1.0
    ker /= ker.sum()
    return cv2.filter2D(frame, -1, ker, borderType=cv2.BORDER_REFLECT)


def degrade(frame, t, case, cfg):
    p = _case_params(case, cfg)
    rng = np.random.default_rng([cfg.seed, SCENARIO_INDEX.get(case.scenario, 99), case.traj_id, t, 7])
    v = motion_vector(case, t, cfg)
    blur_k = 2.0 if p["strong"] else 1.0
    out = motion_blur(frame, v, blur_k * cfg.blur_exposure * float(np.linalg.norm(v)) / cfg.src_step)
    gain = 1.0 + cfg.brightness_amp * math.sin(2 * math.pi * t / p["period"] + p["phase"])
    out = out.astype(np.float32) * gain
    out += rng.normal(0.0, p["sigma"], out.shape).astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if cfg.rtsp_codec:
        return out                                   # кадр далі стискає кодек камери (RTSP), JPEG не потрібен
    q_lo, q_hi = (30, 60) if p["strong"] else cfg.jpeg_quality
    q = int(rng.integers(q_lo, q_hi + 1))
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)
