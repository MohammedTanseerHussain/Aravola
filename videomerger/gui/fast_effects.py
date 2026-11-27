"""Lightweight interactive versions of the lighting overlays.

These are used only while playing/dragging, when the full-quality effects
(which build many full-frame float layers) are too slow. They produce a very
similar look using a single scalar light map that is coloured once, so they
are several times faster. Export and settled previews use the full effects.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import cv2


@lru_cache(maxsize=8)
def _grid(h: int, w: int):
    yy, xx = np.mgrid[0:h, 0:w]
    return yy.astype(np.float32), xx.astype(np.float32)


def _screen(frame: np.ndarray, light: np.ndarray, color) -> np.ndarray:
    combined = frame.astype(np.float32)
    light = cv2.GaussianBlur(np.clip(light, 0, 4), (0, 0), max(1.0, min(frame.shape[:2]) / 90.0))
    tint = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
    lit = np.clip(light[..., None] * tint, 0, 255)
    out = 255.0 - (255.0 - combined) * (1.0 - lit / 255.0 * 0.85)
    return np.clip(out, 0, 255).astype(np.uint8)


def fast_film_burn(frame: np.ndarray, item: dict, t: float) -> np.ndarray:
    h, w = frame.shape[:2]
    yy, xx = _grid(h, w)
    t = float(t) * float(item.get("film_burn_speed", 1.0))
    light = np.zeros((h, w), np.float32)
    for k, (fx, fy, sx, sy, amp) in enumerate((
        (0.1 + 0.8 * ((t * 0.7) % 1.0), 0.3 + 0.3 * np.sin(t * 6.9), 0.40, 0.50, 0.9),
        (0.9 - 0.7 * ((t * 0.5) % 1.0), 0.7 + 0.2 * np.cos(t * 9.7), 0.30, 0.35, 0.7),
        (0.5 + 0.35 * np.sin(t * 4.1), 0.1 + 0.8 * ((t * 0.35) % 1.0), 0.18, 0.22, 1.1),
    )):
        cx, cy = fx * w, fy * h
        r2 = ((xx - cx) / max(1.0, w * sx)) ** 2 + ((yy - cy) / max(1.0, h * sy)) ** 2
        light += amp * np.exp(-1.6 * r2)
    edge = np.clip(np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) - 0.4, 0, 1)
    light += 0.35 * edge ** 1.1
    return _screen(frame, light, (255, 150, 45))


def fast_sun_glare(frame: np.ndarray, item: dict, t: float) -> np.ndarray:
    h, w = frame.shape[:2]
    yy, xx = _grid(h, w)
    pos = str(item.get("sun_glare_position", "Top Left")).lower()
    sx = 0.8 if "right" in pos else 0.5 if "center" in pos else 0.15
    sy = 0.85 if "bottom" in pos else 0.08
    cx, cy = sx * w, sy * h
    dx, dy = xx - cx, yy - cy
    dist = np.sqrt(dx * dx + dy * dy)
    t = float(t) * float(item.get("sun_glare_speed", 0.3))
    core = np.exp(-0.5 * (dist / max(1.0, min(h, w) * 0.06)) ** 2)
    halo = np.exp(-0.5 * (dist / max(1.0, min(h, w) * 0.22)) ** 2) * 0.5
    angle = np.arctan2(dy, dx)
    rays = np.zeros_like(core)
    for i in range(8):
        a = i * np.pi / 4 + t * 0.2
        diff = np.abs(np.arctan2(np.sin(angle - a), np.cos(angle - a)))
        rays += np.clip(1.0 - diff / 0.06, 0, 1) ** 2 * np.clip(1.0 - dist / (max(h, w) * 0.5), 0, 1)
    return _screen(frame, core * 1.2 + halo + rays * 0.5, (255, 205, 130))


def fast_x_flare(frame: np.ndarray, item: dict, t: float) -> np.ndarray:
    h, w = frame.shape[:2]
    yy, xx = _grid(h, w)
    cx, cy = w / 2.0, h / 2.0
    dx, dy = xx - cx, yy - cy
    t = float(t) * float(item.get("x_flare_speed", 0.3))
    pulse = 0.85 + 0.15 * np.sin(t * 3.0)
    core = np.exp(-0.5 * ((dx / (w * 0.035)) ** 2 + (dy / (h * 0.06)) ** 2))
    hz = np.exp(-0.5 * (dy / max(1.0, h * 0.01)) ** 2) * np.exp(-0.5 * (dx / (w * 0.45)) ** 2)
    vt = np.exp(-0.5 * (dx / max(1.0, w * 0.008)) ** 2) * np.exp(-0.5 * (dy / (h * 0.45)) ** 2)
    return _screen(frame, (core + 0.7 * hz + 0.7 * vt) * pulse, (150, 210, 255))


def fast_light_flash(frame: np.ndarray, item: dict, t: float) -> np.ndarray:
    h, w = frame.shape[:2]
    yy, xx = _grid(h, w)
    light = np.zeros((h, w), np.float32)
    t = float(t) * float(item.get("light_flash_speed", 1.0))
    n = min(4, max(2, int(item.get("light_flash_density", 6) / 3)))
    for i in range(n):
        phase = (t * 1.7 + i * 0.37) % 1.0
        amp = max(0.0, 1.0 - abs(phase - 0.5) * 2.4)
        if amp <= 0:
            continue
        cx = w * (0.25 + 0.5 * ((i * 0.37) % 1.0))
        cy = h * (0.3 + 0.4 * ((i * 0.61) % 1.0))
        dx, dy = xx - cx, yy - cy
        r = np.sqrt(dx * dx + dy * dy)
        star = np.exp(-0.5 * (r / max(1.0, min(h, w) * 0.05)) ** 2)
        diag = np.clip(1.0 - np.abs(np.abs(dx) - np.abs(dy)) / max(1.0, min(h, w) * 0.02), 0, 1)
        light += amp * (star + 0.6 * diag * np.clip(1.0 - r / (max(h, w) * 0.2), 0, 1))
    return _screen(frame, light, (255, 245, 215))


def fast_canopy(frame: np.ndarray, item: dict, t: float) -> np.ndarray:
    h, w = frame.shape[:2]
    yy, xx = _grid(h, w)
    fog = np.clip((yy / h - 0.55) / 0.45, 0, 1) ** 1.6 * float(item.get("canopy_fog_density", 0.7))
    src_x, src_y = w * 0.18, h * 0.08
    dx, dy = xx - src_x, yy - src_y
    dist = np.sqrt(dx * dx + dy * dy)
    t = float(t)
    rays = np.zeros_like(fog)
    angle = np.arctan2(dy, dx)
    for i in range(6):
        a = 0.9 + (i - 2.5) * 0.16
        diff = np.abs(np.arctan2(np.sin(angle - a), np.cos(angle - a)))
        rays += np.clip(1.0 - diff / 0.09, 0, 1) ** 2 * np.clip(1.0 - dist / (max(h, w) * 0.6), 0, 1)
    glow = np.exp(-0.5 * (dist / max(1.0, min(h, w) * 0.10)) ** 2)
    light = fog * 0.35 + rays * 0.45 + glow * 0.8
    return _screen(frame, light, (255, 225, 170))


INTERACTIVE_EFFECTS = {
    "film": fast_film_burn,
    "sun": fast_sun_glare,
    "xflare": fast_x_flare,
    "flash": fast_light_flash,
    "canopy": fast_canopy,
}


def fast_all_overlays(frame: np.ndarray, item: dict, t: float, kinds) -> np.ndarray:
    """One shared-grid pass for every active interactive overlay.

    Avoids repeating mgrid/exp/blur work once per effect, which is the main
    cost when several lighting effects are enabled at once.
    """
    h, w = frame.shape[:2]
    yy, xx = _grid(h, w)
    light = np.zeros((h, w, 3), np.float32)
    kinds = set(kinds)

    if "film" in kinds:
        t_f = float(t) * float(item.get("film_burn_speed", 1.0))
        for fx, fy, sx, sy, amp in (
            (0.1 + 0.8 * ((t_f * 0.7) % 1.0), 0.3 + 0.3 * np.sin(t_f * 6.9), 0.40, 0.50, 0.9),
            (0.9 - 0.7 * ((t_f * 0.5) % 1.0), 0.7 + 0.2 * np.cos(t_f * 9.7), 0.30, 0.35, 0.7),
            (0.5 + 0.35 * np.sin(t_f * 4.1), 0.1 + 0.8 * ((t_f * 0.35) % 1.0), 0.18, 0.22, 1.1),
        ):
            r2 = ((xx - fx * w) / max(1.0, w * sx)) ** 2 + ((yy - fy * h) / max(1.0, h * sy)) ** 2
            light += (amp * np.exp(-1.6 * r2))[..., None] * (255, 150, 45)
        edge = np.clip(np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) - 0.4, 0, 1)
        light += (0.35 * edge ** 1.1)[..., None] * (220, 90, 10)

    if "sun" in kinds:
        pos = str(item.get("sun_glare_position", "Top Left")).lower()
        cx = w * (0.8 if "right" in pos else 0.5 if "center" in pos else 0.15)
        cy = h * (0.85 if "bottom" in pos else 0.08)
        dx, dy = xx - cx, yy - cy
        dist = np.sqrt(dx * dx + dy * dy)
        t_s = float(t) * float(item.get("sun_glare_speed", 0.3))
        core = np.exp(-0.5 * (dist / max(1.0, min(h, w) * 0.06)) ** 2)
        halo = np.exp(-0.5 * (dist / max(1.0, min(h, w) * 0.22)) ** 2) * 0.5
        angle = np.arctan2(dy, dx)
        rays = np.zeros_like(core)
        for i in range(6):
            a = i * np.pi / 3 + t_s * 0.2
            diff = np.abs(np.arctan2(np.sin(angle - a), np.cos(angle - a)))
            rays += np.clip(1.0 - diff / 0.08, 0, 1) ** 2
        light += (core * 1.2 + halo + rays * 0.3)[..., None] * (255, 205, 130)

    if "xflare" in kinds:
        dx, dy = xx - w / 2, yy - h / 2
        t_x = float(t) * float(item.get("x_flare_speed", 0.3))
        pulse = 0.85 + 0.15 * np.sin(t_x * 3.0)
        core = np.exp(-0.5 * ((dx / (w * 0.035)) ** 2 + (dy / (h * 0.06)) ** 2))
        hz = np.exp(-0.5 * (dy / max(1.0, h * 0.01)) ** 2) * np.exp(-0.5 * (dx / (w * 0.45)) ** 2)
        vt = np.exp(-0.5 * (dx / max(1.0, w * 0.008)) ** 2) * np.exp(-0.5 * (dy / (h * 0.45)) ** 2)
        light += ((core + 0.7 * hz + 0.7 * vt) * pulse)[..., None] * (150, 210, 255)

    if "flash" in kinds:
        t_f = float(t) * float(item.get("light_flash_speed", 1.0))
        for i in range(3):
            amp = max(0.0, 1.0 - abs(((t_f * 1.7 + i * 0.37) % 1.0) - 0.5) * 2.4)
            if amp <= 0:
                continue
            cx, cy = w * (0.25 + 0.5 * ((i * 0.37) % 1.0)), h * (0.3 + 0.4 * ((i * 0.61) % 1.0))
            r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            star = np.exp(-0.5 * (r / max(1.0, min(h, w) * 0.05)) ** 2)
            light += (amp * star)[..., None] * (255, 245, 215)

    if "canopy" in kinds:
        fog = np.clip((yy / h - 0.55) / 0.45, 0, 1) ** 1.6 * float(item.get("canopy_fog_density", 0.7))
        dx, dy = xx - w * 0.18, yy - h * 0.08
        dist = np.sqrt(dx * dx + dy * dy)
        angle = np.arctan2(dy, dx)
        rays = np.zeros_like(fog)
        for i in range(5):
            a = 0.9 + (i - 2) * 0.2
            diff = np.abs(np.arctan2(np.sin(angle - a), np.cos(angle - a)))
            rays += np.clip(1.0 - diff / 0.10, 0, 1) ** 2
        glow = np.exp(-0.5 * (dist / max(1.0, min(h, w) * 0.10)) ** 2)
        light += (fog * 0.35 + rays * 0.45 + glow * 0.8)[..., None] * (255, 225, 170)

    lit = cv2.GaussianBlur(np.clip(light, 0, 4), (0, 0), max(1.0, min(h, w) / 90.0))
    out = 255.0 - (255.0 - frame.astype(np.float32)) * (1.0 - lit / 255.0 * 0.85)
    return np.clip(out, 0, 255).astype(np.uint8)
