
"""Aravola Gold Outline Effect.

High-quality glowing subject outline with:
- Anti-aliased external contours
- Separate sharp rim and soft glow layers
- Multiple colour palettes
- Ethereal, neon, angel and radial ray variations
- Support for binary, grayscale and probability masks

Input frame format: OpenCV BGR uint8.
Input mask: binary, grayscale, or probability mask.
"""

from __future__ import annotations

import math

import cv2
import numpy as np


# ---------------------------------------------------------
# COLOUR PALETTES (BGR)
# ---------------------------------------------------------

COLOR_PALETTES: dict[
    str,
    tuple[tuple[int, int, int], tuple[int, int, int]]
] = {
    "Gold (Default)": ((60, 205, 255), (15, 135, 205)),
    "Warm Gold": ((140, 230, 255), (40, 160, 220)),
    "Orange": ((40, 150, 255), (10, 80, 210)),
    "Sunset": ((70, 120, 255), (30, 60, 200)),
    "Pink": ((210, 130, 255), (160, 60, 205)),
    "Purple": ((255, 140, 210), (210, 60, 140)),
    "Blue": ((255, 200, 130), (230, 120, 50)),
    "Cyan": ((245, 255, 130), (190, 180, 20)),
    "Green": ((140, 255, 150), (70, 180, 30)),
    "Neon Green": ((90, 255, 170), (30, 210, 40)),
    "White": ((255, 255, 255), (220, 220, 210)),
    "Red": ((100, 100, 255), (30, 30, 200)),
    "Yellow": ((150, 250, 255), (40, 200, 230)),
    "Ice": ((255, 245, 220), (240, 200, 150)),
    "Rose Gold": ((160, 190, 255), (90, 120, 210)),
    "Emerald": ((200, 255, 120), (110, 160, 20)),
    "Sapphire": ((255, 180, 150), (210, 80, 50)),
    "Amethyst": ((255, 160, 220), (220, 70, 150)),
    "Copper": ((110, 170, 255), (40, 90, 190)),
    "Silver": ((250, 240, 240), (190, 170, 170)),
}


# ---------------------------------------------------------
# MASK PREPARATION
# ---------------------------------------------------------

def _prepare_mask(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Convert masks of different formats into float32 probabilities."""

    if mask is None:
        return np.zeros((height, width), dtype=np.float32)

    mask = np.asarray(mask)

    if mask.ndim == 3:
        if mask.shape[2] == 4:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGRA2GRAY)
        else:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    if mask.ndim != 2:
        raise ValueError("Mask must be a 2D or 3D image array.")

    mask = mask.astype(np.float32)

    if not np.isfinite(mask).all():
        mask = np.nan_to_num(mask, nan=0.0, posinf=1.0, neginf=0.0)

    if mask.max() > 1.0:
        mask /= 255.0

    mask = np.clip(mask, 0.0, 1.0)

    if mask.shape != (height, width):
        mask = cv2.resize(
            mask,
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )

    return mask


def _smooth_mask(mask: np.ndarray) -> np.ndarray:
    """Smooth segmentation noise without excessively blurring boundaries."""

    if mask is None or mask.size == 0:
        return mask

    h, w = mask.shape[:2]

    sigma = max(0.6, min(h, w) * 0.0015)

    smooth = cv2.GaussianBlur(
        mask.astype(np.float32),
        (0, 0),
        sigma,
    )

    return np.clip(smooth, 0.0, 1.0)


def _center_of(mask: np.ndarray) -> tuple[int, int]:
    """Return subject centre as (cy, cx)."""

    binary = (mask > 0.5).astype(np.uint8)

    moments = cv2.moments(binary)

    if moments["m00"] > 0:
        cy = int(moments["m01"] / moments["m00"])
        cx = int(moments["m10"] / moments["m00"])
        return cy, cx

    h, w = mask.shape[:2]

    return h // 2, w // 2


# ---------------------------------------------------------
# RADIAL RAYS
# ---------------------------------------------------------

def _radial_rays(
    h: int,
    w: int,
    cy: int,
    cx: int,
    *,
    count: int = 24,
    spread: float = 1.0,
    time: float = 0.0,
    width: float = 0.018,
) -> np.ndarray:

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    angle = np.arctan2(yy - cy, xx - cx)

    distance = np.sqrt(
        (xx - cx) ** 2 + (yy - cy) ** 2
    )

    max_distance = math.hypot(w, h)

    rays = np.zeros((h, w), dtype=np.float32)

    for index in range(count):

        base_angle = (
            (index / count) * math.tau
            + time * 0.12
        )

        difference = np.abs(
            np.arctan2(
                np.sin(angle - base_angle),
                np.cos(angle - base_angle),
            )
        )

        ray = np.clip(
            1.0 - difference / max(width * spread, 0.001),
            0.0,
            1.0,
        ) ** 1.4

        fade = np.clip(
            1.0 - distance / (max_distance * 0.55),
            0.0,
            1.0,
        ) ** 0.8

        rays = np.maximum(rays, ray * fade)

    return rays


# ---------------------------------------------------------
# GOLD OUTLINE RENDERING
# ---------------------------------------------------------

def apply_gold_outline(
    frame: np.ndarray,
    mask: np.ndarray,
    *,
    variation: str = "ethereal",
    color_name: str = "Gold (Default)",
    color_inner: tuple[int, int, int] | None = None,
    color_outer: tuple[int, int, int] | None = None,
    opacity: float = 0.9,
    glow: float = 1.0,
    time: float = 0.0,
) -> np.ndarray:
    """Render a glowing outline around a segmented subject.

    The function retains the original public API for compatibility.
    """

    if frame is None or frame.size == 0 or mask is None:
        return frame

    if frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError("Frame must be a BGR colour image.")

    if opacity <= 0 and glow <= 0:
        return frame

    h, w = frame.shape[:2]

    opacity = float(np.clip(opacity, 0.0, 1.0))
    glow = float(np.clip(glow, 0.0, 5.0))

    # Prepare segmentation mask.
    mask = _prepare_mask(mask, h, w)

    if mask.max() < 0.01:
        return frame

    # Slight smoothing for clean anti-aliased contours.
    smooth = _smooth_mask(mask)

    # Binary mask for morphological operations.
    binary = (smooth > 0.5).astype(np.uint8) * 255

    if cv2.countNonZero(binary) == 0:
        return frame

    # -----------------------------------------------------
    # COLOUR SELECTION
    # -----------------------------------------------------

    inner, outer = COLOR_PALETTES.get(
        color_name,
        COLOR_PALETTES["Gold (Default)"],
    )

    if color_inner is not None:
        inner = tuple(int(np.clip(v, 0, 255)) for v in color_inner)

    if color_outer is not None:
        outer = tuple(int(np.clip(v, 0, 255)) for v in color_outer)

    inner = np.array(inner, dtype=np.float32)
    outer = np.array(outer, dtype=np.float32)

    # -----------------------------------------------------
    # 1. CREATE CLEAN EXTERNAL OUTLINE
    # -----------------------------------------------------

    scale = min(h, w)

    outline_width = int(
        np.clip(scale * 0.0025, 1, 5)
    )

    kernel_size = outline_width * 2 + 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )

    expanded = cv2.dilate(
        binary,
        kernel,
        iterations=1,
    )

    # Only the exterior region is outlined.
    external_outline = cv2.subtract(
        expanded,
        binary,
    )

    # Anti-alias the exterior border.
    crisp_edge = cv2.GaussianBlur(
        external_outline,
        (0, 0),
        max(0.5, scale * 0.0008),
    ).astype(np.float32) / 255.0

    # -----------------------------------------------------
    # 2. CREATE SOFT GOLD GLOW
    # -----------------------------------------------------

    glow_small = cv2.GaussianBlur(
        crisp_edge,
        (0, 0),
        max(1.0, scale * 0.004),
    )

    glow_medium = cv2.GaussianBlur(
        crisp_edge,
        (0, 0),
        max(2.0, scale * 0.012),
    )

    glow_large = cv2.GaussianBlur(
        crisp_edge,
        (0, 0),
        max(4.0, scale * 0.025),
    )

    # -----------------------------------------------------
    # 3. RADIAL RAYS
    # -----------------------------------------------------

    cy, cx = _center_of(smooth)

    variation_l = (variation or "ethereal").lower()

    rays = np.zeros(
        (h, w),
        dtype=np.float32,
    )

    if variation_l in {
        "ethereal",
        "angel_rays",
        "gabriel_rays",
        "spacy_game_rays",
    }:

        count = 20 if variation_l == "ethereal" else 28

        spread = (
            1.6
            if variation_l == "gabriel_rays"
            else 1.0
        )

        rays = _radial_rays(
            h,
            w,
            cy,
            cx,
            count=count,
            spread=spread,
            time=time,
        )

        if variation_l == "angel_rays":

            yy = np.arange(
                h,
                dtype=np.float32,
            )[:, None]

            rays *= np.clip(
                1.0 - (yy - cy) / max(1.0, h * 0.55),
                0.0,
                1.0,
            )

        elif variation_l == "spacy_game_rays":

            rays = np.clip(rays * 1.4, 0.0, 1.0)

    # -----------------------------------------------------
    # 4. BUILD SEPARATE LIGHT LAYERS
    # -----------------------------------------------------

    light = np.zeros(
        (h, w, 3),
        dtype=np.float32,
    )

    # Sharp golden border.
    light += (
        crisp_edge[..., None]
        * inner
        * (2.0 * glow)
    )

    # Tight glow surrounding the border.
    light += (
        glow_small[..., None]
        * inner
        * (1.4 * glow)
    )

    # Wider atmospheric glow.
    light += (
        glow_medium[..., None]
        * outer
        * (0.9 * glow)
    )

    # Distant soft halo.
    light += (
        glow_large[..., None]
        * outer
        * (0.45 * glow)
    )

    # Animated rays.
    if rays.max() > 0:

        pulse = 0.7 + 0.3 * math.sin(time * 2.0)

        light += (
            rays[..., None]
            * inner
            * (0.55 * glow * pulse)
        )

    # -----------------------------------------------------
    # 5. NEON VARIATION
    # -----------------------------------------------------

    if variation_l == "neon":

        neon = cv2.GaussianBlur(
            crisp_edge,
            (0, 0),
            max(1.0, scale * 0.012),
        )

        light += (
            neon[..., None]
            * inner
            * (2.0 * glow)
        )

    # -----------------------------------------------------
    # 6. ANGEL HALO
    # -----------------------------------------------------

    elif variation_l == "angel_rays":

        halo_y = max(
            0,
            cy - int(h * 0.18),
        )

        halo = np.zeros(
            (h, w),
            dtype=np.float32,
        )

        cv2.ellipse(
            halo,
            (cx, halo_y),
            (
                max(10, int(w * 0.10)),
                max(4, int(h * 0.035)),
            ),
            0,
            0,
            360,
            1.0,
            -1,
        )

        halo = cv2.GaussianBlur(
            halo,
            (0, 0),
            max(3.0, scale * 0.012),
        )

        light += (
            halo[..., None]
            * inner
            * (1.8 * glow)
        )

    # -----------------------------------------------------
    # 7. FINAL COMPOSITING
    # -----------------------------------------------------

    base = frame[:, :, :3].astype(np.float32) / 255.0

    light_norm = np.clip(
        light / 255.0,
        0.0,
        1.0,
    )

    # Screen blending produces a luminous effect.
    screen = 1.0 - (
        (1.0 - base)
        * (1.0 - light_norm)
    )

    result = (
        base * (1.0 - opacity)
        + screen * opacity
    )

    return np.clip(
        result * 255.0,
        0,
        255,
    ).astype(np.uint8)


# ---------------------------------------------------------
# PALETTE ACCESS
# ---------------------------------------------------------

def palette_names() -> list[str]:
    """Return available outline colour names."""

    return list(COLOR_PALETTES)
