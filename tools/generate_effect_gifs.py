"""Render one showcase GIF per effect, each on its OWN high-quality photo.

No letterboxing / blurred side columns: every source is centre-cropped to the
editor's 960x540 (16:9) canvas with ImageOps.fit. Person-aware effects use the
real YOLO instance mask of a person in that photo.

Run from the project root:  python tools/generate_effect_gifs.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import requests
import tkinter as tk
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from videomerger.gui.app import VideoMergerStudio  # noqa: E402
from videomerger.gui.runtime import _ensure_moviepy  # noqa: E402

OUT = ROOT / "effect_gifs"
SOURCE_DIR = Path(os.environ.get("TEMP", "/tmp")) / "aravola_effect_sources"
SOURCE_DIR.mkdir(parents=True, exist_ok=True)

RENDER_W, RENDER_H = 960, 540
GIF_W, GIF_H = 480, 270
DURATION_S = 2.4
FPS = 12
PER_FRAME_MS = int(1000 / FPS)

# A distinct, high-quality photo per effect (Unsplash photo ids).
SOURCES = {
    "gold_outline": "photo-1494790108377-be9c29b29330",
    "thug_life": "photo-1568602471122-7832951cc4c5",
    "film_burn": "photo-1470229722913-7c0e2dbbafd3",
    "sun_glare": "photo-1464822759023-fed622ff2c3b",
    "sun_glare_golden_hour": "photo-1506744038136-46273834b3fb",
    "x_flare": "photo-1519608487953-e999c86e7455",
    "light_flash": "photo-1514525253161-7a46d19cd819",
    "canopy": "photo-1448375240586-882707db888b",
    "3d_text_tracking": "photo-1480714378408-67cf0d13bc1b",
    "motion_track": "photo-1503342217505-b0a15ec3261c",
    "ken_burns": "photo-1500530855697-b586d89ba3ee",
    "filter_cinematic_warm": "photo-1519501025264-65ba15a82390",
    "filter_golden_hour": "photo-1497436072909-60f360e1d4b1",
    "filter_vintage_film": "photo-1502920917128-1aa500764cbd",
    "filter_vintage_cam": "photo-1493238792000-8113da705763",
    "filter_bw_memories": "photo-1506794778202-cad84cf45f1d",
    "filter_teal_orange": "photo-1489599849927-2ee91cede3ba",
    "filter_bleach_bypass": "photo-1487958449943-2429e8be8625",
    "filter_cold_blue": "photo-1483347756197-71ef80e95f73",
    "filter_desaturated": "photo-1470770841072-f978cf4d019e",
    "filter_high_contrast": "photo-1514565131-fce0801e5785",
}

FILTER_STYLES = [
    "Cinematic Warm", "Golden Hour", "Vintage Film", "Vintage Cam",
    "BW Memories", "Teal & Orange", "Bleach Bypass", "Cold Blue",
    "Desaturated", "High Contrast",
]
FILTER_SLUGS = {
    "Cinematic Warm": "filter_cinematic_warm",
    "Golden Hour": "filter_golden_hour",
    "Vintage Film": "filter_vintage_film",
    "Vintage Cam": "filter_vintage_cam",
    "BW Memories": "filter_bw_memories",
    "Teal & Orange": "filter_teal_orange",
    "Bleach Bypass": "filter_bleach_bypass",
    "Cold Blue": "filter_cold_blue",
    "Desaturated": "filter_desaturated",
    "High Contrast": "filter_high_contrast",
}
PERSON_SLUGS = {"gold_outline", "thug_life", "motion_track"}


def load_photo(slug):
    """Download (once) and centre-crop a source photo to the full 16:9 canvas."""
    pid = SOURCES[slug]
    path = SOURCE_DIR / f"{slug}.jpg"
    if not path.exists():
        url = f"https://images.unsplash.com/{pid}?w=1400&h=800&fit=crop&q=88"
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    img = Image.open(path).convert("RGB")
    img = ImageOps.fit(img, (RENDER_W, RENDER_H), Image.LANCZOS, centering=(0.5, 0.5))
    return np.asarray(img)


def person_detection(app, frame):
    """Largest person instance in the photo, with its silhouette mask."""
    try:
        persons = app._yolo_track(frame) or []
    except Exception:
        persons = []
    persons = [p for p in persons if p.get("bbox") and p.get("center")]
    if not persons:
        return None
    chosen = max(persons, key=lambda p: float(p.get("area") or 0))
    mask = chosen.get("raw_mask")
    if mask is None:
        mask = chosen.get("mask")
    if mask is None:
        x, y, bw, bh = chosen["bbox"]
        mask = np.zeros((RENDER_H, RENDER_W), np.float32)
        mask[max(0, y):min(RENDER_H, y + bh), max(0, x):min(RENDER_W, x + bw)] = 1.0
    mask = np.asarray(mask, dtype=np.float32)
    if mask.shape[:2] != (RENDER_H, RENDER_W):
        mask = cv2.resize(mask, (RENDER_W, RENDER_H), interpolation=cv2.INTER_LINEAR)
    if mask.max() > 0:
        mask = mask / mask.max()
    return {
        "id": chosen.get("id", 0),
        "class_name": chosen.get("class_name", "person"),
        "bbox": tuple(float(v) for v in chosen["bbox"]),
        "center": tuple(float(v) for v in chosen["center"]),
        "mask": mask,
    }


def make_item(app, frame, person, frame_count):
    item = app.create_clip_model("video", "", "showcase")
    if person is None:
        bbox = (RENDER_W * 0.28, RENDER_H * 0.08, RENDER_W * 0.44, RENDER_H * 0.9)
        mask = np.zeros((RENDER_H, RENDER_W), np.float32)
        mask[int(bbox[1]):int(bbox[1] + bbox[3]), int(bbox[0]):int(bbox[0] + bbox[2])] = 1.0
        person = {
            "id": 0, "class_name": "person", "bbox": bbox,
            "center": (bbox[1] + bbox[3] / 2, bbox[0] + bbox[2] / 2), "mask": mask,
        }
    bbox = person["bbox"]
    keyframes = {}
    for idx in range(frame_count + 1):
        keyframes[str(idx)] = {
            "center": person["center"], "bbox": bbox,
            "ref_w": RENDER_W, "ref_h": RENDER_H,
        }
    item.update({
        "effect_selected_person": person["id"],
        "effect_selected_class": person["class_name"],
        "effect_yolo_locked": True,
        "effect_tracking_keyframes": keyframes,
        "effect_mask_painting": person["mask"],
        "effect_mask_paint_ref_bbox": bbox,
        "effect_mask_user_edited": True,
        "effect_person_mask_template": person["mask"],
        "effect_person_mask_template_bbox": bbox,
        "effect_person_mask_template_ref_wh": (RENDER_W, RENDER_H),
        "motion_track_click_x_frac": 0.5,
        "effect_opacity": 0.85,
        "effect_glow": 1.0,
        "effect_timing": "full_clip",
        "thug_style": "realistic",
        "thug_entry": "top",
        "thug_cap_enabled": True,
    })
    return item


def save_gif(path, frames, duration=PER_FRAME_MS):
    paletted = [
        Image.fromarray(np.asarray(f)).resize(
            (GIF_W, GIF_H), Image.LANCZOS).convert("P", palette=Image.ADAPTIVE, colors=256)
        for f in frames
    ]
    paletted[0].save(
        str(path), save_all=True, append_images=paletted[1:],
        duration=duration, loop=0, optimize=True, disposal=2)
    print(f"  {path.name}  ({len(frames)} frames, {path.stat().st_size // 1024} KB)")


def main():
    _ensure_moviepy()
    OUT.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    root.withdraw()
    app = VideoMergerStudio(root)
    _ensure_moviepy()
    app._fmt_is_mobile = False
    app._auto_rotate_on = False
    app._smart_fill_on = True
    app.smart_fill_var.set(True)
    app.effect_global_enabled.set(True)
    app._sync_ui_settings_cache()
    # The generator suppresses YOLO, so force the gold effect to use the
    # instance mask we already prepared instead of its live identity gate.
    app._get_gold_outline_cached_mask = (
        lambda frame, item, t, selected_id: item.get("effect_mask_painting"))

    def render(slug, apply_fn, count=12, person=False, duration=PER_FRAME_MS, **overrides):
        frame = load_photo(slug)
        detection = person_detection(app, frame) if person else None
        item = make_item(app, frame, detection, count)
        item["_slug"] = slug
        item.update(overrides)
        frames = []
        for i in range(count):
            t = 0.0 if count == 1 else DURATION_S * i / (count - 1)
            frames.append(np.asarray(apply_fn(frame.copy(), item, t), dtype=np.uint8))
        save_gif(OUT / f"{slug}.gif", frames, duration)

    def person_effect(slug, kind, **overrides):
        frame = load_photo(slug)
        detection = person_detection(app, frame)
        item = make_item(app, frame, detection, 12)
        item["_slug"] = slug
        item["effect"] = kind
        item.update(overrides)
        return frame, item

    print("Rendering effect showcase GIFs:")

    # Gold outline (one representative GIF)
    frame, item = person_effect("gold_outline", "gold_outline", effect_variation="ethereal")
    render_frames = [np.asarray(app.apply_dreamy_angel_effect(
        frame.copy(), item, DURATION_S * i / 11), dtype=np.uint8) for i in range(12)]
    save_gif(OUT / "gold_outline.gif", render_frames)

    # Thug life — compose the real accessory artwork directly at exact
    # coordinates for this portrait. The effect's auto-placement is tuned for
    # moving video with face detection; on a single photo with no detected
    # face it lands badly, so the showcase uses precise placement instead.
    from PIL import Image as _Image
    acc = ROOT / "assets" / "accessories"
    thug_base = _Image.fromarray(load_photo("thug_life")).convert("RGBA")

    def place_acc(canvas, name, cx, cy, width):
        art = _Image.open(acc / name).convert("RGBA")
        art = art.resize((width, int(art.height * width / art.width)), _Image.LANCZOS)
        canvas.alpha_composite(art, (int(cx - art.width / 2), int(cy - art.height / 2)))

    thug_frames = []
    for chain_dx in (0, 4):
        img = thug_base.copy()
        place_acc(img, "cap_pixel.png", 615, 75, 330)
        place_acc(img, "glasses_pixel.png", 615, 190, 250)
        place_acc(img, "chain_real.png", 615 + chain_dx, 375, 200)
        thug_frames.append(np.asarray(img.convert("RGB")))
    save_gif(OUT / "thug_life.gif", thug_frames, duration=600)

    # Overlay effects — each needs its own enable flag or the effect function
    # returns the frame untouched.
    render("film_burn", app.apply_film_burn_effect,
           effect_film_burn_enabled=True)
    render("sun_glare", app.apply_sun_glare_effect,
           effect_sun_glare_enabled=True)
    render("sun_glare_golden_hour", app.apply_sun_glare_effect,
           effect_sun_glare_enabled=True, sun_glare_variation="Golden Hour")
    render("x_flare", app.apply_x_flare_effect,
           effect_x_flare_enabled=True)
    render("light_flash", app.apply_light_flash_effect,
           effect_light_flash_enabled=True)
    render("canopy", app.apply_canopy_effect,
           effect_canopy_enabled=True, canopy_ray_intensity=2.2)

    # 3D text tracking
    render("3d_text_tracking", app.apply_3d_text_tracking_effect,
           effect_3d_text_enabled=True, **{
               "3d_text_content": "TRACKING", "3d_text_color": "Orange",
               "3d_text_depth": 0.4, "3d_text_shadow": 0.5,
               "3d_text_style": "Solid Matte", "3d_text_full_clip": True,
               "3d_cam_speed": 8.0,
           })

    # Motion track (arrow + name) with a full keyframe chain
    frame, item_mt = person_effect("motion_track", "none",
                                   effect_motion_track_enabled=True,
                                   motion_track_mode="arrow_and_name",
                                   motion_track_name="SUBJECT",
                                   motion_track_color="Yellow",
                                   motion_track_text_color="Yellow",
                                   motion_track_arrow_len=0.7)
    # Extend keyframes across the whole GIF so the presence gate keeps the
    # arrow visible without a live detector.
    for idx in range(int(DURATION_S * 30) + 1):
        item_mt["effect_tracking_keyframes"][str(idx)] = dict(
            item_mt["effect_tracking_keyframes"]["0"])
    mt_frames = [np.asarray(app.apply_motion_track_effect(
        frame.copy(), item_mt, DURATION_S * i / 11), dtype=np.uint8)
        for i in range(12)]
    save_gif(OUT / "motion_track.gif", mt_frames)

    # Ken Burns (corrected cover-scale + clamped pan), on its own landscape
    kb_frame = load_photo("ken_burns")
    kb_item = app.create_clip_model(
        "image", str(SOURCE_DIR / "ken_burns.jpg"), "ken burns")
    kb_item.update({
        "value": DURATION_S,
        "ken_burns_enabled": True,
        "ken_burns_zoom_in": 1.0,
        "ken_burns_zoom_out": 1.35,
        "ken_burns_pan_x": 0.5,
        "ken_burns_pan_y": 0.25,
    })
    kb_frames = [
        np.asarray(app._get_preview_base_image(
            kb_item, DURATION_S * i / 11, RENDER_W, RENDER_H, False), dtype=np.uint8)
        for i in range(12)
    ]
    save_gif(OUT / "ken_burns.gif", kb_frames)

    # Colour filters, each on its own photo, in a subfolder
    filter_dir = OUT / "filters"
    filter_dir.mkdir(parents=True, exist_ok=True)
    for style in FILTER_STYLES:
        slug = FILTER_SLUGS[style]
        frame = load_photo(slug)
        frames = [np.asarray(app.apply_color_filter(
            frame.copy(), style, intensity=1.0, warmth=0.5,
            saturation=1.0, fade_blacks=0.15), dtype=np.uint8) for _ in range(2)]
        save_gif(filter_dir / f"{slug}.gif", frames, duration=600)

    root.destroy()
    print("Done.")


if __name__ == "__main__":
    main()
