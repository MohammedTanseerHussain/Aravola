"""Full-resolution preview and clip-frame composition.

Split mechanically from the legacy desktop application.  See
``videomerger.gui.runtime`` for shared imports and lazy MoviePy/Pygame setup.
"""
from __future__ import annotations

import traceback

from .runtime import *  # noqa: F401,F403
from .runtime import (
    HAS_PYGAME,
    _HAAR_CASCADE_PATH,
    _MOVIEPY_LOADED,
    _TkExportProgressLogger,
    _ensure_moviepy,
    _ensure_pygame,
    pygame,
)


class PreviewMixin:
    """Full-resolution preview and clip-frame composition."""

    def update_global_preview(self):
        if not _MOVIEPY_LOADED:
            return
        self._sync_ui_settings_cache()
        t = self.playhead_t.get()
        active_item = None
        local_t = 0.0

        for item in self.media_queue:
            start = item.get("tl_start", 0.0)
            dur = self._item_duration(item)
            if start <= t < start + dur:
                active_item = item
                # For highlight clips, don't apply speed here — handle it below
                if item.get('_highlight_effect'):
                    local_t = t - start
                else:
                    local_t = (t - start) * item.get("speed", 1.0)
                break

        if not active_item:
            self.preview_label.config(image='', text="● PLAYBACK  (No clip at this position)", fg="#333333")
            return

        try:
            is_mobile = (self.format_var.get() == "mobile")
            # Always render at the final display canvas.  Interactive mode
            # trades a cached base frame for speed instead of visibly
            # shrinking the preview (which used to make the whole image
            # contract and re-expand while dragging).
            target_w = 540 if is_mobile else 960
            target_h = 960 if is_mobile else 540
            scale_val = active_item.get('scale', 1.0)
            text_3d_enabled = active_item.get('effect_3d_text_enabled', False)

            if active_item['type'] == 'title':
                clip = self.build_finch_title_card(target_w, target_h, active_item, preview_mode=True)
                clip_dur = clip.duration
                if active_item.get('text'):
                    t_start = active_item.get('text_start', 0.0)
                    t_end = active_item.get('text_end', 3.0)
                    if t_start <= local_t <= t_end:
                        lt_t = local_t - t_start
                        lt_dur = t_end - t_start
                        lt_style = active_item.get('lt_style', 'News Headline')
                        if lt_style == 'News Headline':
                            lt_layers = self.build_news_lower_third(active_item['text'], target_w, target_h, lt_dur, lt_dur)
                        elif lt_style == 'Purple Designer Box':
                            lt_layers = self.build_designer_lower_third(active_item['text'], target_w, target_h, lt_dur, lt_dur)
                        elif lt_style == 'Static Aurora Tile (Bracket)':
                            lt_layers = self.build_tile_lower_third(active_item['text'], target_w, target_h, lt_dur, lt_dur)
                        else:
                            lt_layers = self.build_magical_lower_third(active_item['text'], target_w, target_h, lt_dur, lt_dur)
                        comp = CompositeVideoClip([clip.set_duration(clip_dur)] + [l.set_start(0.0) for l in lt_layers], size=(target_w, target_h)).set_duration(clip_dur)
                        frame_array = comp.get_frame(min(lt_t, comp.duration - 0.01))
                        comp.close()
                    else:
                        frame_array = clip.get_frame(min(local_t, clip.duration - 0.01))
                else:
                    frame_array = clip.get_frame(min(local_t, clip.duration - 0.01))
                img = PIL.Image.fromarray(frame_array)
                clip.close()
            else:
                img = self._get_preview_base_image(
                    active_item, local_t, target_w, target_h, is_mobile)

            if self._mask_edit_active or self._show_outline_var.get() or (active_item.get('effect') == 'gold_outline' and self.effect_global_enabled.get()):
                if self._mask_edit_active or self._show_outline_var.get():
                    frame_arr = np.array(img)
                    h_f, w_f = frame_arr.shape[:2]
                    # While editing show the edited mask; otherwise show the
                    # real tracked silhouette for the current frame (not a
                    # stored selection-time mask and not "everything").
                    if self._mask_edit_active:
                        shown_mask = self._get_paint_mask_for_frame(
                            active_item, frame_arr, t=local_t)
                        if shown_mask is None:
                            shown_mask = active_item.get('effect_mask_painting')
                    else:
                        shown_mask = self._get_selected_person_mask(
                            frame_arr, active_item, t=local_t)

                    edges = np.zeros((h_f, w_f), dtype=np.float32)
                    if shown_mask is not None and float(shown_mask.max()) > 0:
                        if shown_mask.shape[:2] != (h_f, w_f):
                            shown_mask = cv2.resize(
                                shown_mask, (w_f, h_f), interpolation=cv2.INTER_LINEAR)
                        mask_u8 = (np.clip(shown_mask, 0, 1) * 255).astype(np.uint8)
                        edges = cv2.Canny(mask_u8, 30, 90)
                        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
                        edges = cv2.GaussianBlur(edges, (3, 3), 0).astype(np.float32) / 255.0

                    drawn = self._get_drawn_mask_for_frame(
                        active_item, frame_arr, t=local_t)
                    if drawn is not None and float(drawn.max()) > 0:
                        if drawn.shape[:2] != (h_f, w_f):
                            drawn = cv2.resize(
                                drawn, (w_f, h_f), interpolation=cv2.INTER_LINEAR)
                        drawn_u8 = (np.clip(drawn, 0, 1) * 255).astype(np.uint8)
                        draw_edges = cv2.Canny(drawn_u8, 30, 90)
                        draw_edges = cv2.dilate(draw_edges, np.ones((3, 3), np.uint8), iterations=1)
                        draw_edges = cv2.GaussianBlur(draw_edges, (3, 3), 0).astype(np.float32) / 255.0
                        edges = np.maximum(edges, draw_edges)

                    overlay = frame_arr.copy().astype(np.float32)
                    green = np.array([0.0, 1.0, 0.0], dtype=np.float32).reshape(1, 1, 3)
                    overlay = overlay + edges[..., np.newaxis] * green * 250.0
                    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
                    img = PIL.Image.fromarray(overlay)
                else:
                    frame_arr = np.array(img)
                    frame_arr = self.apply_dreamy_angel_effect(frame_arr, active_item, local_t)
                    img = PIL.Image.fromarray(frame_arr)

            thug_enabled = active_item.get('effect_thug_life_enabled', False)
            if thug_enabled:
                frame_arr = np.array(img)
                frame_arr = self.apply_thug_life_effect(frame_arr, active_item, local_t)
                img = PIL.Image.fromarray(frame_arr)

            film_burn_enabled = active_item.get('effect_film_burn_enabled', False)
            if film_burn_enabled:
                frame_arr = np.array(img)
                frame_arr = self.apply_film_burn_effect(frame_arr, active_item, local_t)
                img = PIL.Image.fromarray(frame_arr)

            sun_glare_enabled = active_item.get('effect_sun_glare_enabled', False)
            if sun_glare_enabled:
                frame_arr = np.array(img)
                frame_arr = self.apply_sun_glare_effect(frame_arr, active_item, local_t)
                img = PIL.Image.fromarray(frame_arr)

            x_flare_enabled = active_item.get('effect_x_flare_enabled', False)
            if x_flare_enabled:
                frame_arr = np.array(img)
                frame_arr = self.apply_x_flare_effect(frame_arr, active_item, local_t)
                img = PIL.Image.fromarray(frame_arr)

            light_flash_enabled = active_item.get('effect_light_flash_enabled', False)
            if light_flash_enabled:
                frame_arr = np.array(img)
                frame_arr = self.apply_light_flash_effect(frame_arr, active_item, local_t)
                img = PIL.Image.fromarray(frame_arr)

            canopy_enabled = active_item.get('effect_canopy_enabled', False)
            if canopy_enabled:
                frame_arr = np.array(img)
                frame_arr = self.apply_canopy_effect(frame_arr, active_item, local_t)
                img = PIL.Image.fromarray(frame_arr)

            # ── 3D TEXT TRACKING ──────────────────────────────────────────
            # Always applied on the final (already-zoomed/panned) frame, at a
            # fixed size and position — a flat AR-doodle-style marker that
            # doesn't scale with any Ken Burns zoom on the clip. Whether it's
            # visible right now is decided inside apply_3d_text_tracking_effect
            # (the "WHEN IT'S VISIBLE" start/end/fade settings).
            try:
                if text_3d_enabled:
                    frame_arr = np.array(img)
                    frame_arr = self.apply_3d_text_tracking_effect(frame_arr, active_item, local_t)
                    img = PIL.Image.fromarray(frame_arr)
            except Exception as ex:
                print("3D Text Tracking error:", ex)
                traceback.print_exc()

            # Draw the move/resize/rotate handles when actively editing this clip's text
            try:
                if (getattr(self, '_3d_text_place_active', False) and self.selected_idx is not None
                        and self.media_queue[self.selected_idx] is active_item):
                    img = self._draw_3d_text_handles(img, active_item)
            except Exception:
                pass
            # ─────────────────────────────────────────────────────────────────

            # ── MOTION TRACK (arrow + name tracking) ────────────────────────
            try:
                if active_item.get('effect_motion_track_enabled', False):
                    frame_arr = np.array(img)
                    frame_arr = self.apply_motion_track_effect(frame_arr, active_item, local_t)
                    img = PIL.Image.fromarray(frame_arr)
            except Exception as ex:
                print("Motion Track error:", ex)
                traceback.print_exc()
            # ─────────────────────────────────────────────────────────────────

            # ── COLOR FILTER ────────────────────────────────────────────────
            try:
                filter_enabled = self._filter_global_enabled.get()
                per_clip = active_item.get('filter_enabled', False)
                if per_clip:
                    filter_enabled = True
                if filter_enabled:
                    frame_arr = np.array(img)
                    if per_clip:
                        fs = active_item.get('filter_style', 'Cinematic Warm')
                        fi = active_item.get('filter_intensity', 1.0)
                        fw = active_item.get('filter_warmth', 0.5)
                        fsat = active_item.get('filter_saturation', 1.0)
                        fb = active_item.get('filter_fade_blacks', 0.15)
                    else:
                        fs = self._filter_style.get()
                        fi = self._filter_intensity.get()
                        fw = self._filter_warmth.get()
                        fsat = self._filter_saturation.get()
                        fb = self._filter_fade_blacks.get()
                    frame_arr = self.apply_color_filter(frame_arr, fs, fi, fw, fsat, fb)
                    img = PIL.Image.fromarray(frame_arr)
            except Exception:
                pass
            # ─────────────────────────────────────────────────────────────────

            # ── TRANSITION BLENDING ──────────────────────────────────────────
            try:
                img = self._apply_transition_blend(img, t, target_w, target_h)
            except Exception:
                pass
            # ─────────────────────────────────────────────────────────────────

            # Cache full-res frame BEFORE thumbnailing — used by person click
            # detection so YOLO runs on the exact same frame the user sees.
            self._preview_full_frame = np.array(img)

            pw = max(self.preview_label.winfo_width(), 320)
            ph = max(self.preview_label.winfo_height(), 180)
            img.thumbnail((pw, ph), PIL.Image.LANCZOS)
            # Store actual display dimensions for click/box coordinate mapping
            self._preview_disp_w, self._preview_disp_h = img.size
            self._preview_label_w = pw
            self._preview_label_h = ph
            self._preview_offset_x = (pw - self._preview_disp_w) // 2
            self._preview_offset_y = (ph - self._preview_disp_h) // 2

            self.preview_img = ImageTk.PhotoImage(img)
            self.preview_label.config(image=self.preview_img, text="")
        except Exception as ex:
            print("PREVIEW ERROR:", ex)
            traceback.print_exc()

    def _get_preview_base_image(self, item, local_t, target_w, target_h, is_mobile):
        """Base clip frame at final canvas size, cached across effects.

        Interactive edits (moving glasses, dragging sliders, painting the
        mask) only re-run the effect; the expensive decode/resize/Ken Burns
        chain is reused from the cache instead of re-rendering from scratch.
        """
        key = self._preview_cache_key(
            item, local_t, target_w, target_h, is_mobile)
        cached = self._preview_base_cache.get(key)
        if cached is not None:
            return cached.copy()
        img = self._render_clip_frame(item, local_t, target_w, target_h, is_mobile)
        if img.size != (target_w, target_h):
            canvas = PIL.Image.new("RGB", (target_w, target_h), (0, 0, 0))
            canvas.paste(img, ((target_w - img.width) // 2,
                               (target_h - img.height) // 2))
            img = canvas
        if len(self._preview_base_cache) >= self._preview_cache_max:
            oldest = next(iter(self._preview_base_cache))
            del self._preview_base_cache[oldest]
        self._preview_base_cache[key] = img.copy()
        return img

    def _render_clip_frame(self, item, local_t, target_w, target_h, is_mobile):
        """Render a single frame from *item* at *local_t* into a PIL Image
        sized to (target_w, target_h).  Handles video, image, and title clips
        including rotation, flip, scale, smart-fill and Ken Burns."""
        scale_val = item.get('scale', 1.0)
        if item['type'] == 'title':
            clip = self.build_finch_title_card(target_w, target_h, item, preview_mode=True)
            clip_dur = clip.duration if clip.duration is not None else 5.0
            if item.get('text'):
                t_start = item.get('text_start', 0.0)
                t_end = item.get('text_end', 3.0)
                if t_start <= local_t <= t_end:
                    lt_t = local_t - t_start
                    lt_dur = t_end - t_start
                    lt_style = item.get('lt_style', 'News Headline')
                    if lt_style == 'News Headline':
                        lt_layers = self.build_news_lower_third(item['text'], target_w, target_h, lt_dur, lt_dur)
                    elif lt_style == 'Purple Designer Box':
                        lt_layers = self.build_designer_lower_third(item['text'], target_w, target_h, lt_dur, lt_dur)
                    elif lt_style == 'Static Aurora Tile (Bracket)':
                        lt_layers = self.build_tile_lower_third(item['text'], target_w, target_h, lt_dur, lt_dur)
                    else:
                        lt_layers = self.build_magical_lower_third(item['text'], target_w, target_h, lt_dur, lt_dur)
                    comp = CompositeVideoClip([clip.set_duration(clip_dur)] + [l.set_start(0.0) for l in lt_layers], size=(target_w, target_h)).set_duration(clip_dur)
                    comp_dur = comp.duration if comp.duration is not None else clip_dur
                    frame_array = comp.get_frame(min(lt_t, max(0.01, comp_dur) - 0.01))
                    comp.close()
                else:
                    frame_array = clip.get_frame(min(max(0, local_t), max(0.01, clip_dur) - 0.01))
            else:
                frame_array = clip.get_frame(min(max(0, local_t), max(0.01, clip_dur) - 0.01))
            img = PIL.Image.fromarray(frame_array)
            clip.close()
            return img

        if item['type'] == 'video' and item.get('path'):
            if item['path'] not in self._clip_cache:
                self._clip_cache_put(item['path'], VideoFileClip(item['path']))
            raw = self._clip_cache[item['path']]
            read_t = item.get('clip_start', 0.0) + local_t
            hl_effect = item.get('_highlight_effect')
            if hl_effect == 'reverse':
                clip_dur = self._item_duration(item)
                read_t = item.get('clip_start', 0.0) + max(0.0, clip_dur - local_t)
            elif hl_effect == 'slowmo_zoom':
                speed = max(0.1, item.get('speed', 0.3))
                read_t = item.get('clip_start', 0.0) + local_t * speed
            if raw.duration is not None:
                read_t = min(read_t, raw.duration - 0.01)
            frame = raw.get_frame(max(0, read_t))
            base_img = PIL.Image.fromarray(frame)
            if hl_effect == 'slowmo_zoom':
                zoom_level = float(item.get('_highlight_zoom', 1.5))
                clip_dur = max(self._item_duration(item), 0.01)
                region_progress = min(max(local_t / clip_dur, 0.0), 1.0)
                current_zoom = 1.0 + (zoom_level - 1.0) * min(1.0, region_progress * 1.5)
                w0, h0 = base_img.size
                new_w = max(1, int(w0 * current_zoom))
                new_h = max(1, int(h0 * current_zoom))
                zoomed = base_img.resize((new_w, new_h), PIL.Image.BILINEAR)
                left = (new_w - w0) // 2
                top = (new_h - h0) // 2
                base_img = zoomed.crop((left, top, left + w0, top + h0))
        elif item['type'] == 'image' and item.get('path'):
            img_path = item['path']
            if img_path not in self._img_cache:
                self._img_cache[img_path] = PIL.Image.open(img_path).convert("RGB").copy()
                if len(self._img_cache) > 20:
                    first_key = next(iter(self._img_cache))
                    del self._img_cache[first_key]
            base_img = self._img_cache[img_path].copy()
        else:
            base_img = PIL.Image.new("RGB", (target_w, target_h), (20, 20, 20))
            ImageDraw.Draw(base_img).text((100, 150), "PLACEHOLDER", fill=(200, 100, 0))
            return base_img

        rot = item.get('rotation', 0)
        if rot != 0:
            base_img = base_img.rotate(-rot, expand=True)
        if item.get('flip_h', False):
            base_img = base_img.transpose(PIL.Image.FLIP_LEFT_RIGHT)
        if item.get('flip_v', False):
            base_img = base_img.transpose(PIL.Image.FLIP_TOP_BOTTOM)

        base_clip = ImageClip(np.array(base_img))
        if self.auto_rotate_var.get():
            if target_w > target_h and base_clip.w < base_clip.h:
                base_clip = self.safe_transform(base_clip, 90, False, False)
            elif target_w < target_h and base_clip.w > base_clip.h:
                base_clip = self.safe_transform(base_clip, -90, False, False)

        if self.smart_fill_var.get():
            base_sf = max(target_w / base_clip.w, target_h / base_clip.h) * scale_val
        else:
            base_sf = min(target_w / base_clip.w, target_h / base_clip.h) * scale_val

        ken_burns = item.get('ken_burns_enabled', False)
        clip_dur = max(self._item_duration(item), 0.01)
        if ken_burns:
            t_prog = min(local_t / clip_dur, 1.0)
            kb_zoom_in = float(item.get('ken_burns_zoom_in', 1.0))
            kb_zoom_out = float(item.get('ken_burns_zoom_out', 1.3))
            kb_pan_x = float(item.get('ken_burns_pan_x', 0.0))
            kb_pan_y = float(item.get('ken_burns_pan_y', 0.0))
            zoom = kb_zoom_in + (kb_zoom_out - kb_zoom_in) * t_prog
            # Ken Burns must COVER the canvas even when Smart Fill is off;
            # starting from the letterbox scale left up to 80% of the frame
            # black and cropped outside the resized image.
            cover_sf = max(target_w / base_clip.w, target_h / base_clip.h) * scale_val
            total_sf = cover_sf * zoom
            new_w = int(round(base_clip.w * total_sf))
            new_h = int(round(base_clip.h * total_sf))
            overscan_x = max(0, (new_w - target_w) / 2.0)
            overscan_y = max(0, (new_h - target_h) / 2.0)
            offset_x = max(-overscan_x, min(overscan_x, kb_pan_x * overscan_x * t_prog))
            offset_y = max(-overscan_y, min(overscan_y, kb_pan_y * overscan_y * t_prog))
            cx = new_w / 2 + offset_x
            cy = new_h / 2 + offset_y
            base_clip = base_clip.fx(vfx.resize, total_sf).fx(vfx.crop, x_center=cx, y_center=cy, width=target_w, height=target_h)
        elif self.smart_fill_var.get():
            new_w = int(base_clip.w * base_sf)
            new_h = int(base_clip.h * base_sf)
            base_clip = base_clip.fx(vfx.resize, base_sf).fx(vfx.crop, x_center=new_w/2, y_center=new_h/2, width=target_w, height=target_h)
        else:
            base_clip = base_clip.fx(vfx.resize, base_sf)

        vlayers = [ColorClip(size=(target_w, target_h), color=(0, 0, 0)).set_duration(clip_dur), base_clip.set_position("center")]
        if item.get('text'):
            t_start = item.get('text_start', 0.0)
            t_end = item.get('text_end', 3.0)
            if t_start <= local_t <= t_end:
                lt_dur = t_end - t_start
                lt_style = item.get('lt_style', 'Static Aurora Tile (Bracket)')
                if lt_style == 'Purple Designer Box':
                    lt_layers = self.build_designer_lower_third(item['text'], target_w, target_h, lt_dur, lt_dur)
                elif lt_style == 'Static Aurora Tile (Bracket)':
                    lt_layers = self.build_tile_lower_third(item['text'], target_w, target_h, lt_dur, lt_dur)
                else:
                    lt_layers = self.build_magical_lower_third(item['text'], target_w, target_h, lt_dur, lt_dur)
                vlayers.extend([l.set_start(0.0) for l in lt_layers])
        comp = CompositeVideoClip(vlayers, size=(target_w, target_h))
        comp_dur = comp.duration if comp.duration is not None else clip_dur
        frame_array = comp.get_frame(min(max(0, local_t), max(0.01, comp_dur) - 0.01))
        img = PIL.Image.fromarray(frame_array)
        comp.close()
        base_clip.close()
        return img
