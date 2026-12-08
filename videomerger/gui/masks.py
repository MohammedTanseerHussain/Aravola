
"""Person mask extraction, refinement and keyframe handling.

Split mechanically from the legacy desktop application.  See
``videomerger.gui.runtime`` for shared imports and lazy MoviePy/Pygame setup.
"""
from __future__ import annotations

import copy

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


def _tracking_mask_iou(a, b, frame_shape, threshold=0.30):
    """IoU between two soft instance masks after safe frame-size alignment."""
    if a is None or b is None:
        return 0.0
    try:
        h, w = int(frame_shape[0]), int(frame_shape[1])
        aa = np.asarray(a, dtype=np.float32)
        bb = np.asarray(b, dtype=np.float32)
        if aa.ndim != 2 or bb.ndim != 2 or aa.size == 0 or bb.size == 0:
            return 0.0
        if aa.shape != (h, w):
            aa = cv2.resize(aa, (w, h), interpolation=cv2.INTER_LINEAR)
        if bb.shape != (h, w):
            bb = cv2.resize(bb, (w, h), interpolation=cv2.INTER_LINEAR)
        aa = np.clip(np.nan_to_num(aa, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
        bb = np.clip(np.nan_to_num(bb, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
        ma, mb = aa >= float(threshold), bb >= float(threshold)
        union = int(np.logical_or(ma, mb).sum())
        return float(np.logical_and(ma, mb).sum()) / union if union else 0.0
    except Exception:
        return 0.0


def _tracking_bbox_iou(a, b):
    """IoU for xy, y, width, height boxes; invalid boxes safely score zero."""
    if a is None or b is None:
        return 0.0
    try:
        ax, ay, aw, ah = [float(v) for v in a]
        bx, by, bw, bh = [float(v) for v in b]
        if min(aw, ah, bw, bh) <= 0:
            return 0.0
        ix1, iy1 = max(ax, bx), max(ay, by)
        ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = max(1.0, aw * ah + bw * bh - inter)
        return float(inter / union)
    except Exception:
        return 0.0


class MasksMixin:
    """Person mask extraction, refinement and keyframe handling."""

    # --- compatibility helpers ------------------------------------------------
    # The complete reference tracking subsystem below replaced several older
    # helpers that the rest of this application still calls (media import,
    # undo/redo, mask painting, thug-life).  These wrappers adapt the old API
    # to the new identity/SAM-based state without changing its behaviour.

    def _invalidate_person_tracking(self, item=None):
        """Clear cached tracking/SAM state after media or history changes."""
        try:
            if item is not None:
                for key in list(item.keys()):
                    if key.startswith(('_gold_outline_flow_cache', 'effect_flow_',
                                       '_sam_', 'effect_track_miss_streak',
                                       'effect_last_match_frame_idx')):
                        item.pop(key, None)
                return
            for queue in (getattr(self, 'media_queue', []) or [],
                          getattr(self, 'bgm_tracks', []) or []):
                for entry in queue:
                    if isinstance(entry, dict):
                        self._invalidate_person_tracking(entry)
            cache = getattr(self, '_person_mask_cache', None)
            if cache is not None:
                cache.clear()
        except Exception as exc:
            print(f"[TRACK] invalidate skipped: {exc}")

    def _warp_person_mask_to_bbox(self, mask, src_bbox, dst_bbox, w, h):
        """Resize/translate a soft mask from one bbox to another (xywh)."""
        if mask is None or src_bbox is None or dst_bbox is None:
            return None
        try:
            arr = np.asarray(mask, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[..., 0]
            sx, sy, sw, sh = [float(v) for v in src_bbox]
            dx, dy, dw, dh = [float(v) for v in dst_bbox]
            if sw <= 0 or sh <= 0 or dw <= 0 or dh <= 0:
                return None
            out = np.zeros((int(h), int(w)), dtype=np.float32)
            x0, y0 = max(0, int(sx)), max(0, int(sy))
            x1, y1 = min(arr.shape[1], int(sx + sw)), min(arr.shape[0], int(sy + sh))
            if x1 <= x0 or y1 <= y0:
                return None
            cropped = arr[y0:y1, x0:x1]
            nx0, ny0 = max(0, int(dx)), max(0, int(dy))
            nx1, ny1 = min(int(w), int(dx + dw)), min(int(h), int(dy + dh))
            if nx1 <= nx0 or ny1 <= ny0:
                return None
            resized = cv2.resize(cropped, (nx1 - nx0, ny1 - ny0),
                                 interpolation=cv2.INTER_LINEAR)
            out[ny0:ny1, nx0:nx1] = resized
            return out
        except Exception:
            return None

    def _mask_from_tracked_bbox(self, item, frame, bbox):
        """Return a soft mask for *bbox*, preferring the stored template."""
        h, w = frame.shape[:2]
        template = item.get('effect_person_mask_template') or item.get('effect_person_mask_painting')
        template_bbox = item.get('effect_person_mask_template_bbox') or item.get('effect_mask_paint_ref_bbox')
        if template is not None and template_bbox is not None:
            warped = self._warp_person_mask_to_bbox(template, template_bbox, bbox, w, h)
            if warped is not None and float(warped.max()) > 0:
                return warped
        return self._make_person_bbox_mask(frame, bbox)

    def _set_person_mask_template(self, item, mask, bbox, ref_wh=None):
        if mask is None or bbox is None:
            return
        try:
            arr = np.clip(np.nan_to_num(np.asarray(mask, dtype=np.float32)), 0.0, 1.0)
            item['effect_person_mask_template'] = arr
            item['effect_person_mask_template_bbox'] = tuple(float(v) for v in bbox)
            item['effect_person_mask_template_ref_wh'] = tuple(ref_wh) if ref_wh else (arr.shape[1], arr.shape[0])
        except Exception:
            pass

    def _rebase_person_mask_edits(self, item, new_bbox, reset=False):
        if new_bbox is None:
            return
        if reset:
            for key in ('effect_mask_painting', 'effect_drawn_mask', 'effect_editing_base_mask'):
                item.pop(key, None)
            item['effect_mask_user_edited'] = False
            item['effect_mask_paint_ref_bbox'] = None
            self._invalidate_person_tracking(item)
            return
        old_bbox = item.get('effect_mask_paint_ref_bbox')
        for key in ('effect_mask_painting', 'effect_drawn_mask', 'effect_editing_base_mask'):
            painting = item.get(key)
            if painting is not None and old_bbox is not None:
                warped = self._warp_person_mask_to_bbox(
                    painting, old_bbox, new_bbox,
                    np.asarray(painting).shape[1], np.asarray(painting).shape[0])
                if warped is not None:
                    item[key] = warped
        item['effect_mask_paint_ref_bbox'] = tuple(float(v) for v in new_bbox)
        self._invalidate_person_tracking(item)

    def _get_person_bbox_for_item(self, frame, item, t=None):
        """Current tracked bbox as (x, y, w, h)."""
        h, w = frame.shape[:2]
        try:
            t_now = self.playhead_t.get() if t is None else float(t)
            frame_idx = int(round(t_now * self._get_tracking_fps(item)))
            _, bbox = self._get_tracked_center_for_frame(item, frame_idx)
            if bbox is not None:
                return tuple(int(round(v)) for v in bbox)
        except Exception:
            pass
        template_bbox = item.get('effect_mask_paint_ref_bbox') or item.get('effect_person_mask_template_bbox')
        if template_bbox is not None:
            return tuple(int(round(v)) for v in template_bbox)
        persons = self._yolo_track(frame)
        if persons:
            chosen = max(persons, key=lambda p: float(p.get('area') or 0))
            return tuple(int(v) for v in chosen['bbox'])
        return (0, 0, w, h)

    def _get_paint_mask_for_frame(self, item, frame, t=None):
        """Painted mask warped from its edit-time bbox to the current frame."""
        painting = item.get('effect_mask_painting')
        if painting is None:
            return None
        cur_bbox = self._get_person_bbox_for_item(frame, item, t=t)
        ref_bbox = item.get('effect_mask_paint_ref_bbox')
        if ref_bbox is None or cur_bbox is None:
            return np.asarray(painting, dtype=np.float32)
        warped = self._warp_person_mask_to_bbox(
            painting, ref_bbox, cur_bbox, frame.shape[1], frame.shape[0])
        return warped if warped is not None else np.asarray(painting, dtype=np.float32)

    def _get_drawn_mask_for_frame(self, item, frame, t=None):
        drawn = item.get('effect_drawn_mask')
        if drawn is None:
            return None
        cur_bbox = self._get_person_bbox_for_item(frame, item, t=t)
        ref_bbox = item.get('effect_mask_paint_ref_bbox')
        if ref_bbox is None or cur_bbox is None:
            return np.asarray(drawn, dtype=np.float32)
        warped = self._warp_person_mask_to_bbox(
            drawn, ref_bbox, cur_bbox, frame.shape[1], frame.shape[0])
        return warped if warped is not None else np.asarray(drawn, dtype=np.float32)

    def _get_edited_person_mask(self, frame, item, t=None):
        """Authored mask when edited, otherwise the tracked instance mask."""
        if item.get('effect_mask_user_edited', False):
            painted = self._get_paint_mask_for_frame(item, frame, t=t)
            if painted is not None and float(np.asarray(painted).max()) > 0:
                return np.asarray(painted, dtype=np.float32)
        try:
            return self._get_selected_person_mask(frame, item, t=t)
        except Exception:
            return self._mask_from_tracked_bbox(
                item, frame, self._get_person_bbox_for_item(frame, item, t=t))

    def _get_tracking_fps(self, item=None):
        """Return the source clip frame rate used by tracking keyframes."""
        candidates = []
        if isinstance(item, dict):
            for key in ("fps", "source_fps", "video_fps", "frame_rate"):
                candidates.append(item.get(key))
            clip = item.get("clip")
            if clip is not None:
                candidates.append(getattr(clip, "fps", None))
        for value in candidates:
            try:
                fps = float(value)
                if np.isfinite(fps) and 1.0 <= fps <= 240.0:
                    return fps
            except (TypeError, ValueError):
                pass
        return 30.0

    def _tracking_frame_index(self, item, time_seconds=None):
        """Convert clip time to a frame index using that clip's FPS."""
        if time_seconds is None:
            time_seconds = self.playhead_t.get()
        try:
            seconds = max(0.0, float(time_seconds))
        except (TypeError, ValueError):
            seconds = 0.0
        return int(round(seconds * self._get_tracking_fps(item)))

    def _tracking_effect_frame_index(self, item, local_time=None):
        """Return the source-frame index for an effect's clip-local time.

        Gold-outline rendering receives ``local_time`` (time from the start
        of the clip), while click anchoring receives a timeline timestamp.
        Passing clip-local time into ``_tracking_frame_index`` incorrectly
        subtracts ``tl_start`` a second time for clips placed later on the
        timeline. Keep the two time domains explicit here.
        """
        if local_time is None:
            return self._tracking_frame_index(item, None)
        if not isinstance(item, dict) or item.get("type") == "image":
            return 0
        try:
            local_time = max(0.0, float(local_time))
        except (TypeError, ValueError):
            local_time = 0.0
        try:
            clip_start = max(0.0, float(item.get("clip_start", 0.0) or 0.0))
        except (TypeError, ValueError):
            clip_start = 0.0

        highlight = item.get("_highlight_effect")
        if highlight == "reverse":
            try:
                duration = max(0.0, float(self._item_duration(item)))
            except Exception:
                duration = 0.0
            source_time = clip_start + max(0.0, duration - local_time)
        elif highlight == "slowmo_zoom":
            try:
                speed = max(0.1, float(item.get("speed", 0.3)))
            except (TypeError, ValueError):
                speed = 0.3
            source_time = clip_start + local_time * speed
        else:
            try:
                speed = max(0.01, float(item.get("speed", 1.0)))
            except (TypeError, ValueError):
                speed = 1.0
            source_time = clip_start + local_time * speed

        return max(0, int(round(source_time * self._get_tracking_fps(item))))

    def _propagate_selected_mask_optical_flow(self, frame, item, t=None):
        """Propagate the click-time silhouette over a short sequential gap.

        DIS optical flow is preferred because it is more robust than the old
        half-resolution Farneback-only path for articulated bodies and camera
        motion. A forward/backward consistency test rejects unreliable warps.
        The propagated mask is a continuity cue and a short-lived fallback;
        detector masks still correct accumulated flow drift whenever identity
        can be verified.
        """
        if frame is None or frame.size == 0:
            return None, False
        try:
            current_idx = self._tracking_effect_frame_index(item, t)
            previous_idx = item.get("effect_flow_frame_idx")
            previous_gray = item.get("effect_flow_prev_gray")
            previous_mask = item.get("effect_flow_prev_mask")
            if previous_idx is None or previous_gray is None or previous_mask is None:
                return None, False

            delta = int(current_idx) - int(previous_idx)
            if delta == 0:
                cached = item.get("effect_flow_last_mask")
                if cached is not None and item.get("effect_flow_last_frame_idx") == current_idx:
                    return np.asarray(cached, dtype=np.float32).copy(), True
                return None, False
            # Preview rendering is intentionally throttled and the editor may
            # request only one frame every 13-17 source frames. A 0.25 s limit
            # rejected those normal preview intervals, so flow was almost never
            # available precisely when the subject moved fastest. Allow a
            # bounded 0.65 s interval; forward/backward consistency, mask area,
            # and the later appearance/identity gate still decide whether this
            # propagated mask is trusted.
            try:
                fps = float(self._get_tracking_fps(item))
            except Exception:
                fps = 30.0
            if not np.isfinite(fps) or fps < 1.0 or fps > 240.0:
                fps = 30.0
            max_flow_gap = max(8, int(round(fps * 0.65)))
            if delta < 1 or delta > max_flow_gap:
                return None, False

            h, w = frame.shape[:2]
            if previous_gray.shape[:2] != (h, w) or previous_mask.shape[:2] != (h, w):
                return None, False

            current_gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            small_w, small_h = max(96, w // 2), max(64, h // 2)
            prev_small = cv2.resize(previous_gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
            curr_small = cv2.resize(current_gray, (small_w, small_h), interpolation=cv2.INTER_AREA)

            # DIS is substantially more stable on articulated motion than
            # Farneback at this preview resolution. Keep a safe fallback for
            # OpenCV builds without DIS support.
            try:
                dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
                dis.setUseSpatialPropagation(True)
                forward_small = dis.calc(prev_small, curr_small, None)
                reverse_small = dis.calc(curr_small, prev_small, None)
            except Exception:
                params = dict(
                    pyr_scale=0.5, levels=4, winsize=25,
                    iterations=4, poly_n=7, poly_sigma=1.5, flags=0
                )
                forward_small = cv2.calcOpticalFlowFarneback(
                    prev_small, curr_small, None, **params
                )
                reverse_small = cv2.calcOpticalFlowFarneback(
                    curr_small, prev_small, None, **params
                )

            forward = cv2.resize(forward_small, (w, h), interpolation=cv2.INTER_LINEAR)
            reverse = cv2.resize(reverse_small, (w, h), interpolation=cv2.INTER_LINEAR)
            sx, sy = w / float(small_w), h / float(small_h)
            forward[..., 0] *= sx
            forward[..., 1] *= sy
            reverse[..., 0] *= sx
            reverse[..., 1] *= sy

            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            warped = cv2.remap(
                np.asarray(previous_mask, dtype=np.float32),
                xx + reverse[..., 0],
                yy + reverse[..., 1],
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            warped = np.clip(np.nan_to_num(warped, nan=0.0), 0.0, 1.0)

            old_area = int((np.asarray(previous_mask) > 0.35).sum())
            new_area = int((warped > 0.35).sum())
            if old_area < 80 or new_area < 60:
                return None, False
            area_ratio = new_area / float(max(1, old_area))
            if area_ratio < 0.28 or area_ratio > 3.0:
                return None, False

            ys, xs = np.where(np.asarray(previous_mask) > 0.55)
            if len(xs) < 30:
                return None, False
            if len(xs) > 700:
                sample = np.linspace(0, len(xs) - 1, 700).astype(int)
                xs, ys = xs[sample], ys[sample]

            fx, fy = forward[ys, xs, 0], forward[ys, xs, 1]
            nx = np.clip(np.rint(xs + fx).astype(int), 0, w - 1)
            ny = np.clip(np.rint(ys + fy).astype(int), 0, h - 1)
            fb_error = np.sqrt(
                (fx + reverse[ny, nx, 0]) ** 2
                + (fy + reverse[ny, nx, 1]) ** 2
            )
            fb_limit = max(3.0, 0.018 * max(h, w))
            if float(np.mean(fb_error < fb_limit)) < 0.32:
                return None, False

            warped = cv2.GaussianBlur(warped, (3, 3), 0)
            ys2, xs2 = np.where(warped > 0.35)
            if len(xs2) < 60:
                return None, False

            item["effect_flow_last_mask"] = warped.copy()
            item["effect_flow_last_frame_idx"] = current_idx
            item["effect_flow_bbox"] = (
                int(xs2.min()), int(ys2.min()),
                int(xs2.max() - xs2.min() + 1),
                int(ys2.max() - ys2.min() + 1),
            )
            item["effect_flow_center"] = (
                float(np.mean(ys2)), float(np.mean(xs2))
            )
            return warped, True
        except Exception as exc:
            print(f"[MASK-FLOW] propagation skipped: {exc}")
            return None, False

    def _commit_flow_only_mask(self, frame, item, flow_mask, frame_idx):
        """Advance a verified short-gap optical-flow mask during detector misses.

        This is used only for a short run of missed/ambiguous detections.
        Forward/backward flow consistency and mask-area checks have already
        passed in _propagate_selected_mask_optical_flow. The bounded hold avoids
        letting optical flow become an unbounded identity tracker.
        """
        if flow_mask is None:
            return None
        try:
            held_frame_idx = item.get("effect_flow_only_last_frame_idx")
            if held_frame_idx is not None and int(held_frame_idx) == int(frame_idx):
                cached = item.get("effect_flow_last_mask")
                if cached is not None:
                    return np.asarray(cached, dtype=np.float32).copy()

            h, w = frame.shape[:2]
            mask = np.asarray(flow_mask, dtype=np.float32)
            if mask.shape[:2] != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
            mask = np.clip(np.nan_to_num(mask, nan=0.0), 0.0, 1.0)
            binary = mask >= 0.30
            ys, xs = np.where(binary)
            if len(xs) < 50:
                return None

            misses = min(int(item.get("effect_track_miss_streak", 0)) + 1, 20)
            if misses > 8:
                return None

            item["effect_track_miss_streak"] = misses
            item["effect_flow_prev_gray"] = cv2.cvtColor(
                frame, cv2.COLOR_RGB2GRAY
            )
            item["effect_flow_prev_mask"] = mask.copy()
            item["effect_flow_frame_idx"] = int(frame_idx)
            item["effect_flow_last_mask"] = mask.copy()
            item["effect_flow_last_frame_idx"] = int(frame_idx)
            item["effect_flow_only_last_frame_idx"] = int(frame_idx)
            item["effect_flow_bbox"] = (
                int(xs.min()), int(ys.min()),
                int(xs.max() - xs.min() + 1),
                int(ys.max() - ys.min() + 1),
            )
            item["effect_flow_center"] = (
                float(np.mean(ys)), float(np.mean(xs))
            )
            print(
                f"[MASK-TRACK] short flow-only hold ({misses}/8) "
                "while detector reacquires selected person"
            )
            return mask
        except Exception as exc:
            print(f"[MASK-FLOW] flow-only hold skipped: {exc}")
            return None

    def _get_selected_person_mask(self, frame, item, t=None):
        """Return a mask for the selected YOLO person without depending on a
        persistent YOLO ID remaining stable across frames.

        The original selection ID is preferred when it is still present and
        matches the saved appearance. If YOLO loses or changes that ID, nearby
        person detections are reacquired using the saved appearance template
        and last confirmed position. A candidate is never accepted from
        position alone.
        """
        if not item.get("effect_yolo_locked", False):
            return self._get_selected_person_mask_legacy(frame, item, t=t)

        h, w = frame.shape[:2]
        empty_mask = np.zeros((h, w), dtype=np.float32)

        try:
            selected_id = int(item.get("effect_selected_person", -1))
        except (TypeError, ValueError):
            selected_id = -1

        if selected_id < 0:
            print("[MASK-TRACK] YOLO selection is invalid; hiding outline")
            return empty_mask

        current_frame_idx = self._tracking_effect_frame_index(item, t)
        predicted_center, predicted_bbox = self._predict_person_position(
            item, cur_w=w, cur_h=h, frame_idx=current_frame_idx
        )
        anchor_predicted_center = predicted_center
        anchor_predicted_bbox = predicted_bbox
        template = item.get("effect_person_template")

        # Use the shared forward/backward-checked flow helper. It only accepts
        # short sequential gaps and rejects unreliable motion before the mask is
        # allowed to influence identity matching.
        flow_mask, flow_reliable = self._propagate_selected_mask_optical_flow(
            frame, item, t=t
        )
        flow_center = flow_bbox = None
        if flow_reliable and flow_mask is not None:
            ys, xs = np.where(flow_mask >= 0.30)
            if xs.size:
                flow_bbox = (int(xs.min()), int(ys.min()), int(xs.max()-xs.min()+1), int(ys.max()-ys.min()+1))
                flow_center = (flow_bbox[1]+flow_bbox[3]/2, flow_bbox[0]+flow_bbox[2]/2)
            else:
                flow_reliable = False
        if flow_reliable and flow_center is not None and flow_bbox is not None:
            predicted_center, predicted_bbox = flow_center, flow_bbox

        # Selected-person tracking must be identity-verified on every frame.
        # Do not return a propagated mask here: optical flow follows pixels,
        # not identities, and can carry the mask onto a nearby child during
        # crossings. The Gold Outline cache already refreshes selected masks
        # on every playback frame; keep this function as the identity gate.
        current_frame_idx = self._tracking_effect_frame_index(item, t)

        try:
            detections = self._yolo_track(
                frame, frame_idx=current_frame_idx, item=item
            )
            item["effect_last_detector_frame_idx"] = current_frame_idx
        except Exception as exc:
            print(f"[MASK-TRACK] YOLO detection failed: {exc}")
            item["effect_track_miss_streak"] = min(
                int(item.get("effect_track_miss_streak", 0)) + 1, 20
            )
            return empty_mask

        people = [
            person for person in detections
            if int(person.get("class_id", 0)) == 0
            and person.get("class_name", "person") == "person"
            and person.get("bbox") is not None
            and person.get("center") is not None
        ]

        # COCO class 32 is "sports ball". When a ball is held against a
        # player's hand or torso, the person instance mask can absorb it into
        # the silhouette. Keep ball masks as exclusion evidence, but never
        # treat them as person-tracking candidates.
        # Keep box-only ball detections too. Some YOLO exports return a valid
        # class-32 box but no usable mask at this confidence/resolution.
        sports_balls = [
            obj for obj in detections
            if int(obj.get("class_id", -1)) == 32
            and obj.get("bbox") is not None
            and float(obj.get("conf", 0.0)) >= 0.28
        ]

        # Some model builds return person boxes without usable instance masks.
        # In that case, attempt a local MediaPipe/GrabCut segmentation for each
        # detected person rather than either drawing a rectangle or dropping
        # the selected subject immediately.
        if people and not any(p.get("raw_mask") is not None for p in people):
            for person in people:
                try:
                    fallback_mask = self._segment_tracked_person(
                        frame, person["bbox"], person.get("center")
                    )
                    if fallback_mask is not None:
                        person["raw_mask"] = fallback_mask
                except Exception as exc:
                    print(f"[MASK-TRACK] fallback segmentation skipped: {exc}")

        people = [p for p in people if p.get("raw_mask") is not None]

        if not people:
            held = (
                self._commit_flow_only_mask(
                    frame, item, flow_mask, current_frame_idx
                )
                if flow_reliable else None
            )
            if held is not None:
                return held
            item["effect_track_miss_streak"] = min(
                int(item.get("effect_track_miss_streak", 0)) + 1, 20
            )
            print("[MASK-TRACK] no person detections; hiding outline")
            return empty_mask

        # Reacquisition is ALWAYS spatially gated around the last confirmed
        # position. Optical flow improves the position estimate, but must not
        # disable the gate: doing so allowed a visually similar nearby person
        # to win on appearance alone during crossings.
        max_distance = None
        nearby = people
        if predicted_center is not None and predicted_bbox is not None:
            bw, bh = float(predicted_bbox[2]), float(predicted_bbox[3])
            ref_diag = float((bw * bw + bh * bh) ** 0.5)
            misses = min(int(item.get("effect_track_miss_streak", 0)), 5)
            expansion = 1.0 + 0.08 * misses

            # The preview commonly advances 13-17 source frames between
            # tracking evaluations. Scale the no-flow retrieval radius by the
            # actual gap since the last identity-confirmed frame; a fixed
            # 0.18-frame gate was rejecting the selected runner even when its
            # immutable appearance score was ~0.95. This only broadens which
            # detections are considered. The strict appearance threshold,
            # runner-up margin, and identity checks below still decide whether
            # a mask can be emitted.
            last_match_idx = item.get("effect_last_match_frame_idx")
            try:
                frames_since_match = max(
                    1, int(current_frame_idx) - int(last_match_idx)
                ) if last_match_idx is not None else 1
            except (TypeError, ValueError):
                frames_since_match = 1
            gap_scale = 1.0 + min(
                0.055 * max(0, frames_since_match - 1), 0.90
            )

            if flow_reliable:
                base_radius = max(ref_diag * 0.95, max(h, w) * 0.045)
                hard_cap = max(h, w) * 0.22
                max_distance = min(base_radius * expansion, hard_cap)
                search_distance = max_distance
            else:
                base_radius = max(ref_diag * 1.20, max(h, w) * 0.060)
                hard_cap = max(h, w) * 0.34
                max_distance = min(
                    base_radius * expansion * gap_scale, hard_cap
                )
                # Candidate retrieval may be broad after a skipped preview
                # interval, but identity verification remains strict.
                search_distance = min(
                    max_distance * 2.25, max(h, w) * 0.48
                )

            nearby = []
            distances = []
            flow_gate_diagnostics = []
            for person in people:
                cy, cx = person["center"]
                distance = (
                    (cx - predicted_center[1]) ** 2
                    + (cy - predicted_center[0]) ** 2
                ) ** 0.5
                distances.append((distance, person))

                # A fast-moving or articulated subject can have a stale box
                # centre even when its propagated silhouette still overlaps
                # the correct detector instance almost perfectly. Do not let
                # the centre-distance gate discard that strong pixel evidence.
                flow_mask_iou = (
                    _tracking_mask_iou(
                        person.get("raw_mask"), flow_mask, (h, w), threshold=0.30
                    )
                    if flow_reliable and flow_mask is not None else 0.0
                )
                flow_box_iou = (
                    _tracking_bbox_iou(person.get("bbox"), flow_bbox)
                    if flow_reliable and flow_bbox is not None else 0.0
                )
                flow_overlap = max(flow_mask_iou, 0.80 * flow_box_iou)
                flow_gate_diagnostics.append((flow_overlap, person))

                if (
                    distance <= search_distance
                    or (flow_reliable and flow_mask_iou >= 0.025)
                    or (flow_reliable and flow_box_iou >= 0.075)
                ):
                    nearby.append(person)

            # Keep a diagnostic that distinguishes a true detector miss from
            # a candidate rejected only because its centre moved farther than
            # the predicted box while its segmentation still overlaps flow.
            if not nearby and distances:
                closest_distance, closest_person = min(
                    distances, key=lambda entry: entry[0]
                )
                best_flow_overlap, best_flow_person = max(
                    flow_gate_diagnostics, key=lambda entry: entry[0]
                )
                print(
                    "[MASK-TRACK] spatial gate rejected all detections; "
                    f"limit={max_distance:.1f}px, "
                    f"search_limit={search_distance:.1f}px, "
                    f"closest={closest_distance:.1f}px, "
                    f"closest_id={closest_person.get('id')}, "
                    f"best_flow_overlap={best_flow_overlap:.3f}, "
                    f"best_flow_id={best_flow_person.get('id')}, "
                    f"misses={misses}, flow={flow_reliable}"
                )

        if not nearby:
            held = (
                self._commit_flow_only_mask(
                    frame, item, flow_mask, current_frame_idx
                )
                if flow_reliable else None
            )
            if held is not None:
                return held
            item["effect_track_miss_streak"] = min(
                int(item.get("effect_track_miss_streak", 0)) + 1, 20
            )
            print(
                f"[MASK-TRACK] no person near last position "
                f"(limit={max_distance:.1f}px); hiding outline"
                if max_distance is not None
                else "[MASK-TRACK] no eligible person; hiding outline"
            )
            return empty_mask

        # Keep an immutable appearance reference from the exact frame the
        # user clicked. The rolling tracking template may adapt over time, but
        # it must never become the sole identity reference: otherwise one
        # early false match can permanently teach the tracker the wrong person.
        identity_template = item.get("effect_identity_template")
        if identity_template is None and template is not None:
            try:
                identity_template = copy.deepcopy(template)
                item["effect_identity_template"] = identity_template
            except Exception:
                identity_template = template

        if identity_template is None:
            # No appearance reference means we cannot safely distinguish
            # people who are close together. Do not guess from a YOLO ID.
            item["effect_track_miss_streak"] = min(
                int(item.get("effect_track_miss_streak", 0)) + 1, 20
            )
            print("[MASK-TRACK] no saved identity template; hiding outline")
            return empty_mask

        # YOLO IDs are temporary labels. Rank candidates using immutable
        # appearance plus overlap with the previous selected mask propagated
        # by optical flow. The detector ID is only a tiny tie-breaker.
        scored = []

        def _mask_iou(a, b, threshold=0.30):
            return _tracking_mask_iou(a, b, (h, w), threshold=threshold)

        def _bbox_iou(a, b):
            return _tracking_bbox_iou(a, b)

        # Dense flow can be numerically valid but semantically wrong after a
        # camera cut, fast motion or a seek. If no nearby detector instance has
        # even a small overlap with the propagated silhouette, disable flow as
        # a hard gate and fall back to appearance + local-template continuity.
        if flow_reliable and flow_mask is not None and nearby:
            probe_overlaps = []
            for candidate in nearby:
                mo = _mask_iou(candidate.get("raw_mask"), flow_mask)
                bo = _bbox_iou(candidate.get("bbox"), flow_bbox)
                probe_overlaps.append(max(mo, 0.80 * bo))
            if not probe_overlaps or max(probe_overlaps) < 0.012:
                print(
                    "[MASK-TRACK] flow cue rejected as stale "
                    "(no candidate overlap); using appearance/context fallback"
                )
                flow_reliable = False
                flow_mask = None
                flow_bbox = None

        # The click-time identity template is immutable for the entire track.
        # Do not blend in a rolling template: it can absorb a nearby person.
        rolling_template = None
        use_rolling_template = False

        # Track the click-time/last-confirmed grayscale patch locally. Unlike
        # detector IDs, this cue is tied to actual image content and helps when
        # several nearby people have similar clothes.
        local_track_center = None
        local_track_score = 0.0
        try:
            patch = item.get("effect_track_template_patch")
            inner = item.get("effect_track_template_inner_offset")
            if (
                patch is not None and inner is not None
                and predicted_center is not None
                and len(inner) >= 4
            ):
                px, py, pbw, pbh = [float(v) for v in inner]
                ph, pw = patch.shape[:2]
                search_center = (
                    float(predicted_center[1]) + pw * 0.5 - (px + pbw * 0.5),
                    float(predicted_center[0]) + ph * 0.5 - (py + pbh * 0.5),
                )
                hit = self._template_track_local(
                    frame, patch, search_center,
                    search_radius=max(12, int(max_distance or max(h, w) * 0.08)),
                    upsample=2,
                )
                if hit is not None:
                    hx, hy, _, _ = hit["bbox"]
                    local_track_center = (
                        float(hy + py + pbh * 0.5),
                        float(hx + px + pbw * 0.5),
                    )
                    local_track_score = float(np.clip((hit["score"] + 1.0) * 0.5, 0.0, 1.0))
        except Exception as exc:
            print(f"[MASK-TRACK] local context cue skipped: {exc}")

        for person in people:
            # Score every detected person. Candidates outside the motion gate
            # remain competitors, preventing a lone wrong nearby detection from
            # being accepted merely because the true subject was missed.
            idx, identity_score = self._match_person_to_template(
                frame, [person], identity_template,
                last_center=None,
                face_buffer=[],
                max_spatial_dist=max_distance,
            )
            if idx != 0 or not np.isfinite(identity_score):
                continue

            appearance = float(identity_score)

            # In clips with several people wearing the same clothes, appearance
            # alone is weak. A candidate whose *instance mask* overlaps the
            # propagated click-time silhouette is stronger evidence of identity.
            candidate_flow_iou = (
                _mask_iou(person.get("raw_mask"), flow_mask)
                if flow_reliable and flow_mask is not None else 0.0
            )
            if appearance < 0.42 and candidate_flow_iou < 0.10:
                continue

            distance = None
            motion_score = 0.5
            if predicted_center is not None and predicted_bbox is not None:
                cy, cx = person["center"]
                distance = float(((cx - predicted_center[1]) ** 2 + (cy - predicted_center[0]) ** 2) ** 0.5)
                if max_distance is not None:
                    motion_score = max(
                        0.0, 1.0 - distance / max(1.0, search_distance)
                    )

            mask_overlap = _mask_iou(person.get("raw_mask"), flow_mask) if flow_reliable else 0.0
            box_overlap = _bbox_iou(person.get("bbox"), flow_bbox) if flow_reliable else 0.0
            continuity = max(mask_overlap, 0.80 * box_overlap)

            context_score = 0.0
            if local_track_center is not None:
                cy, cx = person["center"]
                local_distance = float(
                    ((cx - local_track_center[1]) ** 2
                     + (cy - local_track_center[0]) ** 2) ** 0.5
                )
                local_radius = max(1.0, float(max_distance or max(h, w) * 0.10))
                context_score = local_track_score * max(
                    0.0, 1.0 - local_distance / local_radius
                )

            # The motion gate is a fallback cue, not an absolute veto. A
            # forward/backward-verified flow mask with real overlap is stronger
            # evidence that this is the selected instance than a stale box
            # centre, particularly when the subject changes pose or moves fast.
            within_gate = (
                max_distance is None
                or distance is None
                or distance <= search_distance
                or (flow_reliable and mask_overlap >= 0.025)
                or (flow_reliable and box_overlap >= 0.075)
            )
            if flow_reliable:
                combined = (
                    0.34 * float(appearance)
                    + 0.52 * continuity
                    + 0.09 * motion_score
                    + 0.05 * context_score
                )
            else:
                combined = (
                    0.76 * float(appearance)
                    + 0.14 * motion_score
                    + 0.10 * context_score
                )

            if (
                flow_reliable and max_distance is not None
                and distance is not None and distance > max_distance
                and (mask_overlap >= 0.025 or box_overlap >= 0.075)
            ):
                print(
                    "[MASK-TRACK] flow-overlap rescued candidate outside centre gate "
                    f"(id={person.get('id')}, distance={distance:.1f}px, "
                    f"limit={max_distance:.1f}px, mask_iou={mask_overlap:.3f}, "
                    f"box_iou={box_overlap:.3f})"
                )

            scored.append({
                "combined": float(combined), "appearance": float(appearance),
                "motion": motion_score, "distance": distance,
                "mask_overlap": mask_overlap, "box_overlap": box_overlap,
                "continuity": continuity, "within_gate": within_gate,
                "context_score": context_score, "person": person,
            })

        scored.sort(key=lambda entry: entry["combined"], reverse=True)

        # Dense flow can follow background texture or the wrong side of an
        # occlusion. If the click-time appearance leader is clearly stronger,
        # remains close to the last confirmed position, and has no flow overlap,
        # treat flow as stale for this frame instead of forcing a false
        # continuity rejection. If appearance is not decisive, retain the
        # conservative flow gate and hide the outline.
        if flow_reliable and len(scored) > 0:
            appearance_leader = max(
                scored,
                key=lambda entry: (
                    entry["appearance"],
                    -(entry["distance"] if entry["distance"] is not None else 1e9),
                ),
            )
            flow_leader = max(
                scored,
                key=lambda entry: entry["continuity"],
            )
            if anchor_predicted_center is not None:
                acy, acx = anchor_predicted_center
                lcy, lcx = appearance_leader["person"]["center"]
                leader_distance = float(
                    ((lcx - acx) ** 2 + (lcy - acy) ** 2) ** 0.5
                )
            else:
                leader_distance = appearance_leader.get("distance")
            gate_radius = max(1.0, float(max_distance or max(h, w) * 0.10))
            close_to_anchor = (
                leader_distance is not None
                and float(leader_distance) <= gate_radius * 0.55
            )
            appearance_gap = (
                appearance_leader["appearance"] - flow_leader["appearance"]
            )
            flow_conflicts_with_identity = (
                appearance_leader["continuity"] < 0.012
                and flow_leader is not appearance_leader
                and flow_leader["continuity"] >= 0.025
                and appearance_gap >= 0.085
                and close_to_anchor
            )
            if flow_conflicts_with_identity:
                flow_reliable = False
                flow_mask = None
                flow_bbox = None
                predicted_center = anchor_predicted_center
                predicted_bbox = anchor_predicted_bbox
                for entry in scored:
                    person_center = entry["person"]["center"]
                    if predicted_center is not None:
                        cy, cx = person_center
                        distance = float(
                            ((cx - predicted_center[1]) ** 2
                             + (cy - predicted_center[0]) ** 2) ** 0.5
                        )
                    else:
                        distance = None
                    entry["distance"] = distance
                    entry["motion"] = (
                        max(0.0, 1.0 - distance / max(1.0, max_distance))
                        if distance is not None and max_distance is not None
                        else 0.5
                    )
                    entry["within_gate"] = (
                        max_distance is None or distance is None
                        or distance <= max_distance
                    )
                    entry["combined"] = (
                        0.76 * entry["appearance"]
                        + 0.14 * entry["motion"]
                        + 0.10 * entry["context_score"]
                    )
                scored.sort(
                    key=lambda entry: entry["combined"], reverse=True
                )
                print(
                    "[MASK-TRACK] rejected conflicting optical-flow cue; "
                    "using strong click-time identity + spatial continuity"
                )

        chosen = None
        appearance_score = None
        if scored:
            best = scored[0]
            runner_up_score = scored[1]["combined"] if len(scored) > 1 else -1.0
            score_margin = best["combined"] - runner_up_score
            if flow_reliable:
                # When two people have similar clothing, mask-to-mask temporal
                # overlap is more discriminative than a colour histogram. A
                # strong overlap can therefore confirm the selected subject
                # without an artificial runner-up margin.
                strong_mask_continuity = best["mask_overlap"] >= 0.075
                continuity_ok = (
                    strong_mask_continuity
                    or best["box_overlap"] >= 0.10
                )
                minimum_appearance = 0.40 if strong_mask_continuity else 0.58
                minimum_combined = 0.48 if strong_mask_continuity else 0.56
                minimum_margin = (
                    0.0 if strong_mask_continuity
                    else (0.035 if len(scored) > 1 else 0.0)
                )
            else:
                # Optical flow is often unavailable during preview seeks,
                # frame-rate conversion, dropped frames, or decoder jumps.
                # A grayscale patch match is useful corroboration, but it is
                # NOT guaranteed to succeed when the subject changes pose or
                # scale. The previous gate required context_score >= 0.62
                # unconditionally, which rejected every candidate whenever
                # the local patch matcher returned no useful hit. That is
                # exactly what the user's logs showed (context=0.000).
                #
                # Recovery is now accepted only when the immutable click-time
                # appearance is strong, the candidate remains inside the
                # motion gate, and it is clearly better than competing people.
                # A good local patch match can still independently corroborate
                # the candidate, but its absence no longer makes tracking
                # impossible.
                distance_value = best.get("distance")
                gate_radius = max(
                    1.0, float(search_distance or max_distance or max(h, w) * 0.10)
                )
                motion_ok = (
                    distance_value is not None
                    and float(distance_value) <= gate_radius
                )
                context_ok = best.get("context_score", 0.0) >= 0.62
                if len(scored) > 1:
                    continuity_ok = (
                        context_ok
                        or (
                            motion_ok
                            and best["appearance"] >= 0.80
                            and score_margin >= 0.055
                        )
                    )
                else:
                    continuity_ok = (
                        context_ok
                        or (
                            motion_ok
                            and best["appearance"] >= 0.82
                        )
                    )
                minimum_appearance = 0.80 if len(scored) > 1 else 0.82
                minimum_combined = 0.69 if len(scored) > 1 else 0.70
                minimum_margin = 0.055 if len(scored) > 1 else 0.0
            if (
                best.get("within_gate", False)
                and best["appearance"] >= minimum_appearance
                and best["combined"] >= minimum_combined
                and score_margin >= minimum_margin
                and continuity_ok
            ):
                chosen = best["person"]
                appearance_score = best["appearance"]

        if chosen is None:
            item["effect_track_miss_streak"] = min(
                int(item.get("effect_track_miss_streak", 0)) + 1, 20
            )
            if scored:
                runner_up = (
                    f"{scored[1]['combined']:.3f}" if len(scored) > 1 else "n/a"
                )
                best = scored[0]
                print(
                    "[MASK-TRACK] identity ambiguous; hiding outline "
                    f"(combined={best['combined']:.3f}, "
                    f"appearance={best['appearance']:.3f}, "
                    f"distance={best['distance'] if best['distance'] is not None else 'n/a'}, "
                    f"search_limit={search_distance:.1f}px, "
                    f"runner_up={runner_up}, flow={flow_reliable}, "
                    f"mask_iou={best['mask_overlap']:.3f}, "
                    f"box_iou={best['box_overlap']:.3f}, "
                    f"margin={score_margin:.3f}, "
                    f"in_gate={best.get('within_gate', False)}, "
                    f"context={best.get('context_score', 0.0):.3f})"
                )
            else:
                print(
                    "[MASK-TRACK] no appearance match; "
                    "hiding outline instead of switching identities"
                )
            # Do not jump to a visually similar neighbour, but also do not
            # make the outline blink off for every ambiguous frame. A
            # forward/backward-verified warp is still the selected person's
            # own previous silhouette, so hold it briefly while the detector
            # reacquires the correct instance.
            held = (
                self._commit_flow_only_mask(
                    frame, item, flow_mask, current_frame_idx
                )
                if flow_reliable and flow_mask is not None else None
            )
            if held is not None:
                return held
            return empty_mask

        center = chosen["center"]
        bbox = chosen["bbox"]
        raw_mask = chosen.get("raw_mask")
        if raw_mask is None:
            item["effect_track_miss_streak"] = min(
                int(item.get("effect_track_miss_streak", 0)) + 1, 20
            )
            print("[MASK-TRACK] matched person has no instance mask; hiding outline")
            return empty_mask

        # IMPORTANT: use the exact instance mask belonging to the candidate
        # that passed identity verification. Do not call
        # _segment_tracked_person(frame, bbox): that helper searches cached
        # instances again using bbox overlap and can select a neighbouring
        # person's mask when two people overlap.
        # Keep detector-owned pixels intact; never carve another instance or
        # a ball out of the tracking mask. Rendering has its own silhouette.
        mask = np.array(raw_mask, dtype=np.float32, copy=True)
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = np.nan_to_num(mask, nan=0.0, posinf=0.0, neginf=0.0)
        if mask.max() > 1.0:
            mask /= 255.0
        mask = np.clip(mask, 0.0, 1.0)
        x, y, bw, bh = map(int, bbox)
        x0, y0, x1, y1 = 0, 0, w, h

        # Remove detached raster speckles while preserving meaningful detached
        # limbs. A fixed six-pixel cutoff was too permissive at 960px inference
        # size: isolated 10-40px fragments survived and became bright gold dots.
        # The cutoff scales gently with the selected person's bbox and is capped
        # so small hands/feet are not aggressively discarded.
        binary = (mask[y0:y1, x0:x1] >= 0.32).astype(np.uint8)
        if binary.size:
            count, labels, stats, _ = cv2.connectedComponentsWithStats(
                binary, connectivity=8
            )
            if count > 1:
                roi = mask[y0:y1, x0:x1]
                min_component_area = max(14, min(48, int(round(bw * bh * 0.00012))))
                for label in range(1, count):
                    area = int(stats[label, cv2.CC_STAT_AREA])
                    if area < min_component_area:
                        roi[labels == label] = 0.0
                mask[y0:y1, x0:x1] = roi

        # Preserve edge detail; a very small blur removes raster stair-steps.
        mask = cv2.GaussianBlur(mask, (3, 3), 0)

        if mask.max() <= 0.01:
            print("[MASK-TRACK] matched person produced an empty mask")
            return empty_mask

        # Keep the original click-time ID as the selection identity. Track
        # the most recently confirmed detector ID separately so the next
        # frame can prefer continuity without trusting the ID by itself.
        previous_detection_id = item.get("effect_last_yolo_detection_id")
        current_detection_id = chosen.get("id")
        item["effect_last_yolo_detection_id"] = current_detection_id
        self._update_tracking_keyframe(
            item, frame, center, bbox, match_score=appearance_score, t=t, person_mask=mask
        )
        item["effect_track_miss_streak"] = 0
        item.pop("effect_flow_only_last_frame_idx", None)
        item["effect_last_match_frame_idx"] = self._tracking_effect_frame_index(item, t)
        try:
            current_gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            item["effect_flow_prev_gray"] = current_gray
            item["effect_flow_prev_mask"] = mask.copy()
            item["effect_flow_frame_idx"] = current_frame_idx
            item["effect_flow_last_mask"] = mask.copy()
            item["effect_flow_last_frame_idx"] = current_frame_idx
            item["effect_flow_bbox"] = tuple(bbox)
            item["effect_flow_center"] = tuple(center)
        except Exception as exc:
            print(f"[MASK-FLOW] could not update optical-flow anchor: {exc}")

        # Log only when the confirmed detector ID changes. The previous
        # implementation printed a reacquisition line on every frame when
        # the click-time ID differed from the current YOLO ID, creating huge
        # terminal output even when tracking was stable.
        if current_detection_id != previous_detection_id:
            if current_detection_id != selected_id:
                print(
                    f"[MASK-TRACK] selected person confirmed under YOLO ID "
                    f"{current_detection_id} (original click ID {selected_id}); "
                    f"appearance={appearance_score:.3f}"
                )
            else:
                print(
                    f"[MASK-TRACK] original YOLO ID {selected_id} confirmed; "
                    f"appearance={appearance_score if appearance_score is not None else 'ID-only'}"
                )
        return mask

    def _get_selected_person_mask_legacy(self, frame, item, t=None):
        """Legacy position/appearance tracking for non-YOLO selections."""
        """Return a mask only when the selected person's identity is verified.

        A missed match produces an empty mask rather than transferring the
        outline to another person.
        """
        selected_id = int(item.get('effect_selected_person', -1))
        if selected_id < 0 and selected_id != -2:
            mask = self._get_mediapipe_mask(frame)
            if mask is not None:
                return mask
            h, w = frame.shape[:2]
            return self._generate_mask_from_bbox(
                frame, (w // 4, h // 4, w // 2, h // 2)
            )

        h, w = frame.shape[:2]
        empty_mask = np.zeros((h, w), dtype=np.float32)
        keyframes = item.get('effect_tracking_keyframes', {})
        predicted_center, predicted_bbox = self._predict_person_position(
            item, cur_w=w, cur_h=h
        )
        template = item.get('effect_person_template')
        if t is None:
            frame_idx = self._tracking_frame_index(item, None)
        else:
            frame_idx = self._tracking_effect_frame_index(item, t)

        def ready_mask(raw_mask, center, bbox):
            if raw_mask is None:
                return None
            mask = raw_mask
            if mask.shape[:2] != (h, w):
                mask = cv2.resize(
                    mask, (w, h), interpolation=cv2.INTER_LINEAR
                )
            mask = self._trim_mask_overlap(mask, center, bbox)
            if mask is None or mask.max() <= 0.01:
                return None
            return mask

        def make_verified_mask(person, appearance_score):
            if appearance_score is None or appearance_score < 0.35:
                return None
            center = person.get('center')
            bbox = person.get('bbox')
            if center is None or bbox is None:
                return None

            context_score = self._verify_local_context(
                item, frame, (center[1], center[0])
            )
            # A candidate is accepted only when the saved local context
            # template can actually verify it. Missing context is not proof
            # of identity, so fail closed instead of switching people.
            if context_score is None or context_score < 0.25:
                print(
                    "[MASK-TRACK] rejected candidate: "
                    f"appearance={appearance_score:.3f}, "
                    f"context={context_score}"
                )
                return None

            self._update_tracking_keyframe(
                item, frame, center, bbox,
                match_score=appearance_score, t=t
            )
            item['effect_track_miss_streak'] = 0

            raw_mask = ready_mask(
                person.get('raw_mask'), center, bbox
            )
            if raw_mask is not None:
                return raw_mask

            refined = self._segment_tracked_person(frame, bbox, center)
            if refined is not None and refined.max() > 0.01:
                cleaned = ready_mask(refined, center, bbox)
                if cleaned is not None:
                    return cleaned
                return refined
            return self._make_person_bbox_mask(frame, bbox)

        # An exact keyframe is a user-confirmed anchor for this frame.
        exact_kf = keyframes.get(str(frame_idx))
        if exact_kf is not None:
            center = exact_kf.get('center')
            bbox = exact_kf.get('bbox')
            if center is not None and bbox is not None:
                ref_w, ref_h = exact_kf.get('ref_w'), exact_kf.get('ref_h')
                if ref_w and ref_h and (ref_w != w or ref_h != h):
                    sx, sy = w / ref_w, h / ref_h
                    center = (center[0] * sy, center[1] * sx)
                    bbox = (
                        bbox[0] * sx, bbox[1] * sy,
                        bbox[2] * sx, bbox[3] * sy,
                    )
                item['effect_track_miss_streak'] = 0
                item['effect_last_match_frame_idx'] = frame_idx
                refined = self._segment_tracked_person(
                    frame, bbox, center
                )
                if refined is not None and refined.max() > 0.01:
                    cleaned = ready_mask(refined, center, bbox)
                    if cleaned is not None:
                        return cleaned
                    return refined
                return self._make_person_bbox_mask(frame, bbox)

        # Stage 1: local template correlation plus mandatory context check.
        patch = item.get('effect_track_template_patch')
        if patch is not None and predicted_center is not None:
            offset = item.get('effect_track_template_inner_offset')
            ref_w, ref_h = item.get(
                'effect_track_template_ref_wh', (None, None)
            )
            match_patch, match_offset = patch, offset

            if ref_w and ref_h and (ref_w != w or ref_h != h):
                sx, sy = w / ref_w, h / ref_h
                try:
                    match_patch = cv2.resize(
                        patch,
                        (
                            max(3, int(patch.shape[1] * sx)),
                            max(3, int(patch.shape[0] * sy)),
                        ),
                        interpolation=cv2.INTER_LINEAR,
                    )
                    if offset:
                        match_offset = (
                            int(offset[0] * sx),
                            int(offset[1] * sy),
                            int(offset[2] * sx),
                            int(offset[3] * sy),
                        )
                except Exception:
                    match_patch, match_offset = patch, offset

            if predicted_bbox:
                obj_w, obj_h = predicted_bbox[2:4]
            elif match_offset:
                obj_w, obj_h = match_offset[2:4]
            else:
                obj_w, obj_h = (
                    match_patch.shape[1], match_patch.shape[0]
                )

            misses = int(item.get('effect_track_miss_streak', 0))
            search_radius = int(
                max(min(int(max(obj_w, obj_h) * 1.1), 80), 9)
                * (1.0 + min(misses, 6) * 0.25)
            )
            local_hit = self._template_track_local(
                frame, match_patch,
                (predicted_center[1], predicted_center[0]),
                search_radius,
            )

            if (
                local_hit is not None
                and local_hit.get('score', 0) >= 0.48
            ):
                px, py, pw, ph = local_hit['bbox']
                if match_offset:
                    ox, oy, bw, bh = match_offset
                    bbox = (px + ox, py + oy, bw, bh)
                else:
                    bbox = (px, py, pw, ph)

                center = (
                    bbox[1] + bbox[3] / 2.0,
                    bbox[0] + bbox[2] / 2.0,
                )
                context_score = self._verify_local_context(
                    item, frame, (center[1], center[0])
                )

                if context_score is not None and context_score >= 0.25:
                    self._update_tracking_keyframe(
                        item, frame, center, bbox,
                        match_score=local_hit['score'], t=t
                    )
                    item['effect_track_miss_streak'] = 0
                    refined = self._segment_tracked_person(
                        frame, bbox, center
                    )
                    if refined is not None and refined.max() > 0.01:
                        cleaned = ready_mask(refined, center, bbox)
                        if cleaned is not None:
                            return cleaned
                        return refined
                    return self._make_person_bbox_mask(frame, bbox)

                print(
                    "[MASK-TRACK] local match rejected: "
                    f"correlation={local_hit['score']:.3f}, "
                    f"context={context_score}"
                )

            item['effect_track_miss_streak'] = min(misses + 1, 8)

        # Stage 2: detector reacquisition. It must be close to the last
        # confirmed position and pass appearance AND context verification.
        if (
            predicted_center is not None
            and predicted_bbox is not None
            and template is not None
        ):
            yolo_persons = [
                person for person in self._yolo_track(
                    frame, frame_idx=current_frame_idx, item=item
                )
                if int(person.get('class_id', 0)) == 0
                and person.get('class_name', 'person') == 'person'
                and person.get('center') is not None
                and person.get('bbox') is not None
            ]

            # When the user selected a YOLO tracking ID, reacquisition must
            # use that exact ID. Never let appearance similarity silently
            # substitute a nearby person with similar clothing.
            # A BoT-SORT ID is authoritative only within the tracker session
            # in which the click occurred. After a timeline seek/source reset,
            # IDs are regenerated; use the immutable click-time appearance
            # template and spatial gate instead of filtering on a stale ID.
            selected_tracker_generation = item.get('effect_yolo_tracker_generation')
            same_tracker_session = (
                selected_tracker_generation is not None
                and selected_tracker_generation
                == getattr(self, '_yolo_tracker_generation', None)
            )
            if item.get('effect_yolo_locked', False) and same_tracker_session:
                selected_id = item.get('effect_selected_person', -1)
                try:
                    selected_id = int(selected_id)
                except (TypeError, ValueError):
                    selected_id = -1
                yolo_persons = [
                    person for person in yolo_persons
                    if person.get('track_id_valid', False)
                    and person.get('id') is not None
                    and int(person.get('id')) == selected_id
                ]

            bw, bh = predicted_bbox[2], predicted_bbox[3]
            ref_diag = (bw * bw + bh * bh) ** 0.5
            max_distance = min(
                max(ref_diag * 2.5, max(h, w) * 0.035),
                max(h, w) * 0.10,
            )
            nearby = []
            for person in yolo_persons:
                cy, cx = person['center']
                distance = (
                    (cx - predicted_center[1]) ** 2
                    + (cy - predicted_center[0]) ** 2
                ) ** 0.5
                if distance <= max_distance:
                    nearby.append((person, distance))

            if nearby:
                nearby.sort(key=lambda pair: pair[1])
                candidates = [person for person, _ in nearby[:5]]
                best_idx, best_score = self._match_person_to_template(
                    frame, candidates, template,
                    last_center=predicted_center,
                    face_buffer=item.get('effect_face_buffer', []),
                    max_spatial_dist=max_distance,
                )
                if best_idx >= 0:
                    accepted_mask = make_verified_mask(
                        candidates[best_idx], best_score
                    )
                    if accepted_mask is not None:
                        return accepted_mask

        # Fail closed: never paint at a stale predicted position after
        # identity verification fails.
        item['effect_track_miss_streak'] = min(
            int(item.get('effect_track_miss_streak', 0)) + 1, 8
        )
        return empty_mask

    def _color_segment_person(self, frame, click_x, click_y, radius=None):
        """Build a person mask by sampling colors around the click point and
        using HSV back-projection + GrabCut. This avoids MediaPipe noise entirely."""
        h, w = frame.shape[:2]
        if radius is None:
            radius = max(30, min(h, w) // 10)

        # Sample colors from a small patch around the click point
        x0 = max(0, click_x - radius)
        y0 = max(0, click_y - radius)
        x1 = min(w, click_x + radius)
        y1 = min(h, click_y + radius)
        sample_patch = frame[y0:y1, x0:x1]
        if sample_patch.size == 0:
            return np.zeros((h, w), dtype=np.float32)

        # Build 2D HSV histogram (H+S) from the sample patch
        hsv_sample = cv2.cvtColor(sample_patch, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv_sample], [0, 1], None, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)

        # Back-project onto full frame
        hsv_full = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        back_proj = cv2.calcBackProject([hsv_full], [0, 1], hist, [0, 180, 0, 256], 1.0)

        # Threshold to get binary mask
        _, mask = cv2.threshold(back_proj, 30, 255, cv2.THRESH_BINARY)

        # Morphological cleanup
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.medianBlur(mask, 7)

        # Find connected components, keep the one nearest to click
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        best_label = -1
        best_dist = float('inf')
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 500:
                continue
            cx, cy = centroids[i]
            dist = ((click_x - cx) ** 2 + (click_y - cy) ** 2) ** 0.5
            if dist < best_dist:
                best_dist = dist
                best_label = i
        if best_label < 0:
            return np.zeros((h, w), dtype=np.float32)

        clean = np.zeros((h, w), dtype=np.uint8)
        clean[labels == best_label] = 255

        # GrabCut refinement using the color mask as guide
        comp_x = stats[best_label, cv2.CC_STAT_LEFT]
        comp_y = stats[best_label, cv2.CC_STAT_TOP]
        comp_w = stats[best_label, cv2.CC_STAT_WIDTH]
        comp_h = stats[best_label, cv2.CC_STAT_HEIGHT]
        pad_x = max(15, int(comp_w * 0.15))
        pad_y = max(15, int(comp_h * 0.15))
        rx0 = max(0, comp_x - pad_x)
        ry0 = max(0, comp_y - pad_y)
        rx1 = min(w, comp_x + comp_w + pad_x)
        ry1 = min(h, comp_y + comp_h + pad_y)
        if rx1 - rx0 >= 30 and ry1 - ry0 >= 30:
            try:
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                gc_mask = np.zeros((h, w), np.uint8)
                gc_mask[:] = cv2.GC_BGD
                gc_mask[ry0:ry1, rx0:rx1] = cv2.GC_PR_FGD
                gc_mask[clean > 200] = cv2.GC_FGD
                bgd_model = np.zeros((1, 64), np.float64)
                fgd_model = np.zeros((1, 64), np.float64)
                rect = (rx0, ry0, rx1 - rx0, ry1 - ry0)
                cv2.grabCut(frame_bgr, gc_mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
                clean = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            except Exception:
                pass

        result = clean.astype(np.float32) / 255.0
        result = cv2.GaussianBlur(result, (5, 5), 0)
        return result

    def _clean_person_mask(self, mask, reference_center=None, bbox=None, frame=None):
        """Remove noise and produce a tight person mask.
        Uses morphological cleanup, connected-component filtering, and optionally
        GrabCut (when frame+bbox provided) to separate person from background using color."""
        h, w = mask.shape[:2]
        mask_uint8 = (mask * 255).astype(np.uint8)

        # --- Stage 1: Morphological cleanup ---
        erode_k = np.ones((7, 7), np.uint8)
        mask_uint8 = cv2.erode(mask_uint8, erode_k, iterations=3)
        open_k = np.ones((5, 5), np.uint8)
        mask_uint8 = cv2.morphologyEx(mask_uint8, cv2.MORPH_OPEN, open_k, iterations=2)
        mask_uint8 = cv2.medianBlur(mask_uint8, 7)

        # --- Stage 2: Connected-component spatial filter ---

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)
        if num_labels <= 1:
            return np.zeros((h, w), dtype=np.float32)

        best_label = -1
        best_score = -1
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 150:
                continue
            cx, cy = centroids[i]
            if bbox is not None:
                bx, by, bw, bh = bbox
                pad_x = int(bw * 0.3)
                pad_y = int(bh * 0.3)
                bx0, by0 = max(0, bx - pad_x), max(0, by - pad_y)
                bx1, by1 = min(w, bx + bw + pad_x), min(h, by + bh + pad_y)
                if cx < bx0 or cx > bx1 or cy < by0 or cy > by1:
                    continue
            if reference_center is not None:
                rcx, rcy = reference_center[1], reference_center[0]
                dist = ((cx - rcx) ** 2 + (cy - rcy) ** 2) ** 0.5
                score = area - dist * 100
            else:
                score = area
            if score > best_score:
                best_score = score
                best_label = i

        if best_label < 0:
            return np.zeros((h, w), dtype=np.float32)

        clean = np.zeros_like(mask_uint8)
        clean[labels == best_label] = mask_uint8[labels == best_label]

        # --- Stage 3: GrabCut refinement (separate person from background by color) ---
        if frame is not None and bbox is not None:
            refined = self._refine_mask_grabcut(frame, clean, bbox)
            if refined is not None:
                clean = refined

        # --- Stage 4: Final polish ---
        close_k = np.ones((9, 9), np.uint8)
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, close_k, iterations=2)
        result = clean.astype(np.float32) / 255.0
        result = cv2.GaussianBlur(result, (5, 5), 0)
        return result

    def _refine_mask_grabcut(self, frame, mask_uint8, bbox):
        """Use GrabCut in RECT-ONLY mode to separate person from background by color.
        First erodes aggressively to find the person's core, then uses that tight
        bbox for GrabCut so background objects outside the core are excluded."""
        h, w = frame.shape[:2]

        # Step 1: Erode aggressively to find the person's inner core
        core = cv2.erode(mask_uint8, np.ones((11, 11), np.uint8), iterations=5)
        core = cv2.medianBlur(core, 7)
        core_binary = (core > 127).astype(np.uint8)

        # Step 2: Find the core's bbox (tight around the person only)
        ys, xs = np.where(core_binary > 0)
        if len(xs) < 100 or len(ys) < 100:
            return None
        cx0, cy0 = int(xs.min()), int(ys.min())
        cx1, cy1 = int(xs.max()), int(ys.max())
        core_w = cx1 - cx0
        core_h = cy1 - cy0
        if core_w < 15 or core_h < 15:
            return None

        # Step 3: Expand core bbox with padding for GrabCut context
        pad_x = max(15, int(core_w * 0.2))
        pad_y = max(15, int(core_h * 0.2))
        rx0 = max(0, cx0 - pad_x)
        ry0 = max(0, cy0 - pad_y)
        rx1 = min(w, cx1 + pad_x)
        ry1 = min(h, cy1 + pad_y)
        if rx1 - rx0 < 30 or ry1 - ry0 < 30:
            return None

        try:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            bgd_model = np.zeros((1, 64), np.float64)
            fgd_model = np.zeros((1, 64), np.float64)
            rect = (rx0, ry0, rx1 - rx0, ry1 - ry0)
            gc_mask = np.zeros((h, w), np.uint8)
            # Pure rectangle mode — GrabCut figures out person by color
            cv2.grabCut(frame_bgr, gc_mask, rect, bgd_model, fgd_model, 8, cv2.GC_INIT_WITH_RECT)
            result = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

            # Step 4: Keep only the largest component overlapping the core center
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(result, connectivity=8)
            core_cx = (cx0 + cx1) // 2
            core_cy = (cy0 + cy1) // 2
            best_label = -1
            best_area = 0
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                if area < 300:
                    continue
                ccx = stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] // 2
                ccy = stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] // 2
                dist = ((ccx - core_cx) ** 2 + (ccy - core_cy) ** 2) ** 0.5
                max_dist = max(core_w, core_h) * 0.7
                if dist < max_dist and area > best_area:
                    best_area = area
                    best_label = i
            if best_label > 0:
                refined = np.zeros_like(result)
                refined[labels == best_label] = 255
                return refined
        except Exception as e:
            print(f"GrabCut refinement failed: {e}")
        return None

    def _predict_person_position(self, item, cur_w=None, cur_h=None, frame_idx=None):
        """Predict the selected person's centre from recent confirmed keyframes.

        The former implementation always returned the last confirmed centre.
        That is safe for static objects but systematically lags behind a person
        who is running, especially when optical flow is unavailable during a
        preview seek or dropped frames. This version uses a short robust
        median-velocity estimate from confirmed keyframes. It never changes
        identity evidence: the predicted location only guides the detector
        search window, and appearance/mask checks still decide the match.

        `cur_w`/`cur_h`` rescale coordinates captured at preview resolution.
        `frame_idx` is a source-frame index; if omitted, the current timeline
        position is used for backward compatibility.
        """
        keyframes = item.get('effect_tracking_keyframes', {})
        if not keyframes:
            return None, None

        try:
            sorted_keys = sorted(keyframes.keys(), key=lambda k: int(k))
            if not sorted_keys:
                return None, None
            latest_key = sorted_keys[-1]
            latest_idx = int(latest_key)
            latest = keyframes[latest_key]
            center = latest.get('center')
            bbox = latest.get('bbox')
            if center is None or bbox is None:
                return None, None

            ref_w, ref_h = latest.get('ref_w'), latest.get('ref_h')
            if cur_w and cur_h and ref_w and ref_h:
                sx, sy = float(cur_w) / float(ref_w), float(cur_h) / float(ref_h)
            else:
                sx = sy = 1.0

            cy = float(center[0]) * sy
            cx = float(center[1]) * sx
            bx, by, bw, bh = (
                float(bbox[0]) * sx, float(bbox[1]) * sy,
                float(bbox[2]) * sx, float(bbox[3]) * sy,
            )

            if frame_idx is None:
                try:
                    frame_idx = self._tracking_frame_index(item, None)
                except Exception:
                    frame_idx = latest_idx
            target_idx = max(latest_idx, int(frame_idx))
            delta = target_idx - latest_idx

            # Estimate velocity from the last few accepted matches. Median
            # velocity suppresses one-off detector jitter and remains useful
            # when a preview frame is skipped.
            if delta > 0 and len(sorted_keys) >= 2:
                recent = sorted_keys[-4:]
                velocities_x, velocities_y = [], []
                for k0, k1 in zip(recent[:-1], recent[1:]):
                    i0, i1 = int(k0), int(k1)
                    dt = i1 - i0
                    if dt <= 0:
                        continue
                    c0 = keyframes[k0].get('center')
                    c1 = keyframes[k1].get('center')
                    if c0 is None or c1 is None:
                        continue
                    velocities_y.append(
                        (float(c1[0]) - float(c0[0])) * sy / dt
                    )
                    velocities_x.append(
                        (float(c1[1]) - float(c0[1])) * sx / dt
                    )

                if velocities_x and velocities_y:
                    vx = float(np.median(velocities_x))
                    vy = float(np.median(velocities_y))
                    speed = float((vx * vx + vy * vy) ** 0.5)
                    frame_diag = float((float(cur_w or ref_w or 1) ** 2
                                        + float(cur_h or ref_h or 1) ** 2) ** 0.5)
                    person_diag = float((bw * bw + bh * bh) ** 0.5)
                    # Reject implausible velocity caused by a bad keyframe.
                    max_speed = max(3.0, min(person_diag * 0.18, frame_diag * 0.035))
                    if speed > max_speed and speed > 1e-6:
                        scale = max_speed / speed
                        vx *= scale
                        vy *= scale

                    # Preview tracking can be evaluated every 13-17 frames,
                    # not necessarily on every decoded source frame. Predict
                    # across that real interval instead of stopping at 8 frames.
                    predict_frames = min(delta, 16)
                    dx, dy = vx * predict_frames, vy * predict_frames
                    max_shift = max(person_diag * 1.20, frame_diag * 0.075)
                    shift = float((dx * dx + dy * dy) ** 0.5)
                    if shift > max_shift and shift > 1e-6:
                        scale = max_shift / shift
                        dx *= scale
                        dy *= scale
                    cx += dx
                    cy += dy
                    bx += dx
                    by += dy

            predicted_center = (cy, cx)
            predicted_bbox = (bx, by, bw, bh)
            return predicted_center, predicted_bbox

        except Exception as exc:
            print(f"[MASK-TRACK] motion prediction skipped: {exc}")
            return None, None

    def _update_tracking_keyframe(self, item, frame, center, bbox, match_score=None, t=None, person_mask=None):
        """Store or update the latest tracking keyframe and face buffer.
        Only updates on high-confidence matches to prevent drift.
        `t`: the actual time (seconds) of the frame being processed.
        IMPORTANT: this must be the frame's own time, not read from the
        live GUI playhead -- during export, frames are rendered one after
        another with no relation to wherever the playhead slider happens
        to be sitting, so relying on it collapses every exported frame's
        keyframe onto the same timestamp, silently breaking velocity
        prediction and the drift-history entirely. Falls back to the
        live playhead only when `t` isn't supplied (e.g. interactive
        mask-painting UI callers that only ever run against the frame
        currently on screen).
        `match_score`, if given, also gates whether the local-tracking
        template patch gets refreshed from this position (see
        _maybe_refresh_track_template) -- a low-confidence fallback match
        shouldn't be allowed to slowly drag that patch toward the wrong
        object.
        Face features are appended to a rolling buffer (not blended),
        so the system remembers the person at different distances/angles."""
        if t is None:
            frame_idx = self._tracking_frame_index(item, None)
        else:
            frame_idx = self._tracking_effect_frame_index(item, t)
        keyframes = item.get('effect_tracking_keyframes', {})

        # Sanity-check the new position against where we predicted this
        # object to be, using a SIZE-AWARE radius (see the note in
        # _get_motion_track_position). A wildly-off position isn't just
        # a bad appearance-template update — if it gets written into the
        # keyframe history unconditionally (the old behaviour), it also
        # poisons the velocity prediction used for every frame after this
        # one, letting a single bad match cascade into a runaway drift
        # instead of self-correcting.
        num_keyframes = len(keyframes)
        h, w = frame.shape[:2]
        predicted_center, _ = self._predict_person_position(item, cur_w=w, cur_h=h, frame_idx=frame_idx)
        max_dim = max(h, w)
        bw, bh = bbox[2], bbox[3]
        ref_diag = (bw ** 2 + bh ** 2) ** 0.5 if (bw and bh) else max_dim * 0.04
        max_drift = min(max(ref_diag * 4.0, max_dim * 0.05), max_dim * 0.16)

        if predicted_center is not None and num_keyframes > 3:
            pcx, pcy = predicted_center[1], predicted_center[0]
            cx, cy = center[1], center[0]
            dist = ((pcx - cx) ** 2 + (pcy - cy) ** 2) ** 0.5
            if dist > max_drift:
                return  # don't let a far-off match corrupt the tracking history

        key = str(frame_idx)
        keyframes[key] = {
            'center': center,
            'bbox': bbox,
            'time': t,
            'ref_w': w,
            'ref_h': h,
        }
        # Keep only last 60 keyframes
        if len(keyframes) > 60:
            sorted_keys = sorted(keyframes.keys(), key=lambda k: int(k))
            for old_key in sorted_keys[:-60]:
                del keyframes[old_key]
        item['effect_tracking_keyframes'] = keyframes
        if item.get('effect_yolo_locked', False):
            # Keep the click-time appearance and local image patch immutable.
            # A false match must never teach the tracker a new identity.
            return

        self._maybe_refresh_track_template(item, frame, bbox, score=match_score)
        new_app = self._get_person_appearance(frame, bbox, person_mask)
        if new_app is None:
            return
        face_buffer = item.get('effect_face_buffer', [])
        if new_app.get('face_embedding') is not None or new_app.get('face_hist') is not None:
            face_buffer.append(new_app)
        if len(face_buffer) > 12:
            face_buffer = face_buffer[-12:]
        item['effect_face_buffer'] = face_buffer
        old_template = item.get('effect_person_template')
        if old_template is not None and new_app.get('body_hist') is not None and old_template.get('body_hist') is not None:
            new_app['body_hist'] = old_template['body_hist'] * 0.8 + new_app['body_hist'] * 0.2
        item['effect_person_template'] = new_app

    def _trim_mask_overlap(self, mask, center, bbox):
        """Light cleanup to remove edge bleed from nearby people.
        Trims overlapping edges and keeps only the main person blob."""
        h, w = mask.shape[:2]
        mask_uint8 = (mask * 255).astype(np.uint8) if mask.dtype != np.uint8 else mask

        # Light erosion to trim thin overlapping edges
        erode_k = np.ones((3, 3), np.uint8)
        trimmed = cv2.erode(mask_uint8, erode_k, iterations=1)

        # Keep only the largest connected component near the person's center
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(trimmed, connectivity=8)
        if num_labels <= 1:
            return mask  # nothing to trim

        cx, cy = center[1], center[0]
        best_label = -1
        best_score = -1
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 200:
                continue
            ccx, ccy = centroids[i]
            dist = ((cx - ccx) ** 2 + (cy - ccy) ** 2) ** 0.5
            # Score: large area + close to center = best
            score = area - dist * 30
            if score > best_score:
                best_score = score
                best_label = i

        if best_label < 0:
            return mask

        clean = np.zeros_like(mask_uint8)
        clean[labels == best_label] = mask_uint8[labels == best_label]
        result = clean.astype(np.float32) / 255.0
        result = cv2.GaussianBlur(result, (3, 3), 0)
        return result

    def _make_person_bbox_mask(self, frame, bbox, full_mask=None):
        """Create a person mask by isolating a bbox region from a full mask,
        or generating a GrabCut mask when no full mask is available."""
        h, w = frame.shape[:2]
        x, y, bw, bh = bbox
        pad_x = int(bw * 0.15)
        pad_y = int(bh * 0.10)
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(w, x + bw + pad_x)
        y1 = min(h, y + bh + pad_y)
        if full_mask is not None:
            person_mask = np.zeros((h, w), dtype=np.float32)
            person_mask[y0:y1, x0:x1] = full_mask[y0:y1, x0:x1]
            # Clean up: keep only the largest connected component in the bbox
            binary = (person_mask > 0.3).astype(np.uint8)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            if num_labels > 1:
                # Find largest component that overlaps the bbox center
                cx, cy = x0 + (x1 - x0) // 2, y0 + (y1 - y0) // 2
                best_label = -1
                best_area = 0
                for i in range(1, num_labels):
                    area = stats[i, cv2.CC_STAT_AREA]
                    lx = stats[i, cv2.CC_STAT_LEFT]
                    ly = stats[i, cv2.CC_STAT_TOP]
                    lw = stats[i, cv2.CC_STAT_WIDTH]
                    lh = stats[i, cv2.CC_STAT_HEIGHT]
                    # Check if component center is near the bbox center
                    ccx = lx + lw // 2
                    ccy = ly + lh // 2
                    dist = ((ccx - cx) ** 2 + (ccy - cy) ** 2) ** 0.5
                    max_dist = max(bw, bh) * 0.8
                    if dist < max_dist and area > best_area:
                        best_area = area
                        best_label = i
                if best_label > 0:
                    person_mask = np.zeros((h, w), dtype=np.float32)
                    person_mask[labels == best_label] = full_mask[labels == best_label]
            # Clean and smooth edges
            ref_center = (y0 + (y1 - y0) // 2, x0 + (x1 - x0) // 2)
            person_mask = self._clean_person_mask(person_mask, ref_center, (x, y, bw, bh), frame)
            if person_mask.max() > 0.01:
                return person_mask
        return self._generate_mask_from_bbox(frame, bbox)

    def _track_person_across_frames(self, item, frame_idx, persons, selected_id):
        """Start a new identity-verified tracking session for a selected person.

        Detection buttons and preview clicks must seed the same identity data:
        an instance mask (when available), a mask-aware appearance template,
        and a clean motion/flow history. A bounding-box-only appearance sample
        contains background and can make a nearby person look like the target.
        """
        if not persons or selected_id < 0 or selected_id >= len(persons):
            return

        chosen = persons[selected_id]
        frame = self._get_preview_frame(item)
        if frame is None or getattr(frame, 'size', 0) == 0:
            return

        h, w = frame.shape[:2]
        fw, fh = w, h
        bbox = tuple(int(round(float(v))) for v in chosen['bbox'])
        center = tuple(int(round(float(v))) for v in chosen['center'])

        # Normalize the exact detector instance mask to the preview frame.
        person_mask = chosen.get('raw_mask', chosen.get('mask'))
        if person_mask is not None:
            try:
                person_mask = np.asarray(person_mask, dtype=np.float32).squeeze()
                if person_mask.ndim != 2 or person_mask.size == 0:
                    person_mask = None
                else:
                    if person_mask.shape != (h, w):
                        person_mask = cv2.resize(
                            person_mask, (w, h), interpolation=cv2.INTER_LINEAR
                        )
                    if float(np.nanmax(person_mask)) > 1.0:
                        person_mask = person_mask / 255.0
                    person_mask = np.clip(
                        np.nan_to_num(person_mask, nan=0.0), 0.0, 1.0
                    )
                    if int(np.count_nonzero(person_mask >= 0.30)) < 30:
                        person_mask = None
            except Exception:
                person_mask = None

        # If this detector has no instance mask, ask the existing segmentation
        # pipeline for a foreground seed. Never pretend a rectangle is a
        # high-quality silhouette; it is only the final fallback.
        if person_mask is None:
            try:
                person_mask = self._segment_tracked_person(frame, bbox, center)
            except Exception:
                person_mask = None
        if person_mask is None:
            try:
                person_mask = self._generate_mask_from_bbox(frame, bbox)
            except Exception:
                person_mask = None
        if person_mask is not None:
            person_mask = np.asarray(person_mask, dtype=np.float32)
            if person_mask.shape[:2] != (h, w):
                person_mask = cv2.resize(
                    person_mask, (w, h), interpolation=cv2.INTER_LINEAR
                )
            if float(np.nanmax(person_mask)) > 1.0:
                person_mask = person_mask / 255.0
            person_mask = np.clip(np.nan_to_num(person_mask, nan=0.0), 0.0, 1.0)

        # A new selection must not inherit any previous subject's motion state.
        for state_key in (
            'effect_flow_prev_gray', 'effect_flow_prev_mask',
            'effect_flow_frame_idx', 'effect_flow_last_mask',
            'effect_flow_last_frame_idx', 'effect_flow_bbox',
            'effect_flow_center', 'effect_flow_only_last_frame_idx',
            'effect_last_detector_frame_idx', 'effect_last_yolo_detection_id',
            '_gold_outline_flow_cache',
        ):
            item.pop(state_key, None)
        item['effect_selection_token'] = int(
            item.get('effect_selection_token', 0)
        ) + 1

        item['_sam_anchor'] = int(frame_idx)
        item['_sam_token'] = item.get('effect_selection_token')
        bx, by, bw, bh = bbox
        item['_sam_box'] = (bx/w, by/h, (bx+bw)/w, (by+bh)/h)
        item['_sam_point'] = None

        # Start a fresh history for the newly selected identity.
        try:
            selection_time = float(self.playhead_t.get())
        except Exception:
            selection_time = float(frame_idx) / max(1.0, float(self._get_tracking_fps(item)))
        item['effect_tracking_keyframes'] = {
            str(frame_idx): {
                'center': center,
                'bbox': bbox,
                'person_id': chosen.get('id', selected_id),
                'time': selection_time,
                'ref_w': fw,
                'ref_h': fh,
            }
        }
        item['effect_track_miss_streak'] = 0
        item['effect_last_match_frame_idx'] = frame_idx
        item['effect_person_mask_template'] = (
            person_mask.copy() if person_mask is not None else None
        )

        # This immutable click/selection-time descriptor is the identity
        # reference. Do not replace it with a rolling sample from later frames.
        new_app = self._get_person_appearance(frame, bbox, person_mask)
        if new_app is not None:
            item['effect_person_template'] = new_app
            item['effect_identity_template'] = copy.deepcopy(new_app)
            item['effect_face_buffer'] = [new_app]
        else:
            item['effect_person_template'] = None
            item['effect_identity_template'] = None
            item['effect_face_buffer'] = []

        item['effect_track_template_patch'], item['effect_track_template_inner_offset'] = (
            self._extract_track_template_patch(frame, bbox)
        )
        item['effect_track_template_ref_wh'] = (fw, fh)

        # Seed optical flow with the exact selected mask so the first temporal
        # step starts from the same subject that produced the identity template.
        if person_mask is not None:
            try:
                item['effect_flow_prev_gray'] = cv2.cvtColor(
                    frame, cv2.COLOR_RGB2GRAY
                )
                item['effect_flow_prev_mask'] = person_mask.copy()
                item['effect_flow_frame_idx'] = int(frame_idx)
                item['effect_flow_last_mask'] = person_mask.copy()
                item['effect_flow_last_frame_idx'] = int(frame_idx)
                item['effect_flow_bbox'] = bbox
                item['effect_flow_center'] = center
            except Exception as exc:
                print(f"[MASK-TRACK] could not seed selection flow: {exc}")

    def _get_tracked_center_for_frame(self, item, frame_idx):
        keyframes = item.get('effect_tracking_keyframes', {})
        key = str(frame_idx)
        if key in keyframes:
            return keyframes[key]['center'], keyframes[key]['bbox']
        sorted_keys = sorted(keyframes.keys(), key=lambda k: int(k))
        if not sorted_keys:
            return None, None
        before = [k for k in sorted_keys if int(k) <= frame_idx]
        after = [k for k in sorted_keys if int(k) > frame_idx]
        if before and after:
            k0, k1 = before[-1], after[0]
            t0, t1 = int(k0), int(k1)
            alpha = (frame_idx - t0) / max(1, t1 - t0)
            c0 = keyframes[k0]['center']
            c1 = keyframes[k1]['center']
            cy = int(c0[0] + alpha * (c1[0] - c0[0]))
            cx = int(c0[1] + alpha * (c1[1] - c0[1]))
            b0 = keyframes[k0]['bbox']
            bw = int(b0[2] + alpha * (keyframes[k1]['bbox'][2] - b0[2]))
            bh = int(b0[3] + alpha * (keyframes[k1]['bbox'][3] - b0[3]))
            bx = int(cx - bw // 2)
            by = int(cy - bh // 2)
            return (cy, cx), (bx, by, bw, bh)
        elif before:
            k0 = before[-1]
            return keyframes[k0]['center'], keyframes[k0]['bbox']
        else:
            k0 = after[0]
            return keyframes[k0]['center'], keyframes[k0]['bbox']

    def _detect_subject_center(self, frame):
        h, w = frame.shape[:2]
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            face_cascade = cv2.CascadeClassifier(
                _HAAR_CASCADE_PATH
            )
            faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))
            if len(faces) > 0:
                largest = max(faces, key=lambda f: f[2] * f[3])
                fx, fy, fw, fh = largest
                return (fy + fh // 2, fx + fw // 2)
        except Exception:
            pass
        gray = frame.mean(axis=2).astype(np.float32)
        Y, X = np.mgrid[:h, :w]
        center_bias = np.exp(-0.5 * (((X - w / 2) / (w * 0.3)) ** 2 + ((Y - h / 2) / (h * 0.3)) ** 2))
        weighted = gray * center_bias
        total = weighted.sum()
        if total > 0:
            cy = int((Y * weighted).sum() / total)
            cx = int((X * weighted).sum() / total)
            return (cy, cx)
        return (h // 2, w // 2)
