"""Template matching and subject tracking across frames.

Split mechanically from the legacy desktop application. See
``videomerger.gui.runtime`` for shared imports and lazy MoviePy/Pygame setup.
"""
from __future__ import annotations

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


class TrackingImplMixin:
    """Template matching and subject tracking across frames."""

    def _get_tracking_fps(self, item=None):
        """Return the source clip frame rate, with a safe fallback."""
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
                if np.isfinite(fps) and fps > 0:
                    return fps
            except (TypeError, ValueError):
                continue

        return 30.0

    def _tracking_source_time(self, item, timeline_seconds=None):
        """Map a timeline timestamp to the source-video timestamp.

        Timeline timestamps are measured from the beginning of the edit.
        Tracking keyframe indices must instead refer to the source frame
        being displayed, accounting for clip placement, trimming, speed,
        and the two preview-only highlight time mappings.
        """
        if timeline_seconds is None:
            try:
                timeline_seconds = self.playhead_t.get()
            except Exception:
                timeline_seconds = 0.0

        try:
            timeline_seconds = max(0.0, float(timeline_seconds))
        except (TypeError, ValueError):
            timeline_seconds = 0.0

        if not isinstance(item, dict):
            return timeline_seconds

        if item.get('type') == 'image':
            return 0.0

        timeline_start = item.get('tl_start', 0.0)
        try:
            timeline_start = float(timeline_start or 0.0)
        except (TypeError, ValueError):
            timeline_start = 0.0

        local_t = max(0.0, timeline_seconds - timeline_start)
        clip_start = item.get('clip_start', 0.0)
        try:
            clip_start = max(0.0, float(clip_start or 0.0))
        except (TypeError, ValueError):
            clip_start = 0.0

        highlight = item.get('_highlight_effect')
        if highlight == 'reverse':
            try:
                duration = float(self._item_duration(item))
            except Exception:
                duration = 0.0
            source_time = clip_start + max(0.0, duration - local_t)
        elif highlight == 'slowmo_zoom':
            try:
                speed = max(0.1, float(item.get('speed', 0.3)))
            except (TypeError, ValueError):
                speed = 0.3
            source_time = clip_start + local_t * speed
        else:
            try:
                speed = max(0.01, float(item.get('speed', 1.0)))
            except (TypeError, ValueError):
                speed = 1.0
            source_time = clip_start + local_t * speed

        return max(0.0, source_time)

    def _tracking_frame_index(self, item, time_seconds=None):
        """Return the source-frame index for a timeline timestamp."""
        source_seconds = self._tracking_source_time(item, time_seconds)
        fps = self._get_tracking_fps(item)
        return max(0, int(round(source_seconds * fps)))

    def _anchor_tracking_at(self, item, frame, center, bbox, is_correction):
        """Anchor tracking to the selected source-video frame."""
        try:
            timeline_time = float(self.playhead_t.get())
        except (AttributeError, TypeError, ValueError):
            timeline_time = 0.0

        source_time = self._tracking_source_time(
            item,
            timeline_time,
        )

        frame_idx0 = self._tracking_frame_index(
            item,
            timeline_time,
        )

        existing = (
            item.get('effect_tracking_keyframes', {})
            if is_correction else {}
        )

        if is_correction:
            existing = {
                key: value
                for key, value in existing.items()
                if int(key) < frame_idx0
            }

        existing[str(frame_idx0)] = {
            'center': center,
            'bbox': bbox,
            'time': source_time,
            'timeline_time': timeline_time,
            'ref_w': frame.shape[1],
            'ref_h': frame.shape[0],
        }

        item['effect_tracking_keyframes'] = existing
        item['effect_track_miss_streak'] = 0
        item['effect_last_match_frame_idx'] = frame_idx0
        item.pop('effect_flow_only_last_frame_idx', None)

        (
            item['effect_track_template_patch'],
            item['effect_track_template_inner_offset']
        ) = self._extract_track_template_patch(frame, bbox)

        item['effect_track_template_ref_wh'] = (
            frame.shape[1],
            frame.shape[0],
        )

        # Seed short-term optical-flow propagation from the exact selected
        # frame. Identity remains anchored to the immutable click-time
        # appearance template, not to YOLO's changing track IDs.
        try:
            flow_mask = item.get('effect_person_mask_template')
            if flow_mask is not None:
                flow_mask = np.asarray(flow_mask, dtype=np.float32)
                if flow_mask.shape[:2] != frame.shape[:2]:
                    flow_mask = cv2.resize(
                        flow_mask,
                        (frame.shape[1], frame.shape[0]),
                        interpolation=cv2.INTER_LINEAR,
                    )
                if flow_mask.size and float(flow_mask.max()) > 1.0:
                    flow_mask = flow_mask / 255.0
                flow_mask = np.clip(flow_mask, 0.0, 1.0)
                item['effect_flow_prev_gray'] = cv2.cvtColor(
                    frame, cv2.COLOR_RGB2GRAY
                )
                item['effect_flow_prev_mask'] = flow_mask.copy()
                item['effect_flow_frame_idx'] = frame_idx0
                item['effect_flow_last_mask'] = flow_mask.copy()
                item['effect_flow_last_frame_idx'] = frame_idx0
                item['effect_flow_bbox'] = tuple(bbox)
                item['effect_flow_center'] = tuple(center)
        except Exception as exc:
            print(f"[MASK-FLOW] could not seed optical flow: {exc}")

        return frame_idx0

    def _extract_track_template_patch(self, frame, bbox, pad_frac=0.05):
        """Extract a grayscale template around the selected bounding box.

        A small amount of surrounding context is retained. Large padding
        can make tall-person templates span the full frame, causing the
        local context verifier to return None because its search window
        cannot contain the template.
        """
        try:
            x, y, bw, bh = bbox
            h, w = frame.shape[:2]

            pad_x = max(4, int(bw * pad_frac))
            pad_y = max(4, int(bh * pad_frac))

            x0 = max(0, int(x - pad_x))
            y0 = max(0, int(y - pad_y))
            x1 = min(w, int(x + bw + pad_x))
            y1 = min(h, int(y + bh + pad_y))

            if x1 - x0 < 6 or y1 - y0 < 6:
                return None, None

            patch = frame[y0:y1, x0:x1]

            gray = (
                cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
                if patch.ndim == 3 else patch
            )

            inner_offset = (
                int(x - x0),
                int(y - y0),
                int(bw),
                int(bh),
            )

            return gray.copy(), inner_offset

        except Exception as _e:
            print("[LOCAL-TRACK] template extraction error:", _e)
            return None, None

    def _template_track_local(
        self, frame, template_gray, search_center,
        search_radius, upsample=3
    ):
        """Locate a template inside a local search window.

        Returns:
            {'bbox': (x, y, width, height), 'score': float}
            or None if no valid match is found.
        """
        if template_gray is None or template_gray.size == 0:
            return None

        th, tw = template_gray.shape[:2]

        if th < 3 or tw < 3:
            return None

        h, w = frame.shape[:2]
        cx, cy = search_center

        win_half_w = int(tw / 2 + search_radius)
        win_half_h = int(th / 2 + search_radius)

        x0 = max(0, int(cx - win_half_w))
        y0 = max(0, int(cy - win_half_h))
        x1 = min(w, int(cx + win_half_w))
        y1 = min(h, int(cy + win_half_h))

        if x1 - x0 < tw or y1 - y0 < th:
            return None

        try:
            window = frame[y0:y1, x0:x1]

            window_gray = (
                cv2.cvtColor(window, cv2.COLOR_RGB2GRAY)
                if window.ndim == 3 else window
            )

            up = max(1, int(upsample))

            if up > 1:
                window_up = cv2.resize(
                    window_gray,
                    None,
                    fx=up,
                    fy=up,
                    interpolation=cv2.INTER_CUBIC,
                )

                template_up = cv2.resize(
                    template_gray,
                    None,
                    fx=up,
                    fy=up,
                    interpolation=cv2.INTER_CUBIC,
                )
            else:
                window_up = window_gray
                template_up = template_gray

            tuh, tuw = template_up.shape[:2]

            if (
                window_up.shape[0] < tuh
                or window_up.shape[1] < tuw
            ):
                window_up = window_gray
                template_up = template_gray
                up = 1

                tuh, tuw = template_up.shape[:2]

            result = cv2.matchTemplate(
                window_up,
                template_up,
                cv2.TM_CCOEFF_NORMED,
            )

            rh, rw = result.shape

            # Bias the match toward the predicted location without
            # preventing genuine movement.
            pred_x = ((cx - x0) - tw / 2.0) * up
            pred_y = ((cy - y0) - th / 2.0) * up

            yy, xx = np.mgrid[0:rh, 0:rw]

            dist = (
                np.sqrt(
                    (xx - pred_x) ** 2
                    + (yy - pred_y) ** 2
                ) / up
            )

            bias_coeff = 0.10 / max(search_radius, 1)
            biased = result - bias_coeff * dist

            my, mx = np.unravel_index(
                np.argmax(biased),
                biased.shape,
            )

            score = float(result[my, mx])

            bbox = (
                int(round(x0 + mx / up)),
                int(round(y0 + my / up)),
                tw,
                th,
            )

            return {
                'bbox': bbox,
                'score': score,
            }

        except Exception as _e:
            print("[LOCAL-TRACK] template match error:", _e)
            return None

    def _verify_local_context(
        self, item, frame, position, radius=14
    ):
        """Check whether a candidate position matches stored context.

        This acts as a verification step for detections that may have
        been found by whole-frame object detection.
        """
        template_patch = item.get('effect_track_template_patch')

        if template_patch is None:
            return None

        h, w = frame.shape[:2]

        patch_ref_w, patch_ref_h = item.get(
            'effect_track_template_ref_wh',
            (None, None),
        )

        match_patch = template_patch

        if (
            patch_ref_w
            and patch_ref_h
            and (patch_ref_w != w or patch_ref_h != h)
        ):
            psx = w / patch_ref_w
            psy = h / patch_ref_h

            new_tw = max(
                3,
                int(template_patch.shape[1] * psx),
            )

            new_th = max(
                3,
                int(template_patch.shape[0] * psy),
            )

            try:
                match_patch = cv2.resize(
                    template_patch,
                    (new_tw, new_th),
                    interpolation=cv2.INTER_LINEAR,
                )
            except Exception:
                match_patch = template_patch

        hit = self._template_track_local(
            frame,
            match_patch,
            position,
            search_radius=radius,
            upsample=3,
        )

        return hit['score'] if hit else None

    def _maybe_refresh_track_template(
        self, item, frame, bbox, score=None
    ):
        """Refresh the tracking template only after a confident match."""
        if score is not None and score < 0.55:
            return

        new_patch, new_offset = self._extract_track_template_patch(
            frame, bbox
        )

        if new_patch is not None:
            item['effect_track_template_patch'] = new_patch
            item['effect_track_template_inner_offset'] = new_offset
            item['effect_track_template_ref_wh'] = (
                frame.shape[1],
                frame.shape[0],
            )

    def _get_person_appearance(self, frame, bbox, person_mask=None):
        """Extract identity descriptors from the exact instance silhouette."""
        h, w = frame.shape[:2]
        try:
            x, y, bw, bh = [int(round(float(v))) for v in bbox]
        except Exception:
            return None
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + bw), min(h, y + bh)
        if x1 - x0 < 5 or y1 - y0 < 5:
            return None
        roi = frame[y0:y1, x0:x1]
        roi_mask = None
        if person_mask is not None:
            try:
                pm = np.asarray(person_mask, dtype=np.float32)
                if pm.ndim == 3: pm = pm.squeeze()
                if pm.shape[:2] != (h, w):
                    pm = cv2.resize(pm, (w, h), interpolation=cv2.INTER_LINEAR)
                if pm.size and float(np.nanmax(pm)) > 1.0: pm /= 255.0
                pm = np.clip(np.nan_to_num(pm, nan=0.0), 0.0, 1.0)
                roi_mask = (pm[y0:y1, x0:x1] >= 0.35).astype(np.uint8) * 255
                if int(np.count_nonzero(roi_mask)) < 30: roi_mask = None
            except Exception:
                roi_mask = None

        face_hist = face_embedding = face_rect = None
        try:
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
            cascade = cv2.CascadeClassifier(_HAAR_CASCADE_PATH)
            faces = cascade.detectMultiScale(gray_roi, 1.1, 4, minSize=(20, 20))
            valid = []
            for fx, fy, fw, fh in faces:
                if roi_mask is not None:
                    fm = roi_mask[fy:fy+fh, fx:fx+fw]
                    if float(np.count_nonzero(fm)) / max(1, fm.size) < 0.55:
                        continue
                valid.append((fx, fy, fw, fh))
            if valid:
                fx, fy, fw, fh = max(valid, key=lambda f: f[2]*f[3])
                face_rect = (x0+fx, y0+fy, fw, fh)
                fr = roi[fy:fy+fh, fx:fx+fw]
                hsv = cv2.cvtColor(fr, cv2.COLOR_RGB2HSV)
                face_hist = cv2.calcHist([hsv], [0,1,2], None, [16,8,4], [0,180,0,256,0,256])
                cv2.normalize(face_hist, face_hist, 0, 1, cv2.NORM_MINMAX)
                gf = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
                face_embedding = cv2.resize(gf, (32,32), interpolation=cv2.INTER_AREA).astype(np.float32)/255.0
        except Exception:
            pass

        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
        body_hist = cv2.calcHist([hsv_roi], [0,1], roi_mask, [12,8], [0,180,0,256])
        if body_hist is not None and float(body_hist.sum()) > 0:
            cv2.normalize(body_hist, body_hist, 0, 1, cv2.NORM_MINMAX)
        else:
            body_hist = None

        # Keep coarse vertical clothing layout (upper body / waist / lower body).
        # This is useful when several people wear similar colours: a blue shirt
        # over dark shorts is more distinctive than one whole-body histogram.
        body_parts = []
        split_edges = np.linspace(0, roi.shape[0], 4, dtype=int)
        for part_idx in range(3):
            py0, py1 = int(split_edges[part_idx]), int(split_edges[part_idx + 1])
            if py1 <= py0:
                body_parts.append(None)
                continue
            part_hsv = hsv_roi[py0:py1]
            part_mask = roi_mask[py0:py1] if roi_mask is not None else None
            if part_mask is not None and int(np.count_nonzero(part_mask)) < 20:
                body_parts.append(None)
                continue
            hist = cv2.calcHist(
                [part_hsv], [0, 1], part_mask,
                [8, 4], [0, 180, 0, 256]
            )
            if hist is None or float(hist.sum()) <= 0:
                body_parts.append(None)
            else:
                cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
                body_parts.append(hist)

        gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        if roi_mask is not None:
            gray = cv2.bitwise_and(gray, gray, mask=roi_mask)
        edges = cv2.Canny(gray, 50, 150)
        edge_template = cv2.resize(edges, (48,80), interpolation=cv2.INTER_AREA).astype(np.float32)/255.0
        silhouette_template = None
        if roi_mask is not None:
            silhouette_template = cv2.resize(roi_mask, (48,80), interpolation=cv2.INTER_AREA).astype(np.float32)/255.0
        return {
            'face_hist': face_hist, 'face_embedding': face_embedding,
            'face_rect': face_rect, 'body_hist': body_hist,
            'body_parts': body_parts,
            'edge_template': edge_template, 'silhouette_template': silhouette_template,
            'person_mask': np.asarray(person_mask, dtype=np.float32).copy() if person_mask is not None else None,
            'bbox': (x,y,bw,bh), 'center': (y0+(y1-y0)//2, x0+(x1-x0)//2),
            'size': (bw,bh), 'area': bw*bh,
        }

    def _compare_silhouette_templates(self, reference, candidate):
        """Compare normalized person silhouettes without relying on YOLO IDs.

        Masks are cropped to each detection box and resized by
        _get_person_appearance, so this comparison is translation/scale
        tolerant. It deliberately uses soft overlap plus coarse horizontal
        and vertical occupancy profiles: articulated poses can change the
        exact silhouette, while the overall body proportions remain useful.
        """
        if reference is None or candidate is None:
            return None
        try:
            a = np.asarray(reference, dtype=np.float32).squeeze()
            b = np.asarray(candidate, dtype=np.float32).squeeze()
            if a.ndim != 2 or b.ndim != 2 or a.size == 0 or b.size == 0:
                return None
            if a.shape != b.shape:
                b = cv2.resize(
                    b, (a.shape[1], a.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            a = np.clip(np.nan_to_num(a, nan=0.0), 0.0, 1.0)
            b = np.clip(np.nan_to_num(b, nan=0.0), 0.0, 1.0)
            if float(a.max()) < 0.05 or float(b.max()) < 0.05:
                return None

            # Soft Dice tolerates modest probability changes at mask edges.
            denom = float(a.sum() + b.sum())
            soft_dice = (
                2.0 * float(np.minimum(a, b).sum()) / denom
                if denom > 1e-6 else 0.0
            )

            # Coarse occupancy profiles are less sensitive to limb pose than
            # pixelwise overlap and help distinguish different body shapes.
            row_a, row_b = a.mean(axis=1), b.mean(axis=1)
            col_a, col_b = a.mean(axis=0), b.mean(axis=0)
            row_sim = 1.0 - float(np.mean(np.abs(row_a - row_b)))
            col_sim = 1.0 - float(np.mean(np.abs(col_a - col_b)))
            profile_sim = 0.65 * row_sim + 0.35 * col_sim

            score = 0.55 * soft_dice + 0.45 * profile_sim
            return float(np.clip(score, 0.0, 1.0))
        except Exception:
            return None

    def _match_person_to_template(
        self,
        frame,
        candidates,
        template,
        last_center=None,
        face_buffer=None,
        max_spatial_dist=None,
    ):
        """Match detected candidates against the stored appearance template.

        Returns the best matching candidate index and confidence score.

        last_center is (cy, cx) from the previous frame. It is used to
        reject candidates that jump too far from the previous position.

        face_buffer contains earlier face appearance samples.
        """
        if template is None or not candidates:
            return -1, 0.0

        if face_buffer is None:
            face_buffer = []

        h, w = frame.shape[:2]

        if max_spatial_dist is None:
            max_spatial_dist = max(h, w) * 0.4

        best_idx = -1
        best_score = -1.0

        for i, person in enumerate(candidates):
            app = self._get_person_appearance(
                frame, person['bbox'], person.get('raw_mask')
            )

            if app is None:
                continue

            score = 0.0
            n_features = 0
            feature_scores = []

            # Face embedding similarity.
            if app.get('face_embedding') is not None:
                best_face_emb_sim = -1.0

                if template.get('face_embedding') is not None:
                    t_fe = template['face_embedding'].flatten()
                    c_fe = app['face_embedding'].flatten()

                    # Center the grayscale descriptor before cosine similarity;
                    # raw grayscale cosine is biased high because pixel values are
                    # non-negative and does not measure actual structural similarity.
                    t_centered = t_fe - float(np.mean(t_fe))
                    c_centered = c_fe - float(np.mean(c_fe))
                    denom = float(np.linalg.norm(t_centered) * np.linalg.norm(c_centered))
                    sim = (
                        float(np.dot(t_centered, c_centered) / denom)
                        if denom > 1e-8 else 0.0
                    )
                    sim = float(np.clip((sim + 1.0) * 0.5, 0.0, 1.0))

                    best_face_emb_sim = max(
                        best_face_emb_sim,
                        sim,
                    )

                for buf_entry in face_buffer:
                    if buf_entry.get('face_embedding') is not None:
                        t_fe = buf_entry['face_embedding'].flatten()
                        c_fe = app['face_embedding'].flatten()

                        sim = float(np.sum(t_fe * c_fe)) / max(
                            1.0,
                            float(
                                np.sqrt(
                                    np.sum(t_fe ** 2)
                                    * np.sum(c_fe ** 2)
                                )
                            ),
                        )

                        best_face_emb_sim = max(
                            best_face_emb_sim,
                            sim,
                        )

                if best_face_emb_sim >= 0:
                    feature_scores.append(
                        ('face_emb', best_face_emb_sim, 0.08)
                    )
                    n_features += 1

            # Face histogram similarity.
            if app.get('face_hist') is not None:
                best_face_sim = -1.0

                if template.get('face_hist') is not None:
                    sim = cv2.compareHist(
                        template['face_hist'].astype(np.float32),
                        app['face_hist'].astype(np.float32),
                        cv2.HISTCMP_CORREL,
                    )
                    sim = float(np.clip((sim + 1.0) * 0.5, 0.0, 1.0))

                    best_face_sim = max(
                        best_face_sim,
                        sim,
                    )

                for buf_entry in face_buffer:
                    if buf_entry.get('face_hist') is not None:
                        sim = cv2.compareHist(
                            buf_entry['face_hist'].astype(np.float32),
                            app['face_hist'].astype(np.float32),
                            cv2.HISTCMP_CORREL,
                        )
                        sim = float(np.clip((sim + 1.0) * 0.5, 0.0, 1.0))

                        best_face_sim = max(
                            best_face_sim,
                            sim,
                        )

                if best_face_sim >= 0:
                    feature_scores.append(
                        ('face', best_face_sim, 0.06)
                    )
                    n_features += 1

            # Body histogram similarity.
            if (
                template.get('body_hist') is not None
                and app.get('body_hist') is not None
            ):
                body_sim = cv2.compareHist(
                    template['body_hist'].astype(np.float32),
                    app['body_hist'].astype(np.float32),
                    cv2.HISTCMP_CORREL,
                )
                body_sim = float(np.clip((body_sim + 1.0) * 0.5, 0.0, 1.0))

                feature_scores.append(
                    ('body', body_sim, 0.26)
                )
                n_features += 1

            # Compare corresponding clothing bands to preserve colour layout.
            template_parts = template.get('body_parts') or []
            candidate_parts = app.get('body_parts') or []
            part_scores = []
            for tp, cp in zip(template_parts, candidate_parts):
                if tp is None or cp is None:
                    continue
                corr = cv2.compareHist(
                    np.asarray(tp, dtype=np.float32),
                    np.asarray(cp, dtype=np.float32),
                    cv2.HISTCMP_CORREL,
                )
                part_scores.append(float(np.clip((corr + 1.0) * 0.5, 0.0, 1.0)))
            if part_scores:
                # Clothing layout is a strong identity cue for this workflow.
                # Keep the individual parts available in the template and weight
                # their combined similarity more heavily than coarse whole-body colour.
                feature_scores.append(('body_parts', float(np.mean(part_scores)), 0.30))
                n_features += 1

            # Edge-template similarity.
            if (
                template.get('edge_template') is not None
                and app.get('edge_template') is not None
            ):
                t_edges = template['edge_template']
                c_edges = app['edge_template']

                edge_sim = float(
                    np.sum(t_edges * c_edges)
                ) / max(
                    1.0,
                    float(
                        np.sqrt(
                            np.sum(t_edges ** 2)
                            * np.sum(c_edges ** 2)
                        )
                    ),
                )

                feature_scores.append(
                    ('edge', edge_sim, 0.08)
                )
                n_features += 1

            # Click-time silhouette comparison. This feature was previously
            # captured in the identity template but never used during matching.
            # It is intentionally a supporting cue, not a hard gate, because
            # running poses and partial occlusions alter body shape.
            silhouette_sim = self._compare_silhouette_templates(
                template.get('silhouette_template'),
                app.get('silhouette_template'),
            )
            if silhouette_sim is not None:
                feature_scores.append(('silhouette', silhouette_sim, 0.22))
                n_features += 1

            if n_features < 1:
                continue

            total_weight = sum(
                weight
                for _, _, weight in feature_scores
            )

            for _, similarity, weight in feature_scores:
                score += similarity * (weight / total_weight)

            # Spatial continuity bonus.
            if last_center is not None:
                pcx = person['center'][1]
                pcy = person['center'][0]

                dy = last_center[0] - pcy
                dx = last_center[1] - pcx

                dist = (dx ** 2 + dy ** 2) ** 0.5

                if dist > max_spatial_dist:
                    continue

                spatial_bonus = 0.6 * (
                    1.0 - dist / max_spatial_dist
                )

                score += spatial_bonus

            if score > best_score:
                best_score = score
                best_idx = i

        return best_idx, best_score