
"""Motion-track arrow and label rendering.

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


class EffectsMotionMixin:
    """Motion-track arrow and label rendering."""

    def _get_motion_track_position(self, frame, item, t):
        """Get tracked object's center and bbox.

        For a manually selected person, uncertain matches are rejected rather
        than replaced with another person.
        Returns (cx, cy, bbox, matched).
        """
        h, w = frame.shape[:2]
        selected_id = int(item.get('effect_selected_person', -1))
        has_template = item.get('effect_person_template') is not None
        has_keyframes = len(item.get('effect_tracking_keyframes', {})) > 0
        selected_class = item.get('effect_selected_class', None)
        person_selected = selected_id >= 0 or selected_id == -2

        yolo_objects = self._yolo_track(frame)

        # Automatic center-based selection is retained only when the user
        # has not explicitly selected an object.
        if not person_selected and not has_template:
            if yolo_objects:
                cy_mid, cx_mid = h // 2, w // 2
                best = min(
                    yolo_objects,
                    key=lambda p: (
                        (p['center'][0] - cy_mid) ** 2
                        + (p['center'][1] - cx_mid) ** 2
                    ),
                )
                return (
                    best['center'][1],
                    best['center'][0],
                    best['bbox'],
                    True,
                )
            return (None, None, None, False)

        predicted_center, predicted_bbox = self._predict_person_position(
            item, cur_w=w, cur_h=h
        )
        template = item.get('effect_person_template')
        face_buffer = item.get('effect_face_buffer', [])
        max_dim = max(h, w)

        # Exact keyframes are known-correct manual or initial anchors.
        frame_idx_now = self._tracking_frame_index(item, t)
        exact_kf = item.get('effect_tracking_keyframes', {}).get(
            str(frame_idx_now)
        )

        if exact_kf is not None:
            ex_center = exact_kf.get('center')
            ex_bbox = exact_kf.get('bbox')
            ex_ref_w = exact_kf.get('ref_w')
            ex_ref_h = exact_kf.get('ref_h')

            if ex_center is not None and ex_bbox is not None:
                if ex_ref_w and ex_ref_h and (
                    ex_ref_w != w or ex_ref_h != h
                ):
                    sx, sy = w / ex_ref_w, h / ex_ref_h
                    ex_center = (
                        ex_center[0] * sy,
                        ex_center[1] * sx,
                    )
                    ex_bbox = (
                        ex_bbox[0] * sx,
                        ex_bbox[1] * sy,
                        ex_bbox[2] * sx,
                        ex_bbox[3] * sy,
                    )

                ex_cy, ex_cx = ex_center
                item['effect_track_miss_streak'] = 0
                item['effect_last_match_frame_idx'] = frame_idx_now
                return (ex_cx, ex_cy, ex_bbox, True)

        # Detector IDs are transient labels; appearance and temporal continuity
        # remain the authority for a manually selected subject.
        # STAGE 1: local template correlation tracking.
        template_patch = item.get('effect_track_template_patch')

        if template_patch is not None and predicted_center is not None:
            inner_offset = item.get(
                'effect_track_template_inner_offset'
            )
            patch_ref_w, patch_ref_h = item.get(
                'effect_track_template_ref_wh', (None, None)
            )

            match_patch = template_patch
            match_offset = inner_offset

            if patch_ref_w and patch_ref_h and (
                patch_ref_w != w or patch_ref_h != h
            ):
                psx = w / patch_ref_w
                psy = h / patch_ref_h
                new_tw = max(
                    3, int(template_patch.shape[1] * psx)
                )
                new_th = max(
                    3, int(template_patch.shape[0] * psy)
                )

                try:
                    match_patch = cv2.resize(
                        template_patch,
                        (new_tw, new_th),
                        interpolation=cv2.INTER_LINEAR,
                    )
                    if inner_offset:
                        match_offset = (
                            int(inner_offset[0] * psx),
                            int(inner_offset[1] * psy),
                            int(inner_offset[2] * psx),
                            int(inner_offset[3] * psy),
                        )
                except Exception:
                    match_patch = template_patch

            if predicted_bbox:
                obj_w, obj_h = (
                    predicted_bbox[2],
                    predicted_bbox[3],
                )
            elif match_offset:
                obj_w, obj_h = (
                    match_offset[2],
                    match_offset[3],
                )
            else:
                obj_w, obj_h = (
                    match_patch.shape[1],
                    match_patch.shape[0],
                )

            miss_streak = int(
                item.get('effect_track_miss_streak', 0)
            )
            widen = 1.0 + min(miss_streak, 6) * 0.35
            search_radius = int(
                max(
                    min(int(max(obj_w, obj_h) * 1.1), 80),
                    9,
                ) * widen
            )

            pcy, pcx = predicted_center
            local_hit = self._template_track_local(
                frame,
                match_patch,
                (pcx, pcy),
                search_radius,
            )

            local_match_threshold = 0.42

            if (
                local_hit is not None
                and local_hit['score'] >= local_match_threshold
            ):
                px, py, pw, ph = local_hit['bbox']

                if match_offset:
                    ox, oy, obw, obh = match_offset
                    bx, by, bw, bh = (
                        px + ox,
                        py + oy,
                        obw,
                        obh,
                    )
                else:
                    bx, by, bw, bh = px, py, pw, ph

                cx = bx + bw / 2.0
                cy = by + bh / 2.0

                # Correlation alone can match a similar-looking nearby
                # person. Verify the surrounding visual context too.
                context_score = self._verify_local_context(
                    item, frame, (cx, cy)
                )
                context_ok = (
                    not person_selected
                    or (
                        context_score is not None
                        and context_score >= 0.25
                    )
                )

                if context_ok:
                    print(
                        f"[LOCAL-TRACK] accepted score="
                        f"{local_hit['score']:.3f} "
                        f"context={context_score} "
                        f"pos=({cx:.0f},{cy:.0f})"
                    )
                    item['effect_track_miss_streak'] = 0
                    self._update_tracking_keyframe(
                        item,
                        frame,
                        (cy, cx),
                        (bx, by, bw, bh),
                        match_score=local_hit['score'],
                        t=t,
                    )
                    return (cx, cy, (bx, by, bw, bh), True)

                print(
                    "[LOCAL-TRACK] rejected possible identity switch: "
                    f"score={local_hit['score']:.3f} "
                    f"context={context_score}"
                )

            elif local_hit is not None:
                print(
                    f"[LOCAL-TRACK] below threshold: "
                    f"score={local_hit['score']:.3f} "
                    f"< {local_match_threshold}"
                )

            item['effect_track_miss_streak'] = min(
                int(item.get('effect_track_miss_streak', 0)) + 1,
                6,
            )

        # STAGE 2: cautious detector + appearance reacquisition.
        # A selected person must pass BOTH appearance and local-context
        # verification. Proximity, class, or YOLO ID alone is insufficient.
        if (
            yolo_objects
            and has_template
            and predicted_center is not None
        ):
            if selected_class:
                search_pool = [
                    p for p in yolo_objects
                    if p.get('class_name') == selected_class
                ]
            else:
                search_pool = yolo_objects

            if predicted_bbox:
                ref_w, ref_h = predicted_bbox[2:4]
                ref_diag = (ref_w ** 2 + ref_h ** 2) ** 0.5
            else:
                ref_diag = max_dim * 0.04

            max_close_dist = min(
                max(ref_diag * 3.0, max_dim * 0.04),
                max_dim * 0.12,
            )

            close_candidates = []
            for candidate in search_pool:
                pcx, pcy = predicted_center[1], predicted_center[0]
                ccx, ccy = (
                    candidate['center'][1],
                    candidate['center'][0],
                )
                distance = (
                    (pcx - ccx) ** 2 + (pcy - ccy) ** 2
                ) ** 0.5

                if distance <= max_close_dist:
                    close_candidates.append(candidate)

            if close_candidates:
                best_idx, app_score = self._match_person_to_template(
                    frame,
                    close_candidates,
                    template,
                    last_center=predicted_center,
                    face_buffer=face_buffer,
                    max_spatial_dist=max_close_dist,
                )

                if best_idx >= 0 and app_score >= 0.45:
                    candidate = close_candidates[best_idx]
                    cx = candidate['center'][1]
                    cy = candidate['center'][0]

                    context_score = self._verify_local_context(
                        item, frame, (cx, cy)
                    )

                    if (
                        context_score is not None
                        and context_score >= 0.25
                    ):
                        print(
                            "[MOTION-TRACK] reacquired with "
                            f"appearance={app_score:.3f}, "
                            f"context={context_score}"
                        )
                        item['effect_track_miss_streak'] = 0
                        self._update_tracking_keyframe(
                            item,
                            frame,
                            candidate['center'],
                            candidate['bbox'],
                            match_score=app_score,
                            t=t,
                        )
                        return (
                            cx,
                            cy,
                            candidate['bbox'],
                            True,
                        )

                    print(
                        "[MOTION-TRACK] rejected reacquisition: "
                        f"appearance={app_score:.3f}, "
                        f"context={context_score}"
                    )
                else:
                    print(
                        "[MOTION-TRACK] no sufficiently confident "
                        "appearance match; selected identity remains locked"
                    )

        # No position-only fallback is allowed for a selected person.
        # If identity cannot be verified, use only the short prediction
        # grace period below. Do not attach the overlay to another person.

        if predicted_center is not None:
            bbox = predicted_bbox
            if bbox is None and has_keyframes:
                frame_idx = self._tracking_frame_index(item, t)
                _, interp_bbox = self._get_tracked_center_for_frame(
                    item, frame_idx
                )
                bbox = interp_bbox if interp_bbox else None

            return (
                predicted_center[1],
                predicted_center[0],
                bbox,
                False,
            )

        if has_keyframes:
            frame_idx = self._tracking_frame_index(item, t)
            interp_center, interp_bbox = (
                self._get_tracked_center_for_frame(item, frame_idx)
            )

            if interp_center is not None:
                return (
                    interp_center[1],
                    interp_center[0],
                    interp_bbox,
                    False,
                )

        return (None, None, None, False)

    def apply_motion_track_effect(self, frame, item, t):
        """Draw a colored arrow + optional name label tracking a person."""
        if not item.get('effect_motion_track_enabled', False):
            return frame

        h, w = frame.shape[:2]
        if h == 0 or w == 0:
            return frame

        cx, cy, bbox, matched = (
            self._get_motion_track_position(frame, item, t)
        )

        if cx is None or cy is None:
            return frame

        frame_idx = self._tracking_frame_index(item, t)

        # Short grace period for temporary missed detections.
        grace_seconds = 0.35
        grace_frames = max(
            1,
            int(round(self._get_tracking_fps(item) * grace_seconds)),
        )

        if matched:
            item['effect_track_miss_streak'] = 0
            item['effect_last_match_frame_idx'] = frame_idx
        else:
            last_match = item.get(
                'effect_last_match_frame_idx', None
            )
            if (
                last_match is None
                or abs(frame_idx - last_match) > grace_frames
            ):
                return frame

        mode = item.get(
            'motion_track_mode', 'arrow_and_name'
        )
        name = item.get('motion_track_name', '')
        color_name = item.get('motion_track_color', 'Yellow')
        text_color_name = item.get(
            'motion_track_text_color', 'Yellow'
        )

        arrow_size = float(
            item.get('motion_track_arrow_size', 1.0)
        )
        arrow_len = float(
            item.get('motion_track_arrow_len', 1.0)
        )
        text_size = float(
            item.get('motion_track_text_size', 1.0)
        )
        offset_y = float(
            item.get('motion_track_offset_y', 0.0)
        )

        arrow_bgr = self.MOTION_TRACK_COLORS.get(
            color_name, (0, 255, 255)
        )
        text_bgr = self.MOTION_TRACK_COLORS.get(
            text_color_name, (0, 255, 255)
        )

        arrow_rgb = (
            arrow_bgr[2], arrow_bgr[1], arrow_bgr[0]
        )
        text_rgb = (
            text_bgr[2], text_bgr[1], text_bgr[0]
        )

        base_dim = min(h, w)
        arrow_head_h = int(base_dim * 0.06 * arrow_size)
        arrow_head_w = int(base_dim * 0.04 * arrow_size)
        arrow_shaft_w = int(base_dim * 0.008 * arrow_size)
        arrow_shaft_h = int(base_dim * 0.12 * arrow_len)
        gap = int(base_dim * 0.01) + int(offset_y)

        person_top_y = int(cy)
        if bbox is not None:
            person_top_y = int(bbox[1])

        tip_y = person_top_y - gap
        tip_x = int(cx)
        shaft_top_y = tip_y - arrow_head_h - arrow_shaft_h
        shaft_bot_y = tip_y - arrow_head_h

        result = frame.copy()

        cv2.line(
            result,
            (tip_x, shaft_top_y),
            (tip_x, shaft_bot_y),
            arrow_rgb,
            arrow_shaft_w + 2,
            cv2.LINE_AA,
        )
        cv2.line(
            result,
            (tip_x, shaft_top_y),
            (tip_x, shaft_bot_y),
            arrow_rgb,
            arrow_shaft_w,
            cv2.LINE_AA,
        )

        pts = np.array(
            [
                [tip_x, tip_y],
                [
                    tip_x - arrow_head_w // 2,
                    tip_y - arrow_head_h,
                ],
                [
                    tip_x + arrow_head_w // 2,
                    tip_y - arrow_head_h,
                ],
            ],
            dtype=np.int32,
        )

        cv2.polylines(
            result,
            [pts],
            True,
            (0, 0, 0),
            max(2, arrow_shaft_w),
            cv2.LINE_AA,
        )
        cv2.fillPoly(
            result,
            [pts],
            arrow_rgb,
            cv2.LINE_AA,
        )

        if mode == 'arrow_and_name' and name.strip():
            font_scale = 0.7 * text_size
            thickness = max(1, int(2 * text_size))

            (tw, th), baseline = cv2.getTextSize(
                name,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                thickness,
            )

            text_x = tip_x - tw // 2
            text_y = shaft_top_y - int(base_dim * 0.015)
            pad = int(base_dim * 0.01)

            cv2.rectangle(
                result,
                (text_x - pad, text_y - th - pad),
                (text_x + tw + pad, text_y + pad),
                (0, 0, 0),
                -1,
                cv2.LINE_AA,
            )
            cv2.rectangle(
                result,
                (text_x - pad, text_y - th - pad),
                (text_x + tw + pad, text_y + pad),
                text_rgb,
                max(2, int(2 * text_size)),
                cv2.LINE_AA,
            )

            cv2.putText(
                result,
                name,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 0),
                thickness + 2,
                cv2.LINE_AA,
            )
            cv2.putText(
                result,
                name,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                text_rgb,
                thickness,
                cv2.LINE_AA,
            )

        return result
