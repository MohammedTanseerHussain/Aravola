"""Preview and export transition blending.

Uses the shared, deterministic :mod:`videomerger.transition_engine` so the
desktop preview, headless preview and export all render the same 24 transitions.
"""
from __future__ import annotations

from ..transition_engine import blend, moviepy_transition, sample_time, transition_duration


class TransitionsMixin:
    """Preview and export transition blending."""

    def _apply_transition_blend(self, img, t, target_w, target_h):
        """Blend the outgoing/incoming frames when the playhead is inside a
        transition zone. Looks at pairs from the end so later clips win."""
        td = self.TRANSITION_DUR
        if td <= 0 or len(self.media_queue) < 2:
            return img

        is_mobile = getattr(self, '_fmt_is_mobile', None)
        if is_mobile is None:
            is_mobile = (self.format_var.get() == "mobile")

        for previous, incoming in reversed(list(zip(self.media_queue, self.media_queue[1:]))):
            start = float(incoming.get("tl_start", 0.0))
            prev_start = float(previous.get("tl_start", 0.0))
            prev_dur = self._item_duration(previous)
            name = incoming.get("trans", "Crossfade")
            gap = start - prev_start - prev_dur
            duration = transition_duration(name, td, self._item_duration(incoming), gap)
            if not duration or not (start <= t < start + duration):
                continue

            def render(item, local):
                return self._render_clip_frame(
                    item, local * item.get("speed", 1.0),
                    target_w, target_h, is_mobile)

            prev_img = render(previous, sample_time(t - prev_start, prev_dur))
            curr_img = render(incoming, t - start)
            return blend(prev_img, curr_img, name, (t - start) / duration)
        return img

    def _apply_export_transitions(self, clips, target_w, target_h):
        """Apply the same shared transitions to MoviePy clips during export.

        ``clips`` is in media_queue order, so neighbouring items tell us which
        transition to apply. Hard cuts and gaps are left untouched.
        """
        td = self.TRANSITION_DUR
        if td <= 0 or len(clips) < 2:
            return list(clips)

        result = list(clips)
        # Highlight clips can create extra MoviePy clips for one media item, so
        # align by timeline position rather than by raw index when possible.
        for i in range(1, len(result)):
            incoming = result[i]
            previous = result[i - 1]
            incoming_t = float(getattr(incoming, "start", 0.0) or 0.0)
            item = next(
                (it for it in self.media_queue
                 if abs(float(it.get("tl_start", 0.0)) - incoming_t) < 0.02),
                None,
            )
            if item is None:
                item = self.media_queue[i] if i < len(self.media_queue) else None
            if item is None:
                continue
            name = item.get("trans", "Crossfade")
            requested = float(item.get("transition_duration", td) or td)
            result[i] = moviepy_transition(previous, incoming, name, requested)
        return result
