"""Composed Tk desktop application.

Every feature lives in a small mixin module under :mod:`videomerger.gui`.
``VideoMergerStudio`` only assembles them and provides the process entry point.
"""
from __future__ import annotations

import tkinter as tk
import signal
import threading

from .audio import AudioMixin
from .audio_render import AudioRenderMixin
from .constants import GuiConstants
from .core import CoreMixin
from .effects_canopy import EffectsCanopyMixin
from .effects_film import EffectsFilmMixin
from .effects_filters import EffectsFiltersMixin
from .effects_flare import EffectsFlareMixin
from .effects_gold import EffectsGoldMixin
from .effects_motion import EffectsMotionMixin
from .effects_settings import EffectsSettingsMixin
from .effects_text3d import EffectsText3DMixin
from .effects_thug import EffectsThugMixin
from .effects_ui import EffectsUIMixin
from .export import ExportMixin
from .inspector import InspectorMixin
from .masks import MasksMixin
from .media import MediaMixin
from .playback import PlaybackMixin
from .preview import PreviewMixin
from .shell import ShellMixin
from .text3d_ui import Text3DUIMixin
from .timeline import TimelineMixin
from .timeline_drag import TimelineDragMixin
from .timeline_render import TimelineRenderMixin
from .title_cards import TitleCardsMixin
from .titles import TitlesMixin
from .tracking_impl import TrackingImplMixin
from .tracking_ui import TrackingUIMixin
from .transitions import TransitionsMixin
from .vision import VisionMixin


class VideoMergerStudio(
    CoreMixin,
    ShellMixin,
    MediaMixin,
    AudioMixin,
    AudioRenderMixin,
    PlaybackMixin,
    PreviewMixin,
    TransitionsMixin,
    InspectorMixin,
    EffectsUIMixin,
    EffectsSettingsMixin,
    TrackingUIMixin,
    Text3DUIMixin,
    TimelineMixin,
    TimelineDragMixin,
    TimelineRenderMixin,
    VisionMixin,
    TrackingImplMixin,
    MasksMixin,
    EffectsFiltersMixin,
    EffectsGoldMixin,
    EffectsFilmMixin,
    EffectsFlareMixin,
    EffectsCanopyMixin,
    EffectsText3DMixin,
    EffectsMotionMixin,
    EffectsThugMixin,
    TitlesMixin,
    TitleCardsMixin,
    ExportMixin,
    GuiConstants,
):
    """Ultimate NLE Studio Pro desktop editor."""



    # PATCH41_LOADING_SCREEN

    def _p41_loading_active(self):
        return getattr(self, "_p41_state", None) is not None

    def _p41_create_overlay(self):
        import tkinter as tk
        from tkinter import ttk

        if getattr(self, "_p41_overlay", None) is not None:
            return

        overlay = tk.Frame(
            self.preview_label,
            bg="#101216",
            bd=0,
            highlightthickness=0,
        )

        content = tk.Frame(
            overlay,
            bg="#101216",
        )

        content.place(
            relx=0.5,
            rely=0.5,
            anchor="center",
            relwidth=0.80,
        )

        tk.Label(
            content,
            text="ARAVOLA",
            bg="#101216",
            fg="#EAC34C",
            font=("Helvetica", 12, "bold"),
        ).pack(pady=(0, 16))

        self._p41_heading = tk.Label(
            content,
            text="Loading frames...",
            bg="#101216",
            fg="#FFFFFF",
            font=("Helvetica", 21, "bold"),
        )

        self._p41_heading.pack(pady=(0, 12))

        self._p41_detail = tk.Label(
            content,
            text="Initialising AI tracking...",
            bg="#101216",
            fg="#B5BBC5",
            font=("Helvetica", 11),
        )

        self._p41_detail.pack(pady=(0, 20))

        style = ttk.Style(self.root)

        style.configure(
            "Aravola41.Horizontal.TProgressbar",
            troughcolor="#30343B",
            background="#EAC34C",
            bordercolor="#30343B",
            lightcolor="#EAC34C",
            darkcolor="#EAC34C",
            thickness=9,
        )

        self._p41_progress = ttk.Progressbar(
            content,
            orient="horizontal",
            mode="indeterminate",
            maximum=100,
            style="Aravola41.Horizontal.TProgressbar",
        )

        self._p41_progress.pack(
            fill="x",
            padx=12,
            pady=(0, 12),
        )

        self._p41_count = tk.Label(
            content,
            text="Preparing video frames",
            bg="#101216",
            fg="#EAC34C",
            font=("Helvetica", 11, "bold"),
        )

        self._p41_count.pack(pady=(0, 16))

        tk.Label(
            content,
            text="Preparing Golden Angel Aura",
            bg="#101216",
            fg="#818894",
            font=("Helvetica", 10),
        ).pack()

        self._p41_overlay = overlay
        self._p41_progress_mode = None

    def _p41_show_overlay(self):
        self._p41_create_overlay()

        self._p41_overlay.place(
            relx=0,
            rely=0,
            relwidth=1,
            relheight=1,
        )

        self._p41_overlay.lift()

    def _p41_set_progress(self, mode, value=0):
        bar = self._p41_progress

        previous = getattr(
            self,
            "_p41_progress_mode",
            None,
        )

        if previous != mode:
            bar.stop()
            bar.configure(mode=mode)
            self._p41_progress_mode = mode

            if mode == "indeterminate":
                bar.start(15)

        if mode == "determinate":
            bar.configure(
                value=max(0, min(100, value))
            )

    def _p41_update_overlay(self, message):
        import re

        self._p41_show_overlay()

        message = str(message or "")
        lower = message.lower()

        # Recovery stages must not display a misleading 100%.
        recovery = (
            "recover" in lower
            or "occlusion" in lower
            or "p37" in lower
            or "p38" in lower
            or "p39" in lower
            or "p40" in lower
            or "p42" in lower
            or "gap=" in lower
            or "gaps=" in lower
        )

        if recovery:
            self._p41_heading.configure(
                text="Recovering subject..."
            )

            self._p41_set_progress("indeterminate")

            if "p42" in lower:
                detail = "AI video memory recovery"

            elif "p40" in lower:
                detail = "SAM2 occlusion recovery"

            elif "p39" in lower:
                detail = "Local feature recovery"

            elif "p38" in lower:
                detail = "Refining partial segmentation"

            elif "p37" in lower:
                detail = "Bidirectional frame recovery"

            else:
                detail = "Recovering missing masks"

            self._p41_detail.configure(text=detail)

            self._p41_count.configure(
                text="Finalising subject tracking..."
            )

            return

        match = re.search(
            r"(\d+)\s*/\s*(\d+)\s*frames",
            message,
            flags=re.IGNORECASE,
        )

        if match:
            current = int(match.group(1))
            total = max(1, int(match.group(2)))

            current = min(current, total)

            percent = int(
                100 * current / total
            )

            self._p41_heading.configure(
                text="Loading frames..."
            )

            self._p41_detail.configure(
                text="Tracking selected object"
            )

            if current >= total:
                self._p41_set_progress(
                    "indeterminate"
                )

                self._p41_count.configure(
                    text="All frames loaded — finalising..."
                )

            else:
                self._p41_set_progress(
                    "determinate",
                    percent,
                )

                self._p41_count.configure(
                    text=(
                        f"{current} / {total} frames"
                        f"     {percent}%"
                    )
                )

            return

        self._p41_heading.configure(
            text="Loading frames..."
        )

        self._p41_set_progress("indeterminate")

        if "ready" in lower:
            detail = "Finalising tracking..."

        elif "queued" in lower:
            detail = "Preparing AI tracking worker..."

        elif "loading" in lower:
            detail = "Loading AI tracking model..."

        else:
            detail = "Initialising AI tracking..."

        self._p41_detail.configure(text=detail)

        self._p41_count.configure(
            text="Please wait..."
        )

    def _p41_finish_loading(
        self,
        state,
        result,
        error=None,
    ):
        if getattr(self, "_p41_state", None) is not state:
            return

        self._p41_state = None

        overlay = getattr(
            self,
            "_p41_overlay",
            None,
        )

        if overlay is not None:
            self._p41_progress.stop()
            self._p41_progress_mode = None
            overlay.place_forget()

        if getattr(self, "_closing", False):
            return

        try:
            self.play_btn.configure(
                state=state.get(
                    "previous_play_state",
                    "normal",
                )
            )
        except Exception:
            pass

        self._interactive_mode = False

        try:
            self.update_global_preview()
        except Exception as exc:
            print(
                "[PATCH41] Preview refresh error:",
                exc,
                flush=True,
            )

        if result == "ready":
            message = "Tracking complete. Ready to play."
            color = "#54D68B"

        elif result == "cancelled":
            message = "Tracking cancelled."
            color = "#EAC34C"

        else:
            message = (
                "Tracking failed. "
                "Please select the object again."
            )
            color = "#FF6464"

        try:
            self.status_label.configure(
                text=message,
                fg=color,
            )

            self._person_status_label.configure(
                text=message,
                fg=color,
            )
        except Exception:
            pass

        print(
            f"[PATCH41] Loading finished: {result}",
            flush=True,
        )

        if error is not None:
            print(
                "[PATCH41] Tracking error:",
                error,
                flush=True,
            )

    def _p41_poll_loading(self, state):
        if getattr(self, "_p41_state", None) is not state:
            return

        if getattr(self, "_closing", False):
            return

        from . import sam_subject

        item = state["item"]
        token = state["token"]
        job = state["job"]

        valid = (
            any(
                candidate is item
                for candidate in self.media_queue
            )
            and item.get(
                "effect_selection_token"
            ) == token
            and sam_subject.eligible(item)
        )

        if not valid:
            sam_subject.cancel(item)

            self._p41_finish_loading(
                state,
                "cancelled",
            )

            return

        if job.done():
            if job.cancelled():
                self._p41_finish_loading(
                    state,
                    "cancelled",
                )

                return

            try:
                job.result()

            except Exception as exc:
                from concurrent.futures import CancelledError

                result = (
                    "cancelled"
                    if isinstance(exc, CancelledError)
                    else "failed"
                )

                self._p41_finish_loading(
                    state,
                    result,
                    exc,
                )

                return

            self._p41_finish_loading(
                state,
                "ready",
            )

            return

        message = sam_subject.progress(item)

        self._p41_update_overlay(message)

        if message:
            self.status_label.configure(
                text=message
            )

        self.root.after(
            200,
            lambda: self._p41_poll_loading(state),
        )

    def _poll_sam_progress(self, item, token):
        # Replaces the original status-only polling.
        from . import sam_subject

        if getattr(self, "_closing", False):
            return

        if item.get("effect_selection_token") != token:
            return

        existing = getattr(
            self,
            "_p41_state",
            None,
        )

        if existing is not None:
            if (
                existing["item"] is item
                and existing["token"] == token
            ):
                return

            sam_subject.cancel(existing["item"])

            self._p41_finish_loading(
                existing,
                "cancelled",
            )

        try:
            job = sam_subject.request(item)

        except Exception as exc:
            self.status_label.configure(
                text=f"Tracking failed: {exc}",
                fg="#FF6464",
            )
            return

        if job is None:
            return

        # Cached results need no loading animation.
        if job.done():
            try:
                job.result()
                self.update_global_preview()

                self.status_label.configure(
                    text="Tracking complete. Ready to play.",
                    fg="#54D68B",
                )

            except Exception as exc:
                self.status_label.configure(
                    text=f"Tracking failed: {exc}",
                    fg="#FF6464",
                )

            return

        # Pause existing playback through the original
        # transport implementation.
        if self.is_playing:
            super().toggle_play()

        previous_state = str(
            self.play_btn.cget("state")
        )

        state = {
            "item": item,
            "token": token,
            "job": job,
            "previous_play_state": previous_state,
        }

        self._p41_state = state

        self.play_btn.configure(
            state="disabled"
        )

        self._p41_update_overlay(
            sam_subject.progress(item)
        )

        print(
            "[PATCH41] Loading screen active",
            flush=True,
        )

        self.root.after(
            200,
            lambda: self._p41_poll_loading(state),
        )

    def toggle_play(self):
        # Blocks both the Play button and callers
        # using the existing toggle_play method.
        if self._p41_loading_active():
            if not self.is_playing:
                self.status_label.configure(
                    text="Please wait for tracking to finish.",
                    fg="#EAC34C",
                )
                return

        return super().toggle_play()

    def update_global_preview(self, *args, **kwargs):
        # Prevent normal preview renders from replacing
        # the loading screen during processing.
        if self._p41_loading_active():
            return

        return super().update_global_preview(
            *args,
            **kwargs,
        )

    def _start_person_select_mode(self):
        if self._p41_loading_active():
            self.status_label.configure(
                text="Please wait or deselect the current object.",
                fg="#EAC34C",
            )
            return

        if self.is_playing:
            super().toggle_play()

        return super()._start_person_select_mode()

    def _deselect_person(self):
        state = getattr(
            self,
            "_p41_state",
            None,
        )

        if state is not None:
            from . import sam_subject

            sam_subject.cancel(state["item"])

            self._p41_finish_loading(
                state,
                "cancelled",
            )

        return super()._deselect_person()



def main() -> None:
    """Create the Tk root, build the editor and enter the event loop."""
    root = tk.Tk()
    app = VideoMergerStudio(root)  # noqa: F841 - keeps the controller alive
    from . import sam_subject, runtime
    from tkinter import messagebox
    closing = False
    interrupted = False
    previous_handlers = {}

    def on_signal(signum, frame):
        nonlocal interrupted
        interrupted = True

    def poll_signal():
        if interrupted and not closing:
            close()
        if not closing:
            root.after(100, poll_signal)

    def poll_close():
        if not sam_subject.shutdown_ready() or any(
            t.is_alive() for t in getattr(app, "_background_threads", [])
        ):
            root.after(100, poll_close)
            return
        sam_subject.finish_shutdown()
        app._clip_cache_clear()
        try:
            shutdown = getattr(runtime, "shutdown_pygame", None)
            if shutdown is not None:
                shutdown()
        except Exception as exc:
            print("[AUDIO] shutdown error:", exc, flush=True)
        print("[APP] controlled shutdown complete", flush=True)
        root.destroy()

    def close():
        nonlocal closing
        if closing:
            return
        if getattr(app, '_export_thread', None) is not None and app._export_thread.is_alive():
            messagebox.showinfo('Export running', 'Please wait for export to finish before closing.')
            return
        closing = True
        app._closing = True
        app._pending_filmstrips.clear()
        app.is_playing = False
        cancel_tick = getattr(app, "_cancel_playback_tick", None)
        if cancel_tick is not None:
            cancel_tick()
        for attr in ('_debounce_job', '_final_preview_job', '_preview_job'):
            job = getattr(app, attr, None)
            if job is not None:
                try:
                    root.after_cancel(job)
                except tk.TclError:
                    pass
                setattr(app, attr, None)
        sam_subject.begin_shutdown()
        root.withdraw()
        root.after(0, poll_close)

    root.protocol('WM_DELETE_WINDOW', close)
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[sig] = signal.signal(sig, on_signal)
    root.after(100, poll_signal)
    try:
        root.mainloop()
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    main()
