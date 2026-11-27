"""Playback transport and preview scheduling.

Split mechanically from the legacy desktop application.  See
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


class PlaybackMixin:
    """Playback transport and preview scheduling."""

    def toggle_play(self):
        _ensure_pygame()
        _ensure_moviepy()
        if not HAS_PYGAME:
            messagebox.showwarning("Pygame Required", "Pygame is not installed or failed to initialize. Live audio preview requires Pygame.\n\nPlease run 'pip install pygame' and ensure your audio device is connected.")
            
        if self.is_playing:
            # STOP: clear the flag first so the running worker exits its loop,
            # then cancel any queued preview work and leave.  Falling through
            # here used to restart playback immediately (the button never
            # actually stopped until the clip ended).
            self.is_playing = False
            self.play_btn.config(text="▶", bg=C["accent3"])
            if HAS_PYGAME:
                try: pygame.mixer.music.stop()
                except: pass
            if self._debounce_job is not None:
                try: self.root.after_cancel(self._debounce_job)
                except: pass
                self._debounce_job = None
            if self._final_preview_job is not None:
                try: self.root.after_cancel(self._final_preview_job)
                except: pass
                self._final_preview_job = None
            if self._preview_job is not None:
                try: self.root.after_cancel(self._preview_job)
                except: pass
                self._preview_job = None
            self._preview_pending = False
            self._interactive_mode = False
            self._post_ui(self._run_final_preview)
            return
        else:
            if self.timeline_dirty and HAS_PYGAME:
                self.status_label.config(text="Mixing Audio...", fg=C["accent4"])
                self.root.update()
                self._build_preview_audio()
                self.timeline_dirty = False
                self.status_label.config(text="Ready.", fg=C["accent3"])

        self.is_playing = True
        self.play_btn.config(text="⏸", bg=C["accent4"])
        self._preview_pending = False
        self._interactive_mode = False
        if self._debounce_job is not None:
            self.root.after_cancel(self._debounce_job)
            self._debounce_job = None
        if self._final_preview_job is not None:
            self.root.after_cancel(self._final_preview_job)
            self._final_preview_job = None
        old_thread = self.play_thread
        if old_thread is not None and old_thread.is_alive():
            old_thread.join(timeout=0.5)
        # Read Tk state here, on the main thread, before spawning the worker.
        start_t = float(self.playhead_t.get())
        max_t = float(self._total_duration())
        self.play_thread = threading.Thread(
            target=self._playback_loop, args=(start_t, max_t), daemon=True)
        self.play_thread.start()

    def _playback_loop(self, start_t, max_t):
        # start_t / max_t are snapshots captured on the Tk thread. Never touch
        # a Tk variable or widget from this worker — use _post_ui instead.

        if self.audio_ready and HAS_PYGAME:
            try:
                print(f"[AUDIO] Playing: {self.temp_audio_path} from {start_t}s")
                pygame.mixer.music.load(self.temp_audio_path)
                try:
                    pygame.mixer.music.play(0, start_t) 
                except TypeError:
                    pygame.mixer.music.play() 
            except Exception as e: 
                print("Pygame playback error:", e)

        start_time_sys = time.perf_counter()
        while self.is_playing:
            if self.audio_ready and HAS_PYGAME:
                pos_ms = pygame.mixer.music.get_pos()
                curr_t = start_t + (pos_ms / 1000.0) if pos_ms != -1 else start_t + (time.perf_counter() - start_time_sys)
            else:
                curr_t = start_t + (time.perf_counter() - start_time_sys)

            if curr_t >= max_t:
                self._post_ui(self._set_playhead, max_t, False)
                break

            self._post_ui(self._set_playhead, curr_t, False)
            if not self._preview_pending:
                self._preview_pending = True
                self._post_ui(self._do_preview_update)
            time.sleep(self._playback_preview_interval)

        self.is_playing = False
        self._post_ui(self._on_playback_stopped)
        if HAS_PYGAME:
            try: pygame.mixer.music.stop()
            except: pass
        # One full-quality render once playback actually stops, so the
        # frame you land on isn't left in the cheaper live-playback mode.
        self._post_ui(self._run_final_preview)

    def _on_playback_stopped(self):
        self.play_btn.config(text="▶", bg=C["accent3"])

    def _do_preview_update(self):
        self._preview_pending = False
        # Drop preview work when the last render is still fresh. Playback
        # keeps advancing the playhead, but we never queue a backlog of
        # expensive preview renders that would freeze the UI.
        if time.time() - getattr(self, '_last_preview_done', 0.0) < 0.005:
            return
        self._interactive_mode = True
        self.update_global_preview()

    def _ensure_playhead_on_selected(self):
        """Park the playhead inside the selected clip so edits are visible."""
        if self.selected_idx is None or self.selected_idx >= len(self.media_queue):
            return False
        item = self.media_queue[self.selected_idx]
        start = float(item.get('tl_start', 0.0))
        dur = max(0.05, self._item_duration(item))
        now = float(self.playhead_t.get())
        if start <= now < start + dur:
            return False
        self._set_playhead(start + min(0.05, dur * 0.1), preview=False)
        return True

    def _debounced_preview(self, delay=50, interactive=False):
        """Debounced preview update. Prevents stacking heavy computations
        when sliders are dragged rapidly. interactive=True uses the cached
        base frame for instant feedback."""
        if interactive:
            self._ensure_playhead_on_selected()
        self._interactive_mode = interactive
        if self._debounce_job is not None:
            self.root.after_cancel(self._debounce_job)
        self._debounce_job = self.root.after(delay, self._run_debounced_preview)
        # Schedule a final full-res preview after interaction settles
        if interactive:
            if self._final_preview_job is not None:
                self.root.after_cancel(self._final_preview_job)
            self._final_preview_job = self.root.after(400, self._run_final_preview)

    def _run_debounced_preview(self):
        self._debounce_job = None
        self.update_global_preview()

    def _run_final_preview(self):
        """Full-res preview after interactive mode settles."""
        self._final_preview_job = None
        self._interactive_mode = False
        self.update_global_preview()

    def _preview_cache_key(self, item, local_t, target_w=None, target_h=None, is_mobile=None):
        """Cache key for the base preview frame.

        Covers every property that changes the rendered pixels, so a cached
        frame is never reused after a transform, Ken Burns or lower-third
        edit.
        """
        return (
            id(item), item.get('path', ''), item.get('type', ''),
            round(float(item.get('clip_start', 0.0) or 0.0), 4),
            round(float(item.get('clip_end', 0.0) or 0.0), 4),
            round(float(local_t), 3), target_w, target_h, is_mobile,
            item.get('rotation', 0), bool(item.get('flip_h', False)),
            bool(item.get('flip_v', False)),
            round(float(item.get('scale', 1.0) or 1.0), 4),
            bool(item.get('ken_burns_enabled', False)),
            round(float(item.get('ken_burns_zoom_in', 1.0) or 1.0), 4),
            round(float(item.get('ken_burns_zoom_out', 1.3) or 1.3), 4),
            round(float(item.get('ken_burns_pan_x', 0.0) or 0.0), 4),
            round(float(item.get('ken_burns_pan_y', 0.0) or 0.0), 4),
            bool(self.smart_fill_var.get()), bool(self.auto_rotate_var.get()),
            item.get('_highlight_effect'),
            round(float(item.get('_highlight_zoom', 1.5) or 1.5), 4),
            item.get('text', ''),
            round(float(item.get('text_start', 0.0) or 0.0), 3),
            round(float(item.get('text_end', 3.0) or 3.0), 3),
            item.get('lt_style', ''),
        )

    def _apply_kenburns_zoom_numpy(self, frame, zoom, pan_x, pan_y, t_prog, target_w, target_h):
        """Zooms/pans an already frame-sized (target_w x target_h) RGB
        array — used to apply Ken Burns *after* the 3D text has been
        composited into the frame, so the text zooms/pans together with
        the scene (staying pinned to the same point in it) instead of
        sitting fixed on screen while the video moves underneath it."""
        if zoom <= 1.0001 and pan_x == 0 and pan_y == 0:
            return frame
        img = PIL.Image.fromarray(frame)
        new_w = max(1, int(round(target_w * zoom)))
        new_h = max(1, int(round(target_h * zoom)))
        big = img.resize((new_w, new_h), PIL.Image.LANCZOS)
        overscan_x = max(0, (new_w - target_w) / 2.0)
        overscan_y = max(0, (new_h - target_h) / 2.0)
        offset_x = max(-overscan_x, min(overscan_x, pan_x * overscan_x * t_prog))
        offset_y = max(-overscan_y, min(overscan_y, pan_y * overscan_y * t_prog))
        cx = new_w / 2.0 + offset_x
        cy = new_h / 2.0 + offset_y
        left = int(round(cx - target_w / 2.0))
        top = int(round(cy - target_h / 2.0))
        left = max(0, min(left, max(0, new_w - target_w)))
        top = max(0, min(top, max(0, new_h - target_h)))
        cropped = big.crop((left, top, left + target_w, top + target_h))
        if cropped.size != (target_w, target_h):
            canvas = PIL.Image.new("RGB", (target_w, target_h), (0, 0, 0))
            canvas.paste(cropped, (0, 0))
            cropped = canvas
        return np.array(cropped)
