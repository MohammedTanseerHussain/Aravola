from __future__ import annotations

import queue
import types

import numpy as np

from videomerger.gui.core import CoreMixin
from videomerger.gui.export import ExportMixin
from videomerger.gui.masks import (
    MasksMixin,
    _tracking_bbox_iou,
    _tracking_mask_iou,
)
from videomerger.gui.media import MediaMixin
from videomerger.gui.playback import PlaybackMixin


def test_classify_media_path_routes_audio_and_visual_files():
    classify = MediaMixin._classify_media_path
    assert classify(None, "clip.MP4") == "video"
    assert classify(None, "photo.jpeg") == "image"
    assert classify(None, "voice.M4A") == "audio"
    assert classify(None, "notes.txt") is None


def test_tracking_iou_helpers_are_symmetric_and_bounded():
    a = np.zeros((20, 20), dtype=np.float32)
    a[2:10, 2:10] = 1.0
    b = a.copy()

    assert _tracking_mask_iou(a, b, (20, 20)) == 1.0
    assert _tracking_bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert _tracking_bbox_iou((0, 0, 10, 10), (50, 50, 10, 10)) == 0.0


def test_tracking_fps_uses_clip_fps():
    fake = types.SimpleNamespace(_get_clip_fps=lambda item: 24.0)
    assert MasksMixin._get_tracking_fps(fake, {"fps": 24}) == 24.0
    assert MasksMixin._get_tracking_fps(types.SimpleNamespace(), {}) == 30.0


def test_preview_cache_key_changes_with_clip_transform():
    class _Var:
        def __init__(self, value):
            self.value = value

        def get(self):
            return self.value

    fake = types.SimpleNamespace(
        smart_fill_var=_Var(True),
        auto_rotate_var=_Var(False),
    )
    item = {
        "path": "clip.mp4",
        "type": "video",
        "clip_start": 0.0,
        "clip_end": 4.0,
        "rotation": 0,
    }

    base = PlaybackMixin._preview_cache_key(fake, item, 1.0, 960, 540, False)
    item["clip_start"] = 1.5
    changed = PlaybackMixin._preview_cache_key(fake, item, 1.0, 960, 540, False)

    assert base != changed


def test_post_ui_queues_callbacks_without_touching_tk():
    class _Fake:
        _post_ui = CoreMixin._post_ui

        def __init__(self):
            self._ui_queue = queue.Queue()

    fake = _Fake()
    calls = []

    def _record(value):
        calls.append(value)

    fake._post_ui(_record, "a", value=1)
    callback, args, kwargs = fake._ui_queue.get_nowait()
    assert callback is _record
    assert args == ("a",) and kwargs == {"value": 1}


def test_export_settings_snapshot_caches_worker_safe_values():
    class _Var:
        def __init__(self, value):
            self.value = value

        def get(self):
            return self.value

    fake = types.SimpleNamespace(
        format_var=_Var("mobile"),
        smart_fill_var=_Var(True),
        auto_rotate_var=_Var(False),
        effect_global_enabled=_Var(True),
        _filter_global_enabled=_Var(False),
        _filter_style=_Var("Cinematic Warm"),
        _filter_intensity=_Var(0.75),
        _filter_warmth=_Var(0.25),
        _filter_saturation=_Var(1.1),
        _filter_fade_blacks=_Var(0.2),
    )
    fake._sync_ui_settings_cache = lambda: CoreMixin._sync_ui_settings_cache(fake)

    settings = ExportMixin._snapshot_export_settings(fake)

    assert settings["is_mobile"] is True
    assert settings["smart_fill"] is True
    assert settings["auto_rotate"] is False
    assert settings["effect_global_enabled"] is True
    assert settings["filter_intensity"] == 0.75
    assert fake._fmt_is_mobile is True
    assert fake._auto_rotate_on is False
    assert fake._smart_fill_on is True
    assert fake._effect_global_on is True
