from __future__ import annotations

import queue
import types

import numpy as np

from videomerger.gui.core import CoreMixin
from videomerger.gui.export import ExportMixin
from videomerger.gui.masks import MasksMixin
from videomerger.gui.media import MediaMixin
from videomerger.gui.playback import PlaybackMixin


def test_classify_media_path_routes_audio_and_visual_files():
    classify = MediaMixin._classify_media_path
    assert classify(None, "clip.MP4") == "video"
    assert classify(None, "photo.jpeg") == "image"
    assert classify(None, "voice.M4A") == "audio"
    assert classify(None, "notes.txt") is None


def test_warp_person_mask_follows_destination_bbox():
    mask = np.zeros((100, 100), dtype=np.float32)
    mask[20:60, 30:50] = 1.0

    warped = MasksMixin._warp_person_mask_to_bbox(
        None, mask, (30, 20, 20, 40), (50, 10, 20, 40), 100, 100)

    assert warped is not None
    assert warped.shape == (100, 100)
    assert warped[10:50, 50:70].min() > 0.9
    assert warped[:9, :].max() == 0
    assert warped[:, :49].max() == 0


def test_tracked_center_rescales_keyframes_to_current_resolution():
    item = {
        "effect_tracking_keyframes": {
            "0": {
                "center": (20.0, 20.0), "bbox": (10.0, 10.0, 20.0, 20.0),
                "ref_w": 100, "ref_h": 100,
            },
            "30": {
                "center": (40.0, 40.0), "bbox": (20.0, 20.0, 40.0, 40.0),
                "ref_w": 200, "ref_h": 200,
            },
        }
    }

    center, bbox = MasksMixin._get_tracked_center_for_frame(
        None, item, 30, cur_w=100, cur_h=100)

    assert center == (20, 20)
    assert bbox == (10, 10, 20, 20)

    center, bbox = MasksMixin._get_tracked_center_for_frame(
        None, item, 0, cur_w=100, cur_h=100)

    assert center == (20, 20)
    assert bbox == (10, 10, 20, 20)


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
