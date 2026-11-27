"""MediaPipe/YOLO initialisation and low-level mask helpers.

Split mechanically from the legacy desktop application. See
``videomerger.gui.runtime`` for shared imports and lazy MoviePy/Pygame setup.
"""
from __future__ import annotations
from .resource_policy import settings as resource_settings

from pathlib import Path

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
from ..config import SEGMENTER_MODEL, YOLO_MODEL


class VisionMixin:
    """MediaPipe/YOLO initialisation and low-level mask helpers."""

    def _init_mediapipe(self):
        self._mp_segmentor = None
        self._mp_available = False
        try:
            import mediapipe as mp  # type: ignore

            model_path = str(SEGMENTER_MODEL) if SEGMENTER_MODEL else ""
            if not model_path or not os.path.exists(model_path):
                print(
                    "WARNING: selfie_segmenter.tflite model not found. "
                    "Gold outline will use GrabCut fallback."
                )
                return

            BaseOptions = mp.tasks.BaseOptions
            ImageSegmenter = mp.tasks.vision.ImageSegmenter
            ImageSegmenterOptions = mp.tasks.vision.ImageSegmenterOptions

            options = ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                output_category_mask=True,
            )

            self._mp_segmentor = ImageSegmenter.create_from_options(options)
            self._mp_available = True
            print("MediaPipe selfie segmenter loaded successfully.")

        except Exception as e:
            print(f"WARNING: MediaPipe initialization failed: {e}")
            self._mp_segmentor = None
            self._mp_available = False

    def _init_yolo(self):
        self._yolo_model = None

        try:
            if YOLO_MODEL is None:
                print("WARNING: YOLOv8-seg model not found.")
                return

            from ultralytics import YOLO

            # Prefer the medium segmentation checkpoint when it is installed
            # beside the configured model; otherwise preserve the configured
            # model path and report it clearly. Never download a model silently.
            configured_model = Path(str(YOLO_MODEL))
            medium_candidates = [
                configured_model.with_name("yolov8m-seg.pt"),
                Path.cwd() / "assets" / "models" / "yolov8m-seg.pt",
                Path(__file__).resolve().parents[2] / "assets" / "models" / "yolov8m-seg.pt",
            ]
            selected_model = next(
                (candidate for candidate in medium_candidates if candidate.is_file()),
                configured_model,
            )
            loaded_model = YOLO(str(selected_model))
            model_task = str(getattr(loaded_model, "task", "") or "").lower()
            if model_task and model_task not in ("segment", "seg"):
                raise RuntimeError(
                    f"Configured YOLO model is task={model_task!r}, not a "
                    "segmentation model. Use yolov8m-seg.pt or yolov8n-seg.pt."
                )
            self._yolo_model = loaded_model
            print(
                "YOLO segmentation model loaded successfully: "
                f"{selected_model} (task={model_task or 'unknown'})"
            )
            if selected_model.name.lower() == "yolov8n-seg.pt":
                print(
                    "[YOLO] Nano segmentation model active. For improved mask "
                    "detail, place yolov8m-seg.pt beside this model; Aravola "
                    "will prefer it automatically."
                )

            # Suppress noisy GMC optical flow warnings.
            try:
                from ultralytics.utils import LOGGER as _yl_logger

                _orig_warning = _yl_logger.warning

                def _no_gmc_warning(msg, *a, **kw):
                    if "GMC failed" in str(msg):
                        return
                    return _orig_warning(msg, *a, **kw)

                _yl_logger.warning = _no_gmc_warning

            except Exception:
                pass

        except Exception as e:
            print(f"WARNING: YOLOv8 initialization failed: {e}")
            self._yolo_model = None

    def _yolo_instance_mask(self, masks_data, index, frame_shape):
        """Return YOLO's native raster instance mask at full frame resolution.

        Use masks.data rather than masks.xy + fillPoly. Polygon conversion can
        join disconnected contours with artificial edges, which may bridge a
        selected person to a nearby person during overlap/crossing.
        """
        if masks_data is None:
            return None

        try:
            mask_tensor = masks_data.data[index]
            if hasattr(mask_tensor, "detach"):
                mask_array = mask_tensor.detach().cpu().numpy()
            elif hasattr(mask_tensor, "cpu"):
                mask_array = mask_tensor.cpu().numpy()
            else:
                mask_array = np.asarray(mask_tensor)

            mask_array = np.asarray(mask_array, dtype=np.float32)
            while mask_array.ndim > 2 and mask_array.shape[0] == 1:
                mask_array = mask_array[0]
            if mask_array.ndim != 2 or mask_array.size == 0:
                return None

            mask_array = np.nan_to_num(
                mask_array, nan=0.0, posinf=0.0, neginf=0.0
            )
            if float(mask_array.max()) > 1.0:
                mask_array = mask_array / 255.0
            mask_array = np.clip(mask_array, 0.0, 1.0)

            frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
            if mask_array.shape != (frame_h, frame_w):
                mask_array = cv2.resize(
                    mask_array,
                    (frame_w, frame_h),
                    interpolation=cv2.INTER_LINEAR,
                )

            mask_array = np.clip(mask_array, 0.0, 1.0)
            if float(mask_array.max()) < 0.05:
                return None
            return mask_array.astype(np.float32, copy=False)

        except Exception as exc:
            print(f"[YOLO-MASK] could not read raster instance mask {index}: {exc}")
            return None

    def _yolo_track(self, frame, frame_idx=None, item=None):
        """Run YOLOv8-seg tracking on a frame.

        Returns a list of dictionaries containing detections, tracking IDs,
        bounding boxes and segmentation masks.
        """
        if self._yolo_model is None:
            self._init_yolo()

        if self._yolo_model is None:
            return []

        # Resolve source identity and source-frame index. Tracking IDs are
        # meaningful only while processing one clip in forward time order.
        # Sparse preview steps are normal; only large gaps reset BoT-SORT.
        if item is None:
            try:
                selected = getattr(self, "selected_idx", None)
                queue = getattr(self, "media_queue", [])
                if selected is not None and 0 <= int(selected) < len(queue):
                    item = queue[int(selected)]
            except Exception:
                item = None
        if frame_idx is None and isinstance(item, dict):
            try:
                frame_idx = self._tracking_effect_frame_index(item, None)
            except Exception:
                try:
                    frame_idx = self._tracking_frame_index(item, None)
                except Exception:
                    frame_idx = None
        try:
            frame_idx = int(frame_idx) if frame_idx is not None else None
        except (TypeError, ValueError):
            frame_idx = None
        source_key = None
        if isinstance(item, dict):
            source_key = (str(item.get("path") or ""), str(item.get("type") or ""),
                          str(item.get("clip_start", 0.0)))
        cache_key = (source_key, frame_idx)

        # Preview and mask rendering may request one frame multiple times.
        try:
            cached_frame = getattr(self, "_yolo_detection_cache_frame", None)
            cached_detections = getattr(self, "_yolo_detection_cache", None)
            if (cached_frame is not None and cached_detections is not None
                    and getattr(self, "_yolo_detection_cache_key", None) == cache_key
                    and cached_frame.shape == frame.shape
                    and np.array_equal(cached_frame, frame)):
                return list(cached_detections)
        except Exception:
            pass

        coco_names = [
            "person", "bicycle", "car", "motorcycle", "airplane", "bus",
            "train", "truck", "boat", "traffic light", "fire hydrant",
            "stop sign", "parking meter", "bench", "bird", "cat", "dog",
            "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
            "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
            "skis", "snowboard", "sports ball", "kite", "baseball bat",
            "baseball glove", "skateboard", "surfboard", "tennis racket",
            "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
            "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
            "hot dog", "pizza", "donut", "cake", "chair", "couch",
            "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
            "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
            "toaster", "sink", "refrigerator", "book", "clock", "vase",
            "scissors", "teddy bear", "hair drier", "toothbrush",
        ]

        try:
            # Use BoT-SORT for real persistent IDs during sequential video
            # playback. Reset it on source changes, reverse seeks, or large
            # timeline jumps; the click-time appearance template then handles
            # identity reacquisition in the new tracker generation.
            last_idx = getattr(self, "_yolo_track_last_frame_idx", None)
            last_source = getattr(self, "_yolo_track_source_key", None)
            use_tracker = frame_idx is not None
            duplicate_timestamp = False
            reset_reason = None

            if use_tracker:
                if last_source != source_key:
                    reset_reason = "source changed"
                elif last_idx is not None:
                    delta = frame_idx - int(last_idx)
                    if delta == 0:
                        # The preview often asks for the same source frame more
                        # than once (effect render, thumbnail, UI refresh).
                        # Do not reset BoT-SORT and do not advance its state for
                        # a duplicate timestamp. If the exact-frame cache above
                        # missed, run a stateless predict pass below.
                        duplicate_timestamp = True
                        use_tracker = False
                    elif delta < 0:
                        reset_reason = f"backward seek ({delta} frames)"
                    else:
                        try:
                            source_fps = float(self._get_tracking_fps(item))
                        except Exception:
                            source_fps = 30.0
                        if not np.isfinite(source_fps) or source_fps < 1.0 or source_fps > 240.0:
                            source_fps = 30.0
                        max_tracker_gap = max(8, int(round(source_fps * 0.75)))
                        if delta > max_tracker_gap:
                            reset_reason = f"timeline jump ({delta} frames)"
            if reset_reason:
                try:
                    predictor = getattr(self._yolo_model, "predictor", None)
                    for tracker_obj in (getattr(predictor, "trackers", None) or []):
                        reset = getattr(tracker_obj, "reset", None)
                        if callable(reset):
                            reset()
                except Exception as reset_exc:
                    print(f"[YOLO-TRACK] reset warning: {reset_exc}")
                self._yolo_tracker_generation = int(
                    getattr(self, "_yolo_tracker_generation", 0)
                ) + 1
                print(f"[YOLO-TRACK] generation {self._yolo_tracker_generation}: {reset_reason}")

            track_kwargs = dict(
                verbose=False, conf=0.12, iou=0.70, imgsz=resource_settings()[2],
                classes=[0, 32], max_det=60, retina_masks=True,
            )
            if use_tracker:
                results = self._yolo_model.track(
                    frame, persist=True, tracker="botsort.yaml", **track_kwargs
                )
            else:
                results = self._yolo_model.predict(frame, **track_kwargs)

            detections = []
            try:
                has_tracking = bool(
                    results and results[0].boxes is not None
                    and results[0].boxes.id is not None
                )
            except Exception:
                has_tracking = False
            if use_tracker:
                self._yolo_track_source_key = source_key
                self._yolo_track_last_frame_idx = frame_idx

            if has_tracking:
                boxes = results[0].boxes.cpu().numpy()
                track_ids = boxes.id.astype(int)
                xyxy = boxes.xyxy
                clss = boxes.cls.astype(int)
                confs = boxes.conf.astype(float)
                masks_data = results[0].masks

                for i, tid in enumerate(track_ids):
                    x1, y1, x2, y2 = xyxy[i]

                    bw = int(x2 - x1)
                    bh = int(y2 - y1)

                    cid = int(clss[i]) if i < len(clss) else 0
                    cname = (
                        coco_names[cid]
                        if cid < len(coco_names)
                        else f"class_{cid}"
                    )

                    sharp_mask = self._yolo_instance_mask(
                        masks_data, i, frame.shape
                    )
                    obj_mask = (
                        cv2.GaussianBlur(sharp_mask, (5, 5), 0)
                        if sharp_mask is not None else None
                    )

                    detections.append({
                        "id": int(tid),
                        "track_id": int(tid),
                        "track_id_valid": True,
                        "class_id": cid,
                        "class_name": cname,
                        "conf": float(confs[i]) if i < len(confs) else 0.0,
                        "mask": obj_mask,
                        "raw_mask": (
                            sharp_mask if sharp_mask is not None else obj_mask
                        ),
                        "bbox": (int(x1), int(y1), bw, bh),
                        "center": (
                            int(y1 + bh // 2),
                            int(x1 + bw // 2),
                        ),
                        "area": bw * bh,
                    })

            else:
                # Stateless per-frame detections; IDs are local indices only.
                if results and results[0].boxes is not None:
                    boxes = results[0].boxes.cpu().numpy()
                    xyxy = boxes.xyxy
                    clss = boxes.cls.astype(int)
                    confs = boxes.conf.astype(float)
                    masks_data = results[0].masks

                    for i in range(len(xyxy)):
                        x1, y1, x2, y2 = xyxy[i]

                        bw = int(x2 - x1)
                        bh = int(y2 - y1)

                        cid = int(clss[i]) if i < len(clss) else 0
                        cname = (
                            coco_names[cid]
                            if cid < len(coco_names)
                            else f"class_{cid}"
                        )

                        sharp_mask = self._yolo_instance_mask(
                            masks_data, i, frame.shape
                        )
                        obj_mask = (
                            cv2.GaussianBlur(sharp_mask, (5, 5), 0)
                            if sharp_mask is not None else None
                        )

                        detections.append({
                            "id": i,
                            "track_id": None,
                            "track_id_valid": False,
                            "class_id": cid,
                            "class_name": cname,
                            "conf": float(confs[i]) if i < len(confs) else 0.0,
                            "mask": obj_mask,
                            "raw_mask": (
                                sharp_mask if sharp_mask is not None else obj_mask
                            ),
                            "bbox": (int(x1), int(y1), bw, bh),
                            "center": (
                                int(y1 + bh // 2),
                                int(x1 + bw // 2),
                            ),
                            "area": bw * bh,
                        })

            # Keep a snapshot so segmentation and repeated preview requests
            # can reuse this frame's masks without calling .track() again.
            try:
                self._yolo_detection_cache_frame = frame.copy()
                self._yolo_detection_cache = list(detections)
                self._yolo_detection_cache_key = cache_key
            except Exception:
                self._yolo_detection_cache_frame = None
                self._yolo_detection_cache = None

            return detections

        except Exception as e:
            print(f"[YOLO-TRACK] tracker inference failed; using detection-only fallback: {e}")
            try:
                results = self._yolo_model.predict(
                    frame, verbose=False, conf=0.12, iou=0.70,
                    imgsz=resource_settings()[2], classes=[0, 32], max_det=60, retina_masks=True,
                )
                fallback = []
                if results and results[0].boxes is not None:
                    boxes = results[0].boxes.cpu().numpy()
                    xyxy = boxes.xyxy
                    confs = boxes.conf.astype(float)
                    masks_data = results[0].masks
                    for i, (x1, y1, x2, y2) in enumerate(xyxy):
                        bw, bh = max(1, int(x2-x1)), max(1, int(y2-y1))
                        sharp = self._yolo_instance_mask(masks_data, i, frame.shape)
                        soft = cv2.GaussianBlur(sharp, (5, 5), 0) if sharp is not None else None
                        fallback.append({
                            "id": int(i), "track_id": None, "track_id_valid": False,
                            "class_id": 0, "class_name": "person",
                            "conf": float(confs[i]) if i < len(confs) else 0.0,
                            "mask": soft, "raw_mask": sharp if sharp is not None else soft,
                            "bbox": (int(x1), int(y1), bw, bh),
                            "center": (int(y1 + bh // 2), int(x1 + bw // 2)),
                            "area": bw * bh,
                        })
                self._yolo_detection_cache_frame = frame.copy()
                self._yolo_detection_cache = list(fallback)
                self._yolo_detection_cache_key = cache_key
                return fallback
            except Exception as fallback_exc:
                print(f"[YOLO-TRACK] detection fallback failed: {fallback_exc}")
                return []

    def _segment_tracked_person(self, frame, bbox, center=None):
        """Return a pixel-level person mask matching the tracked bounding box.

        Reuses the segmentation mask produced by _yolo_track rather than
        running another full-frame YOLO prediction pass.

        MediaPipe and GrabCut are fallback segmentation methods. If
        segmentation fails, return None instead of drawing a rectangle.
        """
        if frame is None or frame.size == 0 or bbox is None:
            return None

        h, w = frame.shape[:2]

        try:
            bx, by, bw, bh = [float(v) for v in bbox]
        except (TypeError, ValueError):
            return None

        if bw < 2 or bh < 2:
            return None

        tx1 = bx
        ty1 = by
        tx2 = bx + bw
        ty2 = by + bh

        target_area = max(1.0, bw * bh)
        target_cx = (tx1 + tx2) / 2.0
        target_cy = (ty1 + ty2) / 2.0
        target_scale = max(1.0, (bw * bw + bh * bh) ** 0.5)

        def _constrain_to_selected_person(mask):
            """Keep segmentation inside this person's detection and remove
            disconnected foreground belonging to nearby people."""
            if mask is None:
                return None
            arr = np.asarray(mask, dtype=np.float32)
            if arr.shape[:2] != (h, w):
                arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
            if arr.size and float(arr.max()) > 1.0:
                arr = arr / 255.0
            arr = np.clip(arr, 0.0, 1.0)

            # A small padding protects hands, hair and loose clothing while
            # preventing masks for adjacent people from leaking into the result.
            pad_x = max(2, int(round(bw * 0.035)))
            pad_y = max(2, int(round(bh * 0.02)))
            x0 = max(0, int(round(bx)) - pad_x)
            y0 = max(0, int(round(by)) - pad_y)
            x1 = min(w, int(round(bx + bw)) + pad_x)
            y1 = min(h, int(round(by + bh)) + pad_y)
            constrained = np.zeros((h, w), dtype=np.float32)
            if x1 <= x0 or y1 <= y0:
                return constrained
            constrained[y0:y1, x0:x1] = arr[y0:y1, x0:x1]

            # Find the main connected person region. Retain nearby smaller
            # components (for separated hands/arms) but discard distant
            # components that usually belong to another detected person.
            binary = (constrained[y0:y1, x0:x1] >= 0.30).astype(np.uint8)
            count, labels, stats, centroids = cv2.connectedComponentsWithStats(
                binary, connectivity=8
            )
            if count <= 1:
                return constrained

            areas = stats[1:, cv2.CC_STAT_AREA]
            main_label = int(np.argmax(areas)) + 1
            main_area = max(1, int(stats[main_label, cv2.CC_STAT_AREA]))
            main_cx = float(centroids[main_label, 0]) + x0
            main_cy = float(centroids[main_label, 1]) + y0
            max_component_distance = max(12.0, 0.24 * target_scale)

            keep = np.zeros_like(binary, dtype=np.uint8)
            for label in range(1, count):
                area = int(stats[label, cv2.CC_STAT_AREA])
                if area <= 0:
                    continue
                cx = float(centroids[label, 0]) + x0
                cy = float(centroids[label, 1]) + y0
                distance = ((cx - main_cx) ** 2 + (cy - main_cy) ** 2) ** 0.5
                if label == main_label or (
                    area >= max(4, int(main_area * 0.012))
                    and distance <= max_component_distance
                ):
                    keep[labels == label] = 1

            result = np.zeros((h, w), dtype=np.float32)
            roi = constrained[y0:y1, x0:x1]
            result[y0:y1, x0:x1] = roi * keep.astype(np.float32)
            return result

        # ---------------------------------------------------------
        # 1. Reuse cached YOLO masks for this exact frame only.
        # ---------------------------------------------------------
        # IMPORTANT: never call _yolo_track() from this segmentation method.
        # That would advance the persistent tracker during mask rendering and
        # can corrupt track IDs when preview frames are requested out of order.
        try:
            cached_frame = getattr(self, "_yolo_detection_cache_frame", None)
            cached_detections = getattr(self, "_yolo_detection_cache", None)
            same_frame = (
                cached_frame is not None
                and cached_detections is not None
                and cached_frame.shape == frame.shape
                and np.array_equal(cached_frame, frame)
            )
            candidates = (
                [
                    person for person in cached_detections
                    if int(person.get("class_id", -1)) == 0
                    and person.get("raw_mask") is not None
                ]
                if same_frame else []
            )

            best_mask = None
            best_score = -1.0

            for person in candidates:
                px, py, pw, ph = [float(v) for v in person["bbox"]]
                ix1 = max(tx1, px)
                iy1 = max(ty1, py)
                ix2 = min(tx2, px + pw)
                iy2 = min(ty2, py + ph)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                union = target_area + max(1.0, pw * ph) - inter
                iou = inter / max(1.0, union)
                pcx = px + pw / 2.0
                pcy = py + ph / 2.0
                distance = ((pcx - target_cx) ** 2 + (pcy - target_cy) ** 2) ** 0.5
                distance_score = max(0.0, 1.0 - distance / (target_scale * 1.5))
                score = 0.75 * iou + 0.25 * distance_score
                if score > best_score:
                    best_score = score
                    best_mask = person["raw_mask"]

            if best_mask is not None and best_score >= 0.18:
                raw = np.asarray(best_mask, dtype=np.float32)
                if raw.shape[:2] != (h, w):
                    raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR)
                if raw.size and float(raw.max()) > 1.0:
                    raw /= 255.0
                raw = np.clip(raw, 0.0, 1.0)
                if float(raw.max()) > 0.05:
                    raw = _constrain_to_selected_person(raw)
                    if raw is not None and float(raw.max()) > 0.05:
                        return cv2.GaussianBlur(raw, (3, 3), 0)

        except Exception as exc:
            print("[PERSON-MASK] Cached YOLO mask reuse unavailable:", exc)

        # ---------------------------------------------------------
        # 2. MediaPipe fallback, restricted to the tracked region.
        # ---------------------------------------------------------
        try:
            mp_mask = self._get_mediapipe_mask(frame)

            if mp_mask is not None and mp_mask.shape[:2] == (h, w):
                x0 = max(0, int(bx - bw * 0.20))
                y0 = max(0, int(by - bh * 0.20))
                x1 = min(w, int(bx + bw * 1.20))
                y1 = min(h, int(by + bh * 1.20))

                if x1 > x0 and y1 > y0:
                    local = np.zeros(
                        (h, w),
                        dtype=np.float32,
                    )

                    local[y0:y1, x0:x1] = np.clip(
                        mp_mask[y0:y1, x0:x1],
                        0.0,
                        1.0,
                    )

                    local = _constrain_to_selected_person(local)
                    if (
                        local is not None
                        and local.max() > 0.15
                        and int((local > 0.35).sum()) > 30
                    ):
                        return cv2.GaussianBlur(local, (3, 3), 0)

        except Exception as exc:
            print(
                "[PERSON-MASK] MediaPipe fallback unavailable:",
                exc,
            )

        # ---------------------------------------------------------
        # 3. GrabCut fallback.
        # ---------------------------------------------------------
        try:
            result = self._generate_mask_from_bbox(
                frame,
                tuple(
                    int(round(v))
                    for v in (bx, by, bw, bh)
                ),
            )

            if (
                result is not None
                and result.size
                and float(result.max()) > 0.05
            ):
                result = _constrain_to_selected_person(result)
                if result is not None and float(result.max()) > 0.05:
                    return cv2.GaussianBlur(result, (3, 3), 0)

        except Exception as exc:
            print(
                "[PERSON-MASK] GrabCut fallback unavailable:",
                exc,
            )

        # No rectangular fallback: it would create an inaccurate outline.
        return None

    def _get_mediapipe_mask(self, frame):
        if self._mp_segmentor is None:
            self._init_mediapipe()

        if self._mp_segmentor is None:
            return None

        try:
            import mediapipe as mp  # type: ignore

            h, w = frame.shape[:2]

            mp_img = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=frame,
            )

            result = self._mp_segmentor.segment(mp_img)

            if (
                result.confidence_masks
                and len(result.confidence_masks) > 0
            ):
                mask = (
                    result.confidence_masks[0]
                    .numpy_view()
                    .astype(np.float32)
                )

                if mask.ndim == 3:
                    mask = mask[..., 0]

                mask = cv2.GaussianBlur(
                    mask,
                    (7, 7),
                    0,
                )

                mask_uint8 = (mask * 255).astype(np.uint8)

                kernel = np.ones((5, 5), np.uint8)

                mask_uint8 = cv2.morphologyEx(
                    mask_uint8,
                    cv2.MORPH_OPEN,
                    kernel,
                    iterations=1,
                )

                mask_uint8 = cv2.morphologyEx(
                    mask_uint8,
                    cv2.MORPH_CLOSE,
                    kernel,
                    iterations=2,
                )

                num_labels, labels, stats, _ = (
                    cv2.connectedComponentsWithStats(
                        mask_uint8,
                        connectivity=8,
                    )
                )

                h_m, w_m = mask_uint8.shape
                min_area = (h_m * w_m) * 0.001

                clean = np.zeros_like(mask_uint8)

                for i in range(1, num_labels):
                    if stats[i, cv2.CC_STAT_AREA] >= min_area:
                        clean[labels == i] = mask_uint8[labels == i]

                mask = clean.astype(np.float32) / 255.0

                return cv2.GaussianBlur(
                    mask,
                    (5, 5),
                    0,
                )

        except Exception as e:
            print(f"WARNING: MediaPipe segmentation failed: {e}")

        return None

    def _apply_zoom_blur(
        self,
        img,
        center,
        zoom_factor=1.08,
        num_steps=25,
    ):
        h, w = img.shape[:2]

        result = np.zeros(
            (h, w, 3),
            dtype=np.float32,
        )

        for i in range(num_steps):
            scale = 1.0 + (
                (zoom_factor - 1.0) * (i / num_steps)
            )

            matrix = cv2.getRotationMatrix2D(
                center,
                0,
                scale,
            )

            scaled = cv2.warpAffine(
                img,
                matrix,
                (w, h),
            )

            result += scaled

        return result / num_steps

    def _smooth_mask_for_outline(self, mask):
        """Smooth a mask to produce clean, flowing outline contours."""
        smooth = cv2.GaussianBlur(
            mask,
            (7, 7),
            0,
        )

        kernel = np.ones((5, 5), np.uint8)

        smooth_uint8 = (smooth * 255).astype(np.uint8)

        smooth_uint8 = cv2.morphologyEx(
            smooth_uint8,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=1,
        )

        smooth = cv2.GaussianBlur(
            smooth_uint8.astype(np.float32) / 255.0,
            (5, 5),
            0,
        )

        return smooth

    def _get_mediapipe_edges(self, frame):
        mask = self._get_mediapipe_mask(frame)

        if mask is None:
            return np.zeros(
                (frame.shape[0], frame.shape[1]),
                dtype=np.float32,
            )

        mask_uint8 = (mask * 255).astype(np.uint8)

        edges = cv2.Canny(
            mask_uint8,
            30,
            90,
        )

        edges = cv2.dilate(
            edges,
            np.ones((3, 3), np.uint8),
            iterations=1,
        )

        edges = cv2.GaussianBlur(
            edges,
            (3, 3),
            0,
        )

        return edges.astype(np.float32) / 255.0

    def _generate_mask_from_bbox(self, frame, bbox):
        """Generate a segmentation mask using GrabCut.

        Returns None if segmentation fails. It deliberately does not return
        the entire bounding rectangle as a substitute for a person mask.
        """
        h, w = frame.shape[:2]

        x, y, bw, bh = bbox

        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(w, x + bw)
        y1 = min(h, y + bh)

        if x1 - x0 < 10 or y1 - y0 < 10:
            return None

        mask_out = np.zeros(
            (h, w),
            dtype=np.float32,
        )

        try:
            bgd_model = np.zeros(
                (1, 65),
                np.float64,
            )

            fgd_model = np.zeros(
                (1, 65),
                np.float64,
            )

            gc_mask = np.zeros(
                (h, w),
                np.uint8,
            )

            pad_x = int((x1 - x0) * 0.1)
            pad_y = int((y1 - y0) * 0.1)

            rect_x = max(0, x0 - pad_x)
            rect_y = max(0, y0 - pad_y)

            rect_w = min(
                w - rect_x,
                (x1 - x0) + 2 * pad_x,
            )

            rect_h = min(
                h - rect_y,
                (y1 - y0) + 2 * pad_y,
            )

            rect = (
                rect_x,
                rect_y,
                max(1, rect_w),
                max(1, rect_h),
            )

            frame_bgr = cv2.cvtColor(
                frame,
                cv2.COLOR_RGB2BGR,
            )

            cv2.grabCut(
                frame_bgr,
                gc_mask,
                rect,
                bgd_model,
                fgd_model,
                5,
                cv2.GC_INIT_WITH_RECT,
            )

            fg_mask = np.where(
                (gc_mask == cv2.GC_FGD)
                | (gc_mask == cv2.GC_PR_FGD),
                1.0,
                0.0,
            ).astype(np.float32)

            fg_region = fg_mask[y0:y1, x0:x1]

            if (
                fg_region.sum()
                < (x1 - x0) * (y1 - y0) * 0.05
            ):
                raise ValueError("GrabCut segmentation too sparse")

            mask_out[y0:y1, x0:x1] = fg_region

            mask_out = cv2.GaussianBlur(
                mask_out,
                (11, 11),
                0,
            )

            mask_out = (
                (mask_out > 0.3).astype(np.float32)
                * mask_out
            )

            mask_out = cv2.GaussianBlur(
                mask_out,
                (7, 7),
                0,
            )

            if float(mask_out.max()) > 0.05:
                return mask_out

        except Exception as exc:
            print(f"[PERSON-MASK] GrabCut failed: {exc}")

        # No rectangular or colour-based fallback. Such fallbacks can include
        # background pixels and produce a visibly incorrect gold outline.
        return None

    def _detect_all_persons(self, frame):
        h, w = frame.shape[:2]
        persons = []

        try:
            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_RGB2GRAY,
            )

            hog = cv2.HOGDescriptor()
            hog.setSVMDetector(
                cv2.HOGDescriptor_getDefaultPeopleDetector()
            )

            rects, weights = hog.detectMultiScale(
                gray,
                winStride=(8, 8),
                padding=(4, 4),
                scale=1.03,
            )

            for (x, y, pw, ph), wt in zip(rects, weights):
                if pw * ph <= (h * w) * 0.008:
                    continue

                aspect = pw / max(1, ph)

                if aspect > 1.2 or aspect < 0.15:
                    continue

                if pw < 30 or ph < 30:
                    continue

                if float(wt) < 0.3:
                    continue

                persons.append({
                    "bbox": (
                        int(x),
                        int(y),
                        int(pw),
                        int(ph),
                    ),
                    "center": (
                        int(y + ph // 2),
                        int(x + pw // 2),
                    ),
                    "weight": float(wt),
                    "area": pw * ph,
                })

            persons.sort(
                key=lambda p: p["area"],
                reverse=True,
            )

        except Exception:
            pass

        if not persons:
            try:
                gray = cv2.cvtColor(
                    frame,
                    cv2.COLOR_RGB2GRAY,
                )

                face_cascade = cv2.CascadeClassifier(
                    _HAAR_CASCADE_PATH
                )

                faces = face_cascade.detectMultiScale(
                    gray,
                    1.1,
                    4,
                    minSize=(30, 30),
                )

                for (fx, fy, fw, fh) in faces:
                    body_h = int(fh * 2.5)

                    persons.append({
                        "bbox": (
                            int(fx),
                            int(fy),
                            int(fw),
                            body_h,
                        ),
                        "center": (
                            int(fy + body_h // 2),
                            int(fx + fw // 2),
                        ),
                        "weight": 1.0,
                        "area": fw * body_h,
                    })

                persons.sort(
                    key=lambda p: p["area"],
                    reverse=True,
                )

            except Exception:
                pass

        # Do not invent a centre-of-frame person when detection fails.
        # Returning an empty list allows the calling code to handle the
        # absence of a detection safely.
        return persons

    def _get_transformed_frame(self, item):
        """Get the frame exactly as displayed in the preview.

        Applies rotation, flips, auto-rotation and smart-fill so click
        coordinates match the displayed frame.
        """
        frame = self._get_preview_frame(item)

        if frame is None:
            return None

        rot = item.get("rotation", 0)

        if rot == 90:
            frame = cv2.rotate(
                frame,
                cv2.ROTATE_90_CLOCKWISE,
            )

        elif rot == 180:
            frame = cv2.rotate(
                frame,
                cv2.ROTATE_180,
            )

        elif rot == 270:
            frame = cv2.rotate(
                frame,
                cv2.ROTATE_90_COUNTERCLOCKWISE,
            )

        if item.get("flip_h", False):
            frame = cv2.flip(frame, 1)

        if item.get("flip_v", False):
            frame = cv2.flip(frame, 0)

        h, w = frame.shape[:2]

        is_mobile = (
            self.format_var.get() == "mobile"
        )

        target_w = 540 if is_mobile else 960
        target_h = 960 if is_mobile else 540

        if self.auto_rotate_var.get():
            if target_w > target_h and w < h:
                frame = cv2.rotate(
                    frame,
                    cv2.ROTATE_90_CLOCKWISE,
                )
                h, w = frame.shape[:2]

            elif target_w < target_h and w > h:
                frame = cv2.rotate(
                    frame,
                    cv2.ROTATE_90_COUNTERCLOCKWISE,
                )
                h, w = frame.shape[:2]

        if self.smart_fill_var.get():
            sf = max(
                target_w / w,
                target_h / h,
            )

            frame = cv2.resize(
                frame,
                (
                    int(w * sf),
                    int(h * sf),
                ),
                interpolation=cv2.INTER_LINEAR,
            )

            h, w = frame.shape[:2]

            x0 = (w - target_w) // 2
            y0 = (h - target_h) // 2

            frame = frame[
                y0:y0 + target_h,
                x0:x0 + target_w,
            ]

        else:
            sf = min(
                target_w / w,
                target_h / h,
            )

            frame = cv2.resize(
                frame,
                (
                    int(w * sf),
                    int(h * sf),
                ),
                interpolation=cv2.INTER_LINEAR,
            )

        return frame