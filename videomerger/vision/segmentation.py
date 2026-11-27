
"""
Person segmentation and detection for Aravola.

Backends:
- YOLOv8-seg: multi-person detection and segmentation.
- MediaPipe: single-person segmentation fallback.
- GrabCut: bounding-box-based fallback.

Masks are kept as soft float32 values in [0, 1] wherever possible.
This preserves edge information for smoother Gold Outline rendering.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ..config import HAAR_CASCADE, SEGMENTER_MODEL, YOLO_MODEL


# ---------------------------------------------------------------------------
# Model cache
# ---------------------------------------------------------------------------

_lock = threading.Lock()

_segmenter = None
_segmenter_failed = False

_yolo = None
_yolo_failed = False

_haar = None


# ---------------------------------------------------------------------------
# Mask utilities
# ---------------------------------------------------------------------------

def _normalise_mask(mask: np.ndarray) -> np.ndarray:
    """Convert a segmentation mask into float32 values between 0 and 1."""

    mask = np.asarray(mask, dtype=np.float32)

    if mask.ndim == 3:
        mask = mask[..., 0]

    if mask.size == 0:
        return mask

    if not np.isfinite(mask).all():
        mask = np.nan_to_num(
            mask,
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        )

    if mask.max() > 1.0:
        mask = mask / 255.0

    return np.clip(mask, 0.0, 1.0)


def _resize_soft_mask(
    mask: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """
    Resize a segmentation mask without destroying its soft edges.

    INTER_LINEAR preserves intermediate edge values.
    Do not threshold the mask here.
    """

    mask = _normalise_mask(mask)

    if mask.size == 0:
        return np.zeros((height, width), dtype=np.float32)

    if mask.shape[:2] != (height, width):
        mask = cv2.resize(
            mask,
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )

    return np.clip(mask.astype(np.float32), 0.0, 1.0)


def _extract_mask_data(result) -> np.ndarray | None:
    """Safely extract segmentation masks from an Ultralytics result."""

    masks = getattr(result, "masks", None)

    if masks is None:
        return None

    data = getattr(masks, "data", None)

    if data is None:
        return None

    try:
        if hasattr(data, "detach"):
            data = data.detach().cpu().numpy()
        else:
            data = np.asarray(data)

        if data.ndim != 3:
            return None

        return data.astype(np.float32)

    except Exception:
        return None


# ---------------------------------------------------------------------------
# MediaPipe segmentation
# ---------------------------------------------------------------------------

def _get_segmenter():
    """Load and cache the MediaPipe segmentation model."""

    global _segmenter, _segmenter_failed

    if _segmenter is not None or _segmenter_failed:
        return _segmenter

    with _lock:

        if _segmenter is not None or _segmenter_failed:
            return _segmenter

        if SEGMENTER_MODEL is None:
            _segmenter_failed = True
            return None

        try:
            import mediapipe as mp

            options = mp.tasks.vision.ImageSegmenterOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path=str(SEGMENTER_MODEL)
                ),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                output_category_mask=True,
                output_confidence_masks=True,
            )

            _segmenter = (
                mp.tasks.vision.ImageSegmenter.create_from_options(
                    options
                )
            )

        except Exception as exc:
            print(f"[Segmentation] MediaPipe loading failed: {exc}")
            _segmenter_failed = True
            _segmenter = None

    return _segmenter


def segment_person(frame: np.ndarray) -> np.ndarray | None:
    """
    Return a soft person mask.

    Output:
        float32 array of shape (H, W), values between 0 and 1.
    """

    if frame is None or frame.size == 0:
        return None

    segmenter = _get_segmenter()

    if segmenter is None:
        return None

    try:
        import mediapipe as mp

        rgb = np.ascontiguousarray(
            frame[:, :, :3].astype(np.uint8)
        )

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb,
        )

        result = segmenter.segment(image)

        masks = getattr(result, "confidence_masks", None)

        if masks:
            mask = masks[0].numpy_view().astype(np.float32)

        else:
            category_mask = getattr(result, "category_mask", None)

            if category_mask is None:
                return None

            mask = category_mask.numpy_view().astype(np.float32)

        mask = _normalise_mask(mask)

        h, w = frame.shape[:2]

        mask = _resize_soft_mask(
            mask,
            width=w,
            height=h,
        )

        if mask.max() < 0.01:
            return None

        return mask

    except Exception as exc:
        print(f"[Segmentation] MediaPipe error: {exc}")
        return None


# ---------------------------------------------------------------------------
# YOLOv8-seg
# ---------------------------------------------------------------------------

def _get_yolo():
    """Load and cache the YOLO segmentation model."""

    global _yolo, _yolo_failed

    if _yolo is not None or _yolo_failed:
        return _yolo

    with _lock:

        if _yolo is not None or _yolo_failed:
            return _yolo

        if YOLO_MODEL is None:
            _yolo_failed = True
            return None

        try:
            from ultralytics import YOLO

            _yolo = YOLO(str(YOLO_MODEL))

            print("[Segmentation] YOLO model loaded successfully.")

        except Exception as exc:
            print(f"[Segmentation] YOLO loading failed: {exc}")
            _yolo_failed = True
            _yolo = None

    return _yolo


# ---------------------------------------------------------------------------
# Person data structure
# ---------------------------------------------------------------------------

@dataclass
class Person:
    id: int
    bbox: tuple[int, int, int, int]
    confidence: float
    center: tuple[int, int]
    mask: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "bbox": list(self.bbox),
            "confidence": round(float(self.confidence), 4),
            "center": list(self.center),
        }


# ---------------------------------------------------------------------------
# YOLO result conversion
# ---------------------------------------------------------------------------

def _people_from_result(
    result,
    shape: tuple[int, int],
) -> list[Person]:
    """Convert an Ultralytics result into Person objects."""

    boxes = getattr(result, "boxes", None)

    if boxes is None or len(boxes) == 0:
        return []

    try:
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()

        ids = getattr(boxes, "id", None)

        track_ids = (
            ids.detach().cpu().numpy().astype(int)
            if ids is not None
            else None
        )

    except Exception as exc:
        print(f"[Segmentation] Box extraction failed: {exc}")
        return []

    h, w = shape

    mask_data = _extract_mask_data(result)

    people: list[Person] = []

    for index, (box, conf) in enumerate(zip(xyxy, confs)):

        x1, y1, x2, y2 = [
            int(round(float(v)))
            for v in box
        ]

        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))

        x2 = max(x1 + 1, min(w, x2))
        y2 = max(y1 + 1, min(h, y2))

        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)

        mask = None

        if mask_data is not None and index < len(mask_data):

            # IMPORTANT:
            # Preserve the soft mask. Do not apply mask > 0.5.
            mask = _resize_soft_mask(
                mask_data[index],
                width=w,
                height=h,
            )

        person_id = (
            int(track_ids[index])
            if track_ids is not None and index < len(track_ids)
            else index
        )

        people.append(
            Person(
                id=person_id,
                bbox=(x1, y1, bw, bh),
                confidence=float(conf),
                center=(
                    y1 + bh // 2,
                    x1 + bw // 2,
                ),
                mask=mask,
            )
        )

    return people


# ---------------------------------------------------------------------------
# Person detection
# ---------------------------------------------------------------------------

def detect_persons(
    frame: np.ndarray,
    confidence: float = 0.25,
) -> list[Person]:
    """
    Detect all people in a frame using YOLOv8-seg.

    Returns:
        List of Person objects, including soft masks when available.
    """

    if frame is None or frame.size == 0:
        return []

    model = _get_yolo()

    if model is None:
        return []

    try:
        results = model.predict(
            frame,
            conf=confidence,
            classes=[0],
            retina_masks=True,
            verbose=False,
        )

        if not results:
            return []

        return _people_from_result(
            results[0],
            frame.shape[:2],
        )

    except Exception as exc:
        print(f"[Segmentation] Person detection error: {exc}")
        return []


# ---------------------------------------------------------------------------
# Intersection over Union
# ---------------------------------------------------------------------------

def _iou(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> float:

    ax, ay, aw, ah = a
    bx, by, bw, bh = b

    x1 = max(ax, bx)
    y1 = max(ay, by)

    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)

    inter = max(0, x2 - x1) * max(0, y2 - y1)

    union = aw * ah + bw * bh - inter

    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Persistent person tracker
# ---------------------------------------------------------------------------

class PersonTracker:
    """
    Persistent person tracking for video processing.

    Uses YOLO tracking when available.
    Falls back to detection and IoU matching.
    """

    def __init__(self, confidence: float = 0.25):

        self.confidence = confidence

        self._last: list[Person] = []

        self._next_id = 1

        self._track_model = None

    def _get_track_model(self):

        if self._track_model is not None:
            return self._track_model

        model = _get_yolo()

        if model is None:
            return None

        self._track_model = model

        return model

    def track(self, frame: np.ndarray) -> list[Person]:

        if frame is None or frame.size == 0:
            return []

        model = self._get_track_model()

        if model is not None:

            try:
                results = model.track(
                    frame,
                    conf=self.confidence,
                    classes=[0],
            retina_masks=True,
                    persist=True,
                    verbose=False,
                )

                if results:

                    people = _people_from_result(
                        results[0],
                        frame.shape[:2],
                    )

                    if people:

                        self._last = people

                        return people

            except Exception as exc:
                print(f"[Tracking] YOLO tracking fallback: {exc}")

        # Fallback: normal detection + IoU matching.

        people = detect_persons(
            frame,
            self.confidence,
        )

        people = self._match(people)

        self._last = people

        return people

    def reset(self):
        """Reset tracking history between videos."""

        self._last = []
        self._next_id = 1
        self._track_model = None

    def _match(self, current: list[Person]) -> list[Person]:
        """Associate detections with prior IDs using boxes, masks and motion.

        The previous greedy IoU-only loop was order-dependent and frequently
        allocated a new ID when a person moved quickly or changed scale. Build
        all plausible old/new pairs first, then assign the strongest pairs
        globally so one old identity cannot be claimed by two detections.
        """
        if not self._last:
            for person in current:
                person.id = self._next_id
                self._next_id += 1
            return current

        pairs: list[tuple[float, int, int]] = []
        for ci, person in enumerate(current):
            px, py, pw, ph = person.bbox
            pcx, pcy = person.center[1], person.center[0]
            for oi, old in enumerate(self._last):
                ox, oy, ow, oh = old.bbox
                ocx, ocy = old.center[1], old.center[0]
                distance = float(((pcx - ocx) ** 2 + (pcy - ocy) ** 2) ** 0.5)
                scale = max(1.0, ((ow * ow + oh * oh) ** 0.5))
                spatial = max(0.0, 1.0 - distance / max(scale * 2.5, 24.0))
                box_iou = _iou(person.bbox, old.bbox)

                mask_iou = 0.0
                if person.mask is not None and old.mask is not None:
                    try:
                        a = _normalise_mask(person.mask) >= 0.35
                        b = _normalise_mask(old.mask) >= 0.35
                        if a.shape != b.shape:
                            b = cv2.resize(
                                b.astype(np.uint8), (a.shape[1], a.shape[0]),
                                interpolation=cv2.INTER_NEAREST,
                            ).astype(bool)
                        union = int(np.logical_or(a, b).sum())
                        if union:
                            mask_iou = float(np.logical_and(a, b).sum()) / union
                    except Exception:
                        mask_iou = 0.0

                # Instance overlap is strongest, then box overlap and motion.
                score = 0.50 * mask_iou + 0.30 * box_iou + 0.20 * spatial
                # Reject implausible long jumps unless the segmentation mask
                # provides direct evidence that this is the same instance.
                if distance > max(scale * 2.5, 24.0) and mask_iou < 0.08 and box_iou < 0.05:
                    continue
                if score >= 0.16:
                    pairs.append((score, ci, oi))

        pairs.sort(key=lambda row: row[0], reverse=True)
        assigned_current: set[int] = set()
        assigned_old: set[int] = set()
        for score, ci, oi in pairs:
            if ci in assigned_current or oi in assigned_old:
                continue
            current[ci].id = self._last[oi].id
            assigned_current.add(ci)
            assigned_old.add(oi)

        for ci, person in enumerate(current):
            if ci not in assigned_current:
                person.id = self._next_id
                self._next_id += 1

        return current


# ---------------------------------------------------------------------------
# Person selection
# ---------------------------------------------------------------------------

def select_person(
    frame: np.ndarray,
    point: tuple[int, int] | None = None,
    *,
    index: int = 0,
) -> Person | None:
    """
    Select a detected person.

    point uses (y, x) coordinates.
    index selects a person when no click position is supplied.
    """

    people = detect_persons(frame)

    if not people:
        return None

    if point is not None:
        py, px = int(point[0]), int(point[1])
        h, w = frame.shape[:2]
        if not (0 <= px < w and 0 <= py < h):
            return None

        # Prefer the instance mask that actually contains the clicked pixel.
        # This disambiguates overlapping bounding boxes and nearby people.
        mask_hits = []
        for person in people:
            if person.mask is None:
                continue
            try:
                mask = _normalise_mask(person.mask)
                if mask.shape != (h, w):
                    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
                pixel = float(mask[py, px])
                if pixel >= 0.35:
                    area = int(np.count_nonzero(mask >= 0.35))
                    mask_hits.append((pixel, float(person.confidence), -area, person))
            except Exception:
                continue

        if mask_hits:
            return max(mask_hits, key=lambda hit: hit[:3])[3]

        # When no mask claims the click, use the smallest containing box. This
        # is safer than confidence alone when two people overlap in the image.
        inside = [
            person for person in people
            if person.bbox[0] <= px <= person.bbox[0] + person.bbox[2]
            and person.bbox[1] <= py <= person.bbox[1] + person.bbox[3]
        ]
        if inside:
            return min(
                inside,
                key=lambda person: (
                    person.bbox[2] * person.bbox[3],
                    -person.confidence,
                ),
            )

        return min(
            people,
            key=lambda person: (
                (person.center[0] - py) ** 2
                + (person.center[1] - px) ** 2
            ),
        )

    return people[
        min(max(0, index), len(people) - 1)
    ]


# ---------------------------------------------------------------------------
# GrabCut fallback
# ---------------------------------------------------------------------------

def grabcut_mask(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> np.ndarray | None:
    """Generate a foreground mask using OpenCV GrabCut."""

    if frame is None or frame.size == 0:
        return None

    try:

        h, w = frame.shape[:2]

        x, y, bw, bh = bbox

        x = max(0, min(w - 1, x))
        y = max(0, min(h - 1, y))

        bw = min(w - x, max(2, bw))
        bh = min(h - y, max(2, bh))

        if bw < 2 or bh < 2:
            return None

        mask = np.zeros(
            (h, w),
            dtype=np.uint8,
        )

        bgd = np.zeros(
            (1, 65),
            dtype=np.float64,
        )

        fgd = np.zeros(
            (1, 65),
            dtype=np.float64,
        )

        rect = (
            x,
            y,
            bw,
            bh,
        )

        cv2.grabCut(
            frame,
            mask,
            rect,
            bgd,
            fgd,
            4,
            cv2.GC_INIT_WITH_RECT,
        )

        out = np.where(
            (mask == cv2.GC_FGD)
            |
            (mask == cv2.GC_PR_FGD),
            1.0,
            0.0,
        ).astype(np.float32)

        # Smooth the hard GrabCut boundary slightly.
        out = cv2.GaussianBlur(
            out,
            (0, 0),
            sigmaX=1.0,
        )

        return np.clip(out, 0.0, 1.0)

    except Exception as exc:

        print(f"[Segmentation] GrabCut error: {exc}")

        return None


# ---------------------------------------------------------------------------
# Unified person mask
# ---------------------------------------------------------------------------

def person_mask(
    frame: np.ndarray,
    *,
    point: tuple[int, int] | None = None,
    index: int = 0,
) -> np.ndarray | None:
    """
    Get a person mask.

    Priority:
    1. YOLOv8-seg selected person mask.
    2. GrabCut for a detected person's bounding box.
    3. MediaPipe for single-person fallback.

    Click selection uses the supplied point.
    """

    if frame is None or frame.size == 0:
        return None

    person = select_person(
        frame,
        point,
        index=index,
    )

    # Preferred: accurate YOLO instance segmentation.

    if person is not None and person.mask is not None:

        mask = _normalise_mask(person.mask)

        if mask.max() > 0.01:
            return mask

    # When a person was detected but has no segmentation mask,
    # use GrabCut around that person's bounding box.

    if person is not None:

        mask = grabcut_mask(
            frame,
            person.bbox,
        )

        if mask is not None and mask.max() > 0.01:
            return mask

    # MediaPipe fallback for a single person.

    if point is None and index == 0:

        mask = segment_person(frame)

        if mask is not None and mask.max() > 0.01:
            return mask

    return None


# ---------------------------------------------------------------------------
# Face detection
# ---------------------------------------------------------------------------

def _get_haar():

    global _haar

    if _haar is None and HAAR_CASCADE is not None:

        try:

            _haar = cv2.CascadeClassifier(
                str(HAAR_CASCADE)
            )

            if _haar.empty():
                _haar = None

        except Exception as exc:

            print(f"[Segmentation] Haar loading failed: {exc}")

            _haar = None

    return _haar


def detect_faces(
    frame: np.ndarray,
) -> list[tuple[int, int, int, int]]:
    """
    Detect faces using the configured Haar cascade.

    Returns:
        List of (x, y, width, height).
    """

    cascade = _get_haar()

    if cascade is None or frame is None or frame.size == 0:
        return []

    try:

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_RGB2GRAY,
        )

        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )

        return [
            tuple(int(v) for v in face)
            for face in faces
        ]

    except Exception as exc:

        print(f"[Segmentation] Face detection error: {exc}")

        return []


def largest_face(
    frame: np.ndarray,
) -> tuple[int, int, int, int] | None:

    faces = detect_faces(frame)

    if not faces:
        return None

    return max(
        faces,
        key=lambda box: box[2] * box[3],
    )
