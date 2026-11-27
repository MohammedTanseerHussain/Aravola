"""Sequential, mask-seeded video tracking in the isolated worker process."""
import os
import cv2
import numpy as np
from pathlib import Path
import json
import tempfile
import shutil



# PATCH34_IDENTITY_LOCK


# PATCH35_OSNET_TRACKING

_REID_MODEL = None


def load_reid():

    global _REID_MODEL

    if _REID_MODEL is not None:
        return _REID_MODEL

    import torch
    import torchreid

    path = Path(
        os.environ.get(
            "ARAVOLA_REID_MODEL",
            "assets/models/osnet_x0_25_msmt17.pth"
        )
    )

    if not path.is_file():
        raise FileNotFoundError(path)

    model = torchreid.models.build_model(
        name="osnet_x0_25",
        num_classes=1000,
        loss="softmax",
        pretrained=False
    )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    state = checkpoint.get(
        "state_dict", checkpoint
    )

    state = {
        k.removeprefix("module."): v
        for k, v in state.items()
    }

    target = model.state_dict()

    matched = {
        k: v
        for k, v in state.items()
        if k in target
        and v.shape == target[k].shape
        and not k.startswith("classifier.")
    }

    required = {
        k for k in target
        if not k.startswith("classifier.")
        and not k.endswith("num_batches_tracked")
    }

    missing = required - matched.keys()

    if missing:
        raise RuntimeError(
            f"Incomplete OSNet weights: {sorted(missing)}"
        )

    model.load_state_dict(
        matched, strict=False
    )

    model.to("cpu")
    model.eval()

    _REID_MODEL = model

    return _REID_MODEL


def descriptor(frame, mask):

    import torch
    import torch.nn.functional as F

    mask = np.asarray(mask, dtype=bool)

    ys, xs = np.nonzero(mask)

    if len(xs) < 40:
        return np.zeros(896, dtype=np.float32)

    x1, x2 = xs.min(), xs.max() + 1
    y1, y2 = ys.min(), ys.max() + 1

    crop = frame[y1:y2, x1:x2].copy()
    selected = mask[y1:y2, x1:x2]

    # Reduce contamination from nearby people.
    # Retain some natural crop context.

    rgb = cv2.cvtColor(
        crop, cv2.COLOR_BGR2RGB
    )

    background = np.array(
        [124, 116, 104], dtype=np.float32
    )

    rgb = rgb.astype(np.float32)

    rgb[~selected] = (
        rgb[~selected] * 0.35
        + background * 0.65
    )

    rgb = cv2.resize(
        rgb,
        (128, 256),
        interpolation=cv2.INTER_LINEAR
    )

    rgb = rgb / 255.0

    mean = np.array(
        [0.485, 0.456, 0.406],
        dtype=np.float32
    )

    std = np.array(
        [0.229, 0.224, 0.225],
        dtype=np.float32
    )

    rgb = (rgb - mean) / std

    tensor = torch.from_numpy(
        np.ascontiguousarray(
            rgb.transpose(2, 0, 1)
        )
    ).unsqueeze(0).float()

    model = load_reid()

    with torch.inference_mode():

        embedding = model(tensor)

        embedding = F.normalize(
            embedding, p=2, dim=1
        )

        embedding = (
            embedding[0].cpu().numpy()
        )

    if not np.isfinite(embedding).all():
        raise RuntimeError(
            "Invalid OSNet embedding"
        )

    # Secondary clothing colour descriptor.

    hsv = cv2.cvtColor(
        crop, cv2.COLOR_BGR2HSV
    )

    hist = cv2.calcHist(
        [hsv],
        [0, 1],
        selected.astype(np.uint8),
        [24, 16],
        [0, 180, 0, 256]
    )

    hist = cv2.normalize(
        hist,
        None,
        alpha=1,
        norm_type=cv2.NORM_L1
    ).reshape(-1)

    return np.concatenate(
        [embedding, hist]
    ).astype(np.float32)


def deep_similarity(a, b):

    if (
        np.linalg.norm(a[:512]) < 0.5
        or np.linalg.norm(b[:512]) < 0.5
    ):
        return 0.0

    score = float(
        np.dot(a[:512], b[:512])
    )

    return max(0.0, min(1.0, score))


def identity_similarity(a, b):

    deep = deep_similarity(a, b)

    colour = 1.0 - cv2.compareHist(
        a[512:].astype(np.float32),
        b[512:].astype(np.float32),
        cv2.HISTCMP_BHATTACHARYYA
    )

    colour = max(
        0.0, min(1.0, colour)
    )

    return 0.85 * deep + 0.15 * colour


def mask_iou(a, b):

    if a is None or b is None:
        return 0.0

    return float(
        np.count_nonzero(a & b)
        / max(
            1,
            np.count_nonzero(a | b)
        )
    )


def center(mask):
    y, x = np.nonzero(mask)
    return np.array([x.mean(), y.mean()]) if len(x) else None


def propagate(previous, current, mask):
    if not mask.any(): return None
    forward = cv2.calcOpticalFlowFarneback(previous,current,None,.5,3,21,3,5,1.2,0)
    backward = cv2.calcOpticalFlowFarneback(current,previous,None,.5,3,21,3,5,1.2,0)
    y,x = np.indices(mask.shape,dtype=np.float32)
    mx,my=x+backward[...,0],y+backward[...,1]
    warped=cv2.remap(mask.astype(np.uint8),mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
    fx=cv2.remap(forward[...,0],mx,my,cv2.INTER_LINEAR)
    fy=cv2.remap(forward[...,1],mx,my,cv2.INTER_LINEAR)
    consistent=(np.hypot(fx+backward[...,0],fy+backward[...,1])<2.5)
    if not warped.any() or consistent[warped].mean()<.80: return None
    ratio=warped.sum()/max(1,mask.sum())
    if not .65<=ratio<=1.55: return None
    return warped



# PATCH33_SUBJECT_RECOVERY




# PATCH36_MULTI_PERSON

import csv
from scipy.optimize import linear_sum_assignment


def p36_box(mask):

    ys, xs = np.nonzero(mask)

    if len(xs) < 40:
        return None

    return np.array([
        xs.min(),
        ys.min(),
        xs.max() + 1,
        ys.max() + 1
    ], dtype=np.float32)


def p36_box_iou(a, b):

    if a is None or b is None:
        return 0.0

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = (
        max(0.0, x2-x1)
        * max(0.0, y2-y1)
    )

    aa = max(1.0, (a[2]-a[0])*(a[3]-a[1]))
    bb = max(1.0, (b[2]-b[0])*(b[3]-b[1]))

    return float(inter / max(1.0, aa+bb-inter))


def p36_measurement(box):

    return np.array([
        (box[0]+box[2])/2,
        (box[1]+box[3])/2,
        max(2.0, box[2]-box[0]),
        max(2.0, box[3]-box[1])
    ], dtype=np.float32)


def p36_valid_descriptor(desc):

    return (
        desc is not None
        and np.isfinite(desc).all()
        and np.linalg.norm(desc[:512]) > 0.5
    )


class P36Track:

    def __init__(self, track_id, box, desc):

        self.id = track_id
        self.anchor = desc.copy()
        self.gallery = [desc.copy()]

        self.box = box.copy()
        self.missed = 0
        self.hits = 1

        self.kf = cv2.KalmanFilter(8, 4)

        transition = np.eye(8, dtype=np.float32)

        for i in range(4):
            transition[i, i+4] = 1.0

        measurement = np.zeros(
            (4, 8), dtype=np.float32
        )

        measurement[:4, :4] = np.eye(
            4, dtype=np.float32
        )

        self.kf.transitionMatrix = transition
        self.kf.measurementMatrix = measurement

        self.kf.processNoiseCov = np.diag([
            3.0, 3.0, 2.0, 2.0,
            1.0, 1.0, 0.5, 0.5
        ]).astype(np.float32)

        self.kf.measurementNoiseCov = (
            np.eye(4, dtype=np.float32) * 8.0
        )

        self.kf.errorCovPost = np.diag([
            20.0, 20.0, 20.0, 20.0,
            100.0, 100.0, 50.0, 50.0
        ]).astype(np.float32)

        state = np.zeros((8, 1), dtype=np.float32)
        state[:4, 0] = p36_measurement(box)

        self.kf.statePost = state

        self.predicted_box = box.copy()

    def predict(self):

        state = self.kf.predict().reshape(-1)

        x, y = state[:2]
        w = max(2.0, state[2])
        h = max(2.0, state[3])

        self.predicted_box = np.array([
            x-w/2,
            y-h/2,
            x+w/2,
            y+h/2
        ], dtype=np.float32)

        return self.predicted_box

    def appearance(self, desc):

        anchor = identity_similarity(
            self.anchor, desc
        )

        adaptive = max(
            identity_similarity(ref, desc)
            for ref in self.gallery
        )

        return 0.45*anchor + 0.55*adaptive

    def update(self, detection, learn=False):

        measurement = p36_measurement(
            detection["box"]
        ).reshape(4, 1)

        self.kf.correct(measurement)

        self.box = detection["box"].copy()

        self.missed = 0
        self.hits += 1

        if learn:

            self.gallery.append(
                detection["desc"].copy()
            )

            # The first reference is immutable.

            if len(self.gallery) > 8:
                self.gallery.pop(1)

    def miss(self):

        self.missed += 1

        # Continue predicting without learning
        # from uncertain observations.

        state = self.kf.statePost.copy()

        if self.missed > 8:
            state[4:, 0] *= 0.85

        self.kf.statePost = state


class P36IdentityEngine:

    def __init__(
        self, frame, seed, candidates, reference
    ):

        self.tracks = {}
        self.next_id = 1

        self.target_id = 0

        self.pending_count = 0
        self.pending_box = None
        self.pending_desc = None

        self.stable = 0
        self.cooldown = 0
        self.previous_target_mask = seed.copy()

        self.height, self.width = frame.shape[:2]

        seed_box = p36_box(seed)

        if seed_box is None:
            raise ValueError("Invalid selected subject")

        self.tracks[0] = P36Track(
            0, seed_box, reference
        )

        # Initialise competing identities
        # from the exact selection frame.

        for det in self.make_detections(
            frame, candidates
        ):

            if mask_iou(seed, det["mask"]) >= 0.35:
                continue

            if p36_box_iou(seed_box, det["box"]) >= 0.65:
                continue

            self.add_track(det)

    def make_detections(self, frame, candidates):

        detections = []

        for candidate in candidates:

            mask = np.asarray(
                candidate, dtype=bool
            )

            box = p36_box(mask)

            if box is None:
                continue

            desc = descriptor(frame, mask)

            if not p36_valid_descriptor(desc):
                continue

            detections.append({
                "mask": mask,
                "box": box,
                "desc": desc
            })

        return detections

    def add_track(self, detection):

        # Bound memory consumption on low-RAM systems.

        if len(self.tracks) >= 48:
            return

        track_id = self.next_id
        self.next_id += 1

        self.tracks[track_id] = P36Track(
            track_id,
            detection["box"],
            detection["desc"]
        )

    def nearby(self, a, b):

        ma = p36_measurement(a)
        mb = p36_measurement(b)

        distance = np.linalg.norm(
            ma[:2] - mb[:2]
        )

        scale = max(
            15.0,
            ma[2],
            mb[2],
            0.30*ma[3],
            0.30*mb[3]
        )

        return (
            p36_box_iou(a, b) > 0.08
            or distance < 1.20*scale
        )

    def association(self, track, detection):

        box = detection["box"]
        desc = detection["desc"]

        prediction = track.predicted_box

        pm = p36_measurement(prediction)
        dm = p36_measurement(box)

        distance = float(
            np.linalg.norm(pm[:2]-dm[:2])
        )

        diagonal = float(
            np.hypot(self.width, self.height)
        )

        scale = max(
            15.0, pm[2], 0.35*pm[3]
        )

        gate = min(
            diagonal*0.40,
            scale*(2.0 + 0.55*track.missed)
        )

        appearance = track.appearance(desc)

        anchor = deep_similarity(
            track.anchor, desc
        )

        iou = p36_box_iou(
            prediction, box
        )

        motion = float(
            np.exp(
                -0.5*(distance/max(scale, 1.0))**2
            )
        )

        area_a = pm[2]*pm[3]
        area_b = dm[2]*dm[3]

        size_score = min(
            area_a, area_b
        ) / max(1.0, area_a, area_b)

        if distance > gate:
            return None

        if anchor < 0.45 or appearance < 0.45:
            return None

        if size_score < 0.20:
            return None

        if track.missed > 0:

            score = (
                0.60*appearance
                + 0.25*motion
                + 0.10*iou
                + 0.05*size_score
            )

        else:

            score = (
                0.40*appearance
                + 0.30*motion
                + 0.25*iou
                + 0.05*size_score
            )

        return {
            "score": float(score),
            "appearance": float(appearance),
            "anchor": float(anchor),
            "motion": float(motion),
            "iou": float(iou),
            "size": float(size_score)
        }

    def reset_pending(self):

        self.pending_count = 0
        self.pending_box = None
        self.pending_desc = None

    def step(
        self, frame, candidates,
        previous_gray, gray
    ):

        detections = self.make_detections(
            frame, candidates
        )

        tracks = list(self.tracks.values())

        for track in tracks:
            track.predict()

        target = self.tracks[self.target_id]

        n = len(tracks)
        m = len(detections)

        # Include dummy assignments so that the
        # optimizer can leave a person unmatched.

        costs = np.full(
            (n, m+n),
            1000.0,
            dtype=np.float64
        )

        scores = {}

        for i, track in enumerate(tracks):

            costs[i, m+i] = 0.48

            for j, detection in enumerate(detections):

                result = self.association(
                    track, detection
                )

                if result is None:
                    continue

                scores[(i, j)] = result

                costs[i, j] = (
                    1.0-result["score"]
                )

        rows, columns = linear_sum_assignment(costs)

        assignments = {}

        for i, j in zip(rows, columns):

            if j < m and (i, j) in scores:

                if scores[(i, j)]["score"] >= 0.52:
                    assignments[i] = j

        target_row = next(
            i for i, track in enumerate(tracks)
            if track.id == self.target_id
        )

        target_col = assignments.get(target_row)

        chosen = None

        info = {
            "status": "missing",
            "tracks": n,
            "detections": m,
            "score": 0.0,
            "anchor": 0.0,
            "appearance": 0.0,
            "motion": 0.0,
            "iou": 0.0,
            "negative": 0.0,
            "margin": 0.0,
            "competition_margin": 0.0,
            "crowded": 0,
            "pending": 0,
            "missed": target.missed,
            "cx": -1,
            "cy": -1
        }

        crowded = any(
            self.nearby(
                target.predicted_box,
                track.predicted_box
            )
            for track in tracks
            if track.id != self.target_id
            and track.missed <= 3
        )

        if target_col is not None:

            det = detections[target_col]

            result = scores[
                (target_row, target_col)
            ]

            info.update({
                key: result[key]
                for key in (
                    "score", "anchor",
                    "appearance", "motion", "iou"
                )
            })

            measurement = p36_measurement(
                det["box"]
            )

            info["cx"] = float(measurement[0])
            info["cy"] = float(measurement[1])

            alternatives = [
                value["score"]
                for (i, j), value in scores.items()
                if i == target_row
                and j != target_col
            ]

            margin = result["score"] - max(
                alternatives, default=0.0
            )

            competitors = [
                value["score"]
                for (i, j), value in scores.items()
                if i != target_row
                and j == target_col
                and tracks[i].missed <= 12
            ]

            competition_margin = (
                result["score"]
                - max(competitors, default=0.0)
            )

            negative = max(
                (
                    track.appearance(det["desc"])
                    for track in tracks
                    if track.id != self.target_id
                    and track.missed <= 12
                ),
                default=0.0
            )

            crowded = crowded or any(
                self.nearby(
                    det["box"], other["box"]
                )
                for j, other in enumerate(detections)
                if j != target_col
            )

            info["negative"] = float(negative)
            info["margin"] = float(margin)

            info["competition_margin"] = float(
                competition_margin
            )

            # A different track claiming the same
            # detection is evidence of ambiguity.

            competing_claim = (
                competition_margin < 0.08
                and negative >= result["appearance"]-0.04
            )

            recovering = (
                target.missed > 0
                or self.pending_count > 0
            )

            accepted = True

            if result["anchor"] < 0.52:
                accepted = False
                info["status"] = "anchor_rejected"

            elif result["appearance"] < 0.56:
                accepted = False
                info["status"] = "appearance_rejected"

            elif margin < 0.045:
                accepted = False
                info["status"] = "candidate_ambiguous"

            elif competing_claim:
                accepted = False
                info["status"] = "competitor_claim"

            elif crowded and (
                margin < 0.10
                or competition_margin < 0.10
                or result["motion"] < 0.45
            ):
                accepted = False
                info["status"] = "crossing_ambiguous"

            elif recovering and (
                result["anchor"] < 0.62
                or result["appearance"] < 0.65
                or margin < 0.075
                or competition_margin < 0.08
            ):
                accepted = False
                info["status"] = "recovery_rejected"

            # Verify optical-flow agreement during
            # uninterrupted tracking. Never render
            # a flow-only mask.

            if (
                accepted
                and not recovering
                and self.previous_target_mask is not None
                and crowded
            ):

                predicted_mask = propagate(
                    previous_gray,
                    gray,
                    self.previous_target_mask
                )

                overlap = mask_iou(
                    predicted_mask,
                    det["mask"]
                )

                if overlap < 0.25:
                    accepted = False
                    info["status"] = "flow_disagreement"

            if accepted and recovering:

                consistent = False

                if (
                    self.pending_box is not None
                    and self.pending_desc is not None
                ):

                    consistent = (
                        self.nearby(
                            self.pending_box,
                            det["box"]
                        )
                        and deep_similarity(
                            self.pending_desc,
                            det["desc"]
                        ) >= 0.75
                    )

                self.pending_count = (
                    self.pending_count+1
                    if consistent else 1
                )

                self.pending_box = det["box"].copy()

                self.pending_desc = det["desc"].copy()

                info["pending"] = self.pending_count

                required = 5 if crowded else 3

                if self.pending_count < required:

                    accepted = False
                    info["status"] = "recovery_pending"

                else:

                    info["status"] = "recovered"
                    self.cooldown = 15

            elif accepted:

                info["status"] = "confirmed"

            if accepted:

                chosen = det["mask"]

                self.stable += 1

                learn = (
                    not crowded
                    and not recovering
                    and self.cooldown == 0
                    and self.stable >= 10
                    and self.stable % 5 == 0
                    and result["anchor"] >= 0.78
                    and margin >= 0.12
                    and competition_margin >= 0.12
                )

                target.update(det, learn=learn)

                self.reset_pending()

                self.previous_target_mask = (
                    chosen.copy()
                )

            elif info["status"] != "recovery_pending":

                self.reset_pending()

        else:

            self.reset_pending()

        if chosen is None:

            target.miss()

            self.stable = 0
            self.cooldown = 15

            self.previous_target_mask = None

        elif self.cooldown > 0:

            self.cooldown -= 1

        if crowded:

            self.cooldown = max(
                self.cooldown, 10
            )

        # Update other people independently.
        # Do not learn new appearance references
        # while identities are competing.

        used = set()

        if target_col is not None:

            # Reserve uncertain target candidates.
            # Avoid immediately creating a new
            # competing identity from the same mask.

            used.add(target_col)

        for i, track in enumerate(tracks):

            if track.id == self.target_id:
                continue

            j = assignments.get(i)

            if j is None:

                track.miss()
                continue

            det = detections[j]

            result = scores[(i, j)]

            used.add(j)

            local_crowd = any(
                self.nearby(
                    det["box"], other["box"]
                )
                for k, other in enumerate(detections)
                if k != j
            )

            rivals = [
                value["score"]
                for (r, c), value in scores.items()
                if c == j and r != i
            ]

            clear = (
                result["score"]
                - max(rivals, default=0.0)
            ) >= 0.08

            if not clear and local_crowd:

                track.miss()
                continue

            learn = (
                not local_crowd
                and clear
                and track.missed == 0
                and result["anchor"] >= 0.75
                and track.hits % 5 == 0
            )

            track.update(det, learn=learn)

        # Keep target identity permanently.
        # Retire stale competing tracks.

        for track_id in list(self.tracks):

            if track_id == self.target_id:
                continue

            if self.tracks[track_id].missed > 45:
                del self.tracks[track_id]

        for j, det in enumerate(detections):

            if j in used:
                continue

            duplicate = any(
                p36_box_iou(
                    det["box"], track.predicted_box
                ) > 0.45
                for track in self.tracks.values()
                if track.missed <= 3
            )

            if duplicate:
                continue

            # During target loss, do not turn a
            # plausible target into a new distractor.

            if target.missed > 0:

                if (
                    target.appearance(det["desc"]) >= 0.60
                    and self.nearby(
                        target.predicted_box,
                        det["box"]
                    )
                ):
                    continue

            self.add_track(det)

        info["crowded"] = int(crowded)
        info["missed"] = target.missed

        return chosen, info




# PATCH37_BIDIRECTIONAL_RECOVERY

def p37_read_mask(folder, idx):

    path = folder / f"{idx:08d}.png"

    raw = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE
    )

    if raw is None:
        raise IOError(f"Cannot read mask {idx}")

    return raw > 127


def p37_find_gaps(folder, count):

    gaps = []
    start = None

    for idx in range(count):

        mask = p37_read_mask(folder, idx)

        if not mask.any():

            if start is None:
                start = idx

        elif start is not None:

            if start > 0:
                gaps.append((start, idx - 1))

            start = None

    # Unbounded gaps at the beginning or end
    # are intentionally not reconstructed.

    return gaps


def p37_ratio(a, b):

    return min(a, b) / max(1.0, a, b)


def p37_candidate(
    frame,
    candidates,
    predicted,
    previous_mask,
    previous_desc,
    endpoint_desc,
    original_desc
):

    if predicted is None:
        return None

    predicted_box = p36_box(predicted)

    if predicted_box is None:
        return None

    pm = p36_measurement(predicted_box)

    scale = max(
        12.0,
        pm[2],
        pm[3] * 0.35
    )

    ranked = []

    for mask in candidates:

        mask = np.asarray(mask, dtype=bool)

        box = p36_box(mask)

        if box is None:
            continue

        cm = p36_measurement(box)

        distance = float(
            np.linalg.norm(cm[:2] - pm[:2])
        )

        if distance > scale * 1.5:
            continue

        overlap = mask_iou(predicted, mask)

        if overlap < 0.18:
            continue

        size = p37_ratio(
            int(mask.sum()),
            int(previous_mask.sum())
        )

        if size < 0.30:
            continue

        desc = descriptor(frame, mask)

        if not p36_valid_descriptor(desc):
            continue

        anchor = deep_similarity(
            original_desc, desc
        )

        endpoint = deep_similarity(
            endpoint_desc, desc
        )

        continuity = deep_similarity(
            previous_desc, desc
        )

        motion = float(
            np.exp(
                -0.5 * (distance / scale) ** 2
            )
        )

        score = (
            0.35 * overlap
            + 0.25 * continuity
            + 0.20 * endpoint
            + 0.10 * anchor
            + 0.05 * motion
            + 0.05 * size
        )

        ranked.append({
            "mask": mask,
            "desc": desc,
            "box": box,
            "score": float(score),
            "anchor": float(anchor),
            "endpoint": float(endpoint),
            "continuity": float(continuity),
            "overlap": float(overlap),
            "motion": float(motion),
            "size": float(size)
        })

    if not ranked:
        return None

    ranked.sort(
        key=lambda d: d["score"],
        reverse=True
    )

    best = ranked[0]

    runner_up = (
        ranked[1]["score"]
        if len(ranked) > 1 else 0.0
    )

    best["margin"] = (
        best["score"] - runner_up
    )

    if best["anchor"] < 0.55:
        return None

    if best["endpoint"] < 0.62:
        return None

    if best["continuity"] < 0.70:
        return None

    if best["score"] < 0.58:
        return None

    if best["margin"] < 0.055:
        return None

    # Stronger protection when another
    # detection overlaps the selected person.

    crowded = False

    for other in candidates:

        other = np.asarray(
            other, dtype=bool
        )

        if mask_iou(
            best["mask"], other
        ) > 0.95:
            continue

        other_box = p36_box(other)

        if other_box is None:
            continue

        if p36_box_iou(
            best["box"], other_box
        ) > 0.10:

            crowded = True
            break

    best["crowded"] = crowded

    if crowded:

        if best["overlap"] < 0.35:
            return None

        if best["margin"] < 0.09:
            return None

        if best["continuity"] < 0.78:
            return None

    return best


def p37_walk(
    start,
    stop,
    direction,
    masks,
    read,
    detect,
    original_desc,
    report
):

    previous_frame = read(start)

    previous_gray = cv2.cvtColor(
        previous_frame,
        cv2.COLOR_BGR2GRAY
    )

    previous_mask = p37_read_mask(
        masks, start
    )

    endpoint_desc = descriptor(
        previous_frame,
        previous_mask
    )

    if not p36_valid_descriptor(endpoint_desc):
        return {}

    previous_desc = endpoint_desc.copy()

    recovered = {}

    for idx in range(
        start + direction,
        stop,
        direction
    ):

        frame = read(idx)

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        predicted = propagate(
            previous_gray,
            gray,
            previous_mask
        )

        if predicted is None:
            break

        candidates = detect(frame)

        best = p37_candidate(
            frame,
            candidates,
            predicted,
            previous_mask,
            previous_desc,
            endpoint_desc,
            original_desc
        )

        if best is None:
            break

        # Never use an optical-flow-only mask.
        # Retain the actual segmentation detection.

        recovered[idx] = best

        previous_mask = best["mask"]
        previous_desc = best["desc"]
        previous_gray = gray

        if idx % 10 == 0:

            report(
                f"SAM2: P37 direction={direction} "
                f"frame={idx} "
                f"score={best['score']:.3f}"
            )

    return recovered


def p37_strong(candidate):

    if candidate is None:
        return False

    if candidate["crowded"]:
        return False

    return (
        candidate["score"] >= 0.72
        and candidate["anchor"] >= 0.65
        and candidate["endpoint"] >= 0.76
        and candidate["continuity"] >= 0.82
        and candidate["overlap"] >= 0.55
        and candidate["margin"] >= 0.10
    )


def p37_reconcile(forward, backward):

    if forward is not None and backward is not None:

        agreement = mask_iou(
            forward["mask"],
            backward["mask"]
        )

        appearance = deep_similarity(
            forward["desc"],
            backward["desc"]
        )

        if agreement >= 0.65 and appearance >= 0.85:

            chosen = max(
                (forward, backward),
                key=lambda d: d["score"]
            )

            return (
                chosen,
                "bidirectional_verified",
                agreement
            )

        # Disagreement between the two
        # directions must never be ignored.

        return None, "direction_conflict", agreement

    candidate = (
        forward if forward is not None
        else backward
    )

    if p37_strong(candidate):

        status = (
            "forward_strong"
            if forward is not None
            else "backward_strong"
        )

        return candidate, status, 0.0

    return None, "unverified", 0.0


def p37_write_recovered(
    masks,
    partial,
    idx,
    mask
):

    target = masks / f"{idx:08d}.png"

    temp = masks / f"{idx:08d}.p37.tmp.png"

    if not cv2.imwrite(
        str(temp),
        mask.astype(np.uint8) * 255
    ):

        raise IOError(
            f"Patch 37 mask write failed: {idx}"
        )

    temp.replace(target)

    partial_temp = (
        partial / f"{idx:08d}.p37.tmp.png"
    )

    shutil.copyfile(target, partial_temp)

    partial_temp.replace(
        partial / target.name
    )


def p37_recover_gaps(
    masks,
    partial,
    count,
    read,
    detect,
    original_desc,
    staging,
    report
):

    gaps = p37_find_gaps(
        masks, count
    )

    restored = 0

    report(
        f"SAM2: P37 found {len(gaps)} "
        f"bounded missing segments"
    )

    diagnostic_path = (
        staging / "recovery_diagnostics.csv"
    )

    fields = [
        "frame",
        "gap_start",
        "gap_end",
        "status",
        "forward_score",
        "backward_score",
        "agreement"
    ]

    with diagnostic_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for start, end in gaps:

            length = end - start + 1

            # Bound recovery work and memory
            # usage on the 8 GB Apple system.

            if length > 180:

                report(
                    f"SAM2: P37 skipping long gap "
                    f"{start}-{end}"
                )

                continue

            report(
                f"SAM2: P37 recovering gap "
                f"{start}-{end} "
                f"({length} frames)"
            )

            forward = p37_walk(
                start - 1,
                end + 1,
                1,
                masks,
                read,
                detect,
                original_desc,
                report
            )

            backward = p37_walk(
                end + 1,
                start - 1,
                -1,
                masks,
                read,
                detect,
                original_desc,
                report
            )

            report(
                f"SAM2: P37 gap candidates "
                f"forward={len(forward)} "
                f"backward={len(backward)}"
            )

            for idx in range(start, end + 1):

                f = forward.get(idx)
                b = backward.get(idx)

                chosen, status, agreement = (
                    p37_reconcile(f, b)
                )

                if chosen is not None:

                    p37_write_recovered(
                        masks,
                        partial,
                        idx,
                        chosen["mask"]
                    )

                    restored += 1

                writer.writerow({
                    "frame": idx,
                    "gap_start": start,
                    "gap_end": end,
                    "status": status,
                    "forward_score": (
                        f["score"] if f else 0.0
                    ),
                    "backward_score": (
                        b["score"] if b else 0.0
                    ),
                    "agreement": agreement
                })

            del forward
            del backward

            file.flush()

    try:

        from datetime import datetime

        folder = (
            Path.home()
            / "Desktop"
            / "Aravola_Patch37_Diagnostics"
        )

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        stamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        output = (
            folder
            / f"recovery_{stamp}.csv"
        )

        shutil.copyfile(
            diagnostic_path,
            output
        )

        report(
            f"SAM2: P37 diagnostics saved "
            f"to {output}"
        )

    except OSError as exc:

        report(
            f"SAM2: P37 diagnostics copy "
            f"failed: {exc}"
        )

    report(
        f"SAM2: P37 restored={restored}"
    )

    return restored





# PATCH38_PARTIAL_OCCLUSION

def p38_flow_walk(start, stop, direction, masks, read):
    previous = read(start)
    previous_mask = p37_read_mask(masks, start)

    if previous_mask is None or not previous_mask.any():
        return {}

    previous_gray = cv2.cvtColor(
        previous, cv2.COLOR_BGR2GRAY
    )

    recovered = {}

    for idx in range(start + direction, stop, direction):
        frame = read(idx)

        gray = cv2.cvtColor(
            frame, cv2.COLOR_BGR2GRAY
        )

        predicted = propagate(
            previous_gray,
            gray,
            previous_mask
        )

        if predicted is None:
            break

        predicted = np.asarray(predicted, dtype=bool)

        if predicted.sum() < 40:
            break

        recovered[idx] = predicted.copy()

        previous_mask = predicted
        previous_gray = gray

    return recovered


def p38_partial_candidate(
    frame,
    candidates,
    forward,
    backward,
    original_desc,
    left_desc,
    right_desc,
    reference_area
):
    if forward is None or backward is None:
        return None, "missing_direction", 0.0

    agreement = mask_iou(forward, backward)

    if agreement < 0.20:
        return None, "flow_disagreement", agreement

    consensus = forward & backward

    if consensus.sum() < 40:
        return None, "empty_consensus", agreement

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (5, 5)
    )

    support = cv2.dilate(
        consensus.astype(np.uint8),
        kernel,
        iterations=1
    ).astype(bool)

    ranked = []

    for index, candidate in enumerate(candidates):
        candidate = np.asarray(candidate, dtype=bool)

        area = int(candidate.sum())

        if area < 40:
            continue

        overlap = int((candidate & support).sum())

        if overlap < 40:
            continue

        precision = overlap / max(area, 1)

        if precision < 0.55:
            continue

        fragment = candidate & support

        fragment_area = int(fragment.sum())

        if fragment_area < max(40, reference_area * 0.04):
            continue

        if fragment_area > reference_area * 1.25:
            continue

        desc = descriptor(frame, fragment)

        if not p36_valid_descriptor(desc):
            continue

        anchor_score = deep_similarity(
            desc, original_desc
        )

        left_score = deep_similarity(
            desc, left_desc
        )

        right_score = deep_similarity(
            desc, right_desc
        )

        endpoint_score = max(
            left_score, right_score
        )

        if anchor_score < 0.60:
            continue

        if endpoint_score < 0.68:
            continue

        coverage = overlap / max(
            int(support.sum()), 1
        )

        score = (
            0.35 * endpoint_score
            + 0.25 * anchor_score
            + 0.25 * precision
            + 0.15 * coverage
        )

        ranked.append({
            "index": index,
            "mask": fragment,
            "score": score
        })

    if not ranked:
        return None, "no_verified_fragment", agreement

    ranked.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    best = ranked[0]

    if best["score"] < 0.62:
        return None, "low_confidence", agreement

    if len(ranked) > 1:
        margin = (
            best["score"] - ranked[1]["score"]
        )

        if margin < 0.10:
            return None, "ambiguous_identity", agreement

    # Exclude pixels shared with competing detections.
    # This is conservative exclusion, not depth estimation.

    competing = np.zeros(
        consensus.shape, dtype=bool
    )

    for index, candidate in enumerate(candidates):
        if index != best["index"]:
            competing |= np.asarray(
                candidate, dtype=bool
            )

    competing = cv2.dilate(
        competing.astype(np.uint8),
        np.ones((3, 3), dtype=np.uint8),
        iterations=1
    ).astype(bool)

    visible = best["mask"] & ~competing

    # Remove isolated segmentation noise.

    number, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            visible.astype(np.uint8),
            connectivity=8
        )
    )

    cleaned = np.zeros(
        visible.shape, dtype=bool
    )

    for label in range(1, number):
        if stats[label, cv2.CC_STAT_AREA] >= 25:
            cleaned |= labels == label

    if cleaned.sum() < max(40, reference_area * 0.04):
        return None, "insufficient_visible_area", agreement

    return cleaned, "partial_verified", agreement


def p38_recover_partial(
    masks,
    partial,
    count,
    read,
    detect,
    original_desc,
    staging,
    report
):
    gaps = p37_find_gaps(masks, count)

    restored = 0

    report(
        f"SAM2: P38 remaining gaps={len(gaps)}"
    )

    diagnostic_path = (
        staging / "partial_occlusion_diagnostics.csv"
    )

    with diagnostic_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "frame",
            "gap_start",
            "gap_end",
            "status",
            "flow_agreement",
            "visible_pixels"
        ])

        for start, end in gaps:

            length = end - start + 1

            # Restrict flow recovery to short,
            # bounded gaps to reduce identity drift.

            if length > 30:
                report(
                    f"SAM2: P38 skipping long gap "
                    f"{start}-{end}"
                )
                continue

            left_mask = p37_read_mask(
                masks, start - 1
            )

            right_mask = p37_read_mask(
                masks, end + 1
            )

            if left_mask is None or right_mask is None:
                continue

            if not left_mask.any() or not right_mask.any():
                continue

            left_desc = descriptor(
                read(start - 1), left_mask
            )

            right_desc = descriptor(
                read(end + 1), right_mask
            )

            if not p36_valid_descriptor(left_desc):
                continue

            if not p36_valid_descriptor(right_desc):
                continue

            if deep_similarity(left_desc, right_desc) < 0.65:
                continue

            reference_area = (
                int(left_mask.sum())
                + int(right_mask.sum())
            ) / 2.0

            forward = p38_flow_walk(
                start - 1,
                end + 1,
                1,
                masks,
                read
            )

            backward = p38_flow_walk(
                end + 1,
                start - 1,
                -1,
                masks,
                read
            )

            report(
                f"SAM2: P38 gap={start}-{end} "
                f"forward={len(forward)} "
                f"backward={len(backward)}"
            )

            proposals = {}

            for idx in range(start, end + 1):

                frame = read(idx)

                candidates = detect(frame)

                mask, status, agreement = (
                    p38_partial_candidate(
                        frame,
                        candidates,
                        forward.get(idx),
                        backward.get(idx),
                        original_desc,
                        left_desc,
                        right_desc,
                        reference_area
                    )
                )

                if mask is not None:
                    proposals[idx] = mask

                writer.writerow([
                    idx,
                    start,
                    end,
                    status,
                    round(agreement, 4),
                    int(mask.sum()) if mask is not None else 0
                ])

            # Require neighbouring verified masks
            # to suppress isolated one-frame flashes.

            for idx, mask in proposals.items():

                neighbours = [
                    proposals[n]
                    for n in (idx - 1, idx + 1)
                    if n in proposals
                ]

                if idx == start:
                    neighbours.append(left_mask)

                if idx == end:
                    neighbours.append(right_mask)

                if not any(
                    mask_iou(mask, other) >= 0.12
                    for other in neighbours
                ):
                    writer.writerow([
                        idx, start, end,
                        "temporal_rejected", 0, 0
                    ])
                    continue

                p37_write_recovered(
                    masks,
                    partial,
                    idx,
                    mask
                )

                restored += 1

                writer.writerow([
                    idx, start, end,
                    "restored", 0, int(mask.sum())
                ])

                report(
                    f"SAM2: P38 restored partial frame={idx}"
                )

            file.flush()

    try:
        from datetime import datetime

        folder = (
            Path.home()
            / "Desktop"
            / "Aravola_Patch38_Diagnostics"
        )

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        stamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        shutil.copyfile(
            diagnostic_path,
            folder / f"partial_{stamp}.csv"
        )

    except OSError as exc:
        report(
            f"SAM2: P38 diagnostic copy failed: {exc}"
        )

    return restored




# PATCH39_LOCAL_FEATURE_RECOVERY

def p39_track_points(start, stop, direction, masks, read):
    frame = read(start)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mask = p37_read_mask(masks, start)

    interior = cv2.erode(
        mask.astype(np.uint8),
        np.ones((3, 3), np.uint8)
    )

    points = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=180,
        qualityLevel=0.01,
        minDistance=4,
        mask=interior * 255,
        blockSize=5
    )

    output = {}

    if points is None or len(points) < 4:
        return output

    for idx in range(start + direction, stop, direction):
        frame = read(idx)
        current = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        options = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(
                cv2.TERM_CRITERIA_EPS |
                cv2.TERM_CRITERIA_COUNT,
                30,
                0.01
            )
        )

        new, status, error = cv2.calcOpticalFlowPyrLK(
            gray, current, points, None, **options
        )

        if new is None or status is None:
            break

        back, reverse_status, _ = cv2.calcOpticalFlowPyrLK(
            current, gray, new, None, **options
        )

        if back is None or reverse_status is None:
            break

        old_xy = points.reshape(-1, 2)
        new_xy = new.reshape(-1, 2)
        back_xy = back.reshape(-1, 2)

        fb_error = np.linalg.norm(
            old_xy - back_xy, axis=1
        )

        valid = (
            (status.reshape(-1) == 1)
            & (reverse_status.reshape(-1) == 1)
            & (fb_error < 1.5)
            & np.isfinite(new_xy).all(axis=1)
        )

        if error is not None:
            valid &= error.reshape(-1) < 25.0

        valid &= (
            (new_xy[:, 0] >= 0)
            & (new_xy[:, 0] < current.shape[1])
            & (new_xy[:, 1] >= 0)
            & (new_xy[:, 1] < current.shape[0])
        )

        points = new_xy[valid].reshape(-1, 1, 2)

        if len(points) < 4:
            break

        output[idx] = points.reshape(-1, 2).copy()
        gray = current

    return output


def p39_point_hits(mask, points):
    if points is None or len(points) == 0:
        return 0, 0.0

    xy = np.rint(points).astype(np.int32)

    x = np.clip(xy[:, 0], 0, mask.shape[1] - 1)
    y = np.clip(xy[:, 1], 0, mask.shape[0] - 1)

    hits = int(mask[y, x].sum())

    return hits, hits / max(1, len(points))


def p39_select_candidate(
    frame,
    candidates,
    expected,
    forward,
    backward,
    original_desc,
    left_desc,
    right_desc,
    reference_area
):
    h, w = frame.shape[:2]

    cx, cy, bw, bh = expected

    x1 = max(0, int(cx - bw * 0.85))
    x2 = min(w, int(cx + bw * 0.85))
    y1 = max(0, int(cy - bh * 0.65))
    y2 = min(h, int(cy + bh * 0.65))

    roi = np.zeros((h, w), dtype=bool)
    roi[y1:y2, x1:x2] = True

    ranked = []

    for index, candidate in enumerate(candidates):
        mask = np.asarray(candidate, dtype=bool)
        area = int(mask.sum())

        if area < max(40, reference_area * 0.025):
            continue

        if area > reference_area * 1.35:
            continue

        spatial = float((mask & roi).sum()) / area

        if spatial < 0.80:
            continue

        box = p36_box(mask)

        if box is None:
            continue

        measurement = p36_measurement(box)

        dx = abs(measurement[0] - cx) / max(12, bw)
        dy = abs(measurement[1] - cy) / max(12, bh)

        if dx > 0.65 or dy > 0.55:
            continue

        motion = float(np.exp(
            -0.5 * (dx * dx + dy * dy)
        ))

        fh, fr = p39_point_hits(mask, forward)
        bhits, br = p39_point_hits(mask, backward)

        desc = descriptor(frame, mask)

        if not p36_valid_descriptor(desc):
            continue

        anchor = deep_similarity(desc, original_desc)
        left = deep_similarity(desc, left_desc)
        right = deep_similarity(desc, right_desc)

        endpoint = max(left, right)

        if anchor < 0.60 or endpoint < 0.72:
            continue

        two_sided = (
            fh >= 3 and bhits >= 3
            and fr >= 0.25 and br >= 0.25
        )

        one_sided = (
            max(fh, bhits) >= 8
            and max(fr, br) >= 0.65
            and anchor >= 0.72
            and endpoint >= 0.82
            and dx <= 0.35
            and dy <= 0.30
        )

        # Reject strong contradictory point evidence.
        if one_sided and not two_sided:
            if fh >= 8 and br >= 0.65 and fr < 0.10:
                one_sided = False

            if bhits >= 8 and fr >= 0.65 and br < 0.10:
                one_sided = False

        if not two_sided and not one_sided:
            continue

        support = (
            (fr + br) / 2.0
            if two_sided
            else max(fr, br) * 0.80
        )

        score = (
            0.30 * endpoint
            + 0.20 * anchor
            + 0.25 * support
            + 0.15 * spatial
            + 0.10 * motion
        )

        ranked.append({
            "index": index,
            "mask": mask,
            "score": float(score),
            "anchor": float(anchor),
            "endpoint": float(endpoint),
            "forward_hits": fh,
            "backward_hits": bhits,
            "two_sided": two_sided
        })

    if not ranked:
        return None, "no_verified_candidate"

    ranked.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    best = ranked[0]

    if best["score"] < 0.65:
        return None, "low_confidence"

    if len(ranked) > 1:
        if best["score"] - ranked[1]["score"] < 0.10:
            return None, "ambiguous_candidate"

    competing = np.zeros((h, w), dtype=bool)

    for index, candidate in enumerate(candidates):
        if index != best["index"]:
            competing |= np.asarray(
                candidate, dtype=bool
            )

    competing = cv2.dilate(
        competing.astype(np.uint8),
        np.ones((3, 3), np.uint8)
    ).astype(bool)

    visible = best["mask"] & roi & ~competing

    number, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            visible.astype(np.uint8),
            connectivity=8
        )
    )

    cleaned = np.zeros((h, w), dtype=bool)

    for label in range(1, number):
        if stats[label, cv2.CC_STAT_AREA] < 25:
            continue

        component = labels == label

        fh, _ = p39_point_hits(component, forward)
        bhits, _ = p39_point_hits(component, backward)

        # Keep only fragments supported by tracked points.
        if fh + bhits >= 2:
            cleaned |= component

    if cleaned.sum() < max(40, reference_area * 0.025):
        return None, "insufficient_visible_area"

    best["mask"] = cleaned

    return best, "candidate_verified"


def p39_recover_local(
    masks,
    partial,
    count,
    read,
    detect,
    original_desc,
    staging,
    report
):
    from datetime import datetime

    gaps = p37_find_gaps(masks, count)
    restored = 0

    diagnostic_path = staging / "p39_diagnostics.csv"

    report(
        f"SAM2: P39 remaining gaps={len(gaps)}"
    )

    with diagnostic_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "frame",
            "gap_start",
            "gap_end",
            "status",
            "forward_points",
            "backward_points",
            "score",
            "anchor",
            "endpoint",
            "visible_pixels"
        ])

        for start, end in gaps:
            length = end - start + 1

            if length > 30:
                continue

            left_mask = p37_read_mask(
                masks, start - 1
            )

            right_mask = p37_read_mask(
                masks, end + 1
            )

            left_box = p36_box(left_mask)
            right_box = p36_box(right_mask)

            if left_box is None or right_box is None:
                continue

            left_desc = descriptor(
                read(start - 1), left_mask
            )

            right_desc = descriptor(
                read(end + 1), right_mask
            )

            if not p36_valid_descriptor(left_desc):
                continue

            if not p36_valid_descriptor(right_desc):
                continue

            if deep_similarity(left_desc, right_desc) < 0.65:
                continue

            if min(
                deep_similarity(left_desc, original_desc),
                deep_similarity(right_desc, original_desc)
            ) < 0.60:
                continue

            left_measurement = p36_measurement(left_box)
            right_measurement = p36_measurement(right_box)

            reference_area = (
                left_mask.sum() + right_mask.sum()
            ) / 2.0

            forward = p39_track_points(
                start - 1, end + 1, 1, masks, read
            )

            backward = p39_track_points(
                end + 1, start - 1, -1, masks, read
            )

            report(
                f"SAM2: P39 gap={start}-{end} "
                f"forward={len(forward)} "
                f"backward={len(backward)}"
            )

            proposals = {}

            for idx in range(start, end + 1):
                t = (idx - start + 1) / (length + 1)

                expected = (
                    (1.0 - t) * left_measurement
                    + t * right_measurement
                )

                frame = read(idx)
                candidates = detect(frame)

                f = forward.get(idx)
                b = backward.get(idx)

                result, status = p39_select_candidate(
                    frame,
                    candidates,
                    expected,
                    f,
                    b,
                    original_desc,
                    left_desc,
                    right_desc,
                    reference_area
                )

                if result is not None:
                    proposals[idx] = result

                writer.writerow([
                    idx, start, end, status,
                    len(f) if f is not None else 0,
                    len(b) if b is not None else 0,
                    round(result["score"], 4) if result else 0,
                    round(result["anchor"], 4) if result else 0,
                    round(result["endpoint"], 4) if result else 0,
                    int(result["mask"].sum()) if result else 0
                ])

            for idx, result in proposals.items():
                mask = result["mask"]

                neighbours = [
                    proposals[n]["mask"]
                    for n in (idx - 1, idx + 1)
                    if n in proposals
                ]

                if idx == start:
                    neighbours.append(left_mask)

                if idx == end:
                    neighbours.append(right_mask)

                if not any(
                    mask_iou(mask, other) >= 0.15
                    for other in neighbours
                ):
                    writer.writerow([
                        idx, start, end,
                        "temporal_rejected",
                        0, 0, 0, 0, 0, 0
                    ])
                    continue

                p37_write_recovered(
                    masks, partial, idx, mask
                )

                restored += 1

                writer.writerow([
                    idx, start, end, "restored",
                    result["forward_hits"],
                    result["backward_hits"],
                    result["score"],
                    result["anchor"],
                    result["endpoint"],
                    int(mask.sum())
                ])

                report(
                    f"SAM2: P39 restored frame={idx}"
                )

            file.flush()

    try:
        folder = (
            Path.home()
            / "Desktop"
            / "Aravola_Patch39_Diagnostics"
        )

        folder.mkdir(parents=True, exist_ok=True)

        stamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        shutil.copyfile(
            diagnostic_path,
            folder / f"local_{stamp}.csv"
        )

    except OSError as exc:
        report(f"SAM2: P39 diagnostic error: {exc}")

    return restored





# PATCH40_SAM2_OCCLUSION_RECOVERY

def p40_sample_points(points, maximum=8):

    if points is None or len(points) == 0:
        return np.empty((0, 2), dtype=np.float32)

    points = np.asarray(
        points, dtype=np.float32
    ).reshape(-1, 2)

    points = points[np.isfinite(points).all(axis=1)]

    if len(points) <= maximum:
        return points

    middle = np.median(points, axis=0)

    first = int(np.argmin(
        np.linalg.norm(points - middle, axis=1)
    ))

    chosen = [first]

    while len(chosen) < maximum:

        distance = np.min(
            np.linalg.norm(
                points[:, None, :]
                - points[chosen][None, :, :],
                axis=2
            ),
            axis=1
        )

        distance[chosen] = -1

        chosen.append(int(np.argmax(distance)))

    return points[chosen]


def p40_filter_points(points, roi):

    if points is None:
        return np.empty((0, 2), dtype=np.float32)

    points = np.asarray(
        points, dtype=np.float32
    ).reshape(-1, 2)

    points = points[np.isfinite(points).all(axis=1)]

    xy = np.rint(points).astype(np.int32)

    valid = (
        (xy[:, 0] >= 0)
        & (xy[:, 0] < roi.shape[1])
        & (xy[:, 1] >= 0)
        & (xy[:, 1] < roi.shape[0])
    )

    points = points[valid]
    xy = xy[valid]

    return points[roi[xy[:, 1], xy[:, 0]]]


def p40_negative_points(
    candidates, positive, roi
):

    negatives = []

    for candidate in candidates:

        candidate = np.asarray(
            candidate, dtype=bool
        )

        if candidate.shape != roi.shape:
            continue

        hits, ratio = p39_point_hits(
            candidate, positive
        )

        # Do not mark a plausible target
        # detection as a negative prompt.

        if hits >= 2 or ratio >= 0.15:
            continue

        region = candidate & roi

        if region.sum() < 40:
            continue

        distance = cv2.distanceTransform(
            region.astype(np.uint8),
            cv2.DIST_L2,
            5
        )

        for _ in range(3):

            y, x = np.unravel_index(
                np.argmax(distance),
                distance.shape
            )

            if distance[y, x] < 2:
                break

            point = np.array(
                [x, y], dtype=np.float32
            )

            if len(positive):

                separation = np.min(
                    np.linalg.norm(
                        positive - point,
                        axis=1
                    )
                )

                if separation >= 8:
                    negatives.append(point)

            cv2.circle(
                distance,
                (int(x), int(y)),
                10,
                0,
                -1
            )

    if not negatives:
        return np.empty((0, 2), dtype=np.float32)

    return p40_sample_points(
        np.asarray(negatives), 8
    )


def p40_clean_mask(mask, positive):

    number, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            mask.astype(np.uint8),
            connectivity=8
        )
    )

    cleaned = np.zeros(
        mask.shape, dtype=bool
    )

    for label in range(1, number):

        if stats[label, cv2.CC_STAT_AREA] < 25:
            continue

        component = labels == label

        hits, _ = p39_point_hits(
            component, positive
        )

        if hits >= 2:
            cleaned |= component

    return cleaned


def p40_segment_frame(
    predictor,
    frame,
    candidates,
    expected,
    forward,
    backward,
    original_desc,
    left_desc,
    right_desc,
    reference_area
):

    h, w = frame.shape[:2]

    cx, cy, bw, bh = expected

    x1 = max(0, int(cx - bw * 0.85))
    x2 = min(w, int(cx + bw * 0.85))
    y1 = max(0, int(cy - bh * 0.70))
    y2 = min(h, int(cy + bh * 0.70))

    if x2 <= x1 or y2 <= y1:
        return None, "invalid_roi"

    roi = np.zeros((h, w), dtype=bool)
    roi[y1:y2, x1:x2] = True

    f = p40_filter_points(forward, roi)
    b = p40_filter_points(backward, roi)

    if max(len(f), len(b)) < 6:
        return None, "insufficient_points"

    prompt_sets = []

    if len(f) >= 4 and len(b) >= 4:

        combined = np.concatenate([
            p40_sample_points(f, 5),
            p40_sample_points(b, 5)
        ])

        prompt_sets.append(combined)

    if len(b) >= 8:
        prompt_sets.append(
            p40_sample_points(b, 8)
        )

    if len(f) >= 8:
        prompt_sets.append(
            p40_sample_points(f, 8)
        )

    if not prompt_sets:
        return None, "insufficient_prompts"

    # Crop around the expected subject.
    # This reduces unrelated scene content.

    padding = int(max(16, bw * 0.25))

    ax = max(0, x1 - padding)
    ay = max(0, y1 - padding)
    bx = min(w, x2 + padding)
    by = min(h, y2 + padding)

    crop = frame[ay:by, ax:bx]

    rgb = cv2.cvtColor(
        crop, cv2.COLOR_BGR2RGB
    )

    predictor.set_image(rgb)

    offset = np.array(
        [ax, ay], dtype=np.float32
    )

    ranked = []

    for positive in prompt_sets:

        negative = p40_negative_points(
            candidates, positive, roi
        )

        points = np.concatenate([
            positive, negative
        ])

        labels = np.concatenate([
            np.ones(
                len(positive), dtype=np.int32
            ),
            np.zeros(
                len(negative), dtype=np.int32
            )
        ])

        sam_masks, sam_scores, _ = predictor.predict(
            point_coords=points - offset,
            point_labels=labels,
            multimask_output=True
        )

        for local_mask, quality in zip(
            sam_masks, sam_scores
        ):

            quality = float(quality)

            if not np.isfinite(quality):
                continue

            if quality < 0.55:
                continue

            mask = np.zeros(
                (h, w), dtype=bool
            )

            mask[ay:by, ax:bx] = (
                np.asarray(local_mask) > 0
            )

            area = int(mask.sum())

            if area < max(
                40, reference_area * 0.025
            ):
                continue

            if area > reference_area * 1.30:
                continue

            spatial = float(
                (mask & roi).sum()
            ) / area

            if spatial < 0.85:
                continue

            mask &= roi

            # Remove competing detections that
            # have no positive-point support.

            competing = np.zeros(
                (h, w), dtype=bool
            )

            for candidate in candidates:

                candidate = np.asarray(
                    candidate, dtype=bool
                )

                hits, ratio = p39_point_hits(
                    candidate, positive
                )

                if hits < 2 and ratio < 0.15:

                    competing |= candidate

            competing = cv2.dilate(
                competing.astype(np.uint8),
                np.ones((3, 3), np.uint8)
            ).astype(bool)

            mask &= ~competing

            mask = p40_clean_mask(
                mask, positive
            )

            area = int(mask.sum())

            if area < max(
                40, reference_area * 0.025
            ):
                continue

            fh, fr = p39_point_hits(mask, f)
            bhits, br = p39_point_hits(mask, b)

            ph, pr = p39_point_hits(
                mask, positive
            )

            if ph < 3 or pr < 0.60:
                continue

            nh, nr = p39_point_hits(
                mask, negative
            )

            if nh > 0:
                continue

            box = p36_box(mask)

            if box is None:
                continue

            measurement = p36_measurement(box)

            dx = abs(
                measurement[0] - cx
            ) / max(12, bw)

            dy = abs(
                measurement[1] - cy
            ) / max(12, bh)

            if dx > 0.60 or dy > 0.60:
                continue

            desc = descriptor(frame, mask)

            if not p36_valid_descriptor(desc):
                continue

            anchor = deep_similarity(
                desc, original_desc
            )

            left = deep_similarity(
                desc, left_desc
            )

            right = deep_similarity(
                desc, right_desc
            )

            endpoint = max(left, right)

            if anchor < 0.60:
                continue

            if endpoint < 0.72:
                continue

            two_sided = (
                fh >= 3
                and bhits >= 3
                and fr >= 0.25
                and br >= 0.25
            )

            one_sided = (
                max(fh, bhits) >= 8
                and max(fr, br) >= 0.65
                and anchor >= 0.72
                and endpoint >= 0.82
                and quality >= 0.75
                and dx <= 0.40
                and dy <= 0.40
            )

            # Reject contradictory evidence
            # from a sufficiently large
            # opposite-direction point set.

            if not two_sided:

                if len(f) >= 8 and fr < 0.10:
                    one_sided = False

                if len(b) >= 8 and br < 0.10:
                    one_sided = False

            if not two_sided and not one_sided:
                continue

            support = (
                (fr + br) / 2.0
                if two_sided
                else max(fr, br) * 0.80
            )

            motion = float(np.exp(
                -0.5 * (dx * dx + dy * dy)
            ))

            score = (
                0.25 * endpoint
                + 0.20 * anchor
                + 0.25 * support
                + 0.15 * quality
                + 0.10 * spatial
                + 0.05 * motion
            )

            if score < 0.68:
                continue

            ranked.append({
                "mask": mask,
                "score": float(score),
                "quality": quality,
                "anchor": float(anchor),
                "endpoint": float(endpoint),
                "forward_hits": fh,
                "backward_hits": bhits,
                "two_sided": two_sided
            })

    if not ranked:
        return None, "no_verified_sam_mask"

    ranked.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    best = ranked[0]

    # SAM may return several nearly identical
    # masks. Only treat distinct alternatives
    # as potential identity conflicts.

    for other in ranked[1:]:

        overlap = mask_iou(
            best["mask"], other["mask"]
        )

        if overlap >= 0.60:
            continue

        if best["score"] - other["score"] < 0.07:
            return None, "ambiguous_sam_mask"

    return best, "sam_candidate_verified"


def p40_recover_sam(
    masks,
    partial,
    count,
    read,
    detect,
    original_desc,
    staging,
    report
):

    import gc
    from datetime import datetime

    gaps = p37_find_gaps(masks, count)

    report(
        f"SAM2: P40 remaining gaps={len(gaps)}"
    )

    eligible = [
        (start, end)
        for start, end in gaps
        if end - start + 1 <= 30
    ]

    if not eligible:
        return 0

    predictor = None
    model = None
    restored = 0

    diagnostic_path = (
        staging / "p40_diagnostics.csv"
    )

    try:

        import torch

        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import (
            SAM2ImagePredictor
        )

        checkpoint = os.environ.get(
            "ARAVOLA_SAM_CHECKPOINT",
            "assets/models/sam2.1_hiera_small.pt"
        )

        config = (
            "configs/sam2.1/"
            "sam2.1_hiera_s.yaml"
        )

        report(
            "SAM2: P40 loading SAM 2.1 Small on CPU"
        )

        model = build_sam2(
            config,
            checkpoint,
            device="cpu"
        )

        model.eval()

        predictor = SAM2ImagePredictor(model)

        report("SAM2: P40 model ready")

        with diagnostic_path.open(
            "w", newline="", encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "frame",
                "gap_start",
                "gap_end",
                "status",
                "forward_points",
                "backward_points",
                "score",
                "sam_quality",
                "anchor",
                "endpoint",
                "visible_pixels"
            ])

            for start, end in eligible:

                length = end - start + 1

                left_mask = p37_read_mask(
                    masks, start - 1
                )

                right_mask = p37_read_mask(
                    masks, end + 1
                )

                left_box = p36_box(left_mask)
                right_box = p36_box(right_mask)

                if left_box is None:
                    continue

                if right_box is None:
                    continue

                left_desc = descriptor(
                    read(start - 1), left_mask
                )

                right_desc = descriptor(
                    read(end + 1), right_mask
                )

                if not p36_valid_descriptor(left_desc):
                    continue

                if not p36_valid_descriptor(right_desc):
                    continue

                if deep_similarity(
                    left_desc, right_desc
                ) < 0.65:
                    continue

                if min(
                    deep_similarity(
                        left_desc, original_desc
                    ),
                    deep_similarity(
                        right_desc, original_desc
                    )
                ) < 0.60:
                    continue

                lm = p36_measurement(left_box)
                rm = p36_measurement(right_box)

                reference_area = (
                    left_mask.sum()
                    + right_mask.sum()
                ) / 2.0

                forward = p39_track_points(
                    start - 1,
                    end + 1,
                    1,
                    masks,
                    read
                )

                backward = p39_track_points(
                    end + 1,
                    start - 1,
                    -1,
                    masks,
                    read
                )

                report(
                    f"SAM2: P40 gap={start}-{end} "
                    f"forward={len(forward)} "
                    f"backward={len(backward)}"
                )

                proposals = {}

                for idx in range(start, end + 1):

                    t = (
                        idx - start + 1
                    ) / (length + 1)

                    expected = (
                        (1.0 - t) * lm + t * rm
                    )

                    frame = read(idx)

                    candidates = detect(frame)

                    f = forward.get(idx)
                    b = backward.get(idx)

                    with torch.inference_mode():

                        result, status = (
                            p40_segment_frame(
                                predictor,
                                frame,
                                candidates,
                                expected,
                                f,
                                b,
                                original_desc,
                                left_desc,
                                right_desc,
                                reference_area
                            )
                        )

                    if result is not None:
                        proposals[idx] = result

                    writer.writerow([
                        idx,
                        start,
                        end,
                        status,
                        len(f) if f is not None else 0,
                        len(b) if b is not None else 0,
                        round(result["score"], 4)
                        if result else 0,
                        round(result["quality"], 4)
                        if result else 0,
                        round(result["anchor"], 4)
                        if result else 0,
                        round(result["endpoint"], 4)
                        if result else 0,
                        int(result["mask"].sum())
                        if result else 0
                    ])

                    file.flush()

                    report(
                        f"SAM2: P40 frame={idx} "
                        f"status={status}"
                    )

                    predictor.reset_predictor()

                # Verify temporal continuity.
                # Compare against adjacent proposals
                # and existing confirmed endpoints.

                for idx, result in proposals.items():

                    mask = result["mask"]

                    neighbours = []

                    for n in (idx - 1, idx + 1):

                        if n in proposals:

                            neighbours.append((
                                n,
                                proposals[n]["mask"]
                            ))

                    if idx == start:

                        neighbours.append((
                            start - 1, left_mask
                        ))

                    if idx == end:

                        neighbours.append((
                            end + 1, right_mask
                        ))

                    verified = False

                    current_gray = cv2.cvtColor(
                        read(idx),
                        cv2.COLOR_BGR2GRAY
                    )

                    for n, other in neighbours:

                        previous_gray = cv2.cvtColor(
                            read(n),
                            cv2.COLOR_BGR2GRAY
                        )

                        predicted = propagate(
                            previous_gray,
                            current_gray,
                            other
                        )

                        if mask_iou(
                            mask, predicted
                        ) >= 0.20:

                            verified = True
                            break

                        if mask_iou(
                            mask, other
                        ) >= 0.30:

                            verified = True
                            break

                    if not verified:

                        writer.writerow([
                            idx, start, end,
                            "temporal_rejected",
                            0, 0, 0, 0, 0, 0, 0
                        ])

                        continue

                    # Never overwrite an existing
                    # nonempty mask.

                    if p37_read_mask(
                        masks, idx
                    ).any():
                        continue

                    p37_write_recovered(
                        masks, partial, idx, mask
                    )

                    restored += 1

                    writer.writerow([
                        idx,
                        start,
                        end,
                        "restored",
                        result["forward_hits"],
                        result["backward_hits"],
                        result["score"],
                        result["quality"],
                        result["anchor"],
                        result["endpoint"],
                        int(mask.sum())
                    ])

                    report(
                        f"SAM2: P40 restored frame={idx}"
                    )

                file.flush()

                del proposals
                del forward
                del backward

                gc.collect()

    except Exception as exc:

        # Preserve the existing tracking results
        # if the optional recovery stage fails.

        report(
            f"SAM2: P40 recovery error: "
            f"{type(exc).__name__}: {exc}"
        )

        import traceback
        traceback.print_exc()

    finally:

        predictor = None
        model = None

        gc.collect()

        try:

            if diagnostic_path.is_file():

                folder = (
                    Path.home()
                    / "Desktop"
                    / "Aravola_Patch40_Diagnostics"
                )

                folder.mkdir(
                    parents=True,
                    exist_ok=True
                )

                stamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )

                output = (
                    folder
                    / f"sam_recovery_{stamp}.csv"
                )

                shutil.copyfile(
                    diagnostic_path, output
                )

                report(
                    f"SAM2: P40 diagnostics={output}"
                )

        except OSError as exc:

            report(
                f"SAM2: P40 diagnostics error: {exc}"
            )

    return restored





# PATCH42_VIDEO_MEMORY

def p42_video_pass(
    predictor,
    folder,
    seed_index,
    seed_mask,
    reverse,
    shape
):
    import torch
    import gc

    state = None
    output = {}

    try:
        with torch.inference_mode():

            state = predictor.init_state(
                video_path=str(folder),
                offload_video_to_cpu=True,
                offload_state_to_cpu=True,
            )

            predictor.add_new_mask(
                inference_state=state,
                frame_idx=int(seed_index),
                obj_id=1,
                mask=seed_mask.astype(bool),
            )

            for idx, ids, logits in (
                predictor.propagate_in_video(
                    state,
                    start_frame_idx=int(seed_index),
                    reverse=reverse,
                )
            ):
                if 1 not in ids:
                    continue

                position = list(ids).index(1)

                confidence = (
                    logits[position]
                    .detach()
                    .float()
                    .cpu()
                    .numpy()
                    .squeeze()
                )

                if confidence.shape != shape:
                    confidence = cv2.resize(
                        confidence,
                        (shape[1], shape[0]),
                        interpolation=cv2.INTER_LINEAR,
                    )

                output[int(idx)] = confidence.copy()

    finally:
        if state is not None:
            try:
                predictor.reset_state(state)
            except Exception:
                pass

        state = None
        gc.collect()

    return output


def p42_verify_mask(
    frame,
    forward_logits,
    backward_logits,
    expected,
    reference_area,
    original_desc,
    left_desc,
    right_desc,
    forward_points,
    backward_points,
):
    if forward_logits is None:
        return None, "missing_forward", 0, 0, 0

    if backward_logits is None:
        return None, "missing_backward", 0, 0, 0

    forward = forward_logits > 0
    backward = backward_logits > 0

    agreement = mask_iou(forward, backward)

    if agreement < 0.30:
        return None, "direction_disagreement", agreement, 0, 0

    # Require agreement between the two memory passes.
    consensus = forward & backward

    # Permit a narrow boundary extension only when
    # both predictors support the region.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3),
    )

    support = cv2.dilate(
        consensus.astype(np.uint8),
        kernel,
        iterations=1,
    ).astype(bool)

    mask = (
        ((forward_logits + backward_logits) > 0)
        & support
    )

    cx, cy, bw, bh = expected

    h, w = mask.shape

    x1 = max(0, int(cx - 0.85 * bw))
    x2 = min(w, int(cx + 0.85 * bw) + 1)

    y1 = max(0, int(cy - 0.75 * bh))
    y2 = min(h, int(cy + 0.75 * bh) + 1)

    roi = np.zeros_like(mask, dtype=bool)
    roi[y1:y2, x1:x2] = True

    spatial = (
        (mask & roi).sum()
        / max(1, mask.sum())
    )

    if spatial < 0.90:
        return None, "spatial_rejected", agreement, 0, 0

    mask &= roi

    # Keep supported components without aggressive
    # erosion that could remove hands or shoes.
    n, labels, stats, centers = (
        cv2.connectedComponentsWithStats(
            mask.astype(np.uint8),
            connectivity=8,
        )
    )

    cleaned = np.zeros_like(mask)

    for component in range(1, n):

        area = stats[
            component,
            cv2.CC_STAT_AREA
        ]

        if area < 8:
            continue

        region = labels == component

        fh, fr = p39_point_hits(
            region, forward_points
        )

        bhits, br = p39_point_hits(
            region, backward_points
        )

        if area >= 0.05 * reference_area:
            cleaned |= region

        elif fh + bhits >= 2:
            cleaned |= region

    mask = cleaned

    area = int(mask.sum())

    if not (
        max(40, 0.025 * reference_area)
        <= area
        <= 1.30 * reference_area
    ):
        return None, "area_rejected", agreement, 0, 0

    box = p36_box(mask)

    if box is None:
        return None, "invalid_box", agreement, 0, 0

    actual = p36_measurement(box)

    dx = abs(actual[0] - cx) / max(1, bw)
    dy = abs(actual[1] - cy) / max(1, bh)

    if dx > 0.60 or dy > 0.60:
        return None, "motion_rejected", agreement, 0, 0

    desc = descriptor(frame, mask)

    if not p36_valid_descriptor(desc):
        return None, "invalid_descriptor", agreement, 0, 0

    anchor = deep_similarity(
        desc, original_desc
    )

    endpoint = max(
        deep_similarity(desc, left_desc),
        deep_similarity(desc, right_desc),
    )

    if anchor < 0.60 or endpoint < 0.72:
        return None, "identity_rejected", agreement, anchor, endpoint

    fh, fr = p39_point_hits(
        mask, forward_points
    )

    bhits, br = p39_point_hits(
        mask, backward_points
    )

    two_sided = (
        fh >= 3
        and bhits >= 3
        and fr >= 0.25
        and br >= 0.25
    )

    one_sided = (
        (
            (fh >= 8 and fr >= 0.65)
            or
            (bhits >= 8 and br >= 0.65)
        )
        and agreement >= 0.60
        and anchor >= 0.72
        and endpoint >= 0.82
    )

    if not (two_sided or one_sided):
        return None, "point_support_rejected", agreement, anchor, endpoint

    return mask, "candidate_verified", agreement, anchor, endpoint


def p42_recover_video(
    masks,
    partial,
    count,
    read,
    original_desc,
    staging,
    report,
):
    import gc
    import torch
    import traceback
    from datetime import datetime

    gaps = p37_find_gaps(masks, count)

    eligible = [
        (start, end)
        for start, end in gaps
        if start > 0
        and end < count - 1
        and end - start + 1 <= 30
    ]

    report(
        f"SAM2: P42 remaining gaps={len(gaps)} "
        f"eligible={len(eligible)}"
    )

    if not eligible:
        return 0

    predictor = None
    restored = 0

    diagnostic_path = (
        staging / "p42_diagnostics.csv"
    )

    try:
        from sam2.build_sam import (
            build_sam2_video_predictor
        )

        checkpoint = os.environ.get(
            "ARAVOLA_SAM_CHECKPOINT",
            "assets/models/sam2.1_hiera_small.pt",
        )

        report(
            "SAM2: P42 loading video memory model on CPU"
        )

        gc.collect()

        predictor = build_sam2_video_predictor(
            "configs/sam2.1/sam2.1_hiera_s.yaml",
            checkpoint,
            device="cpu",
        )

        predictor.eval()

        report("SAM2: P42 video memory model ready")

        with diagnostic_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "frame",
                "gap_start",
                "gap_end",
                "status",
                "agreement",
                "anchor",
                "endpoint",
                "visible_pixels",
            ])

            for start, end in eligible:

                left = start - 1
                right = end + 1

                left_mask = p37_read_mask(
                    masks, left
                )

                right_mask = p37_read_mask(
                    masks, right
                )

                left_box = p36_box(left_mask)
                right_box = p36_box(right_mask)

                if left_box is None or right_box is None:
                    continue

                left_desc = descriptor(
                    read(left), left_mask
                )

                right_desc = descriptor(
                    read(right), right_mask
                )

                if not p36_valid_descriptor(left_desc):
                    continue

                if not p36_valid_descriptor(right_desc):
                    continue

                if deep_similarity(
                    left_desc, right_desc
                ) < 0.65:
                    continue

                if min(
                    deep_similarity(
                        left_desc, original_desc
                    ),
                    deep_similarity(
                        right_desc, original_desc
                    ),
                ) < 0.60:
                    continue

                left_measure = p36_measurement(
                    left_box
                )

                right_measure = p36_measurement(
                    right_box
                )

                reference_area = (
                    left_mask.sum()
                    + right_mask.sum()
                ) / 2.0

                forward_points = p39_track_points(
                    left, right, 1, masks, read
                )

                backward_points = p39_track_points(
                    right, left, -1, masks, read
                )

                report(
                    f"SAM2: P42 recovering gap={start}-{end}"
                )

                with tempfile.TemporaryDirectory(
                    prefix="p42-video-",
                    dir=staging,
                ) as temporary:

                    folder = Path(temporary)

                    # Short clips limit memory use.
                    for idx in range(left, right + 1):

                        frame = read(idx)

                        target = (
                            folder
                            / f"{idx-left:05d}.jpg"
                        )

                        ok = cv2.imwrite(
                            str(target),
                            frame,
                            [
                                cv2.IMWRITE_JPEG_QUALITY,
                                98,
                            ],
                        )

                        if not ok:
                            raise IOError(
                                f"Cannot write {target}"
                            )

                    report(
                        "SAM2: P42 forward video memory"
                    )

                    forward = p42_video_pass(
                        predictor,
                        folder,
                        0,
                        left_mask,
                        False,
                        left_mask.shape,
                    )

                    gc.collect()

                    report(
                        "SAM2: P42 backward video memory"
                    )

                    backward = p42_video_pass(
                        predictor,
                        folder,
                        right-left,
                        right_mask,
                        True,
                        right_mask.shape,
                    )

                proposals = {}

                for idx in range(start, end + 1):

                    t = (
                        (idx-left)
                        / (right-left)
                    )

                    expected = (
                        (1-t) * left_measure
                        + t * right_measure
                    )

                    result = p42_verify_mask(
                        read(idx),
                        forward.get(idx-left),
                        backward.get(idx-left),
                        expected,
                        reference_area,
                        original_desc,
                        left_desc,
                        right_desc,
                        forward_points.get(idx),
                        backward_points.get(idx),
                    )

                    mask, status, agreement, anchor, endpoint = result

                    if mask is not None:
                        proposals[idx] = mask

                    writer.writerow([
                        idx,
                        start,
                        end,
                        status,
                        round(float(agreement), 4),
                        round(float(anchor), 4),
                        round(float(endpoint), 4),
                        int(mask.sum())
                        if mask is not None else 0,
                    ])

                    report(
                        f"SAM2: P42 frame={idx} "
                        f"status={status} "
                        f"agreement={agreement:.3f}"
                    )

                # Only accept temporally supported masks.
                verified = {
                    left: left_mask,
                    right: right_mask,
                }

                pending = dict(proposals)

                while pending:

                    accepted = []

                    for idx, mask in pending.items():

                        neighbours = [
                            verified[n]
                            for n in (idx-1, idx+1)
                            if n in verified
                        ]

                        if any(
                            mask_iou(mask, other) >= 0.20
                            for other in neighbours
                        ):
                            accepted.append(idx)

                    if not accepted:
                        break

                    for idx in accepted:
                        verified[idx] = pending.pop(idx)

                for idx, mask in proposals.items():

                    if idx not in verified:

                        writer.writerow([
                            idx, start, end,
                            "temporal_rejected",
                            0, 0, 0, 0,
                        ])

                        continue

                    # Preserve all existing nonempty masks.
                    if p37_read_mask(
                        masks, idx
                    ).any():
                        continue

                    p37_write_recovered(
                        masks,
                        partial,
                        idx,
                        mask,
                    )

                    restored += 1

                    writer.writerow([
                        idx, start, end,
                        "restored",
                        0, 0, 0,
                        int(mask.sum()),
                    ])

                    report(
                        f"SAM2: P42 restored frame={idx}"
                    )

                file.flush()

                del forward
                del backward
                del proposals
                del verified
                del pending

                gc.collect()

    except Exception as exc:

        report(
            f"SAM2: P42 recovery error: "
            f"{type(exc).__name__}: {exc}"
        )

        traceback.print_exc()

    finally:

        predictor = None
        gc.collect()

        if diagnostic_path.is_file():

            try:
                folder = (
                    Path.home()
                    / "Desktop"
                    / "Aravola_Patch42_Diagnostics"
                )

                folder.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                stamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )

                output = (
                    folder
                    / f"video_memory_{stamp}.csv"
                )

                shutil.copyfile(
                    diagnostic_path,
                    output,
                )

                report(
                    f"SAM2: P42 diagnostics={output}"
                )

            except OSError as exc:
                report(
                    f"SAM2: P42 diagnostics error: {exc}"
                )

    return restored



# PATCH43_FINE_DETAIL_SEGMENTATION

def p43_refine_boundary(frame, coarse_mask):
    """
    Refine a verified subject mask using original-resolution
    image pixels and a constrained GrabCut boundary region.
    """

    H, W = frame.shape[:2]
    mh, mw = coarse_mask.shape[:2]

    original = cv2.resize(
        coarse_mask.astype(np.uint8),
        (W, H),
        interpolation=cv2.INTER_NEAREST
    ).astype(bool)

    area = int(original.sum())

    if area < 100:
        return original, "small_subject", 1.0

    ys, xs = np.where(original)

    bw = int(xs.max() - xs.min() + 1)
    bh = int(ys.max() - ys.min() + 1)

    scale = max(W / mw, H / mh)

    radius = max(2, min(12, round(scale * 2.0)))

    padding = max(
        radius * 3,
        int(max(bw, bh) * 0.08),
        12
    )

    x1 = max(0, int(xs.min()) - padding)
    y1 = max(0, int(ys.min()) - padding)
    x2 = min(W, int(xs.max()) + padding + 1)
    y2 = min(H, int(ys.max()) + padding + 1)

    crop = frame[y1:y2, x1:x2].copy()

    base = original[y1:y2, x1:x2].astype(
        np.uint8
    )

    ch, cw = base.shape

    if min(ch, cw) < 20:
        return original, "small_crop", 1.0

    # Bound temporary memory consumption.
    if ch * cw > 2500000:
        return original, "large_crop_fallback", 1.0

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (radius * 2 + 1, radius * 2 + 1)
    )

    inner = cv2.erode(base, kernel).astype(bool)
    outer = cv2.dilate(base, kernel).astype(bool)

    if inner.sum() < 30:
        return original, "weak_core", 1.0

    if (~outer).sum() < 30:
        return original, "weak_background", 1.0

    # GrabCut labels:
    # 0 = definite background
    # 1 = definite foreground
    # 2 = probable background
    # 3 = probable foreground

    labels = np.full(
        base.shape,
        cv2.GC_BGD,
        dtype=np.uint8
    )

    labels[outer] = cv2.GC_PR_BGD
    labels[base > 0] = cv2.GC_PR_FGD
    labels[inner] = cv2.GC_FGD

    bg_model = np.zeros(
        (1, 65), dtype=np.float64
    )

    fg_model = np.zeros(
        (1, 65), dtype=np.float64
    )

    cv2.grabCut(
        crop,
        labels,
        None,
        bg_model,
        fg_model,
        2,
        cv2.GC_INIT_WITH_MASK
    )

    refined = (
        (labels == cv2.GC_FGD)
        | (labels == cv2.GC_PR_FGD)
    )

    # Never permit unconstrained mask expansion.
    refined &= outer

    # Preserve the verified subject interior.
    refined |= inner

    # Remove disconnected additions without
    # removing existing visible subject fragments.
    number, components, stats, _ = (
        cv2.connectedComponentsWithStats(
            refined.astype(np.uint8),
            connectivity=8
        )
    )

    cleaned = np.zeros_like(refined)

    for label in range(1, number):

        component = components == label

        if np.any(component & (base > 0)):
            cleaned |= component

    refined = cleaned

    old_area = int(base.sum())
    new_area = int(refined.sum())

    intersection = int(
        (refined & (base > 0)).sum()
    )

    union = int(
        (refined | (base > 0)).sum()
    )

    agreement = intersection / max(1, union)

    area_ratio = new_area / max(1, old_area)

    retained = intersection / max(1, old_area)

    added = int(
        (refined & (base == 0)).sum()
    ) / max(1, old_area)

    # Conservative verification thresholds.
    if (
        agreement < 0.80
        or area_ratio < 0.85
        or area_ratio > 1.12
        or retained < 0.88
        or added > 0.10
    ):
        return (
            original,
            "boundary_rejected",
            agreement
        )

    result = original.copy()

    result[y1:y2, x1:x2] = refined

    return result, "refined", agreement


def p43_refine_sequence(
    source_path,
    masks,
    partial,
    count,
    staging,
    report
):
    """
    Process one original-resolution frame at a time.
    Preserve hidden frames and rejected masks.
    """

    from datetime import datetime
    import csv
    import gc

    report(
        "SAM2: P43 Refining subject details..."
    )

    source = cv2.VideoCapture(str(source_path))

    if not source.isOpened():
        report(
            "SAM2: P43 source unavailable; "
            "retaining P42 masks"
        )
        return 0

    diagnostic_path = (
        staging / "p43_diagnostics.csv"
    )

    accepted = 0
    rejected = 0
    hidden = 0

    try:

        with diagnostic_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "frame",
                "status",
                "agreement",
                "source_width",
                "source_height",
                "tracking_width",
                "tracking_height",
                "original_pixels",
                "refined_pixels"
            ])

            for idx in range(count):

                ok, frame = source.read()

                if not ok:
                    report(
                        f"SAM2: P43 decode stopped "
                        f"at frame={idx}"
                    )
                    break

                H, W = frame.shape[:2]

                coarse = p37_read_mask(
                    masks, idx
                )

                if coarse is None:
                    rejected += 1
                    continue

                mh, mw = coarse.shape[:2]

                if not coarse.any():

                    hidden += 1

                    writer.writerow([
                        idx, "hidden_preserved",
                        1.0, W, H, mw, mh, 0, 0
                    ])

                else:

                    original_area = int(
                        coarse.sum()
                    )

                    try:

                        refined, status, agreement = (
                            p43_refine_boundary(
                                frame,
                                coarse
                            )
                        )

                        if status == "refined":

                            p37_write_recovered(
                                masks,
                                partial,
                                idx,
                                refined
                            )

                            accepted += 1

                        else:
                            rejected += 1

                        writer.writerow([
                            idx,
                            status,
                            round(
                                float(agreement), 4
                            ),
                            W, H, mw, mh,
                            original_area,
                            int(refined.sum())
                        ])

                    except Exception as exc:

                        rejected += 1

                        writer.writerow([
                            idx,
                            "error_fallback",
                            0,
                            W, H, mw, mh,
                            original_area,
                            0
                        ])

                        report(
                            f"SAM2: P43 frame={idx} "
                            f"fallback: {exc}"
                        )

                if (
                    idx % 5 == 0
                    or idx == count - 1
                ):

                    report(
                        "SAM2: P43 Refining subject "
                        f"details {idx+1}/{count}; "
                        f"refined={accepted}; "
                        f"fallback={rejected}"
                    )

                    file.flush()

                if idx % 30 == 0:
                    gc.collect()

    finally:

        source.release()

        if diagnostic_path.is_file():

            try:

                folder = (
                    Path.home()
                    / "Desktop"
                    / "Aravola_Patch43_Diagnostics"
                )

                folder.mkdir(
                    parents=True,
                    exist_ok=True
                )

                stamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )

                output = (
                    folder
                    / f"boundary_{stamp}.csv"
                )

                shutil.copyfile(
                    diagnostic_path,
                    output
                )

                report(
                    f"SAM2: P43 diagnostics={output}"
                )

            except OSError as exc:

                report(
                    f"SAM2: P43 diagnostic error={exc}"
                )

        gc.collect()

    report(
        f"SAM2: P43 final frames={count}; "
        f"refined={accepted}; "
        f"fallback={rejected}; "
        f"hidden={hidden}"
    )

    return accepted



def build(item,key,dest,device_for,report):
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    device=device_for(torch)
    model_path=Path(os.environ.get('ARAVOLA_YOLO_MODEL','assets/models/yolov8m-seg.pt'))
    if not model_path.is_file(): raise FileNotFoundError(model_path)
    report(f"SAM2: hybrid loading YOLO on {device}")
    cv2.setNumThreads(1)
    model=YOLO(str(model_path))
    cap=cv2.VideoCapture(key[0]); count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); anchor=int(key[4]); limit=key[-1][1] or 960
    if not 0<=anchor<count: cap.release(); raise ValueError('Invalid anchor')
    dest.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix='hybrid-',dir=dest.parent)); masks=staging/'masks'; masks.mkdir()
    partial=Path(item['partial']); seen=set(); missing=0
    def read(idx):
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES))!=idx: cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
        ok,f=cap.read()
        if not ok: raise IOError(f'Cannot decode frame {idx}')
        h,w=f.shape[:2]; scale=min(1,limit/max(h,w))
        return cv2.resize(f,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA) if scale<1 else f
    def save(idx,mask):
        nonlocal missing
        target=masks/f'{idx:08d}.png'; tmp=partial/f'{idx:08d}.tmp.png'
        if not cv2.imwrite(str(target),mask.astype(np.uint8)*255): raise IOError('Mask write failed')
        shutil.copyfile(target,tmp); tmp.replace(partial/target.name)
        seen.add(idx); missing+=int(not mask.any())
        report(f'SAM2: hybrid {len(seen)}/{count} frames; hidden={missing}')
    def detect(frame):
        result=model.predict(frame,device=device,imgsz=key[-1][2],conf=.25,verbose=False,retina_masks=True)[0]
        if result.masks is None: return []
        raw=result.masks.data.cpu().numpy()
        classes=result.boxes.cls.cpu().numpy().astype(int)
        # Preserve the class selected at the anchor, when supplied.
        selected_class=item.get("selected_class")
        if selected_class:
            raw=[m for m,c in zip(raw,classes) if model.names[int(c)] == selected_class]
        return [cv2.resize(m,(frame.shape[1],frame.shape[0]),interpolation=cv2.INTER_NEAREST)>.5 for m in raw]
    try:
        first=read(anchor); h,w=first.shape[:2]
        seed=cv2.imread(item['seed'],0) if item.get('seed') else None
        if seed is None: raise ValueError('Hybrid tracking requires an instance selection mask')
        seed=cv2.resize(seed,(w,h),interpolation=cv2.INTER_NEAREST)>127
        if not seed.any(): raise ValueError('Empty selection mask')
        load_reid()
        report('SAM2: pretrained OSNet x0.25 loaded on CPU')
        reference=descriptor(first,seed)
        if np.linalg.norm(reference[:512]) < 0.5:
            raise ValueError('Invalid OSNet seed')
        save(anchor,seed)
        report(f'SAM2: hybrid device={device}, detection interval=1; Patch 36 identity lock enabled')




        report(
            f"SAM2: Patch 36 multi-person tracker "
            f"device={device}; detection interval=1"
        )

        diagnostic_fields = [
            "frame",
            "direction",
            "status",
            "tracks",
            "detections",
            "score",
            "anchor",
            "appearance",
            "motion",
            "iou",
            "negative",
            "margin",
            "competition_margin",
            "crowded",
            "pending",
            "missed",
            "cx",
            "cy"
        ]

        diagnostic_path = (
            staging / "identity_diagnostics.csv"
        )

        with diagnostic_path.open(
            "w", newline="", encoding="utf-8"
        ) as diagnostic_file:

            writer = csv.DictWriter(
                diagnostic_file,
                fieldnames=diagnostic_fields
            )

            writer.writeheader()

            anchor_candidates = detect(first)

            for direction in (1, -1):

                previous = cv2.cvtColor(
                    first, cv2.COLOR_BGR2GRAY
                )

                engine = P36IdentityEngine(
                    first,
                    seed,
                    anchor_candidates,
                    reference
                )

                stop = (
                    count if direction == 1 else -1
                )

                last_status = None

                for idx in range(
                    anchor+direction,
                    stop,
                    direction
                ):

                    frame = read(idx)

                    gray = cv2.cvtColor(
                        frame, cv2.COLOR_BGR2GRAY
                    )

                    # Detect every frame to avoid
                    # flow-only identity transfers.

                    candidates = detect(frame)

                    chosen, info = engine.step(
                        frame,
                        candidates,
                        previous,
                        gray
                    )

                    if chosen is None:

                        mask = np.zeros(
                            (h, w), dtype=bool
                        )

                    else:

                        mask = chosen

                    info["frame"] = idx
                    info["direction"] = direction

                    writer.writerow(info)

                    if (
                        info["status"] != last_status
                        or idx % 15 == 0
                    ):

                        report(
                            f"SAM2: P36 frame={idx} "
                            f"status={info['status']} "
                            f"tracks={info['tracks']} "
                            f"score={info['score']:.3f} "
                            f"negative={info['negative']:.3f} "
                            f"margin={info['margin']:.3f} "
                            f"crowded={info['crowded']}"
                        )

                    last_status = info["status"]

                    if idx % 10 == 0:
                        diagnostic_file.flush()

                    save(idx, mask)

                    previous = gray

        # Preserve detailed diagnostics outside the
        # temporary worker directory.

        try:

            from datetime import datetime

            diagnostic_folder = (
                Path.home()
                / "Desktop"
                / "Aravola_Patch36_Diagnostics"
            )

            diagnostic_folder.mkdir(
                parents=True, exist_ok=True
            )

            stamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S_%f"
            )

            output_csv = diagnostic_folder / (
                Path(key[0]).stem
                + "_" + stamp + ".csv"
            )

            shutil.copyfile(
                diagnostic_path, output_csv
            )

            report(
                f"SAM2: P36 diagnostics saved "
                f"to {output_csv}"
            )

        except OSError as exc:

            report(
                f"SAM2: P36 desktop diagnostics "
                f"copy failed: {exc}"
            )

        if len(seen) != count:

            raise RuntimeError(
                f"Incomplete P36 tracking: "
                f"{len(seen)}/{count}"
            )


        # PATCH37: second-pass gap recovery.

        report(
            f"SAM2: P37 first pass complete; "
            f"hidden={missing}"
        )

        restored = p37_recover_gaps(
            masks,
            partial,
            count,
            read,
            detect,
            reference,
            staging,
            report
        )

        missing = max(
            0, missing - restored
        )

        report(
            f"SAM2: P37 final "
            f"frames={count} "
            f"restored={restored} "
            f"hidden={missing}"
        )


        # PATCH38: conservative partial occlusion pass.

        report(
            f"SAM2: P38 starting; hidden={missing}"
        )

        partial_restored = p38_recover_partial(
            masks,
            partial,
            count,
            read,
            detect,
            reference,
            staging,
            report
        )

        missing = max(
            0, missing - partial_restored
        )

        report(
            f"SAM2: P38 final frames={count} "
            f"restored={partial_restored} "
            f"hidden={missing}"
        )


        # PATCH39: local feature recovery.

        report(
            f"SAM2: P39 starting; hidden={missing}"
        )

        local_restored = p39_recover_local(
            masks,
            partial,
            count,
            read,
            detect,
            reference,
            staging,
            report
        )

        missing = max(0, missing - local_restored)

        report(
            f"SAM2: P39 final frames={count} "
            f"restored={local_restored} "
            f"hidden={missing}"
        )



        # PATCH40: SAM2 prompt-based recovery.

        report(
            f"SAM2: P40 starting; hidden={missing}"
        )

        sam_restored = p40_recover_sam(
            masks,
            partial,
            count,
            read,
            detect,
            reference,
            staging,
            report
        )

        # Recount masks directly so the final
        # result reflects actual saved files.

        missing = sum(
            not p37_read_mask(masks, idx).any()
            for idx in range(count)
        )

        report(
            f"SAM2: P40 final frames={count} "
            f"restored={sam_restored} "
            f"hidden={missing}"
        )


        # PATCH42: bidirectional SAM2 video memory.

        report(
            f"SAM2: P42 starting; hidden={missing}"
        )

        video_restored = p42_recover_video(
            masks,
            partial,
            count,
            read,
            reference,
            staging,
            report,
        )

        missing = sum(
            not p37_read_mask(masks, idx).any()
            for idx in range(count)
        )

        report(
            f"SAM2: P42 final frames={count} "
            f"restored={video_restored} "
            f"hidden={missing}"
        )


        # PATCH43: refine verified masks only after
        # all identity and recovery stages finish.

        p43_refined = p43_refine_sequence(
            key[0],
            masks,
            partial,
            count,
            staging,
            report
        )

        missing = sum(
            not p37_read_mask(masks, idx).any()
            for idx in range(count)
        )


        (staging/'complete.json').write_text(json.dumps({'count':count,'hidden':missing,'engine':'hybrid'}))
        if not dest.exists(): staging.rename(dest)
        return dest,count
    finally:
        cap.release()
        if staging.exists(): shutil.rmtree(staging)
