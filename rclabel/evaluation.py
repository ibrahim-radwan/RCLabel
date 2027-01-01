"""Scoring against the human annotation. This module, and no other step of the method, reads it.

An observation is a 2D detection with a score of at least 0.3 that is matched to an annotated object
of the same class (2D IoU above 0.5) and is not cut by the left or right image border.
"""
import collections

import numpy as np

from .constants import CLASSES, EVAL_SCORE, TYPICAL_SIZE
from .data.annotations import class_of
from .geometry import box_corners, iou_2d, rectangle_overlap, yaw_of

THRESHOLDS = (.5, 1., 2., 4.)
DISTANCES = ((0, 30), (30, 60), (60, 100), (100, 300))
METHOD = "RCLabel"
MIN_OBJECTS = 30


def match(cfg, detections, annotations):
    """{detection: annotation}. Greedy by 2D score, against the projected human boxes."""
    width, height = cfg.image_size
    by_image, out = collections.defaultdict(list), {}
    for i, d in enumerate(detections):
        if not d.background:
            by_image[d.key].append(i)
    for (token, _), rows in by_image.items():
        d = detections[rows[0]]
        objects, boxes = [], []
        for a in annotations.get(token, []):
            if class_of(a) is None:
                continue
            l, w, h = a["size"]
            grid = np.array([[x * l / 2, y * w / 2, z * h / 2] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
            c = (grid @ a["R"].T + a["center"] - d.origin) @ d.R
            c = c[c[:, 2] > .3]
            if len(c) < 4:
                continue
            q = c @ d.K.T
            u, v = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]
            objects.append(a)
            boxes.append((u.min(), v.min(), u.max(), v.max()))
        if not objects:
            continue
        boxes = np.clip(np.array(boxes), 0, [width, height, width, height])
        taken = set()
        for i in sorted(rows, key=lambda i: -detections[i].score):
            overlap = iou_2d(detections[i].box, boxes)
            for j in np.argsort(-overlap)[:3]:
                if overlap[j] > .5 and j not in taken:
                    taken.add(j)
                    a = objects[j]
                    out[i] = dict(a, label=class_of(a), yaw=yaw_of(a["R"]),
                                  distance=float(np.hypot(*(a["center"] - d.origin)[:2])))
                    break
    return out


def observations(detections, rows, truth):
    """The detections of ``rows`` that are evaluated."""
    return [i for i in rows if i in truth and truth[i]["label"] == detections[i].label
            and detections[i].score >= EVAL_SCORE and not (detections[i].truncated[0] or detections[i].truncated[2])]


def center_errors(rows, positions, truth):
    return np.array([np.hypot(*(np.asarray(positions[i])[:2] - truth[i]["center"][:2])) if i in positions else 99.
                     for i in rows])


def interval(difference, drives, rounds=10000, seed=0):
    """Mean difference in points and its 95% bootstrap interval. Recording drives are drawn with
    replacement, so all observations of a drive stay together."""
    d, (names, drive) = 100 * np.asarray(difference, float), np.unique(drives, return_inverse=True)
    total, count = np.bincount(drive, d), np.bincount(drive)
    drawn = np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1 / len(names)), rounds)
    return [float(d.mean())] + [float(v) for v in np.percentile(drawn @ total / (drawn @ count), [2.5, 97.5])]


def localization(detections, positions, truth, drive_of, by_distance=True):
    """Share of observations with a centre error below each threshold, for all methods.

    ``positions``: {method: {detection: (x, y)}} with the entry "RCLabel". ``drive_of``: {scene: drive}.
    """
    rows = observations(detections, positions[METHOD], truth)
    label = np.array([detections[i].label for i in rows])
    distance = np.array([truth[i]["distance"] for i in rows])
    drives = np.array([drive_of[detections[i].scene] for i in rows])
    errors = {m: center_errors(rows, p, truth) for m, p in positions.items()}
    out = {}
    for c in CLASSES:
        for lo, hi in ((0, 300),) + (DISTANCES if by_distance else ()):
            w = (label == c) & (distance >= lo) & (distance < hi)
            if w.sum() < MIN_OBJECTS:
                continue
            table = {}
            for m, e in errors.items():
                table[m] = dict(share=[float(100 * np.mean(e[w] < t)) for t in THRESHOLDS])
                if m != METHOD:
                    gain = (errors[METHOD][w] < 1).astype(float) - (e[w] < 1)
                    table[m]["lead"] = interval(gain, drives[w])
            out[f"{c} {lo}-{hi} m" if hi < 300 or lo else c] = dict(n=int(w.sum()), drives=len(set(drives[w])), methods=table)
    return out


def boxes(detections, labels, truth, positions=None):
    """Shares of boxes above a BEV and a 3D IoU. Other methods return only a position; they receive the
    typical length and width, and the heading, lower side and height of RCLabel."""
    rows, out = observations(detections, labels, truth), {}
    for c in CLASSES:
        of_class = [i for i in rows if detections[i].label == c]
        if len(of_class) < MIN_OBJECTS:
            continue
        methods = {METHOD: {i: labels[i].center for i in of_class}}
        methods.update({m: p for m, p in (positions or {}).items() if m != METHOD})
        out[c] = {}
        for m, p in methods.items():
            bev, vol, axis, back = [], [], [], []
            for i in of_class:
                a, v = truth[i], labels[i]
                size, height = v.size if m == METHOD else TYPICAL_SIZE[c][:2], v.height
                center = np.asarray(p.get(i, (1e6, 1e6)))[:2]
                l, w, h = a["size"]
                common = rectangle_overlap(center - a["center"][:2], size, v.yaw, (l, w), a["yaw"])
                low, high = a["center"][2] - h / 2, a["center"][2] + h / 2
                tall = max(0, min(v.bottom + height, high) - max(v.bottom, low))
                bev.append(common / (size[0] * size[1] + l * w - common))
                vol.append(common * tall / (size[0] * size[1] * height + l * w * h - common * tall))
                e = abs((v.yaw - a["yaw"] + np.pi) % (2 * np.pi) - np.pi)
                axis.append(min(e, np.pi - e) < np.radians(10))
                back.append(e > np.pi / 2)
            out[c][m] = {"bev": [float(100 * np.mean(np.array(bev) > t)) for t in (.3, .5, .7)],
                         "3d": [float(100 * np.mean(np.array(vol) > t)) for t in (.3, .5, .7)]}
            if m == METHOD:
                out[c][m].update(axis_10deg=float(100 * np.mean(axis)), reversed=float(100 * np.mean(back)))
    return out


# ---- missed objects counted ------------------------------------------------------------------------
def visible_objects(cfg, frames, images, annotations):
    """Annotated objects whose centre lies in or near each image: {(frame, camera): [object]}."""
    width, height = cfg.image_size
    by_token, out = {f.token: f for f in frames}, {}
    for token, camera in images:
        scan = by_token[token].cameras[camera]
        R, origin, found = scan.pose.R, scan.pose.origin, []
        for a in annotations.get(token, []):
            z = (a["center"] - origin) @ R
            if z[2] < .5:
                continue
            u = (z @ scan.K.T)[:2] / z[2]
            if not (-60 <= u[0] < width + 60 and -60 <= u[1] < height + 60):
                continue
            inside = 0 <= u[0] < width and 0 <= u[1] < height
            distance = float(np.hypot(*(a["center"] - origin)[:2]))
            count = distance <= 75 and a["visibility"] >= 2 and a["lidar_points"] > 0 and inside
            found.append((class_of(a) or "other", a["center"][:2], bool(count)))
        out[token, camera] = found, origin[:2]
    return out


def objects_found(output, objects, name, threshold=1., max_distance=75.):
    """Recall and precision of a complete label set. Labels on objects that do not count (hardly
    visible or far) are neither correct nor wrong. ``output``: {image: [(class, xy, score)]}."""
    count = correct = wrong = 0
    for key, (truth, origin) in objects.items():
        truth = [t for t in truth if t[0] == name]
        count += sum(t[2] for t in truth)
        used = set()
        for _, p, _ in sorted((o for o in output.get(key, []) if o[0] == name), key=lambda o: -o[2]):
            if np.hypot(*(p - origin)) > max_distance:
                continue
            e = [np.hypot(*(p - t[1])) if j not in used else 9e9 for j, t in enumerate(truth)]
            near = [j for j in np.argsort(e) if e[j] < threshold]
            counted = [j for j in near if truth[j][2]]
            if counted:
                used.add(counted[0])
                correct += 1
            elif near:
                used.add(near[0])
            else:
                wrong += 1
    return dict(n=count, recall=100 * correct / max(count, 1), precision=100 * correct / max(correct + wrong, 1))


def corners(label):
    """Eight corners of a label box in the world, for drawing."""
    l, w = label.size
    return box_corners((*label.center, label.bottom + label.height / 2), (l, w, label.height), label.yaw)
