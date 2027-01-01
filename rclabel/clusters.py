"""Radar clusters of every 2D box.

The search region of an object is its 2D box, enlarged to at least +-1.5 degrees. The points in it
are grouped by range, strongest group first. Each cluster is described by eight measurements:

0  log height that the 2D box would have at this range        4  share of moving points
1  log share of the cluster in the total weight               5  log range relative to the mean range
2  log number of points                                       6  mean height of the points
3  log lateral spread                                         7  height above the road at the lower box edge

For training, every box is also moved to an empty place of the same image (``background``).
"""

import numpy as np

from .constants import MAX_CLUSTERS, SURFACE_TO_CENTER
from .data.radar import frame_points
from .geometry import project
from .perception.detection2d import to_objects
from .parallel import processes
from .types import Cluster, Detection

RANGE_WINDOW = 1.0          # half width of a group in range (metres)
NEXT_GROUP = 1.5            # distance of the next group (metres)
MIN_REGION = np.radians(1.5)
EDGE_SOFTNESS = np.radians(1.0)
MOVING = 0.7                # m/s


def _search_region(box, K):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    margin = .1 * w * (w > 40)
    inner = x0 + margin, x1 - margin
    side = K[0, 0] * np.tan(MIN_REGION / 1.5) * 1.5
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    region = (min(inner[0], cx - side), max(inner[1], cx + side),
              min(y0 - .1 * h, cy - side), max(y1 + .05 * h, cy + side))
    return inner, region


def _clusters(box, label, K, R, u, v, local, points, origin, frame_R, frame_t):
    """Up to 20 clusters. ``local``: points in the vehicle frame, ``origin``: camera in that frame."""
    x0, y0, x1, y1 = box
    inner, (u0, u1, v0, v1) = _search_region(box, K)
    inside = (u > u0) & (u < u1) & (v > v0) & (v < v1)
    if not inside.any():
        return []
    px = K[0, 0] * np.tan(EDGE_SOFTNESS)
    outside = np.exp(-.5 * (np.maximum(np.maximum(inner[0] - u, u - inner[1]), 0) / px) ** 2)[inside]
    q, p = local[inside], points[inside]
    foot = (R @ np.linalg.inv(K) @ np.array([(x0 + x1) / 2, y1, 1.])) @ frame_R
    foot = foot / np.hypot(*foot[:2])
    d = q[:, :2] - origin[:2]
    rng = np.hypot(*d.T)
    weight = 10 ** (np.clip(p[:, 4] - p[:, 4].max(), -20, 0) / 20) * outside
    free = np.ones(len(q), bool)
    near = abs(rng[:, None] - rng[None]) < RANGE_WINDOW
    out = []
    for _ in range(MAX_CLUSTERS):
        if not free.any():
            break
        strength = np.where(free, (near * (weight * free)[None]).sum(1), -1)
        middle = rng[int(strength.argmax())]
        m = free & (abs(rng - middle) < RANGE_WINDOW)
        mean = np.average(q[m], axis=0, weights=weight[m])
        surface = np.average(rng[m], weights=weight[m])
        center = surface + SURFACE_TO_CENTER[label]
        azimuth = np.arctan2(mean[1] - origin[1], mean[0] - origin[0])
        spread = np.std(np.arctan2(d[m, 1], d[m, 0])) * center
        features = np.array([
            np.log((y1 - y0) * center / K[1, 1]), np.log(strength.max() / weight.sum() + 1e-3), np.log(m.sum()),
            np.log(spread + .05), float(np.mean(abs(p[m, 3]) > MOVING)),
            np.log(center) - np.log(np.average(rng, weights=weight)), mean[2], origin[2] + foot[2] * surface])
        xy = origin[:2] + center * np.array([np.cos(azimuth), np.sin(azimuth)])
        out.append(Cluster(features, float(surface), float(np.average(p[m, 3], weights=weight[m])),
                           (frame_R @ np.r_[xy, 0.] + frame_t)[:2], p[m].astype(np.float32)))
        free &= abs(rng - middle) >= NEXT_GROUP
    return out


def _empty_place(box, others, width, rng):
    w = box[2] - box[0]
    for _ in range(15):
        x = rng.uniform(2, width - 2 - w) if w < width - 10 else -1
        if x > 0 and all(x + w < b[0] - 10 or x > b[2] + 10 for _, b, _ in others):
            return x, box[1], x + w, box[3]
    return None


def frame_detections(cfg, frame, boxes, short=False):
    """Detections of all cameras of a frame, and the radar points of the frame."""
    width, height = cfg.image_size
    rng = np.random.default_rng(int(frame.token[:8], 16))
    points = frame_points(cfg, frame, short)
    frame_R, frame_t = frame.reference.pose.vehicle_R, frame.reference.pose.vehicle_t
    local = (points[:, :3] - frame_t) @ frame_R
    out = []
    for camera, found in boxes.items():
        scan = frame.cameras[camera]
        pose, K = scan.pose, scan.K
        R, origin = pose.R, pose.origin
        origin_local = (origin - frame_t) @ frame_R
        u, v, _ = project(points, K, R, origin)
        objects = to_objects(found)
        for background in (False, True):
            for i, (label, box, score) in enumerate(objects):
                edges = tuple(map(bool, (box[0] < 3, box[1] < 3, box[2] > width - 3, box[3] > height - 3)))
                if background:
                    box = _empty_place(box, objects, width, rng)
                    if box is None:
                        continue
                c = _clusters(box, label, K, R, u, v, local, points, origin_local, frame_R, frame_t)
                out.append(Detection(
                    frame.scene, frame.token, camera, i, label, score, np.array(box), scan.time,
                    (frame_R @ np.r_[origin_local[:2], 0.] + frame_t)[:2], edges, c, background, K, R, origin,
                    pose.vehicle_R[:, 0], pose.vehicle_t - origin, pose.vehicle_R[:, 2]))
    return out, points


def _job(args):
    return frame_detections(*args)


def extract(cfg, frames, boxes, short=False, workers=8):
    """All detections, and {frame token: radar points}. ``boxes``: output of ``detection2d.detect``."""
    per_frame = {f.token: {} for f in frames}
    for (token, camera), b in boxes.items():
        per_frame[token][camera] = b
    jobs = [(cfg, f, per_frame[f.token], short) for f in frames if per_frame[f.token]]
    detections, cloud = [], {}
    with processes(workers) as pool:
        for job, (found, points) in zip(jobs, pool.map(_job, jobs, chunksize=20)):
            detections += found
            cloud[job[1].token] = points
    return detections, cloud
