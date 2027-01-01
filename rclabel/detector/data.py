"""Views (one image, the radar points in front of it) and the label sets used for training."""
import math
import pickle
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from ..constants import CLASS_INDEX
from ..data.annotations import class_of
from ..data.radar import read_truckscenes
from ..geometry import yaw_of
from .model import CELL, CELLS, IMAGE
from ..parallel import processes

SCALE, CROP = .42, (64, 90)                 # image scale, left and upper border of the crop
REACH = CELLS * CELL


@dataclass
class View:
    """The map frame has its origin below the camera, x ahead of the camera and z upwards."""
    scene: str
    token: str
    camera: str
    K: np.ndarray                           # of the scaled and cropped image
    K_full: np.ndarray
    E: np.ndarray                           # camera -> map
    axes: np.ndarray                        # columns: axes of the map in the world
    origin: np.ndarray
    points: np.ndarray                      # x, y, z, strength, radial speed, compensated radial speed
    objects: list                           # human boxes, for scoring and for the human reference

    @property
    def yaw(self):
        return yaw_of(self.axes)

    def to_map(self, x):
        return (np.asarray(x) - self.origin) @ self.axes


def _radar(cfg, frame):
    parts = []
    for scan in frame.radars.values():
        try:
            p = read_truckscenes(cfg.path(scan.file))
        except FileNotFoundError:
            continue
        pose = scan.pose
        ray = p[:, :3] / np.maximum(np.linalg.norm(p[:, :3], axis=1, keepdims=True), 1e-3)
        raw = (p[:, 3:6] * ray).sum(1)
        world = (p[:, :3] @ pose.mount_R.T + pose.mount_t) @ pose.vehicle_R.T + pose.vehicle_t
        parts.append(np.c_[world, p[:, 6], raw, raw + ray @ ((frame.velocity @ pose.vehicle_R) @ pose.mount_R)])
    points = np.concatenate(parts)
    return points[np.isfinite(points).all(1)]


def _objects(cfg, view, scan, annotations):
    out = []
    for a in annotations:
        name, z = class_of(a), (a["center"] - scan.pose.origin) @ scan.pose.R
        if name is None or z[2] < .5:
            continue
        u, v = (z @ scan.K.T)[:2] / z[2]
        l, w, h = a["size"]
        out.append(dict(label=name, box=(*view.to_map(a["center"]), l, w, h, yaw_of(a["R"]) - view.yaw),
                        visible=a["visibility"] >= 2, inside=0 <= u < cfg.image_size[0] and 0 <= v < cfg.image_size[1]))
    return out


def _views_of_frame(cfg, job):
    import cv2
    cv2.setNumThreads(1)
    frame, cameras, annotations = job
    radar, out = _radar(cfg, frame), []
    R0, t0 = frame.reference.pose.vehicle_R, frame.reference.pose.vehicle_t
    for camera in cameras:
        scan = frame.cameras[camera]
        R, position = scan.pose.R, scan.pose.origin
        left, top = CROP
        image = cv2.resize(cv2.imread(cfg.path(scan.file)), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        image = image[top:top + IMAGE[0], left:left + IMAGE[1]]
        K = scan.K.copy()
        K[:2] *= SCALE
        K[0, 2] -= left
        K[1, 2] -= top
        ahead = R0.T @ R[:, 2]
        c, s = ahead[:2] / np.hypot(*ahead[:2])
        axes = R0 @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        origin = t0 + R0 @ np.array([*(R0.T @ (position - t0))[:2], 0.])
        E = np.eye(4)
        E[:3, :3], E[:3, 3] = axes.T @ R, (position - origin) @ axes
        p = np.c_[(radar[:, :3] - origin) @ axes, radar[:, 3:]]
        p = p[(p[:, 0] > 0) & (p[:, 0] < REACH) & (abs(p[:, 1]) < REACH / 2)].astype(np.float32)
        view = View(frame.scene, frame.token, camera, K, scan.K, E, axes, origin, p, [])
        view.objects = _objects(cfg, view, scan, annotations)
        out.append((view, image))
    return out


def create_views(run, annotations, every=1, workers=8):
    """Views of the labeled images of a run; ``every``: use every n-th image."""
    if run.cfg.dataset != "truckscenes":
        raise ValueError("the detector experiment uses MAN TruckScenes")
    cameras = defaultdict(list)
    for token, camera, _ in run.image_files(True)[::every]:
        cameras[token].append(camera)
    jobs = [(f, cameras[f.token], annotations.get(f.token, [])) for f in run.frames if f.token in cameras]
    with processes(workers) as pool:
        found = [x for r in pool.map(partial(_views_of_frame, run.cfg), jobs, chunksize=4) for x in r]
    return [v for v, _ in found], np.stack([i for _, i in found])


def save_views(folder, views, images):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "images.npy", images)
    with open(folder / "views.pkl", "wb") as f:
        pickle.dump(views, f, protocol=4)


def load_views(folder):
    with open(Path(folder) / "views.pkl", "rb") as f:
        return pickle.load(f), np.load(Path(folder) / "images.npy", mmap_mode="r")


# ---- label sets --------------------------------------------------------------------------------------
def _sector(view, box):
    """Directions covered by a 2D box; the loss ignores them if the detection has no 3D label."""
    K, R = view.K_full, view.E[:3, :3]
    rays = [R @ np.array([(u - K[0, 2]) / K[0, 0], 0, 1]) for u in (box[0], box[2])]
    a = [math.atan2(r[1], r[0]) for r in rays]
    return min(a) - .01, max(a) + .01


def generated_labels(run, views):
    """{image: (boxes, ignored sectors)} from RCLabel. No human label is read."""
    rows, labels, out = defaultdict(list), run.labels, {}
    for i, d in enumerate(run.detections):
        if not d.background:
            rows[d.key].append(i)
    for view in views:
        boxes, ignored = [], []
        for i in rows[view.token, view.camera]:
            d = run.detections[i]
            if d.score < .3 or any(d.truncated) or i not in labels:
                ignored.append(_sector(view, d.box))
                continue
            v = labels[i]
            center = view.to_map((*v.center, v.bottom + v.height / 2))
            boxes.append((CLASS_INDEX[d.label], *center, *v.size, v.height, v.yaw - view.yaw))
        out[view.token, view.camera] = boxes, ignored
    return out


def human_labels(views):
    """All human boxes that are at least 40 % visible; the sectors of the others are ignored."""
    out = {}
    for view in views:
        boxes, ignored = [], []
        for o in view.objects:
            x, y = o["box"][:2]
            if o["inside"] and o["visible"]:
                boxes.append((CLASS_INDEX[o["label"]], *o["box"]))
            elif o["inside"]:
                azimuth, width = math.atan2(y, x), 1.2 / max(math.hypot(x, y), 1)
                ignored.append((azimuth - width, azimuth + width))
        out[view.token, view.camera] = boxes, ignored
    return out


def label_set(views, share, generated=None, seed=10):
    """Human labels for a share of the scenes; ``generated`` labels for the other scenes, if given."""
    scenes = sorted({v.scene for v in views})
    chosen = set(np.random.default_rng(seed).permutation(scenes)[:round(share * len(scenes))].tolist())
    human = human_labels([v for v in views if v.scene in chosen])
    return human if generated is None else {**generated, **human}
