"""Labels for objects that the 2D detector missed in a frame.

The track of the object (also from another camera) predicts its pose; radar points on the predicted
near side correct the range. Used where every annotated object counts.
"""
import collections

import numpy as np

from .geometry import project

MAX_AGE = 1.6                     # seconds between the frame and the nearest observation


def _near_side_residuals(points, origin, center, yaw, size, velocity, margin):
    """Measured range minus range of the predicted near side, for points that move like the object."""
    if points is None or not len(points):
        return np.zeros(0)
    points = points[np.hypot(points[:, 0] - center[0], points[:, 1] - center[1]) < size[0] / 2 + margin]
    if not len(points):
        return np.zeros(0)
    c, s = np.cos(yaw), np.sin(yaw)
    ray = points[:, :2] - origin
    distance = np.hypot(*ray.T)
    ray = ray / distance[:, None]
    o = origin - center
    along = np.array([[c, s], [-s, c]])
    start, direction = along @ o, ray @ along.T + 1e-9
    half = np.array(size) / 2 + .3
    t = np.stack([(-half - start) / direction, (half - start) / direction])
    enter, leave = t.min(0).max(1), t.max(0).min(1)
    residual = distance - enter
    same_speed = abs(points[:, 3] - ray @ velocity) < 1.5
    return residual[(leave > enter) & same_speed & (residual > -margin) & (residual < margin + 1.5)]


def _pose(track, t):
    """Predicted (centre, yaw, size, velocity, age, kind) of a track at time t."""
    time = np.array([v[0] for v in track])
    j = int(np.searchsorted(time, t))
    if 0 < j < len(time) and time[j] - time[j - 1] <= MAX_AGE:
        a, b = track[j - 1], track[j]
        w = (t - a[0]) / (b[0] - a[0])
        velocity = (b[2] - a[2]) / (b[0] - a[0])
        return (1 - w) * a[2] + w * b[2], (a if w < .5 else b)[3], a[4], velocity, min(t - a[0], b[0] - t), "between"
    before = j and (j == len(time) or t - time[j - 1] < time[j] - t)
    window = track[max(0, j - 5):j] if before else track[j:j + 5]
    end = window[-1] if window[-1][0] < t else window[0]
    age = abs(t - end[0])
    if age > MAX_AGE:
        return None
    if len(window) < 2:
        return end[2], end[3], end[4], None, age, "single"
    x = np.array([v[0] for v in window])
    p = np.array([v[2] for v in window])
    velocity = ((x - x.mean())[:, None] * (p - p.mean(0))).sum(0) / ((x - x.mean()) ** 2).sum()
    return p.mean(0) + velocity * (t - x.mean()), end[3], end[4], velocity, age, "outside"


class Recovery:
    def __init__(self, detections, cloud, fits):
        self.d, self.cloud = detections, cloud
        with_motion, first = fits[1].index(), fits[0]
        self.tracks = collections.defaultdict(list)
        for j, (i, t) in enumerate(zip(first.rows, first.track)):
            if i in with_motion:
                center = np.mean([first.center[j], fits[1].center[with_motion[i]]], 0)
                self.tracks[t].append((detections[i].time / 1e6, i, center, first.yaw[j], first.size[j], first.bottom[j]))
        self.track_of = dict(zip(first.rows, first.track))
        self.viewpoint, self.time, self.scene = {}, {}, {}
        for d in detections:
            if not d.background:
                self.viewpoint.setdefault(d.token, d.origin[:2])
            self.time[d.token], self.scene[d.token] = d.time / 1e6, d.scene
        self._learn_offsets()

    def _learn_offsets(self):
        """Typical distance of the points from the near side, per class and per track."""
        by_class, self.by_track = collections.defaultdict(list), collections.defaultdict(list)
        for t, v in self.tracks.items():
            v.sort(key=lambda o: o[0])
            for j in range(1, len(v) - 1, 2):
                velocity = (v[j + 1][2] - v[j - 1][2]) / max(v[j + 1][0] - v[j - 1][0], .1)
                token = self.d[v[j][1]].token
                r = _near_side_residuals(self.cloud.get(token), self.viewpoint[token], v[j][2], v[j][3], v[j][4][:2], velocity, 2.)
                if len(r):
                    by_class[self.d[v[0][1]].label].append(np.median(r))
                    self.by_track[t].append(np.median(r))
        self.offset = {c: (float(np.median(v)), 1.48 * float(np.median(abs(np.array(v) - np.median(v)))))
                       for c, v in by_class.items()}

    def _doppler_velocity(self, track, t):
        o = min(track, key=lambda v: abs(v[0] - t))
        token = self.d[o[1]].token
        points, origin = self.cloud.get(token), self.viewpoint.get(token)
        if points is None or origin is None:
            return None
        ray = (o[2] - origin) / np.hypot(*(o[2] - origin))
        axis = np.array([np.cos(o[3]), np.sin(o[3])])
        near = np.hypot(points[:, 0] - o[2][0], points[:, 1] - o[2][1]) < 2.5
        along = float(axis @ ray)
        return np.median(points[near, 3]) / along * axis if near.sum() > 1 and abs(along) > .5 else None

    def candidates(self, cfg, images):
        """{image: [(class, centre, score, age)]}. ``images``: {(frame, camera): Scan}."""
        out, by_scene, present = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(set)
        for i, t in self.track_of.items():
            present[self.d[i].key].add(t)
        for key in images:
            if key[0] in self.scene:
                by_scene[self.scene[key[0]]].append(key)
        for t, track in self.tracks.items():
            first = self.d[track[0][1]]
            if first.label not in self.offset:
                continue
            score, time = max(self.d[o[1]].score for o in track), np.array([o[0] for o in track])
            predictions = {}                     # the same for all cameras of a frame
            for key in by_scene[first.scene]:
                now = self.time[key[0]]
                if t in present[key] or abs(time - now).min() > MAX_AGE:
                    continue
                if key[0] not in predictions:
                    predictions[key[0]] = self._predict(track, t, key[0], now, first.label)
                o = predictions[key[0]]
                if o is None:
                    continue
                center, age, seen, kind = o
                same_moment = age < .02 and key[1] != first.camera       # seen now by another camera
                if kind != "between" and not seen and not same_moment:
                    continue                                 # beyond the ends of a track the radar must confirm
                scan = images[key]
                z = np.r_[center, track[0][5] + first.origin[2] + .7]
                u, v, depth = project(z[None], scan.K, scan.pose.R, scan.pose.origin)
                if depth[0] < 1 or not (0 <= u[0] < cfg.image_size[0] and 0 <= v[0] < cfg.image_size[1]):
                    continue
                out[key].append((first.label, center, .5 * score * np.exp(-age), age))
        return out

    def _predict(self, track, t, token, now, name):
        pose = _pose(track, now)
        if pose is None:
            return None
        center, yaw, size, velocity, age, kind = pose
        origin = self.viewpoint[token]
        if velocity is None:
            velocity = self._doppler_velocity(track, now)
            velocity = np.zeros(2) if velocity is None else velocity
        if kind != "between":
            o = min(track, key=lambda v: abs(v[0] - now))
            center = o[2] + velocity * (now - o[0])
        ray, margin = (center - origin) / np.hypot(*(center - origin)), 1.5 + 1.5 * age
        r = _near_side_residuals(self.cloud.get(token), origin, center, yaw, size[:2], velocity, margin)
        offset, spread = self.offset[name]
        own = self.by_track.get(t, [])
        offset = (offset + np.sum(own)) / (1 + len(own))
        spread, predicted = max(spread / (1 + len(own)) ** .5, .25), .5 + age
        if len(r):
            step = np.clip(np.median(r) - offset, -margin, margin)
            center = center + ray * step * predicted ** 2 / (predicted ** 2 + spread ** 2)
        return center, age, len(r) > 0, kind


def add_missed(labels, candidates):
    """Adds candidates that are not close to an existing label. Both are {image: [(class, xy, score)]}."""
    out, count = {k: list(v) for k, v in labels.items()}, 0
    for key, found in candidates.items():
        have = out.setdefault(key, [])
        for name, center, score, _ in sorted(found, key=lambda c: c[3]):
            if any(np.hypot(*(o[1] - center)) < (4 if name == "Truck" else 2) for o in have):
                continue
            have.append((name, center, score))
            count += 1
    return out, count
