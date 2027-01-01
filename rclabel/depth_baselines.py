"""Two published ideas that place objects with the depth map, applied to the same inputs as RCLabel.

``monosowa``: label generation of MonoSOWA (ICCV 2025). Objects are tracked in the world, depth points of
stationary objects are merged over time, and a box of typical size is fitted to them.
``polynomial``: the principle of POLAR (CVPR 2026). A polynomial per image maps the predicted depth to the
radar range. The polynomial is fitted directly to the radar points; the network of POLAR needs LiDAR depth for
its training and is not used.
"""
import collections

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .baselines import ObjectView
from .constants import MAX_LINK_SECONDS, TYPICAL_SIZE
from .parallel import processes

MAX_POINTS = 300               # depth points per object in the template fit
SIDEWAYS = np.arange(-2, 2.01, .1)
ALONG = np.arange(-1, 3.01, .1)


def depth_points(d, samples):
    """Depth samples of one object as points in the world (x, y)."""
    s = samples.astype(float)
    return ((np.c_[s[:, :2], np.ones(len(s))] @ np.linalg.inv(d.K).T * s[:, 2:3]) @ d.R.T + d.origin)[:, :2]


# MonoSOWA ------------------------------------------------------------------------------------------------------------
def link(detections, position, gate=10.):
    """Tracks per scene, camera and class: nearest neighbour with constant velocity, at most ``gate`` metres."""
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for i in position:
        d = detections[i]
        groups[d.scene, d.camera, d.label][d.time].append(i)
    tracks = []
    for frames in groups.values():
        active = []
        for time in sorted(frames):
            now = frames[time]
            active = [t for t in active if (time - t["time"]) / 1e6 < MAX_LINK_SECONDS]
            used = set()
            if active:
                ahead = np.array([t["p"] + t["v"] * (time - t["time"]) / 1e6 for t in active])
                cost = np.linalg.norm(ahead[:, None] - np.array([position[i] for i in now])[None], axis=2)
                for a, b in zip(*linear_sum_assignment(np.minimum(cost, gate))):
                    if cost[a, b] < gate:
                        t, i = active[a], now[b]
                        v = (position[i] - t["p"]) / ((time - t["time"]) / 1e6)
                        t.update(p=position[i], v=v if len(t["members"]) < 2 else .5 * t["v"] + .5 * v, time=time)
                        t["members"].append(i)
                        used.add(b)
            for b, i in enumerate(now):
                if b not in used:
                    active.append(dict(p=position[i], v=np.zeros(2), time=time, members=[i]))
                    tracks.append(active[-1])
    return [t["members"] for t in tracks]


def _is_moving(path):
    step = np.diff(path, axis=0)
    return (len(path) > 2 and np.hypot(*(path[-1] - path[0])) > 5.
            and max(abs(step.mean(0)) / (step.std(0) + 1e-6)) > .2)


def _template(length, width, yaw, ray):
    """Points every 0.2 m on the sides of the box that face the camera."""
    c, s = np.cos(yaw), np.sin(yaw)
    front, left, sides = np.array([c, s]), np.array([-s, c]), []
    for normal, edge, offset, extent in ((front, left, length / 2, width), (-front, left, length / 2, width),
                                         (left, front, width / 2, length), (-left, front, width / 2, length)):
        if normal @ ray < -.09:
            sides.append(normal * offset + np.linspace(-extent / 2, extent / 2, max(3, int(extent / .2)))[:, None] * edge)
    return np.concatenate(sides)


def _heading(points):
    """Direction in which most points are close to an edge of the rectangle."""
    def edge(c):
        lo, hi = np.percentile(c, [10, 90])
        return 1 / (1 + np.exp(-10 * np.minimum(abs(c - lo), abs(hi - c))))
    angles = np.radians(np.arange(0, 90, 2.))
    loss = [np.minimum(edge(points @ [np.cos(t), np.sin(t)]), edge(points @ [-np.sin(t), np.cos(t)])).sum() for t in angles]
    return angles[int(np.argmin(loss))]


def _fit(points, start, size, yaws, ray, limit, moving):
    """Position with the largest share of points near the template and of the template near points."""
    aside, along = np.array([-ray[1], ray[0]]), ALONG + (1. if moving else 0.)
    grid = start + along[:, None, None] * ray + SIDEWAYS[None, :, None] * aside
    shape, best, tree = grid.shape[:2], (-1, start), cKDTree(points)
    for yaw in yaws:
        t = _template(*size, yaw, ray)
        a = tree.query((grid[:, :, None] + t).reshape(-1, 2), distance_upper_bound=limit)[0] < limit
        b = cKDTree(t).query((points[None, None] - grid[:, :, None]).reshape(-1, 2), distance_upper_bound=limit)[0] < limit
        score = a.reshape(*shape, -1).mean(-1) + b.reshape(*shape, -1).mean(-1)
        k = np.unravel_index(score.argmax(), shape)
        if score[k] > best[0]:
            best = score[k], grid[k]
    return best[1]


def _track(job):
    """Positions of all observations of one track."""
    label, members, times, origins, clouds, window, limit, wanted = job
    rng, out = np.random.default_rng(0), {}
    path = np.array([np.median(c, 0) for c in clouds])
    moving, size = _is_moving(path), TYPICAL_SIZE[label][:2]
    for n, i in enumerate(members):
        if i not in wanted:
            continue
        ray = path[n] - origins[n]
        ray = ray / np.hypot(*ray)
        points = clouds[n] if moving else np.concatenate([c for c, t in zip(clouds, times) if abs(t - times[n]) <= window])
        if len(points) > MAX_POINTS:
            points = points[rng.permutation(len(points))[:MAX_POINTS]]
        step = path[min(n + 1, len(path) - 1)] - path[max(n - 1, 0)]
        if moving and np.hypot(*step) > 3.:
            yaws = [np.arctan2(step[1], step[0])]
        elif moving:
            yaws = np.radians(np.arange(0, 180, 9.))
        else:
            yaw = _heading(points)
            yaws = [yaw, yaw + np.pi / 2]
        out[i] = _fit(points, np.median(points, 0), size, yaws, ray, limit, moving)
    return out


def monosowa(detections, depth, settings, wanted, workers=8):
    """{detection: position} for ``wanted``. ``settings``: {class: {window: seconds, limit: metres}}.

    ``depth`` must cover all key frames of the video; with gaps longer than ``MAX_LINK_SECONDS`` nothing is linked.
    """
    points = {i: depth_points(detections[i], v[0]) for i, v in depth.items() if not detections[i].background}
    jobs = []
    for members in link(detections, {i: np.median(p, 0) for i, p in points.items()}):
        d = [detections[i] for i in members]
        chosen = set(members) & wanted
        if d[0].label in settings and chosen:
            jobs.append((d[0].label, members, [x.time / 1e6 for x in d], [x.origin[:2] for x in d],
                         [points[i] for i in members], settings[d[0].label]["window"], settings[d[0].label]["limit"], chosen))
    out = {}
    with processes(workers) as pool:
        for part in pool.map(_track, jobs, chunksize=8):
            out.update(part)
    return out


# Polynomial of the depth ---------------------------------------------------------------------------------------------
def fit_polynomial(predicted, measured, degree):
    """Coefficients in units of 50 m, robust least squares on the relative error; None if there are too few pairs."""
    if len(predicted) < 3:
        return None
    degree = min(degree, len(np.unique(predicted.round(1))) // 3)
    A = np.stack([(predicted / 50) ** e for e in (range(degree + 1) if degree else (1,))], 1)
    weight, c = 1 / predicted, None
    for _ in range(15):
        c = np.linalg.lstsq(A * weight[:, None], measured / 50 * weight, rcond=None)[0]
        weight = 1 / predicted / np.sqrt(1 + ((A @ c * 50 - measured) / predicted / .05) ** 2)
    return c


def correction(c, z):
    """Factor of the predicted depth ``z``, limited to 0.5-2."""
    if c is None:
        return 1.
    powers = range(len(c)) if len(c) > 1 else (1,)
    return float(np.clip(sum(k * (z / 50) ** e for k, e in zip(c, powers)) * 50 / z, .5, 2.))


def _polynomial_image(job):
    rows, points, degrees = job
    predicted, measured, views = [], [], []
    for i, d, samples, mask in rows:
        o, s = ObjectView(d, points, samples, mask), samples.astype(float)
        views.append((i, o))
        on = np.where(o.on_mask)[0]
        if len(on):                                        # radar point and the nearest depth sample in the image
            gap, k = cKDTree(s[:, :2]).query(np.c_[o.u[on], o.v[on]])
            ok = (gap < 12) & (abs(np.log(o.z[on] / s[k, 2])) < .7)
            predicted += s[k[ok], 2].tolist()
            measured += o.z[on][ok].tolist()
    c = {n: fit_polynomial(np.array(predicted), np.array(measured), n) for n in set(degrees.values())}
    return {i: o.at(o.distance * correction(c[degrees[o.label]], float(np.median(o.depth))) + o.half, o.azimuth)
            for i, o in views if o.label in degrees}


def polynomial(detections, depth, cloud, settings, workers=8):
    """{detection: position}. ``settings``: {class: {degree: 1-3}}."""
    images = collections.defaultdict(list)
    for i, v in depth.items():
        if not detections[i].background:
            images[detections[i].key].append((i, detections[i], *v))
    degrees, out = {c: s["degree"] for c, s in settings.items()}, {}
    with processes(workers) as pool:
        for part in pool.map(_polynomial_image, ((v, cloud[k[0]], degrees) for k, v in images.items()), chunksize=4):
            out.update(part)
    return out
