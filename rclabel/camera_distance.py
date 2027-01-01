"""Camera distance of every detection from three estimates, without labels.

The estimates are the depth map, the height of the 2D box and the contact point with the road. The
error of each one follows from the disagreement of the pairs (three-cornered hat).
"""
import numpy as np

from .constants import CLASSES, SURFACE_TO_CENTER, TYPICAL_SIZE

MIN_COUNT = 60                      # detections needed to estimate the errors of a class
DEFAULT_ERROR = (.09, .12, .25)
MIN_ERROR = .04
ROBUST_STEPS = 5


def _spread(values):
    return 1.48 * np.median(abs(values - np.median(values)))


def estimates(detections, depth):
    """{class: (rows, (n, 3) horizontal distances to the object centre)}; missing estimates are nan."""
    out = {c: ([], []) for c in CLASSES}
    for i, (samples, _) in depth.items():
        d = detections[i]
        K_inv, vehicle = np.linalg.inv(d.K), d.label in ("Car", "Truck")
        half = SURFACE_TO_CENTER[d.label]
        x0, y0, x1, y1 = d.box
        s = samples.astype(float)
        points = (np.c_[s[:, :2], np.ones(len(s))] @ K_inv.T * s[:, 2:3]) @ d.R.T
        from_depth = np.median(np.hypot(*points[:, :2].T)) + half
        ray = d.R @ K_inv @ np.array([(x0 + x1) / 2, (y0 + y1) / 2, 1.])
        from_height = d.K[1, 1] * TYPICAL_SIZE[d.label][2] / (y1 - y0) * np.hypot(*ray[:2]) + half * vehicle
        foot = d.R @ K_inv @ np.array([(x0 + x1) / 2, y1, 1.])
        slope = foot @ d.road_normal
        t = (d.road_point @ d.road_normal) / slope if abs(slope) > 1e-6 else -1
        from_road = t * np.hypot(*foot[:2]) + half * vehicle if 0 < t < 200 else np.nan
        _, top, _, bottom = d.truncated
        out[d.label][0].append(i)
        out[d.label][1].append((from_depth, np.nan if top or bottom else from_height, np.nan if bottom else from_road))
    return {c: (rows, np.array(v)) for c, (rows, v) in out.items() if rows}


def fuse(per_class):
    """{index: distance}. The height estimate sets the scale, since the typical height is known."""
    out = {}
    for label, (rows, values) in per_class.items():
        logs = np.log(values)
        complete = np.isfinite(logs).all(1)
        shift = np.zeros(3)
        if label == "Truck":                       # the height of trucks and buses varies too much
            variance = np.array([.01, 1e6, 1e6])
        elif complete.sum() >= MIN_COUNT:
            v = logs[complete]
            d01, d02, d12 = [_spread(v[:, i] - v[:, j]) ** 2 for i, j in ((0, 1), (0, 2), (1, 2))]
            variance = np.array([d01 + d02 - d12, d01 + d12 - d02, d12 + d02 - d01]) / 2
            variance = np.clip(variance, MIN_ERROR ** 2, None)
            shift = np.array([0, np.median(v[:, 1] - v[:, 0]), np.median(v[:, 2] - v[:, 0])])
            shift = shift - shift[1]
        else:
            variance = np.array(DEFAULT_ERROR) ** 2
        logs = logs - shift
        weight = np.where(np.isfinite(logs), 1 / variance, 0)
        x = np.where(np.isfinite(logs), logs, 0)
        mean = x[:, 0].copy()
        for _ in range(ROBUST_STEPS):              # an estimate far from the others counts less
            w = weight / (1 + ((x - mean[:, None]) / np.sqrt(variance) / 2) ** 2)
            mean = (w * x).sum(1) / w.sum(1)
        out.update({i: float(np.exp(m)) for i, m in zip(rows, mean)})
    return out


def refine(detections, per_class, fused, probability):
    """Weight of the depth estimate against the fused distance, chosen per class so that the camera
    distance scatters least around the ranges of reliable radar clusters."""
    out = dict(fused)
    for label, (rows, values) in per_class.items():
        if len(rows) < MIN_COUNT:
            continue
        depth, joint = np.log(values[:, 0]), np.log([fused[i] for i in rows])
        radar, p = np.full(len(rows), np.nan), np.zeros(len(rows))
        for n, i in enumerate(rows):
            if detections[i].clusters:
                k = int(probability[i][:-1].argmax())
                p[n] = probability[i][k]
                radar[n] = np.log(detections[i].clusters[k].range + SURFACE_TO_CENTER[label])
        with np.errstate(invalid="ignore"):
            use = (p > .8) & ((abs(radar - joint) < .35) | (abs(radar - depth) < .35))
        if use.sum() < 200:
            continue
        blend = [(_spread((radar - (1 - q) * depth - q * joint)[use]), q) for q in np.linspace(0, 1, 11)]
        spread, q = min(blend)
        if spread > .95 * blend[-1][0]:            # no clear gain: keep the fused distance
            continue
        new = (1 - q) * depth + q * joint
        shift = 0. if label == "Pedestrian" else float(np.median((radar - new)[use]))
        out.update({i: float(np.exp(v + shift)) for i, v in zip(rows, new)})
    return out
