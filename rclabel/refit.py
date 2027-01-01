"""Fits a box again when its distance was changed after the fit of the track.

The distance from the camera stays fixed. Viewing angle, height, heading and size are adjusted until the
projected box agrees with the 2D box, with priors around the values of the track.
"""
import numpy as np
import torch

from .constants import TYPICAL_SIZE

MIN_CHANGE = .05                    # relative change of the distance
SPREAD = dict(angle=.02, bottom=.5, yaw=.2, size=.08)       # rad, m, rad, log
MARGIN = 3, 3, 4, 13                # pixels: an edge of the 2D box this close to the border is not used
STEPS, RATE = 250, .05
LONGEST_PERSON, TALLEST_PERSON = 1.2, 2.1       # m; a larger pedestrian receives the typical size


def fit_at_distance(center, bottom, yaw, size, box, K, R, image_size):
    """Arrays with one row per object, positions relative to the camera. Returns center, bottom, yaw, size."""
    def tensor(x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32)
    center, bottom, yaw, size, box, K, R = map(tensor, (center, bottom, yaw, size, box, K, R))
    width, height = image_size
    limit = torch.tensor([width, height, width, height], dtype=torch.float32)
    left, top, right, low = MARGIN
    used = torch.stack([box[:, 0] > left, box[:, 1] > top, box[:, 2] < width - right, box[:, 3] < height - low], 1).float()
    extent = torch.stack([box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]] * 2, 1)
    tolerance = .03 * extent + 2
    distance, angle = center.norm(dim=1), torch.atan2(center[:, 1], center[:, 0])
    unit = torch.tensor([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (0., 1.)])
    n = len(center)
    d_angle, d_bottom, d_yaw = (torch.zeros(n, requires_grad=True) for _ in range(3))
    d_size = torch.zeros(n, 3, requires_grad=True)
    change = d_angle, d_bottom, d_yaw, d_size

    def values():
        a = angle + SPREAD["angle"] * d_angle
        return (torch.stack([distance * a.cos(), distance * a.sin()], 1), bottom + SPREAD["bottom"] * d_bottom,
                yaw + SPREAD["yaw"] * d_yaw, size * (SPREAD["size"] * d_size).exp())

    optimizer = torch.optim.Adam(change, lr=RATE)
    for _ in range(STEPS):
        c, z, y, s = values()
        o = unit[None] * s[:, None]
        cos, sin = y.cos()[:, None], y.sin()[:, None]
        corner = torch.stack([c[:, :1] + o[..., 0] * cos - o[..., 1] * sin, c[:, 1:] + o[..., 0] * sin + o[..., 1] * cos,
                              z[:, None] + o[..., 2]], -1)
        q = (corner @ R) @ K.transpose(1, 2)
        uv = q[..., :2] / q[..., 2:].clamp(min=.8)
        edges = torch.cat([uv.amin(1), uv.amax(1)], 1)
        x = ((torch.minimum(edges.clamp(min=0), limit) - box) / tolerance).abs()
        loss = (torch.where(x < 1, .5 * x * x, x - .5) * used).sum(1)
        loss = loss + .5 * (d_angle ** 2 + d_bottom ** 2 + d_yaw ** 2 + (d_size ** 2).sum(1))
        optimizer.zero_grad()
        loss.sum().backward()
        optimizer.step()
    with torch.no_grad():
        return [v.numpy().astype(float) for v in values()]


def refit(detections, labels, fit, image_size):
    """Changes the labels whose final distance differs from the one of the track fit, and pedestrians of
    impossible size. Returns their indices."""
    rows, gaps, inputs = [], [], []
    for j, i in enumerate(fit.rows):
        if i not in labels:
            continue
        d, v = detections[i], labels[i]
        origin = d.origin[:2]
        center = np.asarray(v.center)[:2] - origin
        ratio = np.hypot(*center) / max(np.hypot(*(fit.center[j] - origin)), 1.)
        gap = fit.bottom[j] + d.origin[2] - v.bottom            # height correction, applied again below
        size = (*v.size, v.height - gap)
        too_large = d.label == "Pedestrian" and (size[0] > LONGEST_PERSON or size[2] > TALLEST_PERSON)
        if too_large:
            size = TYPICAL_SIZE[d.label]
        if too_large or abs(ratio - 1) >= MIN_CHANGE:
            rows.append(i)
            gaps.append(gap)
            inputs.append((center, fit.bottom[j] * ratio, v.yaw, size, d.box, d.K, d.R))
    if not rows:
        return rows
    fitted = fit_at_distance(*map(np.array, zip(*inputs)), image_size)
    for i, gap, center, bottom, yaw, size in zip(rows, gaps, *fitted):
        d, v = detections[i], labels[i]
        v.center, v.yaw, v.size = center + d.origin[:2], float(yaw), (float(size[0]), float(size[1]))
        v.bottom, v.height = float(bottom + d.origin[2] - gap), float(size[2] + gap)
    return rows
