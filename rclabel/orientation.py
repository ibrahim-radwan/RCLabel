"""Front and rear of the fitted boxes.

Moving vehicles face their direction of travel (track, or Doppler of the points on the box). For
standing vehicles only the image shows the front: a small network on frozen DINOv2 features, trained
with the moving vehicles of the recordings, decides between the two directions of the fitted axis.
"""
import collections
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

CROP = 112
MIN_CROP_HEIGHT = 14
MIN_SPEED = 1.                   # m/s, needed for a direction from the track
TRAIN_SPEED = 3.
VEHICLES = ("Car", "Truck")


def _tracks(fit, detections):
    members = collections.defaultdict(list)
    for j, t in enumerate(fit.track):
        members[t].append(j)
    return {t: np.array(sorted(v, key=lambda j: detections[fit.rows[j]].time)) for t, v in members.items()}


def _velocity(center, time):
    """Slope of a straight line through the positions, and its standard error."""
    t = time - time.mean()
    v = (t[:, None] * (center - center.mean(0))).sum(0) / (t ** 2).sum()
    rest = center - center.mean(0) - t[:, None] * v
    return v, np.sqrt((rest ** 2).sum() / max(2 * len(t) - 4, 1) / (t ** 2).sum())


def _doppler_direction(fit, detections, cloud, rows):
    """Direction of travel from the points on the box; the sign along the viewing ray decides."""
    found = []
    for j in rows:
        d = detections[fit.rows[j]]
        points = cloud.get(d.token)
        ray = fit.center[j] - d.origin[:2]
        ray = ray / np.hypot(*ray)
        axis = np.array([np.cos(fit.yaw[j]), np.sin(fit.yaw[j])])
        along = float(axis @ ray)
        if points is None or not len(points) or abs(along) < .35:
            continue
        near = np.hypot(points[:, 0] - fit.center[j, 0], points[:, 1] - fit.center[j, 1]) < 2.5
        if near.any():
            found.append(np.median(points[near, 3]) / along * axis)
    if not found:
        return None
    m = np.median(found, 0)
    return m if np.hypot(*m) >= 1.5 and np.mean(np.array(found) @ m > 0) > .8 else None


def headings(fit, detections, cloud, left_hand=()):
    """(yaw, moving). Standing objects first follow the traffic rule: objects on the other side of the road
    are oncoming. ``left_hand``: scenes recorded where traffic drives on the left."""
    yaw, moving = np.asarray(fit.yaw, float).copy(), np.zeros(len(fit.rows), bool)
    time = np.array([detections[i].time / 1e6 for i in fit.rows])
    for rows in _tracks(fit, detections).values():
        v = None
        if len(rows) >= 3 and time[rows[-1]] - time[rows[0]] >= .5:
            v, error = _velocity(fit.center[rows], time[rows])
            v = v if np.hypot(*v) >= MIN_SPEED and np.hypot(*v) > 3 * error else None
        if v is None:
            v = _doppler_direction(fit, detections, cloud, rows)
        if v is not None:
            moving[rows] = True
        else:
            d = [detections[fit.rows[j]] for j in rows]
            forward = np.array([x.forward[:2] for x in d])
            r = fit.center[rows] - np.array([x.origin[:2] for x in d])
            side = np.median(forward[:, 0] * r[:, 1] - forward[:, 1] * r[:, 0])
            mean = forward.mean(0)
            axis = np.angle(np.exp(2j * yaw[rows]).mean()) / 2
            axis = np.array([np.cos(axis), np.sin(axis)])
            along = mean @ axis / np.hypot(*mean)
            oncoming = side < -2 if d[0].scene in left_hand else side > 2
            sign = np.sign(along) * (-1. if oncoming else 1.) if abs(along) > .5 else 0.
            v = axis if sign >= 0 else -axis
        against = np.cos(yaw[rows]) * v[0] + np.sin(yaw[rows]) * v[1] < 0
        yaw[rows[against]] += np.pi
    return yaw, moving


# ---- image crops ---------------------------------------------------------------------------------
def _select(fit, detections, moving, tracks):
    """The largest crops of every vehicle track, spread over the track."""
    def height(j):
        return detections[fit.rows[j]].height_px

    def pick(rows, n):
        rows = sorted((j for j in rows if height(j) >= MIN_CROP_HEIGHT), key=height)[-2 * n:]
        return [rows[k] for k in np.unique(np.linspace(0, len(rows) - 1, min(n, len(rows))).astype(int))] if rows else []

    move, stand = [], []
    for rows in tracks.values():
        rows = [j for j in np.sort(rows) if detections[fit.rows[j]].label in VEHICLES]
        if rows:
            (move if moving[rows[0]] else stand).extend(pick(rows, 12 if moving[rows[0]] else 6))
    return move, stand


def crops(fit, detections, paths, rows):
    """{row: (112, 112, 3) RGB crop of the 2D box}. ``paths``: {(frame, camera): file}."""
    cv2.setNumThreads(1)
    by_image, out = collections.defaultdict(list), {}
    for j in rows:
        by_image[detections[fit.rows[j]].key].append(j)

    def read(key):
        image = cv2.imread(paths[key]) if key in paths else None
        if image is None:
            return
        for j in by_image[key]:
            x0, y0, x1, y1 = detections[fit.rows[j]].box
            s = 1.15 * max(x1 - x0, y1 - y0)
            m = np.float32([[CROP / s, 0, CROP / 2 - (x0 + x1) / 2 * CROP / s],
                            [0, CROP / s, CROP / 2 - (y0 + y1) / 2 * CROP / s]])
            out[j] = cv2.warpAffine(image, m, (CROP, CROP), flags=cv2.INTER_AREA if s > CROP else cv2.INTER_LINEAR)[:, :, ::-1].copy()

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(read, by_image))
    return out


def dino_features(images):
    """(n, 2, 3072): features of each crop and of its mirror image (class token and three columns)."""
    import torch
    import torch.nn.functional as F
    mean, std = [torch.tensor(v, device="cuda").view(1, 3, 1, 1) for v in ((.485, .456, .406), (.229, .224, .225))]
    net = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", verbose=False).cuda().eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        for k in range(0, len(images), 128):
            x = (torch.from_numpy(images[k:k + 128].transpose(0, 3, 1, 2).copy()).cuda().float() / 255 - mean) / std
            both = []
            for z in (x, x.flip(3)):
                f = net.forward_features(F.interpolate(z, (168, 168), mode="bilinear"))
                g = f["x_norm_patchtokens"].reshape(len(z), 12, 12, -1)[:, 2:10, 1:11]
                both.append(torch.cat([f["x_norm_clstoken"], g[:, :, :3].mean((1, 2)), g[:, :, 3:7].mean((1, 2)),
                                       g[:, :, 7:].mean((1, 2))], 1))
            out.append(torch.stack(both, 1).half().cpu())
    return torch.cat(out)


def network():
    """793,346 weights: 3,072 features -> 256 units -> cosine and sine of the heading against the ray."""
    from torch import nn
    return nn.Sequential(nn.LayerNorm(3072), nn.Dropout(.4), nn.Linear(3072, 256), nn.GELU(), nn.Dropout(.4), nn.Linear(256, 2))


def _predict(net, features):
    import torch
    import torch.nn.functional as F
    net.eval()
    with torch.no_grad():
        a = F.normalize(net(features[:, 0].cuda().float()), dim=1)
        b = F.normalize(net(features[:, 1].cuda().float()) * torch.tensor([1, -1], device="cuda"), dim=1)
    return ((a + b) / 2).cpu().numpy()


def _ray_angle(fit, detections, j):
    v = detections[fit.rows[j]].ray()
    return np.arctan2(v[1], v[0])


def _track_speed(fit, detections, tracks):
    time = np.array([detections[i].time / 1e6 for i in fit.rows])
    out = np.zeros(len(fit.rows))
    for rows in tracks.values():
        if len(rows) >= 3 and np.ptp(time[rows]) >= .5:
            out[rows] = np.hypot(*_velocity(fit.center[rows], time[rows])[0])
    return out


def orient(fit, detections, cloud, paths, weights, left_hand=()):
    """Final heading of every fitted box. ``weights``: file of the trained network."""
    import torch
    yaw, moving = headings(fit, detections, cloud, left_hand)
    tracks = _tracks(fit, detections)
    speed = _track_speed(fit, detections, tracks)
    move, stand = _select(fit, detections, moving, tracks)
    images = crops(fit, detections, paths, stand + [j for j in move if speed[j] < TRAIN_SPEED])
    if not images:
        return yaw
    net = network().cuda()
    net.load_state_dict(torch.load(weights, weights_only=True))
    rows = list(images)
    predicted, votes = _predict(net, dino_features(np.stack([images[j] for j in rows]))), collections.defaultdict(list)
    for j, p in zip(rows, predicted):
        a = _ray_angle(fit, detections, j)
        ray = np.array([np.cos(a), np.sin(a)])
        votes[fit.track[j]].append(p[0] * ray + p[1] * np.array([-ray[1], ray[0]]))
    for t, v in votes.items():
        axis = np.array([np.cos(yaw[tracks[t]]).mean(), np.sin(yaw[tracks[t]]).mean()])
        if axis @ np.mean(v, 0) < 0:
            yaw[tracks[t]] += np.pi
    return yaw


def training_set(fit, detections, cloud, paths, limit=30000):
    """Features, heading against the viewing ray and scene of moving vehicles. No annotation is used."""
    yaw, moving = headings(fit, detections, cloud)
    tracks = _tracks(fit, detections)
    speed = _track_speed(fit, detections, tracks)
    move, _ = _select(fit, detections, moving, tracks)
    if len(move) > limit:
        move = sorted(np.random.default_rng(0).choice(move, limit, replace=False).tolist())
    images = crops(fit, detections, paths, [j for j in move if speed[j] >= TRAIN_SPEED])
    rows = sorted(images)
    angle = np.array([yaw[j] - _ray_angle(fit, detections, j) for j in rows], np.float32)
    return dino_features(np.stack([images[j] for j in rows])), angle, [detections[fit.rows[j]].scene for j in rows]


def train(sets, out, steps=3000):
    """Trains the network on the training sets of one or more data sets, one sixth of the scenes held out."""
    import torch
    import torch.nn.functional as F
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    features = torch.cat([f for f, _, _ in sets])
    angle = np.concatenate([a for _, a, _ in sets])
    data = np.concatenate([[n] * len(a) for n, (_, a, _) in enumerate(sets)])
    held = []
    for _, _, scenes in sets:
        names = sorted(set(scenes))
        test = set(np.random.default_rng(1).permutation(names)[:len(names) // 6])
        held += [s in test for s in scenes]
    held = np.array(held)
    rows, away = np.where(~held)[0], np.cos(angle) > 0
    weight = np.zeros(len(rows))
    for n in set(data):                       # equal share of data sets and of both directions
        for side in (True, False):
            m = (data[rows] == n) & (away[rows] == side)
            weight[m] = 1 / m.sum()
    weight /= weight.sum()
    net = network().cuda()
    optimizer = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 8e-4, total_steps=steps + 1)
    x, a = features.cuda().float(), torch.from_numpy(angle).cuda()
    for _ in range(steps):
        net.train()
        j = torch.from_numpy(rows[rng.choice(len(rows), 256, p=weight)]).cuda()
        flip = torch.rand(256, device="cuda") < .5
        target = torch.where(flip, -a[j], a[j])
        z = F.normalize(net(torch.where(flip[:, None], x[j, 1], x[j, 0])), dim=1)
        loss = F.smooth_l1_loss(z, torch.stack([target.cos(), target.sin()], 1), beta=.3)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    for n in sorted(set(data)):
        v = np.where(held & (data == n))[0]
        p = _predict(net, features[v])
        print(f"set {n}: correct side on held-out scenes {100 * np.mean(p[:, 0] * np.cos(angle[v]) + p[:, 1] * np.sin(angle[v]) > 0):.1f}%")
    torch.save(net.state_dict(), out)
