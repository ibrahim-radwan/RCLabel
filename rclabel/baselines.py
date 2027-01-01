"""Published association steps, applied to the same 2D boxes, depth samples, masks and radar points.

Only the step that places an object is reproduced. Settings per class were selected with the human
labels of the development scenes (``configs/*.yaml``), which RCLabel does not use.
"""
import collections

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .constants import SURFACE_TO_CENTER, TYPICAL_SIZE
from .geometry import project
from .parallel import processes
from .perception.depth import unpack_mask
from .position_map import best_position, wrap


class ObjectView:
    """Everything the compared methods see of one detection."""

    def __init__(self, d, points, samples, mask):
        self.label, self.box, self.K, self.origin = d.label, np.asarray(d.box), d.K, d.origin
        self.half = SURFACE_TO_CENTER[d.label]
        K_inv = np.linalg.inv(d.K)
        s = samples.astype(float)
        self.surface = (np.c_[s[:, :2], np.ones(len(s))] @ K_inv.T * s[:, 2:3]) @ d.R.T
        self.depth = s[:, 2]
        self.distance = float(np.median(np.hypot(*self.surface[:, :2].T)))
        x0, y0, x1, y1 = self.box

        def azimuth(u):
            v = d.R @ K_inv @ np.array([u, (y0 + y1) / 2, 1.])
            return np.arctan2(v[1], v[0])

        self.left, self.right, self.azimuth = azimuth(x0), azimuth(x1), azimuth((x0 + x1) / 2)
        u, v, z = project(points, d.K, d.R, d.origin)
        self.front = front = np.where(z > 1)[0]
        self.points, self.u, self.v, self.z = points[front], u[front], v[front], z[front]
        self.xy = self.points[:, :2] - d.origin[:2]
        self.range, self.angle = np.hypot(*self.xy.T), np.arctan2(self.xy[:, 1], self.xy[:, 0])
        left, top, m = unpack_mask(mask)
        i, j = (self.v - top).round(), (self.u - left).round()
        ok = (i >= 0) & (i < m.shape[0]) & (j >= 0) & (j < m.shape[1])
        self.on_mask = np.zeros(len(self.u), bool)
        self.on_mask[ok] = m[i[ok].astype(int), j[ok].astype(int)]
        self.in_box = (self.u > x0) & (self.u < x1) & (self.v > y0) & (self.v < y1)

    def at(self, distance, azimuth):
        return self.origin[:2] + distance * np.array([np.cos(azimuth), np.sin(azimuth)])


def camera(o):
    """Median depth of the mask plus half the length."""
    return o.at(o.distance + o.half, o.azimuth)


def rodnet(o, s, st, sr, box):
    """RODNet teacher (WACV / JSTSP 2021): highest peak of the product of a camera and a radar map."""
    p = best_position(o.distance + o.half, o.azimuth, o.range, o.angle, o.origin, o.half, s, st, sr,
                      o.in_box if box else None)
    return camera(o) if p is None else p


def _ovm_box(o, lam):
    """Tight box around the depth points; implausible sizes are replaced by the best typical box."""
    q = o.surface[:, :2]
    mean = q.mean(0)
    vectors = np.linalg.eigh(np.cov((q - mean).T) + 1e-6 * np.eye(2))[1]
    yaw = np.arctan2(vectors[1, 1], vectors[0, 1])
    length, width = TYPICAL_SIZE[o.label][:2]
    R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    p = q @ R.T
    lo, hi = p.min(0), p.max(0)
    size, center = hi - lo, (lo + hi) / 2
    if not (length <= size[0] <= 2 * length and width <= size[1] <= 2 * width):
        best = (9e9,)
        for cx, sx in ((lo[0], 1), (hi[0], -1)):
            for cy, sy in ((lo[1], 1), (hi[1], -1)):
                for s in ((length, width), (width, length)):
                    e = np.array([cx + sx * s[0] / 2, cy + sy * s[1] / 2])
                    a, b = e - np.array(s) / 2, e + np.array(s) / 2
                    ray = np.where(abs(p) < 1e-6, 1e-6, p)
                    t0, t1 = a / ray, b / ray
                    enter, leave = np.minimum(t0, t1).max(1), np.maximum(t0, t1).min(1)
                    hit = (enter <= leave) & (leave > 0)
                    gap = np.minimum(abs(enter - 1), abs(leave - 1)) * np.hypot(*p.T)
                    inside = ((p >= a - .05) & (p <= b + .05)).all(1).mean()
                    loss = np.where(hit, gap, 0).mean() + lam * (1 - inside)
                    if loss < best[0]:
                        best = loss, e, np.array(s)
        center, size = best[1], best[2]
    return center @ R, size, yaw


def ovm3d(o, lam):
    """OVM3D-Det (NeurIPS 2024): camera only, box around the depth points with size priors."""
    return _ovm_box(o, lam)[0] + o.origin[:2]


def centerfusion(o, delta):
    """CenterFusion (WACV 2021): closest radar point in the frustum around the camera's 3D box."""
    center, size, yaw = _ovm_box(o, 1.)
    d, a = np.hypot(*center), np.arctan2(center[1], center[0])
    half = (abs(np.cos(yaw - a)) * size[0] + abs(np.sin(yaw - a)) * size[1]) / 2 * (1 + delta)
    pw, ph = .1 * o.K[0, 0] / o.z, .75 * o.K[1, 1] / o.z       # pillars around the points
    x0, y0, x1, y1 = o.box
    w = (o.u + pw > x0) & (o.u - pw < x1) & (o.v + ph > y0) & (o.v - ph < y1) & (abs(o.range - d) < half + .1)
    return center + o.origin[:2] if not w.any() else o.at(o.range[w].min() + o.half, a)


def lidar_free(o, mean):
    """LiDAR-free auto-labelling (Sensors 2026): all radar points on the mask are the object."""
    if not o.on_mask.any():
        return None
    return o.at((np.mean if mean else np.median)(o.range[o.on_mask]) + o.half, o.azimuth)


def caal(o, td, cam=0.):
    """4D-CAAL (2026): points on the mask, filters for depth, strength and velocity, then completion.
    ``cam`` > 0: depth filter around the camera depth, and the camera position without points."""
    fallback = camera(o) if cam else None
    rows = np.where(o.on_mask)[0]
    if not len(rows):
        return fallback
    chosen, speed, strength = rows, o.points[:, 3], o.points[:, 4]
    if len(rows) >= 3:
        z, q, v = o.z[rows], strength[rows], speed[rows]
        middle = np.median(o.depth) if cam else np.median(z)
        keep = abs(z - middle) < td + cam * np.median(o.depth)
        keep &= abs(q - q.mean()) <= 2.5 * q.std() + 1e-6
        if abs(v.mean()) > .3:
            keep &= abs(v - v.mean()) <= 2. * max(v.std(), .2)
        if not keep.any():
            return fallback
        chosen = rows[keep]
        distance = np.linalg.norm(o.points[:, :3] - o.points[chosen, :3].mean(0), axis=1)
        affinity = np.exp(-distance ** 2 / 2 / .8 ** 2
                          - (speed - speed[chosen].mean()) ** 2 / 2 / max(speed[chosen].std(), .2) ** 2
                          - (strength - strength[chosen].mean()) ** 2 / 2 / max(strength[chosen].std(), 1.) ** 2)
        chosen = np.r_[chosen, np.where((distance < 2.) & ~o.on_mask & (affinity >= .6))[0]]
    m = o.xy[chosen].mean(0)
    return o.at(np.hypot(*m) + o.half, np.arctan2(m[1], m[0]))


def _key_corner(q):
    """Rectangle whose edges at one corner carry most points: (corner, direction a, direction b, size)."""
    best = (9e9,)
    for t in np.radians(np.arange(0, 90, 2.)):
        R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        p = q @ R.T
        lo, hi = p.min(0), p.max(0)
        for x, sx in ((lo[0], 1), (hi[0], -1)):
            for y, sy in ((lo[1], 1), (hi[1], -1)):
                far = ((abs(p[:, 0] - x) > .1 * (hi[1] - lo[1])) & (abs(p[:, 1] - y) > .1 * (hi[0] - lo[0]))).mean()
                d = np.hypot(x, y)
                if far < best[0] - 1e-9 or (abs(far - best[0]) < 1e-9 and d < best[1]):
                    best = far, d, np.array([x, y]) @ R, R[0] * sx, R[1] * sy, hi - lo
    return best[2:]


def fgr(o, ks, seg, used=None):
    """FGR (ICRA 2021) on radar points: region growing, key corner, intersection with the frustum.
    Returns the position and the indices of its points, or (None, None)."""
    free = np.ones(len(o.range), bool) if used is None else ~used
    frustum = np.where(o.in_box & free)[0]
    if not len(frustum):
        return None, None
    lo, hi = o.range[frustum].min() - 15, o.range[frustum].max() + 15
    near = np.where((o.range > lo) & (o.range < hi) & (abs(wrap(o.angle - o.azimuth)) < .6) & free)[0]
    tree, inside, best = cKDTree(o.points[near, :3]), np.isin(near, frustum), np.array([], int)
    for k in ks:
        e = tree.query_pairs(k, output_type="ndarray")
        group = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(near),) * 2), directed=False)[1]
        size = np.bincount(group)
        hits = np.bincount(group, inside, len(size))
        ok = hits / size >= seg
        if ok.any():
            members = near[(group == np.where(ok, hits, -1).argmax()) & inside]
            if len(members) > len(best):
                best = members
    if not len(best):
        return None, None
    q = o.xy[best]
    m = q.mean(0)
    simple = o.at(np.hypot(*m) + o.half, np.arctan2(m[1], m[0]))
    if len(q) < 4:
        return simple, best
    corner, a, b, size = _key_corner(q)
    for _ in range(5):                                     # drop points on the key edges and look again
        d = q - corner
        keep = (abs(d @ b) > .02) & (abs(d @ a) > .02)
        if keep.sum() < 4:
            break
        q = q[keep]
        new = _key_corner(q)
        if np.hypot(*(new[0] - corner)) < .01:
            break
        corner, a, b, size = new
    lengths = []
    for edge, extent in ((a, size[0]), (b, size[1])):      # each edge runs to the side of the frustum
        options = []
        for side in (o.left, o.right):
            n = np.array([-np.sin(side), np.cos(side)])
            slope = edge @ n
            t = -(corner @ n) / slope if abs(slope) > 1e-3 else -1
            if t > .3:
                options.append(t)
        lengths.append(min(options, key=lambda t: abs(t - extent)) if options else extent)
    long_, short = sorted(lengths, reverse=True)
    length, width = TYPICAL_SIZE[o.label][:2]
    if not (.5 * length < long_ < 2 * length and .4 * width < short < 2.2 * width):
        return simple, best
    return o.origin[:2] + corner + a * lengths[0] / 2 + b * lengths[1] / 2, best


METHODS = {"camera": camera, "rodnet": rodnet, "ovm3d": ovm3d, "centerfusion": centerfusion,
           "lidar_free": lidar_free, "caal": caal, "caal_camera": caal}


def _image(job):
    """All rule-based methods on one image. FGR assigns every radar point only once."""
    rows, points, settings = job
    views, out = [(i, ObjectView(d, points, *depth)) for i, d, depth in rows], []
    for i, o in views:
        for name, function in METHODS.items():
            if (name, o.label) in settings:
                try:
                    out.append((name, i, function(o, **settings[name, o.label])))
                except (ValueError, np.linalg.LinAlgError):        # too few points for a box
                    out.append((name, i, None))
    used = np.zeros(len(points), bool)
    order = sorted(views, key=lambda v: np.median(v[1].range[v[1].in_box]) if v[1].in_box.any() else 1e9)
    for i, o in order:
        if ("fgr", o.label) not in settings:
            continue
        position, members = fgr(o, used=used[o.front], **settings["fgr", o.label])
        out.append(("fgr", i, camera(o) if position is None else position))
        if members is not None:
            used[o.front[members]] = True
    return out


def run_rules(detections, depth, cloud, settings, workers=8):
    """{method: {detection: position or None}}. ``settings``: {(method, class): arguments}."""
    images, out = collections.defaultdict(list), collections.defaultdict(dict)
    for i, v in depth.items():
        images[detections[i].key].append((i, detections[i], v))
    jobs = ((v, cloud[k[0]], settings) for k, v in images.items())
    with processes(workers) as pool:
        for part in pool.map(_image, jobs, chunksize=4):
            for name, i, p in part:
                out[name][i] = None if p is None else np.asarray(p)[:2]
    return dict(out)


def nearest_cluster(detections, rows):
    """The cluster with the smallest range."""
    return {i: _pick(detections[i], lambda c: c.range) for i in rows}


def ground_cluster(detections, rows):
    """The cluster whose range agrees best with the contact point of the box on the road."""
    return {i: _pick(detections[i], lambda c: abs(c.features[7])) for i in rows}


def _pick(d, cost):
    return min(d.clusters, key=cost).center if d.clusters else None


ASSOCIATION_HEIGHT = np.log([1.55, 3.5, 1.7, 1.75])


def association_net(detections, rows, camera_positions, variants, epochs=10):
    """AssociationNet: a network trained with the answers of a rule. ``variants``: {class: rule}."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from .association import collect
    torch.manual_seed(0)
    real = [i for i, d in enumerate(detections) if not d.background]
    e = collect([detections[i] for i in real])
    x = e.x.copy()
    big, any_ = np.where(e.valid, 0, 1e3), e.any
    height = ASSOCIATION_HEIGHT[e.label][:, None]
    near, ground = e.range.argmin(1), (abs(x[..., 7]) + big).argmin(1)
    both = (abs(x[..., 0] - height) / .2 + abs(x[..., 7]) / .5 + big).argmin(1)
    x[..., 7] = np.arcsinh(x[..., 7] * 2)
    g = x[any_][e.valid[any_]]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.clip((x - g.mean(0)) / g.std(0), -6, 6).astype(np.float32)
    rules = {"ground": (ground, any_), "ground, purified": (ground, any_ & (ground == both)), "nearest": (near, any_),
             "nearest, purified": (near, any_ & (near == both)), "both, purified": (both, any_ & (both == ground))}
    features = torch.cat([torch.tensor(x), F.one_hot(torch.tensor(e.label), 4).float()[:, None].expand(-1, x.shape[1], -1)], -1)
    valid, out = torch.tensor(e.valid), {}
    for name, (target, use) in rules.items():
        if name not in variants.values():
            continue
        net = nn.Sequential(nn.Linear(12, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
        optimizer = torch.optim.Adam(net.parameters(), 1e-3)
        index, target = torch.tensor(np.where(use)[0]), torch.tensor(target)
        for _ in range(epochs):
            for j in index[torch.randperm(len(index))].split(128):
                z = net(features[j])[..., 0]
                positive = z.gather(1, target[j][:, None])[:, 0]
                negative = valid[j].clone()
                negative.scatter_(1, target[j][:, None], False)
                s = negative & (torch.rand(negative.shape) < .5)
                loss = F.softplus(-positive).mean() + (F.softplus(z) * s).sum() / s.sum().clamp(min=1) \
                    + F.softplus((z - positive[:, None])[s]).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            choice = net(features)[..., 0].masked_fill(~valid, -1e9).argmax(1).numpy()
        for n, i in enumerate(real):
            if i in rows and variants[detections[i].label] == name:
                out[i] = detections[i].clusters[choice[n]].center if any_[n] else camera_positions[i]
    return out


def shift_away(detections, positions, offset):
    """Moves positions along the viewing ray; ``offset``: metres per class (selected for trucks)."""
    out = {}
    for i, p in positions.items():
        if p is None:
            continue
        ray = p - detections[i].origin[:2]
        out[i] = p + offset.get(detections[i].label, 0.) * ray / np.hypot(*ray)
    return out


def run_video(cfg, detections, depth, video_depth, linked):
    """MonoSOWA and PLOT, which combine the depth maps of all key frames; positions of the labeled images."""
    from .depth_baselines import monosowa
    from .video_baselines import plot
    wanted, settings, out = set(depth), cfg.video_baselines, {}
    for name, positions in (("monosowa", monosowa(detections, video_depth, settings["monosowa"], wanted)),
                            ("plot", plot(detections, video_depth, linked, settings["plot"], wanted))):
        out[name] = shift_away(detections, positions, {c: s["offset"] for c, s in settings[name].items()})
    return out


def run(cfg, detections, depth, cloud, short):
    """All compared methods with the settings of the config.

    ``short``: (detections, cloud) from fewer radar sweeps. Each method uses the input that
    was better for it on the development scenes. Returns {method: {detection: position}}.
    """
    inputs = {"joined": (detections, cloud), "short": short}
    result = {name: {} for name in cfg.baselines}
    for which, (found, points) in inputs.items():
        rules, networks, offsets = {}, set(), {}
        for name, classes in cfg.baselines.items():
            for label, s in classes.items():
                if s["radar"] == which:
                    offsets.setdefault(name, {})[label] = s.get("offset", 0.)
                    if name == "association_net":
                        networks.add(label)
                    elif name not in ("nearest", "ground", "polynomial"):
                        rules[name, label] = {k: tuple(v) if isinstance(v, list) else v
                                              for k, v in s.items() if k not in ("radar", "offset")}
        rules.update({("camera", c): {} for c in networks})       # used where a detection has no cluster
        positions = run_rules(found, depth, points, rules)
        if "nearest" in offsets:
            positions["nearest"] = nearest_cluster(found, depth)
        if "ground" in offsets:
            positions["ground"] = ground_cluster(found, depth)
        if "polynomial" in offsets:
            from .depth_baselines import polynomial
            chosen = {c: cfg.baselines["polynomial"][c] for c in offsets["polynomial"]}
            positions["polynomial"] = polynomial(found, depth, points, chosen)
        if networks:
            variants = {c: s["rule"] for c, s in cfg.baselines["association_net"].items()}
            wanted = {i for i in depth if found[i].label in networks}
            positions["association_net"] = association_net(found, wanted, positions["camera"], variants)
        for name, classes in offsets.items():
            chosen = {i: p for i, p in positions[name].items() if found[i].label in classes}
            result[name].update(shift_away(found, chosen, classes))
    return result
