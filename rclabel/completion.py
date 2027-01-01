"""Box completion: one rigid 3D box per track.

The box has one size for the whole track and one centre, bottom height and heading per frame. It is
fitted by gradient descent so that it agrees with the 2D box, the accepted radar points, the camera
distance, a plausible motion and the class size. The class sizes are learned from the fitted boxes.
"""
import collections
import math
from dataclasses import dataclass

import numpy as np
import torch

from .constants import (ACCEPT_PROBABILITY, CLASS_INDEX, CLASSES, LOG_LONG, MAX_LINK_SECONDS, SURFACE_TO_CENTER,
                        TYPICAL_SIZE)

TRUCK, PEDESTRIAN, LONG = CLASS_INDEX["Truck"], CLASS_INDEX["Pedestrian"], len(CLASSES)
#: spread of the log size per class, last row: articulated truck
SIZE_SPREAD = [[.12, .08, .08], [.25, .08, .2], [.2, .2, .08], [.15, .25, .08], [.08, .05, .08]]
OUTLIER = .05                # share of camera distances without any relation to the object
ROUNDS = 3                   # fit, learn the class sizes, repeat
STEPS = (160, 90, 90)
MOVING = 2.                  # m/s, mean speed of a moving track


@dataclass
class Fit:
    """Fitted boxes. ``rows`` are indices of detections; all other fields have the same order."""
    rows: list
    center: np.ndarray       # world x, y
    bottom: np.ndarray       # height of the lower side relative to the camera
    yaw: np.ndarray
    size: np.ndarray         # length, width, height
    track: np.ndarray
    kind_energy: np.ndarray  # energy as articulated truck minus energy as single truck
    frames: np.ndarray       # number of frames of the track

    def index(self):
        return {a: i for i, a in enumerate(self.rows)}


def huber(x):
    return torch.where(x.abs() < 1, .5 * x * x, x.abs() - .5)


def _tensor(a):
    return torch.tensor(np.array(a), dtype=torch.float32)


def _observations(detections, camera, probability, track, reliability):
    """One entry per usable detection: start position, points and camera distance."""
    out, number = [], int(track.max()) + 1
    for i, d in enumerate(detections):
        if d.background:
            continue
        ray, k, p = d.ray(), -1, 0.
        if d.clusters:
            k = int(probability[i][:-1].argmax())
            p = float(probability[i][k])
        distance, trust = None, (1., .6, 1e3, 2e3)
        radar_shift = 0.
        if i in camera:
            r = reliability[CLASS_INDEX[d.label]]
            # for persons the learned shift corrects the radar range, for the other classes the camera
            person = d.label == "Pedestrian"
            distance = camera[i] * np.exp(0. if person else r.shift)
            radar_shift = r.shift if person else 0.
            trust = distance, r.share, r.sigma, r.wide
        if d.clusters and (p >= ACCEPT_PROBABILITY or distance is None):
            surface = d.clusters[k].range + SURFACE_TO_CENTER[d.label]
            start, points, radar = d.origin[:2] + surface * np.exp(-radar_shift) * ray[:2], d.clusters[k].points, True
        elif distance is not None:
            start, radar, p = d.origin[:2] + distance * ray[:2], False, 1.
            points = (d.origin + (distance - SURFACE_TO_CENTER[d.label]) * ray)[None].astype(np.float32)
        else:
            continue
        t = int(track[i])
        if t < 0:
            t, number = number, number + 1
        if p >= ACCEPT_PROBABILITY:
            out.append((i, t, start, points[:, :3], radar, trust))
    return out


class _Problem:
    """All tracks of a recording, fitted at the same time."""

    def __init__(self, detections, observations, use_motion):
        tracks = collections.defaultdict(list)
        for o in observations:
            d = detections[o[0]]
            tracks[d.scene, d.camera, o[1]].append(o)
        tracks = [sorted(v, key=lambda o: detections[o[0]].time) for v in tracks.values()]
        rows = [o for v in tracks for o in v]
        d = [detections[o[0]] for o in rows]
        self.rows, self.n, self.m = [o[0] for o in rows], len(rows), len(tracks)
        self.track = np.repeat(np.arange(self.m), [len(v) for v in tracks])
        self.frames = np.bincount(self.track, minlength=self.m)
        self.of = torch.tensor(self.track)
        self.origin = np.array([x.origin for x in d])
        time = np.array([x.time / 1e6 for x in d])
        self.box, self.K, self.R = _tensor([x.box for x in d]), _tensor([x.K for x in d]), _tensor([x.R for x in d])
        self.label = torch.tensor([CLASS_INDEX[x.label] for x in d])
        self.track_label = torch.tensor([CLASS_INDEX[detections[v[0][0]].label] for v in tracks])
        self.truncated = torch.tensor([list(x.truncated) for x in d])
        radar = np.array([o[4] for o in rows])
        self.radar = torch.tensor(radar).float()
        self.trust = _tensor([o[5] for o in rows])
        self.points = _tensor(np.concatenate([o[3] - x.origin for o, x in zip(rows, d)]))[:, :2]
        self.point_of = torch.tensor(np.repeat(np.arange(self.n), [len(o[3]) for o in rows]))
        self.points_per_row = torch.bincount(self.point_of, minlength=self.n).float()

        start = np.array([o[2] for o in rows]) - self.origin[:, :2]
        self.start = _tensor(start)
        self.start_range = self.start.norm(dim=1)
        self.ray = self.start / self.start_range[:, None]
        foot = _tensor([x.R @ np.linalg.inv(x.K) @ np.array([(x.box[0] + x.box[2]) / 2, x.box[3], 1.]) for x in d])
        bottom = foot[:, 2] / foot[:, :2].norm(dim=1) * self.start_range
        road = _tensor([np.r_[x.road_point, x.road_normal] for x in d])
        on_road = road[:, 2] + ((self.start - road[:, :2]) * -road[:, 3:5]).sum(1) / road[:, 5]
        self.start_bottom = torch.where(self.truncated[:, 3], on_road, bottom)

        w, h = self.box[:, 2] - self.box[:, 0], self.box[:, 3] - self.box[:, 1]
        self.edge_scale = 2. + .03 * torch.stack([w, h] * 2, 1)
        grid = [[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (0, 1)]
        self.corners = _tensor(grid)
        self._links(time, use_motion)
        self._start_heading(start + self.origin[:, :2], time, radar, np.array([x.forward[:2] for x in d]))

    def _links(self, time, use_motion):
        """Pairs of consecutive frames, and triples for the change of velocity."""
        a = np.where(self.track[1:] == self.track[:-1])[0]
        a = a[(time[a + 1] - time[a]) < MAX_LINK_SECONDS]
        self.pair = torch.tensor(a)
        self.use_motion = use_motion and len(a) > 0
        self.pair_time = _tensor(time[a + 1] - time[a])
        self.pair_shift = _tensor((self.origin[a + 1] - self.origin[a])[:, :2])
        triple = a[:-1][a[1:] == a[:-1] + 1] if len(a) > 1 else a[:0]
        position = {int(v): k for k, v in enumerate(a)}
        self.triple = torch.tensor(triple)
        self.first = torch.tensor([position[int(v)] for v in triple], dtype=torch.long)
        self.second = torch.tensor([position[int(v) + 1] for v in triple], dtype=torch.long)

    def _start_heading(self, world, time, radar, forward):
        """Direction of the path for moving tracks, direction of the road for standing ones."""
        heading, speed = np.zeros(self.n), np.zeros(self.n)
        for i in range(self.n):
            j = np.arange(max(0, i - 3), min(self.n, i + 4))
            j = j[(self.track[j] == self.track[i]) & (abs(time[j] - time[i]) < MAX_LINK_SECONDS) & radar[j]]
            if len(j) > 2:
                v = np.polyfit(time[j] - time[i], world[j], 1)[0]
                speed[i], heading[i] = np.hypot(*v), math.atan2(v[1], v[0])
        moving = (np.bincount(self.track, speed, self.m) / self.frames)[self.track] > MOVING
        self.moving = torch.tensor(moving)
        self.start_yaw = _tensor(np.where(moving & (speed > 1), heading, np.arctan2(forward[:, 1], forward[:, 0])))

    # ---- energy -------------------------------------------------------------------------------
    def _box_edges(self, center, bottom, yaw, size):
        """The projected corners fill the 2D box; edges on the image border may lie outside."""
        corner = self.corners[None] * size[:, None]
        c, s = yaw.cos()[:, None], yaw.sin()[:, None]
        world = torch.stack([center[:, :1] + corner[..., 0] * c - corner[..., 1] * s,
                             center[:, 1:] + corner[..., 0] * s + corner[..., 1] * c,
                             bottom[:, None] + corner[..., 2]], -1)
        q = (world @ self.R) @ self.K.transpose(1, 2)
        z = q[..., 2].clamp(min=1.)
        u, v = q[..., 0] / z, q[..., 1] / z
        e = (torch.stack([u.amin(1), v.amin(1), u.amax(1), v.amax(1)], 1) - self.box) / self.edge_scale
        cut = self.truncated
        e = torch.cat([torch.where(cut[:, :2], e[:, :2].clamp(min=0), e[:, :2]),
                       torch.where(cut[:, 2:], e[:, 2:].clamp(max=0), e[:, 2:])], 1)
        return huber(e).sum(1)

    def _radar_points(self, center, yaw, size):
        """The accepted points lie on the border of the box, on the side that faces the sensor."""
        i = self.point_of
        p = self.points - center[i]
        c, s = yaw.cos()[i], yaw.sin()[i]
        x, y = p[:, 0] * c + p[:, 1] * s, -p[:, 0] * s + p[:, 1] * c
        ax, ay = x.abs() - size[i, 0] / 2, y.abs() - size[i, 1] / 2
        outside = torch.sqrt(ax.clamp(min=0) ** 2 + ay.clamp(min=0) ** 2 + 1e-6)
        inside = torch.maximum(ax, ay).clamp(max=0)
        behind = (p * self.ray[i]).sum(1).clamp(min=0)
        e = (huber(outside / .3) + .5 * huber(inside / .5) + huber(behind / .4)) * self.radar[i]
        return torch.zeros(self.n).index_add(0, i, e) * 2 / (self.points_per_row + 1)

    def _camera_distance(self, center, yaw, size):
        """Mixture of two Gaussians and a small constant part for wrong distances."""
        distance, share, sigma, wide = self.trust.T
        c = (center[:, 0] * yaw.cos() + center[:, 1] * yaw.sin()).abs() / center.norm(dim=1)
        half = 1 / torch.maximum(c / (size[:, 0] / 2), (1 - c * c).clamp(min=1e-6).sqrt() / (size[:, 1] / 2))
        # the distance of a truck refers to its near side: use the half extent of the fitted box
        long_ = (self.label == TRUCK) & (distance > 4.)
        expected = torch.where(long_, distance.clamp(min=4.) - SURFACE_TO_CENTER["Truck"] + half, distance)
        x = (center.norm(dim=1) / expected).log()
        narrow = share.log() - .5 * (x / sigma) ** 2
        broad = ((1 - share) * sigma / wide).log() - .5 * (x / wide) ** 2
        constant = (OUTLIER * sigma * (2 * math.pi) ** .5 / math.log(100.)).log()
        return -torch.logaddexp(torch.logaddexp(narrow, broad), constant)

    def _motion(self, energy, center, yaw):
        """Vehicles do not slide sideways, turn slowly, keep their velocity; standing ones stay."""
        i = self.pair
        step, h = center[i + 1] - center[i] + self.pair_shift, yaw[i]
        e = huber((-step[:, 0] * h.sin() + step[:, 1] * h.cos()) / .3) * (self.label[i] != PEDESTRIAN)
        e = e + 2 * (1 - (2 * (yaw[i + 1] - yaw[i])).cos()) / (.1 ** 2) * .25
        e = e + torch.where(self.moving[i], torch.zeros_like(e), huber(step.norm(dim=1) / .3))
        energy = energy.index_add(0, i, e)
        if len(self.triple):
            v = step / self.pair_time[:, None]
            energy = energy.index_add(0, self.triple + 1, huber((v[self.second] - v[self.first]).norm(dim=1)))
        return energy

    def energy(self, center, bottom, yaw, log_size, mean, spread, kind):
        """Energy of every track. ``kind``: row of the size prior of each track."""
        size = log_size.exp()[self.of]
        e = self._box_edges(center, bottom, yaw, size) + self._radar_points(center, yaw, size)
        e = e + self._camera_distance(center, yaw, size)
        if self.use_motion:
            e = self._motion(e, center, yaw)
        total = torch.zeros(self.m).index_add(0, self.of, e)
        total = total + (.5 * ((log_size - mean[kind]) / spread[kind]) ** 2 + spread[kind].log()).sum(1)
        return total + .5 * torch.zeros(self.m).index_add(0, self.of, (bottom - self.start_bottom) ** 2)

    def solve(self, start, mean, spread, kind, steps):
        p = [x.clone().requires_grad_() for x in start]
        optimizer = torch.optim.Adam([dict(params=[x], lr=lr) for x, lr in zip(p, (.12, .03, .03, .02))])
        for i in range(steps):
            for group in optimizer.param_groups:
                group["lr"] *= .985 if i > steps // 3 else 1
            e = self.energy(*p, mean, spread, kind)
            optimizer.zero_grad()
            e.sum().backward()
            optimizer.step()
        with torch.no_grad():
            return [x.detach() for x in p], self.energy(*p, mean, spread, kind)

    def fit(self):
        mean = _tensor([[math.log(v) for v in TYPICAL_SIZE[c]] for c in CLASSES] + [LOG_LONG])
        spread = _tensor(SIZE_SPREAD)
        # first round: standing objects along or across the road, trucks single or articulated
        runs, kinds = [], []
        for long_ in (False, True):
            for turn in (0., math.pi / 2):
                kind = torch.where((self.track_label == TRUCK) & long_, torch.full_like(self.track_label, LONG), self.track_label)
                yaw = self.start_yaw + torch.where(self.moving, torch.zeros(self.n), torch.full((self.n,), turn))
                along = (self.ray[:, 0] * yaw.cos() + self.ray[:, 1] * yaw.sin()).abs()
                deeper = torch.where(kind[self.of] == LONG, 5.25 * along, torch.zeros(self.n))
                start = self.start + self.ray * deeper[:, None], self.start_bottom, yaw, mean[kind]
                runs.append(self.solve(start, mean, spread, kind, STEPS[0]))
                kinds.append(kind)
        cost = torch.stack([e for _, e in runs])
        cost[1] += 1.
        cost[3] += 1.                 # across the road only if clearly better
        best = cost.argmin(0)
        rows, tracks = torch.arange(self.n), torch.arange(self.m)
        state = [torch.stack([p[j] for p, _ in runs])[best[self.of], rows] for j in range(3)]
        state.append(torch.stack([p[3] for p, _ in runs])[best, tracks])
        kind = torch.stack(kinds)[best, tracks]
        difference = torch.minimum(cost[2], cost[3]) - torch.minimum(cost[0], cost[1])
        self._learn_sizes(state[3], kind, mean)
        for steps in STEPS[1:ROUNDS]:
            state, _ = self.solve(state, mean, spread, kind, steps)
            self._learn_sizes(state[3], kind, mean)
        center, bottom, yaw, log_size = state
        return Fit(self.rows, center.numpy() + self.origin[:, :2], bottom.numpy(), yaw.numpy(),
                   log_size.exp().numpy()[self.track], self.track, difference.numpy()[self.track], self.frames[self.track])

    def _learn_sizes(self, log_size, kind, mean):
        long_enough = torch.tensor(self.frames >= 4)
        for c in range(len(mean)):
            z = log_size[(kind == c) & long_enough]
            if len(z) >= 15:
                mean[c] = .5 * mean[c] + .5 * z.median(0)[0]


def complete_boxes(detections, camera, probability, track, reliability, use_motion=True, threads=4):
    """Fits the boxes of all tracks. RCLabel averages a fit with and one without the motion term."""
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    observations = _observations(detections, camera, probability, track, reliability)
    return _Problem(detections, observations, use_motion).fit()
