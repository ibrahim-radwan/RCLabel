"""Final labels: decides between radar and camera, and combines both box fits.

1. position from the accepted cluster and the two fits, or from the camera distance
2. trucks: weighted mean of a single and an articulated truck; the length of the single truck is learned
3. cars without a reliable cluster: best position on the camera-radar map
4. a cluster of a car is rejected where the camera is expected to be more accurate, unless the
   camera distance has failed in the whole recording (e.g. in dense fog);
   pedestrians: radar range and camera distance weighted by their precision
5. size of cars, height above the road
"""
import collections

import numpy as np
from scipy.special import erf

from .constants import (ACCEPT_PROBABILITY, CARRY_SECONDS, CARRY_UNCERTAINTY, CLASS_INDEX, LONG_TRUCK,
                        MAX_CAMERA_DEVIATION, MAX_DEVIATION_PEDESTRIAN, RANGE_SIGMA_PEDESTRIAN,
                        SURFACE_TO_CENTER, TYPICAL_SIZE)
from .geometry import half_extent, project, sigmoid
from .position_map import best_position
from .types import Label

PROBABILITY_INTERVALS = ((.5, .8), (.8, .95), (.95, .99), (.99, 1.01))
MIN_PER_INTERVAL = 50
SIDE_VIEW, LENGTH_QUARTILE = .7, 75             # |cos| between viewing direction and heading; percentile of the lengths
MIN_FRAMES, MIN_SIDE_TRACKS = 4, 30             # for the learned length of a single truck
MAP_AZIMUTH, MAP_RANGE = .5, .3                 # sigma_b (degrees) and sigma_r (metres)
DEFAULT_HEIGHT = {c: s[2] for c, s in TYPICAL_SIZE.items()}
NEAR_RANGE, NEAR_COUNT = 20., 60
FAILED_SHARE, FAILED_COUNT = .9, 20               # failed camera distance: share and number of car clusters


class Labeler:
    """All inputs of the last step. ``fits``: box fits with and without the motion term."""

    def __init__(self, detections, cloud, camera, probability, track, reliability, fits, long_truck_share):
        self.d, self.cloud, self.camera = detections, cloud, camera
        self.p, self.track, self.reliability = probability, track, reliability
        self.fits = [(f, f.index()) for f in fits]
        self.long_share = long_truck_share

    # ---- helpers ---------------------------------------------------------------------------------
    def _trust(self, i):
        return self.reliability[CLASS_INDEX[self.d[i].label]]

    def _camera_center(self, i):
        """Camera distance; for persons without the learned shift."""
        shift = 0. if self.d[i].label == "Pedestrian" else self._trust(i).shift
        return self.camera[i] * np.exp(shift)

    def _best(self, i):
        """Most probable cluster and its probability."""
        if not self.d[i].clusters:
            return None, 0.
        k = int(self.p[i][:-1].argmax())
        return self.d[i].clusters[k], self.p[i][k]

    def _fitted(self, i):
        return [(f, index[i]) for f, index in self.fits if i in index]

    def _direction(self, i):
        v = (self.d[i].R @ np.linalg.inv(self.d[i].K) @
             np.array([(self.d[i].box[0] + self.d[i].box[2]) / 2, (self.d[i].box[1] + self.d[i].box[3]) / 2, 1.]))[:2]
        return v / np.hypot(*v)

    # ---- step 1 ----------------------------------------------------------------------------------
    def _seconds_to_radar(self):
        """Time from every frame of a track to the nearest frame with an accepted cluster."""
        fit, out = self.fits[0][0], {}
        members = collections.defaultdict(list)
        for i, t in zip(fit.rows, fit.track):
            members[t].append(i)
        for v in members.values():
            v.sort(key=lambda i: self.d[i].time)
            time = np.array([self.d[i].time for i in v]) / 1e6
            accepted = np.array([self._best(i)[1] >= ACCEPT_PROBABILITY for i in v])
            if accepted.any():
                out.update({i: float(abs(time[accepted] - t).min()) for i, t in zip(v, time)})
        return out

    def positions(self):
        wait, first, out = self._seconds_to_radar(), self.fits[0], {}
        for i, camera in self.camera.items():
            d = self.d[i]
            if d.background:
                continue
            trust, ray, origin = self._trust(i), self._direction(i), d.origin[:2]
            distance = self._camera_center(i)
            cluster, p = self._best(i)
            radar = cluster is not None and p >= ACCEPT_PROBABILITY
            if radar:
                shift = trust.shift if d.label == "Pedestrian" else 0.
                chosen = origin + (cluster.range + SURFACE_TO_CENTER[d.label]) * np.exp(-shift) * ray
                radar = abs(np.log(np.hypot(*(chosen - origin)) / distance)) / trust.sigma < MAX_CAMERA_DEVIATION
            fitted = self._fitted(i)
            centers = [f.center[j] for f, j in fitted]
            size, yaw = TYPICAL_SIZE[d.label][:2], 0.
            if fitted:
                f, j = fitted[0]
                size, yaw = f.size[j][:2], f.yaw[j]
            if radar:
                own = [] if centers and d.label in ("Truck", "Cyclist") else [chosen]
                center = np.mean(own + centers, 0)
            elif i in first[1] and wait.get(i, np.inf) <= CARRY_SECONDS and trust.sigma * distance > CARRY_UNCERTAINTY:
                center, radar = first[0].center[first[1][i]], True      # the track carries the position
            else:
                center = origin + distance * ray
            out[i] = Label(np.asarray(center)[:2], tuple(size), float(yaw), bool(radar))
        return out

    # ---- step 2 ----------------------------------------------------------------------------------
    def _truck_kinds(self):
        """Probability of "articulated" for every fitted truck, from the fit energy and the height."""
        rows = [i for i in self.fits[0][1] if self.d[i].label == "Truck"]
        if not rows:
            return {}
        fit, index = self.fits[0]
        track = np.unique([fit.track[index[i]] for i in rows], return_inverse=True)[1]
        n = track.max() + 1
        energy = np.bincount(track, [self._kind_energy(i) for i in rows], n) / np.bincount(track)
        height = np.full(len(rows), np.nan)
        for m, i in enumerate(rows):
            cluster, p = self._best(i)
            if p >= ACCEPT_PROBABILITY:
                height[m] = cluster.features[0]
        height = np.array([np.nanmedian(height[track == t]) if np.isfinite(height[track == t]).any() else np.nan
                           for t in range(n)])
        known = np.isfinite(height)
        h, share, ratio = height[known], self.long_share, np.zeros(n)
        q = sigmoid(np.log(share / (1 - share)) - energy)
        if known.sum() < 2:
            return {i: float(q[t]) for i, t in zip(rows, track)}

        def gaussian(w):
            mean = (w * h).sum() / w.sum()
            return mean, max(.06, np.sqrt((w * (h - mean) ** 2).sum() / w.sum()))

        for _ in range(200):
            (m1, s1), (m0, s0) = gaussian(q[known]), gaussian(1 - q[known])
            ratio[known] = np.clip(-.5 * ((h - m1) / s1) ** 2 - np.log(s1) + .5 * ((h - m0) / s0) ** 2 + np.log(s0), -3, 3)
            q = sigmoid(np.log(share / (1 - share)) - energy + ratio)
            share = float(np.clip(q.mean(), .02, .98))
        return {i: float(q[t]) for i, t in zip(rows, track)}

    def _kind_energy(self, i):
        return np.mean([f.kind_energy[j] / f.frames[j] for f, j in self._fitted(i)])

    def _single_length(self, kinds):
        """Length of a single truck in the recordings, learned from the fitted boxes without labels.

        Only a truck seen from the side shows its length. Occlusion can only make it look shorter, so the
        upper quartile over the tracks is used. The typical length is kept if too few tracks are available.
        """
        fit, index = self.fits[0]
        tracks = {}
        for i, q in kinds.items():
            j, d = index[i], self.d[i]
            ray = fit.center[j] - d.origin[:2]
            along = abs(ray @ [np.cos(fit.yaw[j]), np.sin(fit.yaw[j])]) / np.hypot(*ray)
            if q < .5 and fit.frames[j] >= MIN_FRAMES and along < SIDE_VIEW and not any(d.truncated):
                tracks[fit.track[j]] = fit.size[j][0]
        if len(tracks) < MIN_SIDE_TRACKS:
            return TYPICAL_SIZE["Truck"][0]
        return float(np.percentile(list(tracks.values()), LENGTH_QUARTILE))

    def adjust_trucks(self, labels):
        kinds, long_ = self._truck_kinds(), LONG_TRUCK[:2]
        single = self._single_length(kinds), TYPICAL_SIZE["Truck"][1]
        prior = np.log(self.long_share / (1 - self.long_share))
        for i, label in labels.items():
            if self.d[i].label != "Truck" or not self._fitted(i):
                continue
            q = kinds[i] if i in kinds else float(sigmoid(prior - self._kind_energy(i)))
            origin = self.d[i].origin[:2]
            ray = (label.center - origin) / np.hypot(*(label.center - origin))
            # the near side stays where it is, the centre moves behind it
            surface = half_extent(ray, label.yaw, label.size) if label.radar else SURFACE_TO_CENTER["Truck"]
            depth = q * half_extent(ray, label.yaw, long_) + (1 - q) * half_extent(ray, label.yaw, single)
            label.center = label.center + (depth - surface) * ray
            label.size = q * long_[0] + (1 - q) * single[0], single[1]

    # ---- steps 3 and 4 ---------------------------------------------------------------------------
    def map_position(self, i):
        d, trust = self.d[i], self._trust(i)
        points = self.cloud[d.token]
        _, _, z = project(points, d.K, d.R, d.origin)
        xy = points[z > 1][:, :2] - d.origin[:2]
        direction = d.R @ np.linalg.inv(d.K) @ np.array([(d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2, 1.])
        azimuth, distance = np.arctan2(direction[1], direction[0]), self.camera[i] * np.exp(trust.shift)
        best = best_position(distance, azimuth, np.hypot(*xy.T), np.arctan2(xy[:, 1], xy[:, 0]), d.origin,
                             SURFACE_TO_CENTER[d.label], trust.sigma, MAP_AZIMUTH, MAP_RANGE)
        return d.origin[:2] + distance * np.array([np.cos(azimuth), np.sin(azimuth)]) if best is None else best

    def person_position(self, i):
        """Radar range and corrected camera distance of a pedestrian, weighted by their precision.

        The radar counts with the association probability, and not at all beyond two camera widths. The
        body has no near side at a fixed distance from its centre, so its range is the position itself.
        """
        trust = self._trust(i)
        camera = self.camera[i] * np.exp(trust.shift)
        cluster, p = self._best(i)
        distance, radar = camera, False
        if cluster is not None:
            deviation = np.log((cluster.range + SURFACE_TO_CENTER["Pedestrian"]) / camera)
            if abs(deviation) < MAX_DEVIATION_PEDESTRIAN * trust.sigma:
                a, b = p / RANGE_SIGMA_PEDESTRIAN ** 2, 1 / (trust.sigma * camera) ** 2
                distance, radar = (a * cluster.range + b * camera) / (a + b), p >= ACCEPT_PROBABILITY
        return self.d[i].origin[:2] + distance * self._direction(i), radar

    def scenes_with_failed_camera(self):
        """Recordings in which nearly all chosen car clusters contradict the camera distance."""
        trust, contradicts = self.reliability[CLASS_INDEX["Car"]], collections.defaultdict(list)
        for i in self.camera:
            d = self.d[i]
            cluster, p = self._best(i)
            if d.label != "Car" or d.background or cluster is None or p < ACCEPT_PROBABILITY:
                continue
            x = np.log((cluster.range + SURFACE_TO_CENTER["Car"]) / (self.camera[i] * np.exp(trust.shift)))
            contradicts[d.scene].append(abs(x) >= MAX_CAMERA_DEVIATION * trust.sigma)
        return {s for s, v in contradicts.items() if len(v) >= FAILED_COUNT and np.mean(v) >= FAILED_SHARE}

    def less_accurate_than_camera(self, labels, name):
        """Detections of a class whose cluster is expected to be less accurate than the camera."""
        trust, half = self.reliability[CLASS_INDEX[name]], SURFACE_TO_CENTER[name]
        rows = [i for i, v in labels.items() if self.d[i].label == name and v.radar and self.d[i].clusters]
        if not rows:
            return []
        camera = np.array([self.camera[i] for i in rows])
        best = [self._best(i) for i in rows]
        p = np.array([b[1] for b in best])
        x = np.log([(b[0].range + half) for b in best] / (camera * np.exp(trust.shift)))

        def gauss(v, s):
            return np.exp(-.5 * (v / s) ** 2) / s

        def correct(v):
            return trust.share * gauss(v, trust.sigma) + (1 - trust.share) * gauss(v, trust.wide)

        outside = max(.4, trust.outside)
        camera_ok = trust.share * erf(1 / (trust.sigma * camera * 2 ** .5)) + \
            (1 - trust.share) * erf(1 / (trust.wide * camera * 2 ** .5))
        grid = np.linspace(-MAX_CAMERA_DEVIATION * trust.sigma, MAX_CAMERA_DEVIATION * trust.sigma, 401)
        norm_correct, norm_wrong = correct(grid).mean(), gauss(grid, outside).mean()
        radar_ok = np.ones(len(rows))
        for lo, hi in PROBABILITY_INTERVALS:
            w = (p >= lo) & (p < hi)
            if w.sum() < MIN_PER_INTERVAL:
                continue
            share = .7
            for _ in range(100):
                q = share * correct(x[w]) / norm_correct
                q = q / (q + (1 - share) * gauss(x[w], outside) / norm_wrong)
                share = q.mean()
            radar_ok[w] = q
        return [i for i, a, b in zip(rows, radar_ok, camera_ok) if a < b]

    # ---- step 5 ----------------------------------------------------------------------------------
    def complete(self, labels):
        """Height, bottom and the size of cars from the first fit."""
        fit, index = self.fits[0]
        car = [j for i, j in index.items() if self.d[i].label == "Car"]
        median = np.median(fit.size[car], 0) if car else None
        for i, label in labels.items():
            d = self.d[i]
            if i not in index:
                label.height = DEFAULT_HEIGHT[d.label]
                label.bottom = float(d.origin[2] + d.road_point[2])
                continue
            size = fit.size[index[i]]
            label.height, label.bottom = float(size[2]), float(fit.bottom[index[i]] + d.origin[2])
            if d.label == "Car":          # half of the measured deviation from the median, on a log scale
                length, width, height = TYPICAL_SIZE["Car"]
                label.size = length, width * float(size[1] / median[1]) ** .5
                label.height = height * float(size[2] / median[2]) ** .5

    def run(self):
        labels = self.positions()
        self.adjust_trucks(labels)
        for i, label in labels.items():
            if self.d[i].label == "Car" and not label.radar:
                label.center = self.map_position(i)
        failed = self.scenes_with_failed_camera()
        for i in self.less_accurate_than_camera(labels, "Car"):
            if self.d[i].scene in failed:
                continue
            labels[i].center, labels[i].radar = self.map_position(i), False
        for i, label in labels.items():
            if self.d[i].label == "Pedestrian":
                label.center, label.radar = self.person_position(i)
        self.complete(labels)
        return labels


def height_offset(detections, labels, fitted):
    """Median height of the fitted boxes above the road, per class, from near objects.

    The lower edge of a 2D box lies slightly above the projected lower edge of the 3D box, so fitted
    boxes float. ``fitted``: detections with a fitted box.
    """
    gaps = collections.defaultdict(list)
    for i, v in labels.items():
        if i not in fitted:
            continue
        d = detections[i]
        near = np.hypot(*(v.center - d.origin[:2])) < NEAR_RANGE
        if d.label in ("Car", "Truck") and d.score >= .3 and not (d.truncated[0] or d.truncated[2]) and near:
            gaps[d.label].append(v.bottom - ground_height(d, v.center))
    return {c: float(np.median(g)) for c, g in gaps.items() if len(g) >= NEAR_COUNT}


def ground_height(d, xy):
    """Height of the ground plane of the vehicle frame below a world position."""
    point, n = d.road_point + d.origin, d.road_normal
    return point[2] - (n[0] * (xy[0] - point[0]) + n[1] * (xy[1] - point[1])) / n[2]


def correct_height(detections, labels, fitted):
    """Puts the boxes on the road; the upper side stays where it is."""
    offset = height_offset(detections, labels, fitted)
    for i, v in labels.items():
        gap = offset.get(detections[i].label, 0.)
        v.bottom, v.height = v.bottom - gap, v.height + gap
    return offset
