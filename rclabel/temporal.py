"""Association over time: links detections to tracks, then infers the cluster of every frame.

The clusters of one track form a chain. The transition score compares two clusters of consecutive
frames under "same object" and "different objects"; the widths of both cases are learned by EM.
A forward and a backward pass give the probability of each cluster given the whole track.
"""
import collections

import numpy as np
from scipy.optimize import linear_sum_assignment

from .constants import MAX_LINK_SECONDS

GROUP = np.array([0, 0, 1, 2])          # car and truck may change into each other
NOT_LINKED = 4.5                        # cost above which a detection starts a new track
EM_TRACKS, EM_STEPS = 900, 4
CHANGE_STATE = -3.                      # score between a cluster and "none"
STAY = -.05

#: change of range, range change minus Doppler prediction, sideways step, implied height, ground offset
MEASURES = 5


def link(detections, e, probability):
    """Track number of every detection (-1: no radar cluster in the search region)."""
    height = np.where(e.use[:, :1] > 0, e.x[..., 0], np.nan)
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, d in enumerate(detections):
        if not d.background and e.valid[i].any():
            groups[d.scene, d.camera][d.time].append(i)
    track = -np.ones(len(detections), int)
    log_p = np.log10(np.maximum(probability[:, :-1], 1e-6))
    best = probability[:, :-1].argmax(1)
    count = 0
    for frames in groups.values():
        active = []                                  # track, last detection, position, velocity, time
        for t in sorted(frames):
            now = frames[t]
            active = [a for a in active if (t - a[4]) / 1e6 < MAX_LINK_SECONDS]
            cost, choice = np.full((len(active), len(now)), 1e3), np.zeros((len(active), len(now)), int)
            for m, (_, i, p, v, t0) in enumerate(active):
                dt = (t - t0) / 1e6
                ray = p - detections[i].viewpoint
                ray = ray / np.linalg.norm(ray)
                predicted = p + (e.speed[i, best[i]] * ray if v is None else v) * dt
                group = GROUP[e.label[i]]
                along, across = (1.5, 1.2) if v is not None else (2., 3.5 if group == 0 else 1.5)
                for n, j in enumerate(now):
                    if group != GROUP[e.label[j]]:
                        continue
                    k = e.valid[j].sum()
                    d = e.center[j, :k] - predicted
                    c = np.sqrt((d @ ray / along) ** 2 + (d @ np.array([-ray[1], ray[0]]) / across) ** 2)
                    c = c + np.nan_to_num(abs(height[j, :k] - height[i, best[i]]) / .25) - .6 * log_p[j, :k]
                    choice[m, n] = c.argmin()
                    cost[m, n] = c.min()
            taken = set()
            if active:
                for m, n in zip(*linear_sum_assignment(np.minimum(cost, NOT_LINKED))):
                    if cost[m, n] < NOT_LINKED:
                        number, _, p, v, t0 = active[m]
                        j = now[n]
                        q = e.center[j, choice[m, n]]
                        step = (q - p) / ((t - t0) / 1e6)
                        active[m] = number, j, q, step if v is None else .4 * v + .6 * step, t
                        track[j] = number
                        taken.add(n)
            for n, j in enumerate(now):
                if n not in taken:
                    track[j] = count
                    active.append((count, j, e.center[j, best[j]], None, t))
                    count += 1
    return track


def _log_mixture(x, h):
    share, s1, s2 = h
    return np.logaddexp(np.log(share) - .5 * (x / s1) ** 2 - np.log(s1),
                        np.log(1 - share) - .5 * (x / s2) ** 2 - np.log(s2))


class Chain:
    """Forward-backward inference over tracks (lists of detections in the order of time)."""

    def __init__(self, detections, e, scores):
        self.detections, self.e, self.scores = detections, e, scores
        self.height = np.where(e.use[:, :1] > 0, e.x[..., 0], np.nan)
        x = e.x.copy()
        self.ground = np.where(e.use[:, 7:8] > 0, np.arcsinh(x[..., 7] * 2), np.nan)
        self.count = e.valid.sum(1)
        #: per measure: (share, narrow, wide) for the same object and for different objects
        self.widths = [[(.7, .4, 2.), (.5, 3., 15.)] for _ in range(3)] + [[(.7, .1, .4), (.5, .5, 1.5)] for _ in range(2)]

    def _changes(self, i, j):
        e, dt = self.e, (self.detections[j].time - self.detections[i].time) / 1e6
        if dt > MAX_LINK_SECONDS:
            return None
        a, b = self.count[i], self.count[j]
        d = e.center[j, :b][None] - e.center[i, :a][:, None]
        ray = e.center[j, :b] - self.detections[j].viewpoint
        ray = ray / np.linalg.norm(ray, axis=1, keepdims=True)
        radial = (d * ray[None]).sum(-1)
        lateral = d[..., 0] * ray[None, :, 1] - d[..., 1] * ray[None, :, 0]
        speed = (e.speed[i, :a][:, None] + e.speed[j, :b][None]) / 2
        return np.stack([radial, radial - speed * dt, lateral, self.height[j, :b][None] - self.height[i, :a][:, None],
                         self.ground[j, :b][None] - self.ground[i, :a][:, None]], -1)

    def _transition(self, changes, a, b):
        score = np.zeros((a + 1, b + 1))
        if changes is not None:
            score[:] = CHANGE_STATE
            score[-1, -1] = STAY
            ratio = sum(np.nan_to_num(_log_mixture(changes[..., q], self.widths[q][0]) -
                                      _log_mixture(changes[..., q], self.widths[q][1])) for q in range(MEASURES))
            score[:-1, :-1] = np.clip(STAY + ratio, -8, 5)
        return score

    def infer(self, tracks, statistics=None):
        """{detection: probability of its clusters and of "none"}."""
        total, out = np.logaddexp.reduce, {}
        for v in tracks:
            single = [np.r_[self.scores[i, :self.count[i]], self.scores[i, -1]] for i in v]
            changes = [self._changes(i, j) for i, j in zip(v, v[1:])]
            steps = [self._transition(c, self.count[i], self.count[j]) for c, i, j in zip(changes, v, v[1:])]
            forward, backward = [single[0]], [np.zeros(len(single[-1]))]
            for s, u in zip(steps, single[1:]):
                forward.append(total(forward[-1][:, None] + s, axis=0) + u)
            for s, u in zip(steps[::-1], single[:0:-1]):
                backward.append(total(s + (u + backward[-1])[None], axis=1))
            backward = backward[::-1]
            for i, f, b in zip(v, forward, backward):
                out[i] = np.exp(f + b - total(f + b))
            if statistics is not None:
                for t, c in enumerate(changes):
                    if c is None:
                        continue
                    pair = forward[t][:, None] + steps[t] + (single[t + 1] + backward[t + 1])[None]
                    pair = np.exp(pair - total(pair.ravel()))[:-1, :-1].ravel()
                    for q in range(MEASURES):
                        if np.isfinite(c[..., q]).all():
                            statistics[q].append((c[..., q].ravel(), pair))
        return out

    def learn(self, tracks):
        """EM: inference with the current widths, then new widths from the pair probabilities."""
        for _ in range(EM_STEPS):
            statistics = [[] for _ in range(MEASURES)]
            self.infer(tracks, statistics)
            for q, pairs in enumerate(statistics):
                x = np.concatenate([a for a, _ in pairs])
                same = np.concatenate([b for _, b in pairs])
                for case, w in enumerate((same, 1 - same)):
                    share, s1, s2 = self.widths[q][case]
                    for _ in range(3):
                        l1 = np.log(share) - .5 * (x / s1) ** 2 - np.log(s1)
                        l2 = np.log(1 - share) - .5 * (x / s2) ** 2 - np.log(s2)
                        p = np.exp(l1 - np.logaddexp(l1, l2))
                        share = float(np.clip((w * p).sum() / w.sum(), .05, .95))
                        s1 = max(.03, np.sqrt((w * p * x * x).sum() / (w * p).sum()))
                        s2 = max(1.5 * s1, np.sqrt((w * (1 - p) * x * x).sum() / (w * (1 - p)).sum()))
                    self.widths[q][case] = share, s1, s2


def infer_tracks(detections, e, scores, probability, count, seed=0):
    """Probabilities over time and tracks of the first ``count`` detections. Further detections (other
    recordings) only help to learn the widths."""
    track = link(detections, e, probability)
    members = collections.defaultdict(list)
    for i in np.where(track >= 0)[0]:
        members[track[i]].append(i)
    tracks = [sorted(v, key=lambda i: detections[i].time) for v in members.values()]
    chain = Chain(detections, e, scores)
    long_ = [v for v in tracks if len(v) > 2]
    order = np.random.default_rng(seed).permutation(len(long_))[:EM_TRACKS]
    chain.learn([long_[i] for i in order])
    out = probability[:count].copy()
    for i, p in chain.infer([v for v in tracks if v[0] < count]).items():
        out[i] = 0
        out[i, :len(p) - 1] = p[:-1]
        out[i, -1] = p[-1]
    return out, track[:count]


def associate(detections, camera, extra=(), seed=0):
    """Association probabilities (n, 21), tracks and camera reliability of all detections.

    ``extra``: detections of further unlabeled recordings, used for learning only.
    """
    from .association import camera_reliability, collect, probabilities, train_and_score
    everything = list(detections) + list(extra)
    e = collect(everything)
    scores, reliability = camera_reliability(e, train_and_score(e, seed), camera)
    p, track = infer_tracks(everything, e, scores, probabilities(scores), len(detections), seed)
    return p, track, reliability
