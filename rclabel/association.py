"""Association of one detection with one of its radar clusters, or with none.

``DensityNet`` gives for every class one density of the measurements of the object and one of the
surroundings. It is trained with the marginal likelihood of all clusters of a detection, so no
annotation is needed. ``camera_reliability`` then learns by EM how far the camera distance deviates
from the radar, and adds this evidence.
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import CLASS_INDEX, CLASSES, HALF, MAX_CLUSTERS, NUM_FEATURES

EPOCHS, BATCH, LEARNING_RATE = 7, 128, 4e-3
MIN_COUNT = 60
IMPOSSIBLE = -1e4


@dataclass
class Evidence:
    """The clusters of all detections as arrays: n detections, 20 clusters."""
    x: np.ndarray            # (n, 20, 8) measurements
    valid: np.ndarray        # (n, 20)
    range: np.ndarray
    speed: np.ndarray
    center: np.ndarray       # (n, 20, 2)
    label: np.ndarray
    background: np.ndarray
    use: np.ndarray          # (n, 8): measurements that are defined for this box

    def __len__(self):
        return len(self.label)

    @property
    def any(self):
        return self.valid.any(1)


def collect(detections):
    n, k = len(detections), MAX_CLUSTERS
    e = Evidence(np.zeros((n, k, NUM_FEATURES), np.float32), np.zeros((n, k), bool), np.full((n, k), 1e4, np.float32),
                 np.zeros((n, k), np.float32), np.zeros((n, k, 2)),
                 np.array([CLASS_INDEX[d.label] for d in detections]), np.array([d.background for d in detections]),
                 np.ones((n, NUM_FEATURES), np.float32))
    for i, d in enumerate(detections):
        for j, c in enumerate(d.clusters):
            e.x[i, j], e.valid[i, j], e.range[i, j] = c.features, True, c.range
            e.speed[i, j], e.center[i, j] = c.speed, c.center
        _, top, _, bottom = d.truncated
        if top or bottom:
            e.use[i, 0] = 0           # the height of a cut box says nothing about the range
        if bottom:
            e.use[i, 7] = 0
    return e


class DensityNet(nn.Module):
    """8,545 weights: class embedding -> two Gaussian densities per measurement and a prior."""

    def __init__(self, features=NUM_FEATURES, width=64):
        super().__init__()
        self.features = features
        self.embedding = nn.Embedding(len(CLASSES), 32)
        self.body = nn.Sequential(nn.Linear(32, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.object = nn.Linear(width, 2 * features)
        self.surroundings = nn.Linear(width, 2 * features)
        self.prior = nn.Linear(width, 1)
        for layer in (self.object, self.surroundings):
            nn.init.normal_(layer.weight, std=.02)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.prior.weight)
        nn.init.constant_(self.prior.bias, 2.2)

    def _log_density(self, h, x, use):
        mean = h[:, None, :self.features]
        width = F.softplus(h[:, None, self.features:] + .54) + .15
        return -(.5 * ((x - mean) / width) ** 2 + width.log() + .919).mul(use[:, None]).sum(-1)

    def forward(self, x, valid, label, use):
        """Scores of the 20 clusters and of "none", and the log density of the surroundings."""
        h = self.body(self.embedding(label))
        around = self._log_density(self.surroundings(h), x, use)
        ratio = (self._log_density(self.object(h), x, use) - around).masked_fill(~valid, IMPOSSIBLE)
        prior = self.prior(h)[:, 0]
        clusters = ratio + (F.logsigmoid(prior) - valid.sum(1).clamp(min=1).log())[:, None]
        return torch.cat([clusters, F.logsigmoid(-prior)[:, None]], 1), (around * valid).sum(1)


def train_and_score(e, seed=0):
    """Trains the network on all detections with clusters; returns the scores (n, 21)."""
    torch.set_num_threads(1)          # small batches; one thread is fastest and repeatable
    torch.manual_seed(seed)
    x = e.x.copy()
    x[..., 7] = np.arcsinh(x[..., 7] * 2)
    known = x[e.any][e.valid[e.any]]
    mean, std = known.mean(0), known.std(0)
    std = np.where(std < 1e-6, 1., std)        # nuScenes radar gives no height
    # measurements first in memory: the order of summation decides the last digits, and training amplifies them
    x = torch.tensor(((x - mean) / std).transpose(2, 0, 1).copy()).permute(1, 2, 0).clamp(-6, 6).float()
    valid, label = torch.tensor(e.valid), torch.tensor(e.label)
    use = torch.tensor(e.use)
    background, nearest = torch.tensor(e.background), torch.tensor(e.range.argmin(1))
    net = DensityNet()
    optimizer = torch.optim.Adam(net.parameters(), LEARNING_RATE)
    rows = torch.tensor(np.where(e.any)[0])
    for epoch in range(EPOCHS):
        for group in optimizer.param_groups:
            group["lr"] = LEARNING_RATE * (.3 if epoch >= EPOCHS - 2 else 1)
        for j in rows[torch.randperm(len(rows))].split(BATCH):
            score, around = net(x[j], valid[j], label[j], use[j])
            # the first epoch starts from the nearest cluster, later ones sum over all explanations
            real = score.gather(1, nearest[j][:, None])[:, 0] if epoch == 0 else torch.logsumexp(score, 1)
            loss = -torch.where(background[j], around, real + around).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.)
            optimizer.step()
    with torch.no_grad():
        parts = [net(x[i], valid[i], label[i], use[i])[0] for i in torch.arange(len(e)).split(8192)]
    scores = torch.cat(parts).double().numpy()
    scores[~e.any, -1] = 0
    scores[~e.any, :-1] = IMPOSSIBLE
    return scores


#: limits of the values learned by EM: largest shift, narrow width (from, to), share of the narrow part (from, to)
MAX_SHIFT, SIGMA_RANGE, SHARE_RANGE = .1, (.03, .3), (.3, .95)


@dataclass
class Reliability:
    """Relative deviation between camera and radar distance of one class: two Gaussians."""
    shift: float = 0.        # m_c
    share: float = .6        # weight of the narrow part
    sigma: float = .08       # sigma_c, width of the narrow part
    wide: float = .25
    outside: float = .7      # width for clusters that are not the object

    def log_density(self, deviation):
        return np.logaddexp(np.log(self.share) + _log_gauss(deviation - self.shift, self.sigma),
                            np.log(1 - self.share) + _log_gauss(deviation - self.shift, self.wide))


def _log_gauss(x, s):
    return -.5 * (x / s) ** 2 - np.log(s)


def at_limit(reliability):
    """Classes whose learning stopped at a limit, which shows without annotations that it failed."""
    return [name for name, r in zip(CLASSES, reliability)
            if r.share <= SHARE_RANGE[0] + 1e-6 or abs(r.shift) >= MAX_SHIFT - 1e-6 or r.sigma >= SIGMA_RANGE[1] - 1e-6]


def camera_reliability(e, scores, camera):
    """EM over all detections with a camera distance. Adds the camera evidence to ``scores``."""
    distance = np.full(len(e), np.nan)
    for i, d in camera.items():
        distance[i] = d
    deviation = np.log((e.range + HALF[e.label][:, None]) / distance[:, None])
    deviation[~e.valid] = np.nan
    scores, out = scores.copy(), []
    for c in range(len(CLASSES)):
        rows = np.where((e.label == c) & e.any & ~e.background & np.isfinite(distance))[0]
        x = deviation[rows]
        ok = np.isfinite(x)
        r = Reliability(outside=max(.4, float(np.std(x[ok]))) if ok.any() else .7)
        x = np.where(ok, x, 0.)
        if len(rows) >= MIN_COUNT:
            for _ in range(40):
                narrow = np.log(r.share) + _log_gauss(x - r.shift, r.sigma)
                wide = np.log(1 - r.share) + _log_gauss(x - r.shift, r.wide)
                evidence = np.logaddexp(narrow, wide) - _log_gauss(x, r.outside)
                p = np.where(ok, scores[rows, :-1] + evidence, IMPOSSIBLE)
                p = np.exp(p - np.logaddexp.reduce(np.c_[p, scores[rows, -1]], 1)[:, None]) * ok
                part = np.exp(narrow - np.logaddexp(narrow, wide))
                g1, g2 = p * part, p * (1 - part)
                r.shift = float(np.clip((g1 * x).sum() / g1.sum(), -MAX_SHIFT, MAX_SHIFT))
                r.sigma = float(np.clip(np.sqrt((g1 * (x - r.shift) ** 2).sum() / g1.sum()), *SIGMA_RANGE))
                r.wide = float(np.clip(np.sqrt((g2 * (x - r.shift) ** 2).sum() / max(g2.sum(), 1e-6)), 1.5 * r.sigma, .6))
                r.share = float(np.clip(g1.sum() / p.sum(), *SHARE_RANGE))
        out.append(r)
        scores[rows, :-1] = np.where(ok, scores[rows, :-1] + r.log_density(x) - _log_gauss(x, r.outside), scores[rows, :-1])
    return scores, out


def probabilities(scores):
    return np.exp(scores - np.logaddexp.reduce(scores, 1, keepdims=True))
