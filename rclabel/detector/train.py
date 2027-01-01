"""Training and inference of the detector."""
import math
import time

import numpy as np
import torch
import torch.nn as nn

from ..constants import CLASSES
from .model import CELL, CELLS, IMAGE, BEVFusion

EPOCHS, BATCH, ACCUMULATE, LEARNING_RATE = 20, 8, 2, 2e-4
MAX_POINTS, MAX_BOXES = 2048, 200
SUPPRESSION = (4., 12., .175, .85)          # squared distance below which the weaker box is removed
YY, XX = np.mgrid[0:CELLS, 0:CELLS]


def heatmap_radius(l, w, overlap=.1):
    """Radius of the heat map peak, as in CenterPoint."""
    b, c = l + w, w * l * (1 - overlap) / (1 + overlap)
    r1 = (b + math.sqrt(max(b * b - 4 * c, 0))) / 2
    b, c = 2 * (l + w), (1 - overlap) * w * l
    r2 = (b + math.sqrt(b * b - 16 * c)) / 2
    a, b, c = 4 * overlap, -2 * overlap * (l + w), (overlap - 1) * w * l
    r3 = (b + math.sqrt(b * b - 4 * a * c)) / 2
    return max(2, int(min(r1, r2, r3)))


class Views(torch.utils.data.Dataset):
    """``labels``: {image: (boxes, ignored sectors)}; without labels no augmentation is applied."""

    def __init__(self, views, images, rows, labels=None):
        self.views, self.images, self.rows, self.labels = views, images, rows, labels

    def __len__(self):
        return len(self.rows)

    def _augment(self, image, K, E, points, boxes):
        import cv2
        r = np.random
        scale, angle = r.uniform(.9, 1.31), np.radians(r.uniform(-5.4, 5.4))
        A = np.array([[scale * np.cos(angle), -scale * np.sin(angle), 0], [scale * np.sin(angle), scale * np.cos(angle), 0], [0, 0, 1.]])
        size = np.array([IMAGE[1], IMAGE[0]])
        A[:2, 2] = size / 2 - A[:2, :2] @ (size / 2) + r.uniform(-1, 1, 2) * size * max(scale - 1, 0) / 2
        if r.rand() < .5:
            A = np.array([[-1, 0, IMAGE[1] - 1.], [0, 1, 0], [0, 0, 1]]) @ A
        image, K = cv2.warpAffine(image, A[:2], (IMAGE[1], IMAGE[0]), flags=cv2.INTER_LINEAR), A @ K
        k, flip, shift = r.uniform(.9, 1.1), -1. if r.rand() < .5 else 1., r.normal(0, .5, 3)
        axes = np.array([k, k * flip, k])
        G = np.diag([*axes, 1.])
        G[:3, 3] = shift
        points[:, :3] = points[:, :3] * axes + shift
        points[:, 4:6] *= k
        boxes[:, 1:4] = boxes[:, 1:4] * axes + shift
        boxes[:, 4:7] *= k
        boxes[:, 7] *= flip
        return image, K, G @ E, flip, shift

    def __getitem__(self, n):
        import cv2
        cv2.setNumThreads(0)
        n = self.rows[n]
        view, image = self.views[n], np.array(self.images[n][:, :, ::-1])
        K, E, points = view.K.astype(float), view.E.copy(), view.points.copy()
        boxes, ignored = self.labels[view.token, view.camera] if self.labels is not None else ([], [])
        boxes, flip, shift = np.array(boxes, float).reshape(-1, 8), 1., np.zeros(3)
        if self.labels is not None:
            image, K, E, flip, shift = self._augment(image, K, E, points, boxes)
        heat, weight = np.zeros((len(CLASSES), CELLS, CELLS), np.float32), np.ones((CELLS, CELLS), np.float32)
        azimuth = np.arctan2(((YY + .5 - CELLS / 2) * CELL - shift[1]) * flip, (XX + .5) * CELL - shift[0])
        for a, b in ignored:
            weight[(azimuth > a) & (azimuth < b)] = 0
        target, m = np.zeros((MAX_BOXES, 10), np.float32), 0
        for c, x, y, z, l, w, h, yaw in boxes:
            i, j = x / CELL, y / CELL + CELLS / 2
            a, b = int(i), int(j)
            if not (0 <= i < CELLS and 0 <= j < CELLS) or m >= MAX_BOXES:
                continue
            r = heatmap_radius(l / CELL, w / CELL)
            peak = np.exp(-((XX - a) ** 2 + (YY - b) ** 2) / (2 * ((2 * r + 1) / 6) ** 2))
            peak[(abs(XX - a) > r) | (abs(YY - b) > r)] = 0
            heat[int(c)] = np.maximum(heat[int(c)], peak)
            target[m] = c, b * CELLS + a, i - a, j - b, z, math.log(l), math.log(w), math.log(h), math.sin(yaw), math.cos(yaw)
            weight[max(0, b - 2):b + 3, max(0, a - 2):a + 3] = 1
            m += 1
        points[:, 3:] /= np.array([30, 10, 10])
        q = min(len(points), MAX_POINTS)
        padded, valid = np.zeros((MAX_POINTS, 6), np.float32), np.zeros(MAX_POINTS, bool)
        padded[:q], valid[:q] = points[:q], True
        t = torch.from_numpy
        return (t(image.transpose(2, 0, 1).copy()), torch.tensor(K, dtype=torch.float32), torch.tensor(E, dtype=torch.float32),
                t(padded), t(valid), t(heat), t(weight), t(target), m)


def _regression(output):
    return torch.cat([output[k] for k in ("reg", "height", "dim", "rot")], 1).flatten(2).permute(0, 2, 1)


def loss_of(outputs, heat, weight, target, count):
    """Gaussian focal loss of the heat maps and 0.25 x L1 loss of the box values."""
    total, used = 0., torch.arange(MAX_BOXES, device=heat.device)[None] < count[:, None]
    for c, o in enumerate(outputs):
        p, g = o["heatmap"][:, 0].sigmoid().clamp(1e-4, 1 - 1e-4), heat[:, c]
        peak = g.eq(1)
        focal = torch.where(peak, (1 - p) ** 2 * p.log(), (1 - g) ** 4 * p ** 2 * (1 - p).log())
        b, k = (used & (target[..., 0] == c)).nonzero(as_tuple=True)
        error = (_regression(o)[b, target[b, k, 1].long()] - target[b, k, 2:]).abs().sum()
        total = total - (focal * weight).sum() / peak.sum().clamp(min=1) + .25 * error / max(len(b), 1)
    return total


def decode(outputs, threshold=.03, top=100):
    """Per view an array of boxes: class, score, x, y, z, length, width, height, yaw."""
    out = [[] for _ in range(len(outputs[0]["reg"]))]
    for c, o in enumerate(outputs):
        score, i = o["heatmap"][:, 0].sigmoid().flatten(1).topk(500)
        r = torch.gather(_regression(o), 1, i[..., None].expand(-1, -1, 8))
        x, y = ((i % CELLS) + r[..., 0]) * CELL, ((i // CELLS) + r[..., 1] - CELLS / 2) * CELL
        found = torch.stack([torch.full_like(score, c), score, x, y, r[..., 2], *r[..., 3:6].exp().unbind(-1),
                             torch.atan2(r[..., 6], r[..., 7])], -1).cpu().numpy()
        for b, boxes in enumerate(found):
            kept = []
            for e in boxes[boxes[:, 1] > threshold]:
                if all((e[2] - k[2]) ** 2 + (e[3] - k[3]) ** 2 > SUPPRESSION[c] for k in kept):
                    kept.append(e)
                if len(kept) >= top:
                    break
            out[b] += kept
    return [np.array(sorted(v, key=lambda e: -e[1])[:top]).reshape(-1, 9) for v in out]


def _loader(dataset, train, workers):
    return torch.utils.data.DataLoader(dataset, BATCH, shuffle=train, drop_last=train, num_workers=workers,
                                       pin_memory=True, persistent_workers=train and workers > 0)


def train(views, images, labels, seed, weights, epochs=EPOCHS, workers=3, max_steps=None):
    """Trains with the labels of the views that ``labels`` holds; the number of steps does not depend on
    the number of labeled views."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rows = [n for n, v in enumerate(views) if (v.token, v.camera) in labels]
    epochs = round(epochs * len(views) / len(rows))
    model, loader = BEVFusion().cuda().train(), _loader(Views(views, images, rows, labels), True, workers)
    steps = max_steps or epochs * len(loader) // ACCUMULATE
    warm = min(500, max(steps // 8, 1))
    optimizer = torch.optim.AdamW(model.parameters(), LEARNING_RATE, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (1 / 3 + 2 / 3 * s / warm if s < warm else 1.) * (
        1e-3 + (1 - 1e-3) * .5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    scaler, start, batches = torch.amp.GradScaler(), time.time(), 0
    print(f"{len(rows)} views, {steps} steps", flush=True)
    while batches < steps * ACCUMULATE:
        for batch in loader:
            batch = [x.cuda(non_blocking=True) for x in batch]
            with torch.autocast("cuda", dtype=torch.float16):
                outputs = model(*batch[:5])
            loss = loss_of(outputs, *batch[5:])
            scaler.scale(loss / ACCUMULATE).backward()
            batches += 1
            if batches % ACCUMULATE == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 35.)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                schedule.step()
                if batches // ACCUMULATE % 100 == 0:
                    print(f"step {batches // ACCUMULATE}: loss {loss.item():.3f}, {time.time() - start:.0f} s", flush=True)
            if batches >= steps * ACCUMULATE:
                break
    torch.save(model.state_dict(), weights)
    return model


@torch.no_grad()
def predict(weights, views, images, workers=3):
    model = BEVFusion(pretrained=False).cuda()
    model.load_state_dict(torch.load(weights, map_location="cuda", weights_only=True))
    model.eval()
    out = []
    for batch in _loader(Views(views, images, range(len(views))), False, workers):
        with torch.autocast("cuda", dtype=torch.float16):
            outputs = model(*[x.cuda(non_blocking=True) for x in batch[:5]])
        out += decode(outputs)
    return out
