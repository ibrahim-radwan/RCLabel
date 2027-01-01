"""BEVFusion (Liu et al., ICRA 2023) with camera and radar input, written without compiled operators.

The layers follow the public configuration camera+radar/resnet50 of github.com/mit-han-lab/bevfusion.
Differences: ground map in front of one camera, six radar features, four classes, no velocity output.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models.resnet import BasicBlock

from ..constants import CLASSES

CELLS, CELL = 128, .6                  # ground map: 76.8 m x 76.8 m
IMAGE = (256, 704)
OUTPUTS = dict(reg=2, height=1, dim=3, rot=2, heatmap=1)


def conv(i, o, kernel=3, stride=1, padding=1):
    return nn.Sequential(nn.Conv2d(i, o, kernel, stride, padding, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


def stage(i, o, blocks, stride):
    down = None
    if stride != 1 or i != o:
        down = nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
    return nn.Sequential(BasicBlock(i, o, stride, down), *[BasicBlock(o, o) for _ in range(blocks - 1)])


def cell_of(x, y):
    i, j = torch.floor(x / CELL).long(), torch.floor(y / CELL + CELLS / 2).long()
    return i, j, (i >= 0) & (i < CELLS) & (j >= 0) & (j < CELLS)


class Pyramid(nn.Module):
    """Four image scales -> 4 x 128 channels at 1/16 of the image size."""

    def __init__(self):
        super().__init__()

        def branch(layer):
            return nn.Sequential(layer, nn.BatchNorm2d(128, eps=1e-3, momentum=.01), nn.ReLU(True))
        self.branches = nn.ModuleList([
            branch(nn.Conv2d(256, 128, 4, 4, bias=False)), branch(nn.Conv2d(512, 128, 2, 2, bias=False)),
            branch(nn.ConvTranspose2d(1024, 128, 1, 1, bias=False)),
            branch(nn.ConvTranspose2d(2048, 128, 2, 2, bias=False))])

    def forward(self, scales):
        return torch.cat([b(x) for b, x in zip(self.branches, scales)], 1)


class LiftSplat(nn.Module):
    """Distributes the image features over 59 depths (1 m to 59 m) and adds them up per ground cell."""

    def __init__(self, i=512, channels=64):
        super().__init__()
        self.channels = channels
        depth = torch.arange(1., 60., 1.)
        self.net = nn.Conv2d(i, len(depth) + channels, 1)
        u, v = torch.linspace(0, IMAGE[1] - 1, IMAGE[1] // 16), torch.linspace(0, IMAGE[0] - 1, IMAGE[0] // 16)
        d, v, u = torch.meshgrid(depth, v, u, indexing="ij")
        self.register_buffer("rays", torch.stack([u * d, v * d, d], -1), persistent=False)

    def forward(self, x, K, E):
        n, depths = len(x), len(self.rays)
        x = self.net(x).float()
        p, x = x[:, :depths].softmax(1), x[:, depths:]
        g = torch.einsum("bij,dhwj->bdhwi", E[:, :3, :3] @ torch.inverse(K), self.rays) + E[:, None, None, None, :3, 3]
        i, j, ok = cell_of(g[..., 0], g[..., 1])
        ok &= g[..., 2].abs() < 10
        b = torch.arange(n, device=x.device).view(-1, 1, 1, 1).expand_as(i)
        features = (p[:, None] * x[:, :, None]).permute(0, 2, 3, 4, 1)[ok]
        out = x.new_zeros(n * CELLS * CELLS, self.channels)
        out.index_add_(0, (b * CELLS * CELLS + j * CELLS + i)[ok], features)
        return out.view(n, CELLS, CELLS, self.channels).permute(0, 3, 1, 2)


class RadarEncoder(nn.Module):
    """Four linear layers per radar point, then the maximum per ground cell."""

    def __init__(self, features=6):
        super().__init__()
        width = [features + 2, 128, 128, 128, 64]
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(a, b, bias=False), nn.BatchNorm1d(b, eps=1e-3, momentum=.01), nn.ReLU())
            for a, b in zip(width[:-1], width[1:])])

    def forward(self, points, valid):
        n = len(points)
        i, j, ok = cell_of(points[..., 0], points[..., 1])
        ok &= valid & (points[..., 2] > -5) & (points[..., 2] < 8)
        b = torch.arange(n, device=points.device)[:, None].expand_as(i)
        q, i, j, b = points[ok], i[ok], j[ok], b[ok]
        x = torch.cat([q[:, :1] / 76.8, q[:, 1:2] / 76.8 + .5, (q[:, 2:3] + 5) / 13, q[:, 3:],
                       q[:, :1] - (i[:, None] + .5) * CELL, q[:, 1:2] - (j[:, None] + .5 - CELLS / 2) * CELL], 1).float()
        for layer in self.layers:
            x = layer(x)
        cell = (b * CELLS * CELLS + j * CELLS + i)[:, None].expand(-1, 64)
        out = x.new_zeros(n * CELLS * CELLS, 64).scatter_reduce(0, cell, x, "amax", include_self=False)
        return out.view(n, CELLS, CELLS, 64).permute(0, 3, 1, 2)


class CenterHead(nn.Module):
    def __init__(self, i=256):
        super().__init__()
        self.shared = conv(i, 64)
        self.tasks = nn.ModuleList([
            nn.ModuleDict({k: nn.Sequential(conv(64, 64), nn.Conv2d(64, o, 3, padding=1)) for k, o in OUTPUTS.items()})
            for _ in CLASSES])
        for t in self.tasks:
            nn.init.constant_(t["heatmap"][1].bias, -2.19)

    def forward(self, x):
        x = self.shared(x)
        return [{k: layer(x).float() for k, layer in t.items()} for t in self.tasks]


class BEVFusion(nn.Module):
    """38.9 million weights. Input: image, intrinsics, camera pose in the map, radar points and their mask."""

    def __init__(self, pretrained=True):
        super().__init__()
        r = torchvision.models.resnet50(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.backbone = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        self.pyramid, self.lift, self.radar = Pyramid(), LiftSplat(), RadarEncoder()
        self.fusion = conv(128, 64)
        self.decoder = nn.ModuleList([stage(64, 128, 2, 2), stage(128, 256, 2, 2), stage(256, 512, 2, 1)])
        self.neck1 = nn.Sequential(conv(640, 256, 1, 1, 0), conv(256, 256))
        self.neck2 = conv(256, 256)
        self.head = CenterHead()
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, image, K, E, points, valid):
        x = self.stem((image.float() / 255 - self.mean) / self.std)
        scales = []
        for layer in self.backbone:
            x = layer(x)
            scales.append(x)
        camera = self.lift(self.pyramid(scales), K, E)
        with torch.autocast(points.device.type, enabled=False):
            radar = self.radar(points, valid)
        x, maps = self.fusion(torch.cat([camera, radar], 1)), []
        for layer in self.decoder:
            x = layer(x)
            maps.append(x)
        y = F.interpolate(maps[2], size=maps[0].shape[-2:], mode="bilinear", align_corners=True)
        y = self.neck1(torch.cat([y, maps[0]], 1))
        return self.head(self.neck2(F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=True)))
