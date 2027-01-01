"""PLOT and MonoSOWA on simulated objects, and the reader of View-of-Delft."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from rclabel import depth_baselines, video_baselines as vb
from rclabel.data import vod

rng = np.random.default_rng(0)


def test_rigid_motion():
    R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    R *= np.sign(np.linalg.det(R))
    a = rng.normal(size=(60, 3))
    found = vb.rigid(a, a @ R.T + [1, 2, 3])
    assert np.allclose(found[0], R) and np.allclose(found[1], [1, 2, 3]) and found[2] < 1e-9


@pytest.mark.parametrize("window, limit", [(1, .5), (9, .1)])
def test_joined_box_of_a_moving_car(window, limit):
    """The car drives past the camera; each image shows one half of it, the joined points show all of it."""
    yaw, shape = np.arctan2(1, 3), rng.uniform(-.5, .5, (600, 3)) * [4.6, 1.9, 1.5]
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    centers = [np.array([20., -8, .8]) + k * np.array([3., 1, 0]) for k in range(9)]
    whole = [shape @ R.T + c for c in centers]
    motion = [vb.rigid(a, b) for a, b in zip(whole, whole[1:])]
    parts = [w[(shape[:, 0] < .8) if k < 4 else (shape[:, 0] > -.8)] for k, w in enumerate(whole)]
    center, angle, size = vb.joined_box(parts, motion, 4, window, 0)
    error = np.hypot(*(center - centers[4][:2]))
    assert error < limit if window > 1 else error > limit
    if window > 1:
        assert abs((angle - yaw + np.pi / 2) % np.pi - np.pi / 2) < .02 and np.allclose(size, [4.6, 1.9], atol=.1)


def test_links_follow_the_displacement():
    def entry(x0, y0, x1, y1):
        m = np.ones((y1 - y0, x1 - x0), np.uint8)
        uv = np.c_[rng.integers(x0, x1, 200), rng.integers(y0, y1, 200), np.ones(200)].astype(np.float32)
        return uv, (x0, y0, m.shape, np.packbits(m))
    shift = np.stack([np.full((300, 500), 20.), np.full((300, 500), 5.)])
    now, then = {1: entry(50, 60, 110, 100), 2: entry(300, 60, 360, 100)}, {8: entry(320, 65, 380, 105), 9: entry(70, 65, 130, 105)}
    out = vb.match(shift, np.ones((2, 300, 500)), 1., now, then)
    assert {a: v[0] for a, v in out.items()} == {1: 9, 2: 8}
    assert np.allclose(out[1][1] - now[1][0][:, :2], [20, 5])


def _video(step):
    """A parked car seen from a moving vehicle in 8 images, ``step`` seconds apart."""
    car = np.array([20., 3.]) + rng.uniform(-.5, .5, (300, 2)) * [4., 1.8]
    K, R = np.array([[1000., 0, 800], [0, 1000, 450], [0, 0, 1]]), np.array([[0., 0, 1], [-1, 0, 0], [0, -1, 0]])
    detections, depth = [], {}
    for k in range(8):
        o = np.array([k * 1., 0, 1.5])
        local = np.c_[car + rng.normal(0, .05, car.shape) - o[:2], np.zeros(len(car))] @ R
        detections.append(SimpleNamespace(scene="s", camera="c", label="Car", time=k * step * 1e6, origin=o, K=K, R=R,
                                          background=False, key=(k, "c")))
        depth[k] = np.c_[(local / local[:, 2:]) @ K.T[:, :2], local[:, 2]], None
    return detections, depth


def test_only_a_dense_video_is_linked():
    """The mistake found in an earlier version: depth in every fourth image only, so nothing was linked."""
    for step, tracks in ((.5, 1), (2., 8)):
        detections, depth = _video(step)
        position = {i: np.median(depth_baselines.depth_points(detections[i], v[0]), 0) for i, v in depth.items()}
        assert len(depth_baselines.link(detections, position)) == tracks


def test_both_methods_place_a_parked_car():
    detections, depth = _video(.5)
    links = {k: (k + 1, depth[k + 1][0][:, :2], np.ones(len(depth[k][0]))) for k in range(7)}
    plot = vb.plot(detections, depth, links, {"Car": dict(window=5, percentile=0)}, {2, 6}, 1)
    sowa = depth_baselines.monosowa(detections, depth, {"Car": dict(window=1., limit=.5)}, {2, 6}, 1)
    assert set(plot) == set(sowa) == {2, 6}
    assert all(np.hypot(*(p - [20, 3])) < .5 for p in plot.values())
    assert all(np.hypot(*(p - [20, 3])) < 2. for p in sowa.values())


def test_view_of_delft(tmp_path):
    """Two drives; an object at a known place is read from the radar and from the annotation."""
    for name in ("lidar/training/pose", "lidar/training/calib", "lidar/training/label_2", "radar/training/calib", "radar/training/velodyne"):
        (tmp_path / name).mkdir(parents=True)
    camera = np.array([[0., 0, 1], [-1, 0, 0], [0, -1, 0]])                  # columns: camera axes in the world
    to_camera = np.c_[camera.T, [0, 0, 0]]                                   # radar at the camera, x forward
    text = "P2: 1000 0 960 0 0 1000 600 0 0 0 1 0\nTr_velo_to_cam: " + " ".join(map(str, to_camera.ravel())) + "\n"
    point = np.array([[20, 1, -1., 5, -4, 0, 0]], np.float32)
    for n in range(12):
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = camera, [n * .5 + (100 if n >= 6 else 0), 0, 1.3]
        (tmp_path / f"lidar/training/pose/{n:05d}.json").write_text(json.dumps(dict(odomToCamera=pose.ravel().tolist())))
        for sensor in ("lidar", "radar"):
            (tmp_path / f"{sensor}/training/calib/{n:05d}.txt").write_text(text)
        point.tofile(tmp_path / f"radar/training/velodyne/{n:05d}.bin")
        (tmp_path / f"lidar/training/label_2/{n:05d}.txt").write_text(f"Car 7 0 0 900 500 1000 600 1.5 1.8 4.2 -1 1.3 20 {-np.pi / 2}\n")
    cfg = SimpleNamespace(root=tmp_path, sweep_window=.2, path=lambda f: str(tmp_path / f))
    assert [(name, len(v)) for name, v, _ in vod.drives(tmp_path)] == [("vod_00000", 6), ("vod_00006", 6)]
    frames = vod.build_index(cfg, ["vod_00006"])
    assert [int(f.token, 16) for f in frames] == [6, 11] and {f.scene for f in frames} == {"vod_00006"}
    scan = frames[0].radars["RADAR_FRONT"] if hasattr(frames[0], "radars") else frames[0].radar
    assert np.allclose(vod.read_scan(cfg, scan)[0, :3], [103 + 20, 1, .3], atol=1e-3)
    truth = vod.load_annotations(cfg, frames)[frames[0].token][0]
    assert np.allclose(truth["center"], [103 + 20, 1, .75], atol=1e-6) and truth["size"] == (4.2, 1.8, 1.5)
    assert abs(truth["R"][:2, 0] @ [1, 0]) > .999 and truth["category"] == "vehicle.car"
