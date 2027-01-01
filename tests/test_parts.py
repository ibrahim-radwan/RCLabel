"""Single functions against values that are known."""
import numpy as np
import torch

from rclabel.association import DensityNet
from rclabel.constants import CLASSES
from rclabel.data.annotations import join_trailers
from rclabel.geometry import iou_2d, rectangle_overlap, rotation, yaw_of
from rclabel.position_map import best_position


def test_geometry():
    R = rotation((np.cos(.2), 0, 0, np.sin(.2)))
    assert np.allclose(R @ R.T, np.eye(3)) and abs(yaw_of(R) - .4) < 1e-9
    assert abs(iou_2d((0, 0, 2, 2), np.array([[1, 0, 3, 2]]))[0] - 1 / 3) < 1e-9
    assert abs(rectangle_overlap((1, 0), (4, 2), 0, (4, 2), 0) - 6) < 1e-5
    assert abs(rectangle_overlap((0, 0), (4, 2), np.pi / 2, (4, 2), 0) - 4) < 1e-5


def test_number_of_weights():
    from rclabel.orientation import network
    assert sum(p.numel() for p in DensityNet().parameters()) == 8545
    assert sum(p.numel() for p in network().parameters()) == 793346


def test_position_map_prefers_supported_range():
    azimuth = np.radians(np.array([0., .1, -.1, 20.]))
    p = best_position(30., 0., np.array([29., 29.1, 28.9, 10.]), azimuth, np.zeros(3), 1.6, .08, .5, .3)
    assert np.hypot(p[0] - 30.6, p[1]) < .7


def test_tractor_and_trailer_are_joined():
    def box(category, x, length):
        return dict(instance=category, category=category, center=np.array([x, 0., 2.]), size=(length, 2.5, 4.), R=np.eye(3),
                    visibility=4, lidar_points=5)
    out = join_trailers([box("vehicle.trailer", 0., 12.), box("vehicle.truck", 9., 5.), box("vehicle.car", 30., 4.)])
    assert len(out) == 2
    truck = next(a for a in out if a["category"] == "vehicle.truck")
    assert abs(truck["size"][0] - 17.5) < 1e-9 and abs(truck["center"][0] - 2.75) < 1e-9


def test_detector_model_and_loss():
    from rclabel.detector.model import CELLS, BEVFusion
    from rclabel.detector.train import MAX_BOXES, decode, loss_of
    model = BEVFusion(pretrained=False).eval()
    assert round(sum(p.numel() for p in model.parameters()) / 1e6, 1) == 38.9
    E = torch.eye(4)[None]
    E[0, :3, :3] = torch.tensor([[0., 0, 1], [-1, 0, 0], [0, -1, 0]])
    K = torch.tensor([[[500., 0, 352], [0, 500, 128], [0, 0, 1]]])
    points = torch.rand(1, 50, 6) * torch.tensor([60., 20, 2, 1, 1, 1])
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 256, 704, dtype=torch.uint8), K, E, points, torch.ones(1, 50, dtype=torch.bool))
    assert len(out) == len(CLASSES) and out[0]["heatmap"].shape == (1, 1, CELLS, CELLS)
    heat, target = torch.zeros(1, 4, CELLS, CELLS), torch.zeros(1, MAX_BOXES, 10)
    cell = 64 * CELLS + 50
    heat[0, 0].view(-1)[cell] = 1
    target[0, 0] = torch.tensor([0, cell, .5, .5, 1, 1.4, .6, .4, 0, 1.])
    good = [{k: torch.zeros_like(v) for k, v in o.items()} for o in out]
    for o in good:
        o["heatmap"] -= 9
    good[0]["heatmap"].view(-1)[cell] = 9
    for k, v in dict(reg=target[0, 0, 2:4], height=target[0, 0, 4:5], dim=target[0, 0, 5:8], rot=target[0, 0, 8:]).items():
        good[0][k][0, :, 64, 50] = v
    count, weight = torch.tensor([1]), torch.ones(1, CELLS, CELLS)
    assert loss_of(good, heat, weight, target, count) < .1 < loss_of(out, heat, weight, target, count)
    boxes = decode(good)[0]
    assert len(boxes) == 1 and np.allclose(boxes[0, 2:4], (30.3, .3), atol=1e-4)


def test_average_precision():
    from types import SimpleNamespace

    from rclabel.detector.evaluation import average_precision
    box = (20., 0., 1., 4., 2., 1.5, 0.)
    view = SimpleNamespace(objects=[dict(label="Car", box=box, visible=True, inside=True),
                                    dict(label="Car", box=(40., 5., 1., 4., 2., 1.5, 0.), visible=False, inside=True)])
    exact = np.array([[0, .9, *box], [0, .8, 40.2, 5., 1., 4., 2., 1.5, 0.]])        # the second one is ignored
    assert all(abs(v - 100) < 1e-6 for k, v in average_precision([exact], [view], "Car").items() if k != "objects")
    false = np.array([[0, .95, 50., -8., 1., 4., 2., 1.5, 0.], [0, .9, *box]])
    assert abs(average_precision([false], [view], "Car")["center 1"] - 50) < 1e-6


def test_human_boxes_in_view():
    from types import SimpleNamespace as N
    from rclabel.visualize import in_view
    scan = N(pose=N(R=np.eye(3), origin=np.zeros(3)), K=np.array([[1000., 0, 500], [0, 1000, 300], [0, 0, 1]]))
    box = lambda x, z: dict(center=np.array([x, 0., z]), size=(4., 2., 1.5), R=np.eye(3))
    assert in_view(box(0, 10), scan, 1000) and in_view(box(6, 10), scan, 1000)       # second one: cut by the edge
    assert not in_view(box(9, 10), scan, 1000) and not in_view(box(0, -10), scan, 1000)


def test_depth_baselines_on_simulated_data(run):
    """Both methods return a position near the camera distance for every object."""
    from rclabel.depth_baselines import monosowa, polynomial
    for out in (monosowa(run.detections, run.depth, {"Car": {"window": 0., "limit": 1.}}, set(run.depth), workers=2),
                polynomial(run.detections, run.depth, run.cloud, {"Car": {"degree": 1}}, workers=2)):
        assert set(out) == {i for i in run.depth if not run.detections[i].background}
        assert all(np.isfinite(p).all() for p in out.values())


def test_polynomial_corrects_a_wrong_scale():
    from rclabel.depth_baselines import correction, fit_polynomial
    z = np.linspace(5, 80, 40)
    y = 1.2 * z
    y[::10] *= 3                                           # false returns
    assert abs(correction(fit_polynomial(z, y, 1), 40.) - 1.2) < .03
    assert correction(fit_polynomial(z[:2], y[:2], 1), 40.) == 1.


def test_box_is_fitted_again_at_its_final_distance():
    from types import SimpleNamespace as N
    from rclabel.geometry import box_corners
    from rclabel.refit import refit
    K, R = np.array([[1000., 0, 800], [0, 1000., 450], [0, 0, 1]]), np.array([[0., 0, 1], [-1, 0, 0], [0, -1, 0]])
    origin = np.array([5., 3., 1.5])

    def project(center, bottom, size, yaw):
        q = (box_corners((*center, bottom + size[2] / 2), size, yaw) - origin) @ R @ K.T
        q = q[:, :2] / q[:, 2:]
        return np.r_[q.min(0), q.max(0)]
    true = np.array([25., 5.]), 0., (4.4, 1.8, 1.6), .2
    d = N(label="Car", origin=origin, box=project(*true), K=K, R=R)
    fit = N(rows=[0], center=np.array([[45., 7.]]), bottom=np.array([-3.]))      # fitted twice as far away
    out = {0: N(center=np.array([25., 5.]), bottom=-1.6, height=1.7, size=(4.4, 1.8), yaw=.1)}
    assert refit([d], out, fit, (1600, 900)) == [0]
    v = out[0]
    assert abs(np.hypot(*(v.center - origin[:2])) - np.hypot(20., 2.)) < 1e-3
    assert abs(v.bottom + .1 - true[1]) < .1                                     # 0.1 m: height correction
    edges = project(v.center, v.bottom + .1, (*v.size, v.height - .1), v.yaw)
    assert np.abs(edges - d.box).max() < 5


def test_person_of_impossible_height_gets_a_typical_size():
    from types import SimpleNamespace as N
    from rclabel.refit import TALLEST_PERSON, refit
    K, R = np.array([[1000., 0, 800], [0, 1000., 450], [0, 0, 1]]), np.array([[0., 0, 1], [-1, 0, 0], [0, -1, 0]])
    d = N(label="Pedestrian", origin=np.zeros(3), box=np.array([770., 475., 830., 645.]), K=K, R=R)   # 1.7 m at 10 m
    fit = N(rows=[0], center=np.array([[10., 0.]]), bottom=np.array([-1.95]))    # distance unchanged
    out = {0: N(center=np.array([10., 0.]), bottom=-1.95, height=2.8, size=(.7, .6), yaw=0.)}
    assert refit([d], out, fit, (1600, 900)) == [0]
    assert 1.5 < out[0].height < TALLEST_PERSON
    ordinary = {0: N(center=np.array([10., 0.]), bottom=-1.95, height=1.7, size=(.7, .6), yaw=0.)}
    assert refit([d], ordinary, fit, (1600, 900)) == []
