"""Rotations, projections and overlaps."""
import cv2
import numpy as np


def rotation(q):
    """Rotation matrix of a quaternion (w, x, y, z)."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw_of(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def viewing_ray(box, K, R):
    """Viewing ray through the middle of a 2D box, scaled to a horizontal length of one."""
    ray = R @ np.linalg.inv(K) @ np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, 1.0])
    return ray / np.hypot(*ray[:2])


def project(points, K, R, origin):
    """World points -> pixel u, v and depth. Points closer than 1 m get u = v = -1e9."""
    cam = (points[:, :3] - origin) @ R
    front = cam[:, 2] > 1
    u = np.full(len(points), -1e9)
    v = u.copy()
    h = cam[front] @ K.T
    u[front], v[front] = h[:, 0] / h[:, 2], h[:, 1] / h[:, 2]
    return u, v, cam[:, 2]


def half_extent(direction, yaw, size):
    """Distance from the centre of a rectangle to its border along a direction."""
    c = abs(direction[0] * np.cos(yaw) + direction[1] * np.sin(yaw))
    s = max(1 - c * c, 1e-9) ** 0.5
    return 1 / max(c / (size[0] / 2), s / (size[1] / 2))


def iou_2d(box, boxes):
    """IoU of one axis-parallel box with many."""
    w = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    h = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    inter = w * h
    area = (box[2] - box[0]) * (box[3] - box[1])
    return inter / (area + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - inter)


def rectangle_overlap(offset, size_a, yaw_a, size_b, yaw_b):
    """Common area of two rotated rectangles; ``offset`` is centre a minus centre b."""
    a = ((float(offset[0]), float(offset[1])), (float(size_a[0]), float(size_a[1])), float(np.degrees(yaw_a)))
    b = ((0.0, 0.0), (float(size_b[0]), float(size_b[1])), float(np.degrees(yaw_b)))
    points = cv2.rotatedRectangleIntersection(a, b)[1]
    return 0.0 if points is None else cv2.contourArea(cv2.convexHull(points))


def box_corners(center, size, yaw):
    """Eight corners of a box with (length, width, height); ``center`` is the middle of the box."""
    l, w, h = size
    grid = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * (l, w, h)
    c, s = np.cos(yaw), np.sin(yaw)
    return grid @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + np.asarray(center)
