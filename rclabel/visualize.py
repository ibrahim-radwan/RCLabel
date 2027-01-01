"""Label boxes in the image and in the bird's-eye view, next to the human boxes."""
import cv2
import numpy as np

from .evaluation import corners

COLORS = {"Car": "#1f77b4", "Truck": "#d95f02", "Pedestrian": "#c2185b", "Cyclist": "#2e7d32"}
EDGES = [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def _bgr(color):
    return tuple(int(color[i:i + 2], 16) for i in (5, 3, 1))


def in_view(annotation, scan, width):
    """Is a part of a human box between the left and the right edge of the image?"""
    signs = np.array(np.meshgrid([-.5, .5], [-.5, .5], [-.5, .5])).reshape(3, -1).T
    c = annotation["center"] + signs * annotation["size"] @ annotation["R"].T
    u, _, z = ((c - scan.pose.origin) @ scan.pose.R @ scan.K.T).T
    return bool(np.any((z > .5) & (u >= 0) & (u < width * z)))


def draw_boxes(image, scan, labels, names, thickness=3):
    """Draws the 3D boxes of one camera into a copy of the image."""
    image = image.copy()
    for label, name in zip(labels, names):
        c = (corners(label) - scan.pose.origin) @ scan.pose.R
        for a, b in EDGES:
            p, q = c[a], c[b]
            if max(p[2], q[2]) < .5:
                continue
            if min(p[2], q[2]) < .5:                       # cut the edge in front of the camera
                near, far = (p, q) if p[2] < q[2] else (q, p)
                near = far + (near - far) * (far[2] - .5) / (far[2] - near[2])
                p, q = near, far
            (u0, v0), (u1, v1) = [(k @ scan.K.T)[:2] / k[2] for k in (p, q)]
            if max(abs(v) for v in (u0, v0, u1, v1)) < 1e5:
                cv2.line(image, (int(u0), int(v0)), (int(u1), int(v1)), _bgr(COLORS[name]), thickness, cv2.LINE_AA)
    return image


def view(cfg, frame, camera, points, labels, names, truth, out, reach=80.):
    """One figure: image with boxes (left), radar points, labels and human boxes from above (right)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scan = frame.cameras[camera]
    R, origin = scan.pose.R, scan.pose.origin
    ahead = R[:2, 2] / np.hypot(*R[:2, 2])
    axes = np.array([[ahead[1], -ahead[0]], ahead])               # right, forward

    def local(xy):
        return (np.asarray(xy) - origin[:2]) @ axes.T

    image = draw_boxes(cv2.imread(cfg.path(scan.file)), scan, labels, names)
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2), width_ratios=(1.75, 1), layout="constrained")
    left.imshow(image[:, :, ::-1])
    left.axis("off")
    p = local(points[:, :2])
    inside = (p[:, 1] > 0) & (p[:, 1] < reach) & (abs(p[:, 0]) < reach / 2)
    dots = right.scatter(*p[inside].T, c=points[inside, 3], s=3, cmap="coolwarm", vmin=-15, vmax=15)
    figure.colorbar(dots, ax=right, label="speed over ground (m/s)", fraction=.045, pad=.02)

    def outline(center, size, yaw, **style):
        c, s = np.cos(yaw), np.sin(yaw)
        q = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1], [1, 1]]) * np.array(size[:2]) / 2
        right.plot(*local(q @ np.array([[c, s], [-s, c]]) + center).T, **style)

    for a in truth:
        outline(a["center"][:2], a["size"], np.arctan2(a["R"][1, 0], a["R"][0, 0]), color="black", lw=1)
    for label, name in zip(labels, names):
        outline(label.center, label.size, label.yaw, color=COLORS[name], lw=1.6)
    right.set(xlim=(-reach / 2, reach / 2), ylim=(0, reach), aspect="equal", xlabel="right (m)", ylabel="forward (m)")
    handles = [plt.Line2D([], [], color=c, label=n) for n, c in COLORS.items() if n in names]
    right.legend(handles=handles + [plt.Line2D([], [], color="black", lw=1, label="human")], fontsize=7, loc="upper right", framealpha=.9)
    figure.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(figure)
