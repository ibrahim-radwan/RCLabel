"""Best position on the product of a camera map and a radar map in front of one camera.

Used by RCLabel for cars without a reliable cluster (with the learned camera uncertainty), and by
the RODNet teacher baseline for every object (with preset widths).
"""
import numpy as np

AZIMUTH_SIGMA = np.radians(1.)          # width of one radar point


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def best_position(distance, azimuth, center_range, point_azimuth, origin, half, sigma, sigma_azimuth, sigma_range,
                  allowed=None):
    """World position (x, y) with the highest score, or None without a radar point near the camera distance.

    ``distance``: camera distance to the object centre. ``center_range``: range of every radar point.
    ``sigma``: relative uncertainty of the camera distance. ``sigma_azimuth``: degrees.
    """
    width = sigma * distance
    difference = wrap(point_azimuth - azimuth)
    use = (abs(center_range + half - distance) < 4 * width) & (abs(difference) < np.radians(4 * sigma_azimuth))
    if allowed is not None:
        use &= allowed
    if not use.any():
        return None
    r = np.arange(max(1, distance - 3 * width), distance + 3 * width, .1)
    a = np.radians(np.linspace(-2.5 * sigma_azimuth, 2.5 * sigma_azimuth, 21))
    radar = (-.5 * ((r[:, None] - (center_range[use] + half)[None]) / sigma_range) ** 2)[:, None] \
        - (.5 * ((a[:, None] - difference[use][None]) / AZIMUTH_SIGMA) ** 2)[None]
    score = radar.max(-1) - .5 * ((r - distance) / width)[:, None] ** 2 \
        - (.5 * (a / np.radians(sigma_azimuth)) ** 2)[None]
    i, j = np.unravel_index(score.argmax(), score.shape)
    return origin[:2] + r[i] * np.array([np.cos(azimuth + a[j]), np.sin(azimuth + a[j])])
