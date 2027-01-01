"""The length of single trucks is learned from side views; occluded and cut trucks do not shorten it."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rclabel.constants import TYPICAL_SIZE
from rclabel.labels import Labeler


def labeler(lengths, angle, truncated=False, frames=5):
    n = len(lengths)
    fit = NS(center=np.tile([20., 0.], (n, 1)), yaw=np.full(n, angle), frames=np.full(n, frames), track=np.arange(n),
             size=np.c_[lengths, np.full(n, 2.5), np.full(n, 3.)])
    out = Labeler.__new__(Labeler)
    out.d = [NS(origin=np.zeros(3), truncated=(truncated, False, False, False)) for _ in range(n)]
    out.fits = [(fit, {i: i for i in range(n)})]
    return out, {i: .1 for i in range(n)}


def test_length_from_side_views():
    lengths = np.r_[np.full(30, 4.), np.full(30, 6.5)]              # half of the trucks are partly hidden
    x, kinds = labeler(lengths, np.pi / 2)
    assert x._single_length(kinds) == pytest.approx(6.5)
    assert x._single_length({i: .9 for i in kinds}) == TYPICAL_SIZE["Truck"][0]        # only long trucks


@pytest.mark.parametrize("change", [dict(angle=0.), dict(angle=np.pi / 2, truncated=True), dict(angle=np.pi / 2, frames=2)])
def test_typical_length_without_evidence(change):
    x, kinds = labeler(np.full(60, 5.), **change)
    assert x._single_length(kinds) == TYPICAL_SIZE["Truck"][0]
