"""Tests of single-sided clustering with a free number of points."""

import numpy as np
import pytest

import turbigen.mesh._clusterfunc.single as single

DMIN, DMAX, ER, X0 = 0.0049423543072688375, 0.025586406562689245, 1.2, 0.02013943534
"""A gap whose fewest cells, 48, end in a run of them at the largest size."""


@pytest.mark.parametrize("nudge", [0.0, -1e-13, -3e-14, 3e-14, 1e-13, 3e-13])
def test_rounding_does_not_decide_the_number_of_points(nudge):
    """Cells made at the largest size are not refused for rounding just over it."""
    x = single.free(DMIN * (1.0 + nudge), DMAX, ER, X0, 1.0)
    assert len(x) == 49


def test_the_limits_still_hold():
    dx = np.diff(single.free(DMIN, DMAX, ER, X0, 1.0))
    assert dx[0] == pytest.approx(DMIN, rel=1e-6)
    assert dx.max() <= DMAX * (1.0 + 1e-8)
    assert (dx[1:] / dx[:-1]).max() <= ER * (1.0 + 1e-8)
