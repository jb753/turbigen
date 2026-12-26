"""Tests for the gain that a knob learns.

Test cases:
- test_no_moves_leave_the_declared_gain: the first step is as ever
- test_a_linear_error_is_nulled_from_a_poor_gain: in a few steps, for either sign
- test_a_stalled_error_does_not_raise_the_gain: what a fitted slope got wrong
- test_the_wrong_sign_is_never_learned: nor more than a factor of the declared
- test_a_clip_that_binds_grows: and goes back once the answer is passed
- test_the_loop_learns_only_when_asked: and from the errors of every iteration
"""

import dataclasses

import numpy as np
import pytest
from test_blade import build
from test_iterate import Fixed

from turbigen import Result, iterate
from turbigen.iterate import _learn, _loop


def march(error, gain, clip=0.0, n=12):
    u, e = [0.0], [error(0.0)]
    while abs(e[-1]) > 0.05 and len(u) < n:
        u.append(u[-1] + _learn.next_move(gain, clip, u, e))
        e.append(error(u[-1]))
    return u, e


def test_no_moves_leave_the_declared_gain():
    assert _learn.next_move(0.3, 0.0, [1.0], [2.0]) == pytest.approx(-0.6)
    assert _learn.next_move(0.3, 0.1, [1.0], [2.0]) == pytest.approx(-0.1)


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("factor", [0.2, 0.5, 1.8])
def test_a_linear_error_is_nulled_from_a_poor_gain(sign, factor):
    """The gain is `factor` of the reciprocal of the slope."""
    slope = sign * 4.0
    u, e = march(lambda u: slope * (u - 1.3), factor / slope)
    assert abs(e[-1]) <= 0.05 and len(u) <= 7


def test_a_stalled_error_does_not_raise_the_gain():
    stalled = _learn.learn_gain(0.2, np.full(6, 1.0), np.full(6, -1e-3))
    assert stalled == pytest.approx(0.2, rel=0.05)
    assert _learn.learn_gain(0.2, np.full(3, 1.0), np.zeros(3)) == pytest.approx(0.2)


def test_the_wrong_sign_is_never_learned():
    """A drift from elsewhere can move an error the wrong way, by any amount."""
    for gain in (0.2, -0.2):
        for change in (-50.0, -1.0, 0.1, 1.0, 50.0):
            got = _learn.learn_gain(gain, np.array([5.0]), np.array([change]))
            assert 1 / _learn.LIMIT <= got / gain <= _learn.LIMIT
            if change * gain < 0:
                assert got == pytest.approx(gain)


def test_a_clip_that_binds_grows():
    e = [9.0, 8.0, 7.0, 6.0, 5.0]
    assert _learn.stretch_clip(1.0, [], e[:1]) == 1.0
    assert _learn.stretch_clip(1.0, [1.0], e[:2]) == 2.0
    assert _learn.stretch_clip(1.0, [1.0, 2.0, 4.0], e[:4]) == 4.0
    assert _learn.stretch_clip(1.0, [1.0, 0.5], e[:3]) == 1.0
    assert _learn.stretch_clip(1.0, [1.0, 2.0], [9.0, 5.0, -3.0]) == 1.0


@pytest.mark.parametrize("learn", [False, True])
def test_the_loop_learns_only_when_asked(learn):
    knob = Fixed(slope=1.0, target=3.0, gain=0.2, tolerance=1e-2, learn_gain=learn)
    config = dataclasses.replace(build(), iterate=iterate.Iteration(correct=(knob,)))
    seen = []

    def run(config, i_iter):
        seen.append(float(config.mean_line.psi))
        return Result()

    _, _, converged = _loop.converge(config, run, max_iter=60)
    assert converged
    assert (len(seen) <= 8) == learn
    # The same first step, as nothing is known then
    assert seen[1] - seen[0] == pytest.approx(0.2 * (3.0 - seen[0]))
