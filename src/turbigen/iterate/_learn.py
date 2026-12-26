"""The gain of one knob, learned from the moves a design has already made.

A gain is a change of the knob over a change of its error, and is fitted here as
that: by least squares over the moves so far, held towards the declared gain, with
errors in tolerances. An error that stalls then says nothing, and leaves the gain
where it was declared. A slope fitted the other way up, as a Jacobian is, reads the
same stall as no response, and asks for an enormous step.

Each knob by itself. A handful of iterations, in which every knob moves every time,
cannot tell what one did to the error of another. Where the error went the way that
the sign of the gain rules out, the others moved it, and that move is left out.
"""

import numpy as np

HOLD = 0.25
"""Weight of the declared gain, as that of a move that changed the error by the
square root of this many tolerances."""

MEMORY = 0.5
"""Weight of each move over that of the one after it, as the response bends."""

LIMIT = 10.0
"""Most a gain may differ from the declared one, as a factor either way. Never in
sign, which is known."""

STRETCH = 4.0
"""Most a clip may grow, as a factor of the declared one."""


def learn_gain(gain, moves, changes):
    """Return the gain of a knob, given what it did.

    Parameters
    ----------
    gain : float
        The declared one, in units of the knob over tolerances of its error.
    moves : (n,) array
        Change of the knob over each iteration, oldest first.
    changes : (n,) array
        Change of its error over the same, in tolerances.

    """
    weight = MEMORY ** np.arange(len(moves))[::-1] * (moves * changes * gain > 0.0)
    fitted = HOLD * gain + np.sum(weight * moves * changes)
    fitted /= HOLD + np.sum(weight * changes**2)
    return gain * float(np.clip(fitted / gain, 1.0 / LIMIT, LIMIT))


def stretch_clip(clip, moves, errors):
    """Return the clip of a knob, doubled for each move in a row that it cut short.

    Back to the declared one once the error has changed sign, as the answer is then
    between two moves, or once a move was shorter than it.
    """
    now = clip
    for i, move in enumerate(moves):
        cut = abs(move) >= 0.99 * now
        onwards = errors[i] * errors[i + 1] > 0.0
        now = min(2.0 * now, STRETCH * clip) if cut and onwards else clip
    return now


def next_move(gain, clip, values, errors):
    """Return the change to make to a knob.

    `values` and `errors` are of every iteration so far, the last being the one to
    move from, with `errors` in tolerances and `gain` to match. A `clip` of zero is
    no limit.
    """
    values, errors = np.asarray(values, dtype=float), np.asarray(errors, dtype=float)
    moves = np.diff(values)
    change = -learn_gain(gain, moves, np.diff(errors)) * errors[-1]
    if clip:
        limit = stretch_clip(clip, moves, errors)
        change = float(np.clip(change, -limit, limit))
    return change
