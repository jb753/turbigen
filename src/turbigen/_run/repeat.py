"""A repeating stage's inlet profile, followed while the flow is marched.

:class:`turbigen.iterate.Repeat` passes the exit profile back to the inlet once a
solve, so finding the profile takes several. With its `in_solver` set, and a solver
that can alter its boundary conditions as it goes, :class:`Follower` does the same
within one, by the iterator's own measurement and in its own coefficients.
"""

import logging
from types import SimpleNamespace

import ember.cut
import numpy as np

from turbigen.iterate import Repeat
from turbigen.result import Result
from turbigen._run import bconds

logger = logging.getLogger("turbigen")

RF = 0.3
"""Fraction of the way the inlet moves to the exit profile at each call [--].

On a half-size turbine stage 0.2 and 0.4 settle in as many steps, and 0.1 in a
fifth more.
"""

SETTLED = 0.5
"""Error counted as settled, in the iterator's tolerances [--].

Under one, as the mean flow the iterator goes on to measure is not quite the one
of any step.
"""


class Follower:
    """Move the inlet profile of a grid towards the one at its exit, when called.

    What a solver takes as `adjust`: it calls this with the grid every few steps,
    and is told whether the profile has settled. :attr:`config` is the config with
    the profile as it now stands.
    """

    def __init__(self, config, machine, iterator):
        self.config = config
        self.machine = machine
        self.iterator = iterator
        self.xr = machine.cut_planes(config.cuts.offset)[-1]
        self.warned = False

    def __call__(self, grid):
        try:
            error = self._measure(grid)
        except Exception as err:
            # A flow on its way from a guess can be one with no mean to take
            if not self.warned:
                logger.warning(f"Could not measure the exit profile, so far: {err}")
            self.warned = True
            return False

        iterator, config = self.iterator, self.config
        clip, tolerance = iterator.clips(config), iterator.tolerances(config)
        moved = {
            name: value - float(np.clip(RF * error[name], -clip[name], clip[name]))
            for name, value in iterator.unknowns(config).items()
        }
        self.config = iterator.with_unknowns(config, moved)
        bconds.apply_inlet(grid, self.machine, self.config.inlet_profile)
        return all(abs(error[k]) <= SETTLED * tolerance[k] for k in moved)

    def _measure(self, grid):
        """Return the iterator's error for the flow as it stands."""
        plane = ember.cut.structured_traverse(grid, self.xr)
        cuts = SimpleNamespace(plane=[plane])
        error = self.iterator.error(
            self.config, Result(machine=self.machine, cuts=cuts)
        )
        if not all(np.isfinite(list(error.values()))):
            raise ValueError("it is not finite")
        return error


def follower(config, machine):
    """Return a :class:`Follower` for `config`, or None.

    None unless a `repeat` iterator asks for one and the solver can call it. A solver
    that cannot is left to march as ever, with the profile passed back between solves.
    """
    asked = [
        it for it in config.iterate.correct if isinstance(it, Repeat) and it.in_solver
    ]
    if not asked:
        return None
    if not config.solver.can_adjust():
        logger.info(
            f"The {config.solver.type} solver cannot alter its inlet as it marches, so "
            "the repeating profile is passed back between iterations instead."
        )
        return None
    return Follower(config, machine, asked[0])
