"""Flow solvers.

A :class:`Solver` is a config node that marches a grid. The family exists so a
config can name one by ``type:``; a member holds the settings and runs them.

The ember member is the whole integration::

    class Ember(Solver, ember.solver.Solver):
        type: ClassVar[str] = "ember"

Nothing is restated and nothing is delegated. :class:`ember.solver.Solver` is
already a frozen dataclass of plain scalars that carries ``run(grid)``, so
inheriting it gives the fields, the defaults and the march at once, and the
config protocol supplies the rest --- ``type:`` dispatch, unknown keys rejected
by name, values converted against ember's own annotations, and every resolved
default written into the archived config.

That matters more than it sounds: a schema copied by hand is a schema that
drifts from the solver it describes, with nothing to check it.
"""

import logging
from typing import ClassVar

import ember.solver

from turbigen.node import Node

try:
    import ember.plugins.ts as ember_ts
except ImportError:  # the Turbostream plugin is optional
    ember_ts = None

logger = logging.getLogger("turbigen")


class Solver(Node):
    """Base for flow solvers.

    One field, and it is deliberately the only one. Everything else a solver
    needs is its own, and a convergence verdict belongs to the history a run
    produces rather than to the settings that produced it.

    A solver is also expected to carry ``soft()``, returning a copy of itself
    detuned for a robust start. Not declared here, because the one solver there
    is inherits a working one from :class:`ember.solver.Solver` and a stub would
    only shadow what it already has; a family member without one fails at the
    call site, naming the method it lacks.
    """

    n_step_soft: int = 0
    """Steps of a detuned march to run before the real one; 0 for none [--].

    Buys robustness where the guess is poor, by marching ``soft()`` -- the same
    problem on the same grid, with settings that survive a start the production
    ones cannot -- and leaving the field it reaches for the real march to
    continue from. Nothing else of it is kept.

    Runs once per invocation: the `run` verb, or the first iteration of an
    `iterate`, whatever guess or restart field the grid is carrying. Later
    iterations and the points of a `chic` sweep start from a solution already,
    which is what this exists to stand in for. A later iteration that diverges
    anyway is what :attr:`n_step_retry` is for.

    The steps are not free, so this is off unless asked for. ``soft()`` names
    its own count and this replaces it, because how long to spend on a robust
    start is a property of the case rather than of the solver.
    """

    n_step_retry: int = 0
    """Steps of a detuned march to retry a diverged hard start with; 0 for none [--].

    A solve that had no soft start --- an `iterate` iteration after the first,
    or a `run` with :attr:`n_step_soft` at zero --- and diverges is rebuilt from
    the field it started from and marched again, behind this many steps of
    ``soft()``. Once: a retry that diverges too is the failure recorded.

    A chained restart is a solution to the design before the corrector moved
    it, and a large enough step --- blade counts, recamber and loss all at once
    --- can blow that field up at a mixing plane within a few tens of steps,
    where a short detuned start carries it through to the same answer. Paying
    for a soft start on every iteration would cost most of a second march each
    time for the few that need one; this pays only on those.

    Not for the points of a `chic` sweep, where a divergence near a limit is the
    answer the bisection is looking for.
    """

    def __post_init__(self):
        # Checked when the config loads, so a bad count is a message rather
        # than an ember error about an averaging window after the mesh is paid
        # for.
        counts = dict(n_step_soft=self.n_step_soft, n_step_retry=self.n_step_retry)
        for name, value in counts.items():
            if value < 0:
                raise ValueError(
                    f"solver.{name} must be >= 0, got {value}. It "
                    "is a number of steps to march, and 0 is how it is declined."
                )
        if (post_init := getattr(super(), "__post_init__", None)) is not None:
            post_init()

    def solve(self, grid, workdir=None):
        """March `grid` in place and return its convergence history.

        `workdir` is the directory this run keeps its files in, for a solver
        that runs outside the process; one that runs in memory ignores it.
        Every member is an ember solver underneath, whose ``run`` takes both,
        so this is the whole of the call.
        """
        return self.run(grid, workdir)

    def converged(self, history):
        """Return whether a run that produced `history` converged.

        Divergence only, for now. :meth:`ember.convergence_history.
        ConvergenceHistory.check_convergence` disables its residual-decay and
        residual-slope criteria at their defaults and always checks divergence,
        so calling it bare is exactly that -- and is the call that grows
        thresholds later without changing this signature.
        """
        return bool(history.check_convergence())

    def yplus_law(self):
        """Return the wall law y+ is read under for a solution this marched.

        The law ember's own wall treatment uses, which is a setting only ember
        has; another solver's solution is read under ember's default.
        """
        return "fit"


class Ember(Solver, ember.solver.Solver):
    """The ember explicit time-marching solver.

    Every field and ``run`` itself come from :class:`ember.solver.Solver`, so
    the settings this accepts are whatever ember accepts, always, and
    :meth:`Solver.options` lists them.

    Its defaults are ember's too: a config states only what its case needs otherwise.
    """

    type: ClassVar[str] = "ember"

    # Restated to carry a description, which ember does not give it.
    n_step: int
    """Number of time steps to march [--]."""

    def yplus_law(self):
        return self.wall_law


if ember_ts is not None:

    class TS3(Solver, ember_ts.TS3Solver):
        """Turbostream 3, run through the ember-cfd-ts plugin.

        As :class:`Ember`, every field, ``run``, ``soft`` and ``restart`` come
        from the plugin's :class:`~ember.plugins.ts.TS3Solver`, so the settings
        this accepts are whatever it accepts. It writes its input, output and
        log in the run's directory, and needs the GPU node its
        `environment_script` sets Turbostream up on. Defined only when the
        plugin is installed, so without it a config naming ``ts3`` is refused
        as an unknown type.
        """

        type: ClassVar[str] = "ts3"
