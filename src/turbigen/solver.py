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

import dataclasses
import inspect
import logging
from typing import ClassVar

import ember.solver

from turbigen.node import Node

try:
    from ember.implicit import ImplicitSolver
except ImportError:  # an ember from before it had one
    ImplicitSolver = None

try:
    import ember.plugins.ts as ember_ts
except ImportError:  # the Turbostream plugin is optional
    ember_ts = None

logger = logging.getLogger("turbigen")


class Solver(Node):
    """Base for flow solvers.

    A member supplies its own settings, with the steps of a full solve as
    ``n_step``, and a ``soft()`` returning a copy of itself detuned for a robust
    start.
    """

    n_step_soft: int = 0
    """Steps of a detuned march to run before the real one; 0 for none [--].

    For a case that diverges from its initial guess. The detuned march uses
    more robust settings on the same grid, and only its flow field is kept, to
    start the real march from. Runs once: at the start of a `run`, or of the
    first iteration of an `iterate`. Later iterations and the points of a
    `chic` start from a solution already; see :attr:`n_step_retry` for one that
    diverges.
    """

    n_step_retry: int = 0
    """Steps of a detuned march to retry a diverged run with; 0 for none [--].

    For a solve that had no soft start, such as an `iterate` iteration after
    the first, where a large change to the design can make the previous
    solution diverge. It is started again from the same field behind this many
    detuned steps, once only. Not used for the points of a `chic` sweep, where
    a divergence marks the limit.
    """

    n_step_restart: int = 0
    """Steps to march each iteration of an `iterate` after the first; 0 for as many
    as any other solve [--].

    The flow need not settle while the design is still moving, as each iteration
    goes on from the last. Once the design is within tolerance it is solved again as
    it stands, for as many steps as any other solve, and has converged only if it is
    still within tolerance; if not, the iterations carry on. The most steps, for a
    solver that stops when the flow has settled. Not used by a `run`, or for the
    points of a `chic`.
    """

    def __post_init__(self):
        # Checked when the config loads, so a bad count is a message rather
        # than an ember error about an averaging window after the mesh is paid
        # for.
        counts = dict(
            n_step_soft=self.n_step_soft,
            n_step_retry=self.n_step_retry,
            n_step_restart=self.n_step_restart,
        )
        for name, value in counts.items():
            if value < 0:
                raise ValueError(
                    f"solver.{name} must be >= 0, got {value}. It "
                    "is a number of steps to march, and 0 is how it is declined."
                )
        n_step_avg = getattr(self, "n_step_avg", 0)
        if 0 < self.n_step_restart < n_step_avg:
            raise ValueError(
                f"solver.n_step_restart={self.n_step_restart} is shorter than "
                f"solver.n_step_avg={n_step_avg}, the steps at the end of a march "
                "that are averaged; raise one or lower the other."
            )
        if (post_init := getattr(super(), "__post_init__", None)) is not None:
            post_init()

    def continuing(self, short=False):
        """Return a copy to go on from a solution, for :attr:`n_step_restart` steps
        if `short` and there are any."""
        solver = self.restart()
        if short and self.n_step_restart:
            solver = dataclasses.replace(solver, n_step=self.n_step_restart)
        return solver

    def can_adjust(self):
        """Return whether :meth:`solve` can take an `adjust`."""
        return "adjust" in inspect.signature(self.run).parameters

    def solve(self, grid, workdir=None, adjust=None):
        """March `grid` in place and return its convergence history.

        `workdir` is the directory this run keeps its files in, for a solver
        that runs outside the process; one that runs in memory ignores it.
        Every member is an ember solver underneath, whose ``run`` takes both,
        so this is the whole of the call.

        `adjust` is a function the solver calls with the grid every so often as it
        marches, to alter the boundary conditions from the flow, which returns
        whether it has finished. Only for a solver that :meth:`can_adjust`.
        """
        if adjust is None:
            return self.run(grid, workdir)
        return self.run(grid, workdir, adjust=adjust)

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

    def yplus_law(self):
        return self.wall_law


if ImplicitSolver is not None:

    class Implicit(Solver, ImplicitSolver):
        """The ember implicit solver, for some hundreds of steps in place of thousands.

        As :class:`Ember`, every field, ``run``, ``soft`` and ``restart`` come from
        :class:`~ember.implicit.ImplicitSolver`. The equations it solves are
        those of :class:`Ember`, for a perfect gas and joins that match. Its march
        has a gentle start of its own, so `n_step_soft` is rarely needed, and `n_step` is
        the most steps it takes: it stops once the flow has settled.
        """

        type: ClassVar[str] = "implicit"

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
