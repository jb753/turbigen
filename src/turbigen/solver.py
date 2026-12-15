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

That matters more than it sounds. The wrapper in the package this replaces
restates the field list by hand, and it has rotted: of its 27 fields only 9
still exist in ember, 11 of ember's real settings cannot be reached from a
config file at all, and the module no longer imports. A schema copied by hand
is a schema that drifts, and nothing was checking.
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
        for name in ("n_step_soft", "n_step_retry"):
            if getattr(self, name) < 0:
                raise ValueError(
                    f"solver.{name} must be >= 0, got {getattr(self, name)}. It "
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


class Ember(Solver, ember.solver.Solver):
    """The ember explicit time-marching solver.

    Every field and ``run`` itself come from :class:`ember.solver.Solver`, so
    the settings this accepts are whatever ember accepts, always, and
    :meth:`Solver.options` lists them.

    Twelve defaults are restated below. ember tunes its own for large machine
    meshes; turbigen also meshes small cascades with thin boundary cells, where
    ember's ``cfl = 5`` is far past the stability limit its own docstring gives
    for the default ``n_stage = 0`` scheme (``cfl ~ 0.6``). Five pick the bare,
    single-grid scree march that holds together on those: no multigrid, no
    implicit residual smoothing, a Courant number inside the documented limit.
    A config that knows its case can raise any of them.

    Two are the mixing plane's relaxation, ``rf_mix`` and
    ``rf_exchange``, faster than ember's 0.01 of each: the values a sweep of
    several hundred axial turbine stages was run at. The rest smooth by the
    pressure sensor, more where it is high and less elsewhere than ember's
    constant factors, the local factor capped under the 0.5 at which the
    smoother amplifies at a block face, and limit a cell's five changes
    together, so that none is kept while another is cut.
    """

    type: ClassVar[str] = "ember"

    # Restated to carry a description, which ember does not give it.
    n_step: int
    """Number of time steps to march [--]."""

    cfl: float = 0.4
    n_stage: int = 0
    n_levels: int = 0
    fac_mgrid: float = 0.0
    sf_resid: float = 0.0

    rf_mix: float | None = 0.05
    rf_exchange: float | None = 0.02

    adaptive_smoothing: bool = True
    sf2: float = 0.5
    sf2_max: float = 0.3
    sf4: float = 0.005
    damp_shared: bool = True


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
