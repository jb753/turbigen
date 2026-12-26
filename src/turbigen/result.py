"""What running a machine produces."""

import dataclasses

import numpy as np

from turbigen.machine import Machine
from turbigen.meanline import MeanLine
from turbigen._util import lock_fields


@dataclasses.dataclass(frozen=True)
class Result:
    """The outcome of designing, and running, a machine.

    Only the flow has a nominal and an actual. There is no actual annulus:
    the annulus that was designed is the annulus, and a CFD solution does not
    produce a different one. The same holds for blades --- the deviation
    iterator changes a blade, but that yields a new *design* for the next
    iteration, not an actual version of the current one. So geometry is held
    once, on the machine, and the mean line appears twice: as designed, and
    mixed out of the CFD.
    """

    machine: Machine | None = None
    """Geometry, and the flow it was designed for.

    Optional so that a result can be read back without designing, which a
    script scraping many runs may not want to pay for.
    """

    mixed_out: MeanLine | None = None
    """Mean line mixed out from the CFD solution, once there is one.

    The whole record of the answer at the stations: everything else about it,
    :attr:`actual` included, can be worked out again from this.
    """

    actual: dict = dataclasses.field(default_factory=dict)
    """What the CFD achieved, in the design's own terms: the mean-line
    design's :meth:`~turbigen.design.MeanLineDesign.backward` of
    :attr:`mixed_out`, its design variables and diagnostics, less any it
    declares it cannot invert.

    Under the names the config's ``mean_line:`` uses, so ``mean_line.psi`` is
    what was asked for and ``actual.psi`` what the CFD gave. Derived, but
    written into the result as plain numbers and read back as they are, so
    that what reads a finished run needs neither the design's code nor a
    designed machine to know how it did. Empty without a mixed-out mean line.
    Floats, or lists of them for a quantity per row.
    """

    Ds_mix: object | None = None
    """Specific entropy rise from mixing each cut to uniformity [J/kg/K].

    The loss the reduction to :attr:`mixed_out` introduces, one value per
    station in the same ``(2, n_row)`` shape --- the mixed-out entropy less
    the mass-averaged entropy of the cut. Kept beside ``mixed_out`` because it
    is measured in the same pass, and not within it because it compares the
    mixed-out state with the cut, which the mean line does not hold. An
    ``ndarray`` in memory, nested lists once serialised.
    """

    cuts: object | None = None
    """The :class:`~turbigen._solution.cuts.Cuts` of the solved grid, once there is one.

    Everything downstream of a solve reads the flow here rather than off the
    grid, so the grid is cut once and need not outlive the run. In memory
    only; a run saves them beside its config as ``cuts.npz``.
    """

    converged: bool = False
    """Whether the run met its convergence criteria."""

    history: object | None = None
    """Convergence history of the march, once there has been one.

    In memory only, like the cuts: it is one record every `n_step_log` steps of
    residuals and station quantities, which is far more than a result file
    should carry, and it is worthless without the run it came from. The
    convergence plot reads it here rather than being handed it separately, so
    that a post-processor still takes only a config and a result.
    """

    operating_point: object | None = None
    """Where the machine turned out to be running, when that is not where it
    was asked to run.

    Only a throttled exit produces one: it is handed a mass flow and finds the
    pressure that passes it, so the pressure is an outcome of the run in the
    way every other boundary condition is an input to it. `None` otherwise,
    which is every unthrottled run and every throttled one whose controller
    had not settled.

    Carried here rather than returned alongside, so that the one thing a solve
    produces stays one object --- and read by
    :func:`turbigen._run.loop.converge_design`, which has to hand the operating
    point a design converged at to whatever sweeps it next.
    Not written to the result file: it belongs in the `operating_point:`
    section of the resolved config, where it can be run again, and it is
    written there instead.
    """

    inlet_profile: object | None = None
    """The inlet profile the solve ended on, when it moved it.

    Only a `repeat` iterator with `in_solver` set has one moved. In memory only,
    and in the resolved config instead, as for :attr:`operating_point`.
    """

    error: dict = dataclasses.field(default_factory=dict)
    """What each configured iterator measured, by name.

    Every run records these, iterating or not: the exit angle a row achieved
    and the incidence its leading edge saw are observations of the flow, worth
    keeping for their own sake, and a design that iterates is only a design
    that acts on them. Stored, unlike the grid and the history, because a
    handful of scalars describing the answer is exactly what a result file is
    for --- and because a run archived today is a sample for whatever fits
    these errors later.
    """

    run: dict = dataclasses.field(default_factory=dict)
    """What produced this result, and how long it took.

    The turbigen version and the commit it was built from, ember's version,
    the host, and when the run started and finished with the wall time between
    [s]. Covers designing, meshing, solving and measuring, not drawing the
    report, which comes after the result is written.

    Versions are those recorded when each package was installed. The commit
    is null for an editable install, whose recorded one is the checkout as it
    was then and not as it ran, so a record that must name an exact commit
    belongs in the config's `notes`, written by whatever knows the checkout.
    """

    def __post_init__(self):
        # Frozen stops a field being reassigned; this stops one being written
        lock_fields(self)

    @property
    def nominal(self) -> MeanLine:
        """The mean line as designed."""
        if self.machine is None:
            raise ValueError(
                "This result carries no machine, so there is no nominal mean "
                "line to compare against. Read it with design=True, or design "
                "the config yourself."
            )
        return self.machine.mean_line

    #
    # SERIALISATION
    #
    # Written under `result:` beside the config. `to_dict` stores only small
    # measured quantities, listed explicitly, and `actual`, derived but kept
    # so that a reader needs no design code; the machine, grid and other
    # derived values are rebuilt or recomputed instead.
    #

    @classmethod
    def from_dict(cls, data, fluid, machine=None):
        """Rebuild a result from `data`, an equation of state and a machine."""
        # The mixed-out state was once written as `actual`, the name that now
        # holds what it achieved in the design's terms. Read as the new one it
        # would pass for a dict of design variables named P, T and Vx.
        actual = data.get("actual") or {}
        if "mixed_out" not in data and set(MeanLine._STATE) <= set(actual):
            raise ValueError(
                "This result holds its mixed-out mean line under `actual`, the "
                "name it had before `actual` came to mean what the run achieved "
                "in the design's terms; it is now `mixed_out`. Rename the key, "
                "or run the case again."
            )
        mixed_out = data.get("mixed_out")
        Ds_mix = data.get("Ds_mix")
        return cls(
            machine=machine,
            mixed_out=MeanLine.from_dict(mixed_out, fluid) if mixed_out else None,
            actual=dict(data.get("actual", {})),
            Ds_mix=np.asarray(Ds_mix, dtype=float) if Ds_mix is not None else None,
            converged=bool(data.get("converged", False)),
            error=dict(data.get("error", {})),
            run=dict(data.get("run", {})),
        )

    def to_dict(self):
        """Return everything worth keeping from a run."""
        data = {"converged": bool(self.converged)}
        if self.run:
            data["run"] = dict(self.run)
        if self.actual:
            data["actual"] = {
                name: _plain(value) for name, value in self.actual.items()
            }
        if self.mixed_out is not None:
            data["mixed_out"] = self.mixed_out.to_dict()
        if self.Ds_mix is not None:
            data["Ds_mix"] = np.asarray(self.Ds_mix, dtype=float).tolist()
        if self.error:
            # Floats, not numpy scalars, so the file reads as YAML rather than
            # as a pickle of array types.
            data["error"] = {name: float(value) for name, value in self.error.items()}
        return data


def _plain(value):
    """Return `value` as YAML writes plainly: a float, or nested lists."""
    array = np.asarray(value, dtype=float)
    return float(array) if array.ndim == 0 else array.tolist()
