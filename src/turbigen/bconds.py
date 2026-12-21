"""Boundary conditions for a meshed grid.

The mesher creates the patches; this puts the design's flow onto them. Like
:mod:`turbigen._run.guess` it is a free function of a grid and the machine it was
meshed from, so it can be run and inspected without solving anything.

Kept out of the mesher deliberately. Reference scales belong there because they
have to precede any flow being written at all, but boundary conditions are the
operating point --- the thing you vary while holding a mesh fixed. Baked into
the mesher, a speedline would cost a re-mesh per point.

Shaft speed is the clearest case of that, and it divides the same way: the
mesher decides *where* a wall is not attached to its row, and this decides *how
fast* everything turns. So a rotating patch is placed by geometry and valued
here, and changing the speed is a boundary condition rather than a redesign.
"""

import dataclasses
import functools
import hashlib
import logging
from pathlib import Path
from typing import ClassVar

import numpy as np
from numpy.polynomial import legendre

from turbigen._mesh import nozzle
from turbigen.node import Node

logger = logging.getLogger("turbigen")

OMEGA_STATIONARY = 0.0
"""Angular velocity of a wall a `RotatingPatch` marks off [rad/s].

Zero, because every such wall a mesher places stands still: a casing over a
tip gap, and a `stationary` stretch of a duct's endwall
(:class:`turbigen.mesh.StationaryStretch`). It is named rather than written in
place because it is the value a contra-rotating wall would change, and because
zero here means "stationary in the absolute frame" rather than "no rotation
configured".
"""

RF_RADIAL_EQUILIBRIUM = 0.1
"""Relaxation factor on the exit radial-equilibrium profile [--].

The profile is re-derived from the solution every step, so it is a boundary
condition that follows the flow it is imposed on, and a loose relaxation is
what stops the two chasing each other. A hundredth is what the package this
replaces used; ember's own default is a tenth, which is its default for a
patch used on its own rather than under a design loop.
"""


class InletProfile(Node):
    """A non-uniform inlet, as a spanwise perturbation from the mean line.

    Every field is a departure from the design, so zero is a uniform inlet.
    Interpolated onto the span fractions of the inlet patch, so a profile does
    not need to know the mesh. Spanwise only: ember does not accept a
    pitchwise-varying inlet.

    Non-dimensionalised by dynamic head and dynamic temperature rather than by
    absolute levels, which stay meaningful at any Mach number. A boundary layer
    reads as ``DPo`` running from 0 in the free stream to -1 at the wall.

    **The two scales are the same scale in disguise**, since
    :math:`(p_0-p)/p \\simeq \\gamma \\mathit{Ma}^2/2` and
    :math:`(T_0-T)/T = (\\gamma-1)\\mathit{Ma}^2/2`. So equal perturbations in
    ``DPo`` and ``DTo`` are *isentropic*, which makes each physical case a
    clean statement:

    ===========================  ===============================
    a clean velocity distortion  ``DPo`` and ``DTo`` equal
    a boundary layer or wake     ``DPo`` alone
    a hot streak                 ``DTo`` alone
    ===========================  ===============================

    Two members, differing only in how a column is written down. `Sampled` is
    values at span fractions, as from rig data. `Legendre` is series
    coefficients, which an analytic profile should use because sampling and
    interpolating it back loses accuracy.
    """

    COLUMNS: ClassVar[tuple[str, ...]] = ("DPo", "DTo", "DAlpha", "DBeta")
    """The perturbations, in the order they are reported.

    ``DPo`` and ``DTo`` are fractions of inlet dynamic head and dynamic
    temperature; ``DAlpha`` and ``DBeta`` are degrees added to the design
    angle. Empty means uniform in that quantity.
    """

    def column(self, name, spf):
        """Return one perturbation evaluated at `spf`, or zero if not given."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement column(self, name, spf)"
        )

    def state(self, spf, inlet):
        """Return the absolute inlet state at span fractions `spf`.

        The node that defines what its numbers mean is the node that turns them
        into a state, which is why this lives here rather than in `apply` ---
        the same reason `MeanLine.to_dict` owns the choice of quantities and
        the datum rule rather than whatever writes one out.

        Parameters
        ----------
        spf : array_like
            Span fractions to evaluate at, typically an inlet patch's own.
        inlet : MeanLine
            The design's inlet station, supplying both the values perturbed
            from and the scales perturbed by.

        Returns
        -------
        dict
            ``Po``, ``To``, ``Alpha`` and ``Beta``, each an array over `spf`.

        """
        spf = np.asarray(spf, dtype=float)

        Po = float(inlet.Po)
        To = float(inlet.To)
        # The scales: stagnation minus static, which is what vanishes when the
        # flow does. Both are positive for any moving fluid.
        q = Po - float(inlet.P)
        dT = To - float(inlet.T)

        return {
            "Po": Po + self.column("DPo", spf) * q,
            "To": To + self.column("DTo", spf) * dT,
            "Alpha": float(inlet.Alpha) + self.column("DAlpha", spf),
            "Beta": float(inlet.Beta) + self.column("DBeta", spf),
        }


class Sampled(InletProfile):
    """A profile given as values at span fractions.

    What a person writes from rig data or a measured traverse. Interpolated
    linearly onto the patch, so the span fractions given are the resolution the
    profile has.
    """

    type: ClassVar[str] = "sampled"

    spf: tuple[float, ...]
    """Span fractions the profile is given at, hub to casing [--].

    Must run from exactly 0 to exactly 1. Interpolation clamps outside the
    range it is given, so a profile stated over ``[0.1, 0.9]`` would quietly
    hold its end values across the rest of the span instead of saying it was
    incomplete.
    """

    DPo: tuple[float, ...] = ()
    """Stagnation pressure deficit, as a fraction of inlet dynamic head [--]."""

    DTo: tuple[float, ...] = ()
    """Stagnation temperature excess, as a fraction of inlet dynamic
    temperature [--]."""

    DAlpha: tuple[float, ...] = ()
    """Yaw angle added to the design value [deg]."""

    DBeta: tuple[float, ...] = ()
    """Pitch angle added to the design value [deg]."""

    def __post_init__(self):
        # Checked when the config is read: none of it needs a design, and a
        # profile that cannot be applied should not survive to the point where
        # a grid exists to apply it to.
        spf = np.asarray(self.spf, dtype=float)

        if spf.size < 2:
            raise ValueError(
                f"An inlet profile needs at least two span fractions, got {list(spf)}."
            )
        if np.any(np.diff(spf) <= 0.0):
            raise ValueError(
                f"Inlet profile spf must increase from hub to casing, got {list(spf)}."
            )
        if spf[0] != 0.0 or spf[-1] != 1.0:
            raise ValueError(
                f"An inlet profile must span the whole annulus, from spf 0 to "
                f"spf 1, but this one runs {spf[0]} to {spf[-1]}. Interpolation "
                f"clamps, so the ends would be held rather than reported "
                f"missing."
            )

        given = [name for name in self.COLUMNS if getattr(self, name)]
        if not given:
            raise ValueError(
                f"An inlet profile perturbs nothing: give at least one of "
                f"{list(self.COLUMNS)}, or leave the section out."
            )

        for name in given:
            column = np.asarray(getattr(self, name), dtype=float)
            if column.shape != spf.shape:
                raise ValueError(
                    f"Inlet profile {name} has {column.size} value(s) against "
                    f"{spf.size} span fraction(s)."
                )

    def column(self, name, spf):
        values = getattr(self, name)
        if not values:
            return np.zeros_like(np.asarray(spf, dtype=float))
        return np.interp(spf, np.asarray(self.spf, dtype=float), values)


def face_weights(spf):
    """Return the span each station at `spf` stands for, summing to the range.

    Edges half way between neighbours, and half a spacing beyond each end
    clipped to the annulus. A least-squares fit weighted by these minimises the
    span integral of the squared error, rather than a sum over however the
    stations happen to be spaced --- which, on a cut clustered towards the
    endwalls, would weight the walls by point density instead of by span.
    """
    spf = np.asarray(spf, dtype=float)
    if spf.size < 2:
        raise ValueError(f"Face weights need at least two stations, got {spf.size}.")
    edges = np.concatenate(
        [
            [spf[0] - 0.5 * (spf[1] - spf[0])],
            0.5 * (spf[1:] + spf[:-1]),
            [spf[-1] + 0.5 * (spf[-1] - spf[-2])],
        ]
    )
    return np.diff(np.clip(edges, 0.0, 1.0))


class Modes:
    """The spanwise shapes a modal profile's coefficients multiply.

    Not a config node: what a :class:`Modal` profile delegates to, and what
    :class:`turbigen.iterate.Repeat` fits with before any profile exists. Kept
    apart from the profile because an empty profile is refused, and a fit needs
    the shapes before it has coefficients to put in one.
    """

    identity = None
    """What two profiles must share for their coefficients to mean the same."""

    def modes(self, name, spf, n):
        """Return the first `n` modes of column `name` at `spf`, (n, len(spf))."""
        raise NotImplementedError

    def fit(self, name, spf, values, n):
        """Return `n` coefficients of `values` at `spf`, fitted over the span.

        Least squares weighted by :func:`face_weights`, so that clustering the
        stations buys resolution without also buying emphasis. A constant is
        fitted alongside the modes and dropped, as a profile carries no level:
        left out of the fit instead, a measured level would leak into whichever
        modes happen to overlap it.
        """
        spf = np.asarray(spf, dtype=float)
        A = np.vstack([np.ones_like(spf), self.modes(name, spf, n)]).T
        root_weight = np.sqrt(face_weights(spf))
        coefficients = np.linalg.lstsq(
            A * root_weight[:, None], np.asarray(values) * root_weight, rcond=None
        )[0]
        return tuple(float(value) for value in coefficients[1:])

    def profile(self, **columns):
        """Return the profile holding `columns` of coefficients in these modes."""
        raise NotImplementedError


class LegendreModes(Modes):
    """Legendre polynomials shifted to the span, mode ``n`` being
    :math:`P_n(2\\,\\mathit{spf} - 1)` from ``n = 1``."""

    identity = "legendre"

    def modes(self, name, spf, n):
        x = 2.0 * np.asarray(spf, dtype=float) - 1.0
        return legendre.legvander(x, n)[:, 1:].T

    def profile(self, **columns):
        return Legendre(**columns)


def file_sha256(path):
    """Return the hex SHA-256 of the bytes at `path`."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@functools.lru_cache(maxsize=8)
def _read_basis(path, sha256):
    """Return the validated mode table at `path`, whose hash must be `sha256`.

    Cached per path and hash, the hash being checked on the first read of each
    pair in a process. A file rewritten in place hashes differently, so a
    profile naming the new hash reads it afresh and one naming the old hash is
    refused, the next time either is read in a fresh process.
    """
    actual = file_sha256(path)
    if actual != sha256:
        raise ValueError(
            f"The POD basis at {path} has changed since it was named: its hash "
            f"is {actual}, not {sha256}. A basis is fixed for a sweep, so "
            f"coefficients written against the old one mean nothing in this."
        )

    with np.load(path, allow_pickle=False) as data:
        if "spf" not in data.files:
            raise ValueError(f"The POD basis at {path} has no 'spf' array.")
        spf = np.asarray(data["spf"], dtype=float)
        table = {
            name: np.asarray(data[name], dtype=float)
            for name in InletProfile.COLUMNS
            if name in data.files
        }

    if spf.ndim != 1 or spf.size < 2 or np.any(np.diff(spf) <= 0.0):
        raise ValueError(f"The POD basis at {path} needs spf increasing, got {spf}.")
    if spf[0] != 0.0 or spf[-1] != 1.0:
        raise ValueError(
            f"The POD basis at {path} must be tabulated from spf 0 to spf 1, but "
            f"runs {spf[0]} to {spf[-1]}. Interpolation clamps, so the ends "
            f"would be held rather than reported missing."
        )
    if not table:
        raise ValueError(
            f"The POD basis at {path} has no modes: give at least one of "
            f"{list(InletProfile.COLUMNS)}."
        )

    weight = face_weights(spf)
    for name, modes in table.items():
        if modes.ndim != 2 or modes.shape[1] != spf.size:
            raise ValueError(
                f"POD basis {name} modes must be (n_mode, {spf.size}), got "
                f"{modes.shape}."
            )
        level = modes @ weight
        norm = np.sqrt((modes**2) @ weight)
        if np.any(np.abs(level) > 1e-6 * np.maximum(norm, 1e-300)):
            raise ValueError(
                f"POD basis {name} modes carry a level (weighted span means "
                f"{level}). A profile redistributes; a level is the mean line's "
                f"business."
            )

    return spf, table


class PodModes(Modes):
    """Modes tabulated in an npz, as :func:`turbigen._pod.build_basis` writes.

    The file holds ``spf``, running from exactly 0 to exactly 1, and an
    ``(n_mode, n_spf)`` array for each column it has modes for, ordered most
    energetic first. Anything else in it is provenance and is not read.
    """

    def __init__(self, basis, sha256=None):
        path = Path(basis)
        if not path.is_absolute():
            raise ValueError(
                f"A POD basis must be named by an absolute path, got {basis!r}. "
                f"Configs are copied into working directories, where a relative "
                f"path would point somewhere else."
            )
        if not path.is_file():
            raise ValueError(f"There is no POD basis at {basis}.")

        self.basis = str(path)
        self.sha256 = file_sha256(path) if sha256 is None else sha256
        self.spf, self.table = _read_basis(self.basis, self.sha256)

    @property
    def identity(self):
        return self.sha256

    def n_modes(self, name):
        """Return how many modes the basis has for column `name`, or zero."""
        return self.table[name].shape[0] if name in self.table else 0

    def modes(self, name, spf, n):
        if n > self.n_modes(name):
            raise ValueError(
                f"The POD basis at {self.basis} has {self.n_modes(name)} {name} "
                f"mode(s), fewer than the {n} asked for."
            )
        spf = np.asarray(spf, dtype=float)
        return np.array(
            [np.interp(spf, self.spf, mode) for mode in self.table[name][:n]]
        )

    def profile(self, **columns):
        return Pod(basis=self.basis, sha256=self.sha256, **columns)


class Modal(InletProfile):
    """A profile given as coefficients multiplying spanwise modes, per column.

    Evaluated at whatever span fractions the inlet patch has, so nothing is
    resampled and the mesh's own resolution is what the profile is applied at.
    That is the point of the family: anything producing a profile analytically
    --- :class:`turbigen.iterate.Repeat` above all --- would otherwise have to
    write it out as samples and lose accuracy doing so.

    Members differ only in where the modes come from, which :meth:`modes`
    returns; evaluating, fitting and writing a profile are the same for all.

    **There is no constant term.** The lists start at the first mode that is
    not a level, so a profile cannot carry one. A level is the mean line's
    business, and one here would fight the design it is supposed to perturb.

    There is no ``order`` field either: the order is the length of the lists,
    so nothing can contradict them.
    """

    DPo: tuple[float, ...] = ()
    """Coefficients, in fractions of inlet dynamic head."""

    DTo: tuple[float, ...] = ()
    """Coefficients, in fractions of dynamic temperature."""

    DAlpha: tuple[float, ...] = ()
    """Coefficients, in degrees."""

    DBeta: tuple[float, ...] = ()
    """Coefficients, in degrees."""

    def __post_init__(self):
        given = [name for name in self.COLUMNS if getattr(self, name)]
        if not given:
            raise ValueError(
                f"An inlet profile perturbs nothing: give at least one of "
                f"{list(self.COLUMNS)}, or leave the section out."
            )

        # One order for the whole profile, so a column cannot silently be
        # fitted to a different resolution from its neighbours.
        orders = {name: len(getattr(self, name)) for name in given}
        if len(set(orders.values())) > 1:
            raise ValueError(
                f"Every column of a {type(self).__name__} inlet profile must "
                f"have the same number of coefficients, but got {orders}."
            )

    def modes(self):
        """Return the :class:`Modes` this profile's coefficients multiply."""
        raise NotImplementedError(f"{type(self).__name__} must implement modes(self)")

    @property
    def identity(self):
        """What another profile must share for its coefficients to mean the same."""
        return self.modes().identity

    @property
    def order(self):
        """Number of modes carried."""
        for name in self.COLUMNS:
            values = getattr(self, name)
            if values:
                return len(values)
        return 0

    def column(self, name, spf):
        spf = np.asarray(spf, dtype=float)
        values = np.asarray(getattr(self, name), dtype=float)
        if not values.size:
            return np.zeros_like(spf)
        return values @ self.modes().modes(name, spf, values.size)


class Legendre(Modal):
    """A profile given as the coefficients of a Legendre series over the span.

    Shifted to the span, so mode ``n`` is :math:`P_n(2\\,\\mathit{spf} - 1)`,
    starting at ``n = 1``. Orthogonal, so the coefficients are independent:
    truncating drops a mode rather than redistributing the others, which is
    what makes a low order a *statement* rather than a fit artefact.
    """

    type: ClassVar[str] = "legendre"

    def modes(self):
        return LegendreModes()


class Pod(Modal):
    """A profile given as coefficients of modes tabulated in a basis file.

    The modes are whatever shapes a set of runs actually produced --- see
    :func:`turbigen._pod.build_basis` --- so a few of them follow endwall and
    tip features that a low-order polynomial can only ring around.

    **The coefficients mean nothing without the file**, so the file is named
    by an absolute path and pinned by its hash: a basis rewritten in place is
    refused rather than silently reinterpreting every profile written against
    the old one. One basis serves a whole sweep.
    """

    type: ClassVar[str] = "pod"

    basis: str
    """Absolute path to the npz holding the modes."""

    sha256: str
    """Hex SHA-256 of that file, as it was when these coefficients were fitted."""

    def __post_init__(self):
        super().__post_init__()
        modes = self.modes()
        for name in self.COLUMNS:
            n = len(getattr(self, name))
            if n > modes.n_modes(name):
                raise ValueError(
                    f"This profile carries {n} {name} coefficient(s), but the "
                    f"POD basis at {self.basis} has {modes.n_modes(name)} "
                    f"{name} mode(s)."
                )

    def modes(self):
        return PodModes(self.basis, self.sha256)


class OperatingPoint(Node):
    """Where a fixed machine is run, as a departure from its design point.

    A design states one condition; a machine has a whole characteristic. This
    is how to reach the rest of it without redesigning anything, which is why
    it is read here and not by any design stage --- and why it sits outside
    :data:`turbigen._run.database.SUBTREE`, so that two runs of one machine at
    different back pressures are not read as two different designs.
    """

    # The exit static pressure is moved so that
    #
    #   dp = dp_design * (1 + DP_adjust),  dp_design = Po_in - p_out
    #
    # Zero reproduces the design; positive means more pressure change for a
    # compressor or a turbine alike, the design's own dp carrying the sign. A
    # change rather than a ratio, because a fraction of a ratio means nothing
    # physical and grows without bound as the machine gets slower.
    DP_adjust: float = 0.0
    """Change in the design pressure change through the machine, as a fraction [--]."""

    # The other way along a characteristic: target a mass flow,
    # mdot = mdot_design * (1 + mdot_adjust), and let a controller on the
    # outlet patch move the exit pressure until it is reached. It starts from
    # DP_adjust, or in `iterate` from where the last pass or the run beside
    # restart: got to, and achieved() records where it got to. None (not
    # 0.0) means no throttle: asking for a mass flow and accepting one are
    # different requests. Use it when the design's variables include mdot;
    # ember allows one throttled outlet patch, and the target must be positive.
    mdot_adjust: float | None = None
    """Change in the design mass flow, as a fraction [--]; null for no throttle."""

    # The controller's gains, as ember.patch.OutletPatch.set_throttle takes
    # them, dimensionless; its defaults. Read only when mdot_adjust is set.
    throttle_Kp: float = 0.5
    """Proportional gain of the throttle [--]."""

    throttle_Ki: float = 0.002
    """Integral gain of the throttle [--]."""

    throttle_tol: float = 1.0e-2
    """Mass-flow error a throttled run must finish inside, as a fraction of its
    target, for its design to count as settled [--]: the tolerance of the
    :class:`~turbigen.iterate.Throttle` iterator. Measured on the mixed-out
    mean line, :func:`mdot_error`, so that it can be judged again from a
    stored result. The pressure the throttle reached is recorded either way,
    being nearer the answer than the guess it started from. ember's controller
    reaches parts in ten thousand on a converged march; a solver whose throttle
    closes more slowly may want it looser."""

    # A third way: squeeze the exit duct into a choked nozzle, morphing the
    # mesh (see turbigen._mesh.nozzle), so the throat fixes mdot sqrt(To)/Po and the
    # exit pressure is set low enough not to matter. None for no nozzle.
    nozzle_area: float | None = None
    """Throat area of a choked exit nozzle, as a fraction of the outlet area
    [--]; null for none."""

    nozzle_Ma: float = 1.1
    """Mach number the nozzle expands to at the outlet, which sets both its
    exit area and the exit pressure [--]."""

    nozzle_spans: float = 1.0
    """Length of the nozzle upstream of the outlet, in outlet spans [--]."""

    # Every row's shaft speed scaled together, the blades keeping the shape
    # they were designed and meshed in: a speedline of the same machine, with
    # no account taken of how it untwists with speed.
    speed: float = 1.0
    """Shaft speed, as a fraction of the design's [--]."""

    def __post_init__(self):
        # Checked when the config is read, because it needs no design.
        if not self.speed > 0.0:
            raise ValueError(f"speed must be positive, got {self.speed}.")
        if self.nozzle_area is not None:
            if not self.nozzle_area > 0.0:
                raise ValueError(
                    f"nozzle_area must be positive, got {self.nozzle_area}."
                )
            if not self.nozzle_Ma > 1.0:
                raise ValueError(
                    f"nozzle_Ma must be supersonic, got {self.nozzle_Ma}: the "
                    f"exit must be past the throat for it to be choked."
                )
            if not self.nozzle_spans > 0.0:
                raise ValueError(
                    f"nozzle_spans must be positive, got {self.nozzle_spans}."
                )
            if self.mdot_adjust is not None:
                raise ValueError(
                    "A choked nozzle fixes the mass flow, so it cannot also be "
                    "throttled to one: state nozzle_area or mdot_adjust, not both."
                )

        if self.mdot_adjust is None:
            return

        if self.mdot_adjust <= -1.0:
            raise ValueError(
                f"mdot_adjust={self.mdot_adjust} asks for a mass flow of "
                f"{1.0 + self.mdot_adjust:.4g} times the design, which is not "
                f"a flow the exit can be throttled to."
            )


def _spanwise(patch, values):
    """Return `values` laid out on `patch`'s own axes, spanwise.

    A bare ``(nspan,)`` array is documented as acceptable, and for three of the
    four setters it is. :meth:`ember.inlet.InletPatch.set_Beta` is the
    exception: it subtracts the face angle ``chi_node`` *before* the shape is
    checked, and that is already on the patch's axes, so a spanwise array
    broadcasts against it into a pitchwise-varying one and is then refused for
    varying pitchwise. Giving every setter the patch's own axes sidesteps that
    and keeps one shape for all four.
    """
    shape = [1] * len(patch.block_view.shape)
    shape[patch.span_dim] = -1
    return np.asarray(values, dtype=float).reshape(shape)


def apply(grid, machine, operating_point=None, inlet_profile=None):
    """Impose an operating point on `grid`, in place.

    Stagnation pressure and temperature and both flow angles go onto every
    inlet patch, static pressure onto every outlet patch, and each row's shaft
    speed onto its blocks and their walls. An operating point that states a
    mass flow additionally throttles the exit to it, the prescribed pressure
    becoming the controller's starting point rather than its answer.

    The exit pressure is a level and not a profile: the spanwise shape is
    radial equilibrium, re-derived from the solution each step, because
    swirling flow leaving a machine carries a radial pressure gradient that a
    single prescribed number would fight.

    Parameters
    ----------
    grid : ember.grid.Grid
        A meshed grid, which is modified.
    machine : Machine
        The design the grid was meshed from.
    operating_point : OperatingPoint or None
        Where to run it, as a departure from the design point. ``None`` is the
        design point itself, which is what a config that says nothing means.
    inlet_profile : InletProfile or None
        What feeds it, if not a uniform flow. A separate argument from the
        operating point, and not a field of it, because the same profile
        applies at every point of a characteristic: what feeds a machine does
        not change because you moved along its map.

    """
    inlet = machine.mean_line.inlet
    outlet = design_exit(machine)
    # The stagnation state is the same all along the inlet duct, but the swirl
    # angle is not
    Alpha_in = float(design_inlet(machine).Alpha)

    patches_in = grid.patches.inlet
    patches_out = grid.patches.outlet
    if not patches_in or not patches_out:
        raise ValueError(
            f"The grid has {len(patches_in)} inlet and {len(patches_out)} outlet "
            f"patches; boundary conditions need at least one of each."
        )

    for patch in patches_in:
        if inlet_profile is None:
            patch.set_Po_To(float(inlet.Po), float(inlet.To))
            patch.set_Alpha(Alpha_in)
            patch.set_Beta(float(inlet.Beta))
        else:
            # Evaluated per patch, on its own span fractions, so a profile is a
            # statement about the annulus rather than about a mesh.
            state = inlet_profile.state(patch.spf, inlet)
            patch.set_Po_To(
                _spanwise(patch, state["Po"]), _spanwise(patch, state["To"])
            )
            DAlpha = Alpha_in - float(inlet.Alpha)
            patch.set_Alpha(_spanwise(patch, state["Alpha"] + DAlpha))
            patch.set_Beta(_spanwise(patch, state["Beta"]))

    P_out = exit_pressure(machine, operating_point)
    for patch in patches_out:
        patch.set_P(P_out)

        # Swirling exit flow has a radial pressure gradient, dp/dr = rho Vt^2/r,
        # and a flat imposed pressure fights it until flow is pushed back in at
        # the casing. So a radial-equilibrium profile, anchored at the hub and
        # updated from the solution each step, is added to the level `set_P`
        # enforces, which leaves the throttle free to set that level.
        patch.set_adjustment(radial_equilibrium=True, rf=RF_RADIAL_EQUILIBRIUM)
        patch.set_backflow_Po_To(outlet.Po, outlet.To)
        patch.set_backflow_Vt(outlet.Vt)

    apply_throttle(patches_out, machine, operating_point)

    # Every row on the same fraction of its design speed; both stations of a
    # row share a shaft, so the inlet value stands for the row.
    speed = 1.0 if operating_point is None else operating_point.speed
    apply_rotation(grid, machine.mean_line.Omega[0] * speed)

    logger.debug(
        f"Inlet Po={float(inlet.Po):.4g} Pa, To={float(inlet.To):.4g} K, "
        f"Alpha={Alpha_in:.4g} deg; outlet P={P_out:.4g} Pa"
    )


def design_inlet(machine):
    """Return the design's flow at the domain inlet, a scalar mean line.

    Not the first station of the mean line, which is the first row's leading
    edge: the annulus starts ahead of it, through a duct whose area and radius
    can both change. Holding the leading edge's flow angle at the inlet would
    then deliver another swirl. Ahead of a radial turbine's rotor the flow
    speeds up and thins as it runs inwards, so its meridional velocity rises
    faster than its swirl does and the angle falls: the inlet's has to be the
    steeper, by a degree in seventy-seven for a swirl that would otherwise be
    a tenth short. So the flow is carried back along the duct as
    :func:`design_exit` carries it on to the outlet. A constant-area,
    constant-radius duct gives back the leading edge's state, as does a
    machine with no annulus. Computed once per machine and kept,
    :attr:`Machine.design_inlet`.
    """
    return machine.design_inlet


def design_exit(machine):
    """Return the design's flow at the domain exit, a scalar mean line.

    Not the last station of the mean line, which is the last row's trailing
    edge: the annulus carries on past it to the outlet, through a duct whose
    area and radius can both change. A radial compressor's vaneless diffuser
    raises the static pressure by a tenth on its way there, so holding the
    trailing edge's pressure at the outlet would ask for a different machine.
    So the flow is carried along the duct conserving mass, stagnation
    enthalpy, angular momentum and entropy, by
    :meth:`~turbigen.meanline.MeanLine.interpolate_to`. A constant-area,
    constant-radius duct gives back the trailing edge's state.

    Computed once per machine and kept, :attr:`Machine.design_exit`, since
    :func:`design_DP`, :func:`exit_pressure` and :func:`apply` each ask.
    """
    return machine.design_exit


def exit_flow(mean_line, annulus):
    """Return `mean_line` carried along the exit duct of `annulus` to the
    domain exit, a scalar mean line; see :func:`design_exit`, which is this
    applied to the design's own. Its last station where there is no annulus.
    """
    if annulus is None:
        return mean_line.outlet
    return mean_line.interpolate_to(annulus, [annulus.m_max])[0]


def design_DP(machine):
    """Return the inlet stagnation pressure and the design's pressure change to
    the domain exit, ``(Po_in, DP_design)`` [Pa], the scale every
    :attr:`OperatingPoint.DP_adjust` is measured on."""
    Po_in = float(machine.mean_line.inlet.Po)
    return Po_in, Po_in - float(design_exit(machine).P)


def DP_adjust_at(machine, P_exit):
    """Return the :attr:`OperatingPoint.DP_adjust` that holds `P_exit` at the
    domain exit of `machine` [--]; the inverse of :func:`exit_pressure`."""
    Po_in, DP_design = design_DP(machine)
    return (Po_in - P_exit) / DP_design - 1.0


def exit_pressure(machine, operating_point=None):
    """Return the static pressure to hold at exit [Pa].

    The design's own at the domain exit, :func:`design_exit`, moved by
    :attr:`OperatingPoint.DP_adjust`. Split out so that where a machine is
    being run can be read, and tested, without a grid.

    Parameters
    ----------
    machine : Machine
        The design, which supplies the pressure change to scale.
    operating_point : OperatingPoint or None
        ``None`` is the design point.

    Returns
    -------
    float

    """
    Po_in, DP_design = design_DP(machine)
    exit = design_exit(machine)
    P_out = float(exit.P)

    # Behind a choked throat the exit pressure only has to be low enough to
    # leave it choked: the isentropic one at the nozzle's exit Mach number,
    # from the inlet stagnation pressure, below the exit's at any speed a
    # compressor still raises pressure at
    if operating_point is not None and operating_point.nozzle_area is not None:
        P_nozzle = Po_in * nozzle.p_ratio(operating_point.nozzle_Ma, float(exit.gamma))
        logger.info(
            f"Operating point: choked nozzle, exit P={P_nozzle:.5g} Pa for "
            f"Ma={operating_point.nozzle_Ma:.3g} at exit."
        )
        return P_nozzle

    if operating_point is None or not operating_point.DP_adjust:
        return P_out

    # Signed, so that one line covers a machine that raises pressure and one
    # that drops it: DP_design is negative for a compressor, and a positive
    # adjustment makes it more negative -- more rise -- exactly as it makes a
    # turbine's more positive.
    DP = DP_design * (1.0 + operating_point.DP_adjust)

    P_out_now = Po_in - DP
    if P_out_now <= 0.0:
        raise ValueError(
            f"DP_adjust={operating_point.DP_adjust} asks for an exit pressure "
            f"of {P_out_now:.4g} Pa, which is not a pressure. The design's "
            f"pressure change is {DP_design:.4g} Pa."
        )

    logger.info(
        f"Operating point: DP={DP:.5g} Pa against a design {DP_design:.5g} Pa, "
        f"so exit P={P_out_now:.5g} Pa against a design {P_out:.5g} Pa."
    )
    return P_out_now


def exit_mdot(machine, operating_point=None):
    """Return the annulus mass flow to throttle the exit to [kg/s], or None.

    ``None`` whenever nothing asked for a throttle, which is what an absent
    ``operating_point`` and an absent :attr:`OperatingPoint.mdot_adjust` both
    mean. Split out from :func:`apply` for the same reason
    :func:`exit_pressure` is: where a machine is being run should be readable,
    and testable, without a grid.

    Parameters
    ----------
    machine : Machine
        The design, which supplies the mass flow to scale.
    operating_point : OperatingPoint or None
        ``None`` is the design point, prescribing pressure.

    Returns
    -------
    float or None

    """
    if operating_point is None or operating_point.mdot_adjust is None:
        return None

    # The machine outlet, because that is the station the throttled patch sits
    # at. On a machine that neither bleeds nor is fed part-way this is the
    # inlet value as well, but reading it where the patch is means a machine
    # that does one of those still throttles to the flow passing the exit.
    mdot_design = float(machine.mean_line.outlet.mdot)
    mdot = mdot_design * (1.0 + operating_point.mdot_adjust)

    logger.info(
        f"Operating point: throttling to mdot={mdot:.5g} kg/s against a "
        f"design {mdot_design:.5g} kg/s."
    )
    return mdot


def apply_throttle(patches_out, machine, operating_point=None):
    """Throttle the exit to a mass flow, or leave its pressure prescribed.

    Always one or the other, never neither: a patch that is not being
    throttled has its throttle *cleared*, so that applying an operating point
    twice to one grid says the same thing as applying it once. `bconds` exists
    to be re-run on a meshed grid --- that is what makes a speedline cost no
    re-mesh --- and a controller left wound up from the previous point would
    be the one piece of state that did not come back.

    Parameters
    ----------
    patches_out : list of ember.outlet.OutletPatch
        Every outlet patch on the grid.
    machine : Machine
        The design the grid was meshed from.
    operating_point : OperatingPoint or None

    """
    mdot = exit_mdot(machine, operating_point)

    if mdot is None:
        for patch in patches_out:
            patch.set_throttle(None)
        return

    # Refused here rather than at the march, where `ember.solver
    # ._validate_throttle` would catch it several stages later: this is the
    # place that knows the exit is one patch or many, and the answer does not
    # depend on anything a solve produces. Splitting the target between them
    # is not an alternative -- the split is only known once the answer is.
    if len(patches_out) > 1:
        raise ValueError(
            f"The grid has {len(patches_out)} outlet patches, and a mass flow "
            f"can only be throttled through one. Either mesh the exit as a "
            f"single patch or state DP_adjust instead of mdot_adjust."
        )

    (patch,) = patches_out

    # Per passage, which is what the patch measures: ember integrates the mass
    # flux over the faces it actually has, and the mesh carries one passage per
    # row. `Nb` is the same number `mixout` multiplies by to get back to the
    # annulus, so the two agree by construction.
    Nb = int(patch.block.Nb)
    patch.set_throttle(
        mdot / Nb, Kp=operating_point.throttle_Kp, Ki=operating_point.throttle_Ki
    )

    logger.debug(
        f"Throttling {patch.label!r} to {mdot / Nb:.5g} kg/s per passage, Nb={Nb}."
    )


def achieved(grid, machine, operating_point=None):
    """Return `operating_point` with the pressure a throttle reached, or None.

    The inverse of :func:`exit_pressure` composed with :func:`apply_throttle`:
    the throttle moved the exit pressure, and this says where to, in the units
    the config states a pressure in. ``None`` whenever there is nothing to say
    --- no throttle --- which leaves the caller's operating point as the caller
    wrote it.

    Recorded whether or not the throttle arrived: where it got to is nearer the
    pressure that passes the target than the guess it started from, which is
    the only other value there is to record. Whether it arrived is judged
    apart, by :func:`mdot_error` against :attr:`OperatingPoint.throttle_tol`.

    **The boundary level, not the mixed-out mean line.** They are different
    numbers: the mean line is cut at the design stations, 2% of a chord behind
    the trailing edge, and is mixed out at constant area, while this is the
    pitchwise-mean pressure imposed at the exit plane a duct further
    downstream. Only the boundary one reproduces the run when it is prescribed
    back, which is the whole purpose of recording it --- and
    :attr:`DP_adjust` is defined against the boundary, so only the boundary one
    is even the right quantity.

    Measured against the *nominal* pressure change, like every other
    :attr:`DP_adjust`, so a sweep that follows reads on one scale set by the
    design rather than one that moves with the solution.

    Parameters
    ----------
    grid : ember.grid.Grid
        The solved grid, read but not modified.
    machine : Machine
        The design it was meshed from.
    operating_point : OperatingPoint or None
        What was asked for.

    Returns
    -------
    OperatingPoint or None

    """
    if operating_point is None or operating_point.mdot_adjust is None:
        return None

    patches_out = grid.patches.outlet
    if len(patches_out) != 1:
        return None

    (patch,) = patches_out

    stats = patch.get_throttle_stats()
    if not stats["mdot_target"]:
        return None

    DP_adjust = DP_adjust_at(machine, float(patch.P_throttle))

    logger.info(
        f"Throttle finished at exit P={float(patch.P_throttle):.5g} Pa, which "
        f"is DP_adjust={DP_adjust:.5g}."
    )

    return dataclasses.replace(operating_point, DP_adjust=DP_adjust)


def mdot_error(config, result):
    """Return how far a throttled run's mass flow finished from its target, or
    None.

    A fraction of the target [--], positive for too much flow. ``None`` with
    no throttle, or without a mixed-out mean line.

    **Rebuilt from the result, not read off the controller.** The mixed-out
    flow at the machine outlet against :func:`exit_mdot`'s target, so that a
    stored result is judged the same way as the run that wrote it, and with
    nothing recorded beside it. The controller's own measure, at the exit
    patch a duct further on, agrees once the march has converged; before then
    the two differ, and this one is the flow the design is judged on.

    Parameters
    ----------
    config : Config
        What was run.
    result : Result
        What it achieved. A result read back without its machine has the
        machine designed again from `config`.

    Returns
    -------
    float or None

    """
    point = config.operating_point
    if point is None or point.mdot_adjust is None:
        return None
    if result is None or result.mixed_out is None:
        return None

    machine = result.machine if result.machine is not None else config.design()
    target = float(machine.mean_line.outlet.mdot) * (1.0 + point.mdot_adjust)
    return float(result.mixed_out.outlet.mdot) / target - 1.0


def apply_rotation(grid, Omega):
    """Set every row turning at its own angular velocity.

    A block's angular velocity is the frame its row is solved in, and every
    wall of that block turns with it unless a `RotatingPatch` says otherwise.
    So a shrouded row needs only the block speed, and the patches the mesher
    placed over tip gaps and on stationary stretches of a duct's endwalls are
    set to :data:`OMEGA_STATIONARY` --- the two halves of the same statement,
    made together so they cannot disagree.

    Parameters
    ----------
    grid : ember.grid.Grid
        A meshed grid, which is modified.
    Omega : array-like
        Angular velocity of each row [rad/s], shape ``(n_row,)``.

    """
    Omega_row = np.atleast_1d(np.asarray(Omega, dtype=float))

    rows = grid.rows
    if len(rows) != len(Omega_row):
        raise ValueError(
            f"The grid has {len(rows)} row(s) but the mean line has "
            f"{len(Omega_row)}; boundary conditions need one speed per row."
        )

    for i_row, (blocks, Omega_now) in enumerate(zip(rows, Omega_row)):
        for block in blocks:
            block.set_Omega(float(Omega_now))
            for patch in block.patches.rotating:
                patch.set_Omega(OMEGA_STATIONARY)

        logger.debug(f"Row {i_row}: Omega={float(Omega_now):.5g} rad/s")

    # No check that every rotating patch was reached: `grid.rows` puts every
    # block in some row, so the loop above visits them all, and a row count
    # mismatch is caught above. A missed patch would be loud anyway, because
    # `RotatingPatch` defaults to Omega=nan rather than zero.
