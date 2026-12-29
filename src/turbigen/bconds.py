"""Boundary conditions a config sets: where the machine is run, and its inlet.

Two config nodes, read from the ``operating_point:`` and ``inlet_profile:``
keys. An :class:`OperatingPoint` moves a fixed machine off its design point,
by exit pressure, mass flow, shaft speed or an exit nozzle; an
:class:`InletProfile` makes the inlet non-uniform across the span. Neither
changes the design or the mesh, so a speedline or an inlet distortion study
re-runs only the solve. They are applied to a meshed grid by
:mod:`turbigen._run.bconds`.
"""

import functools
import hashlib
from pathlib import Path
from typing import ClassVar

import numpy as np
from numpy.polynomial import legendre

from turbigen.node import Node


DPO_MIN = -1.0
"""Least ``DPo`` an inlet is given: the loss of the whole design dynamic head [--].

A profile that is still being iterated can ask for less, which leaves nothing to
drive the flow in and reverses it at the wall.
"""

ALPHA_MAX = 60.0
"""Steepest yaw angle an inlet is given, either way, by a profile [deg].

A profile that is still being iterated can run on past ninety. Not for a design
that is itself steeper than this, as the inlet of a radial turbine is.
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

    Three types, differing only in how a column is written down. ``sampled``
    is values at span fractions, as from rig data. ``legendre`` is series
    coefficients, which an analytic profile should use because sampling and
    interpolating it back loses accuracy. ``pod`` is coefficients of modes
    tabulated in a file.
    """

    COLUMNS: ClassVar[tuple[str, ...]] = ("DPo", "DTo", "DAlpha", "DBeta")
    """The perturbations, in the order they are reported.

    ``DPo`` and ``DTo`` are fractions of inlet dynamic head and dynamic
    temperature; ``DAlpha`` and ``DBeta`` are degrees added to the design
    angle. Empty means uniform in that quantity.
    """

    identity: ClassVar[str | None] = None
    """What another profile must share for its coefficients to mean the same;
    None for one given as values, which has no modes."""

    def column(self, name, spf):
        """Return one perturbation evaluated at `spf`, or zero if not given."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement column(self, name, spf)"
        )

    def state(self, spf, inlet):
        """Return the absolute inlet state at span fractions `spf`.

        ``DPo`` is held at or above :data:`DPO_MIN` and the yaw angle within
        :data:`ALPHA_MAX` here, not in the numbers the profile carries, so an
        iterator moving those still converges on them.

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

        Alpha = float(inlet.Alpha) + self.column("DAlpha", spf)
        if abs(float(inlet.Alpha)) < ALPHA_MAX:
            Alpha = np.clip(Alpha, -ALPHA_MAX, ALPHA_MAX)

        return {
            "Po": Po + np.maximum(self.column("DPo", spf), DPO_MIN) * q,
            "To": To + self.column("DTo", spf) * dT,
            "Alpha": Alpha,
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

    The modes are whatever shapes a set of runs actually produced, so a few
    of them follow endwall and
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

    Reaches the rest of the characteristic without redesigning anything. A
    ``database:`` does not count runs of one machine at different operating
    points as different designs.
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
    target, for its design to count as settled [--]."""

    # A third way: squeeze the exit duct into a choked nozzle, morphing the
    # mesh (see turbigen._run.nozzle), so the throat fixes mdot sqrt(To)/Po and the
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
