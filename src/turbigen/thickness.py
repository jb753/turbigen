"""
.. _thickness:

Thickness distributions
^^^^^^^^^^^^^^^^^^^^^^^^

A :class:`ThicknessDesign` evaluates thickness as a function of normalised
arc length `s` along the camber line, and its lengths are fractions of the
camber line's length, so a design is evaluable as soon as it exists. On a
blade they are written as fractions of a reference length instead, and the
blade re-expresses them against each section's camber line length with
:meth:`~ThicknessDesign.scaled`; see :class:`~turbigen.blade.ReferenceLength`.
Laid out along the camber line rather than against meridional distance, the
leading edge radius is the true radius of the nose and the wedge the true
angle between the surfaces, whatever the stagger.

:class:`Taylor` (``taylor``) is the built-in distribution: two cubic splines in
shape space meeting at the point of maximum thickness, after
:cite:`Taylor2016`.

:class:`Clark` (``clark``) is the two-sided alternative, after Clark (2019): a
Bernstein polynomial in shape space per surface, so the aerofoil need not be
symmetric about its camber line. A distribution answers with a half-thickness
for each surface, suction first, and one that says nothing about sides gives
the same number twice.

:class:`Impeller` (``impeller``) is the radial compressor blade of
:cite:`Brind2024`: an elliptic nose, constant thickness, and a parabolic taper
to a blunt trailing edge.
"""

import dataclasses
import logging
from typing import ClassVar

import numpy as np

from turbigen._curves import shapespace
from turbigen.node import Node

logger = logging.getLogger("turbigen")

_PEAK_TOL = 1e-10
"""Slack on the peak thickness check, for round-off in the cubic fit."""

_ROOT_TOL = 1e-9
"""Largest imaginary part for a root to count as real."""


class ThicknessDesign(Node):
    """Base for thickness distributions, normalised by camber line length.

    The :doc:`/blade` page covers how a distribution is placed on a blade.
    """

    @classmethod
    def bounded_fields(cls, fields):
        """Return constructor `fields`, blended between sections, pulled back
        inside whatever bounds this design keeps; unchanged by default.

        For :func:`turbigen.blade._interpolate`, which hands every section it
        builds through this first: a spline between valid sections can
        overshoot to one that is not.
        """
        return fields

    round_TE: bool = False
    """Close the trailing edge with a circular arc rather than leave it blunt.

    The distribution itself is unchanged: it still arrives at the trailing
    edge thickness and wedge it declares. The blade then replaces the last
    part of each surface with the arc of a circle centred on the camber line,
    tangent to the surface and closing at the camber line's end, so that
    `t_TE` becomes, near enough, the diameter of the trailing edge circle. See
    :mod:`turbigen.blade`. A blunt trailing edge is needed to round off, so
    `t_TE` must be positive.
    """

    blend_circum: bool = False
    """Blend the pressure side's thickness toward circumferential over
    mid-chord, after :cite:`Clark2019`, rather than offset it perpendicular.

    Off, both surfaces are perpendicular offsets of the camber line, which
    turn with it when a section is restaggered. A perpendicular offset
    amplifies the camber curvature on the concave side by
    ``1 / (1 - t kappa)`` and folds it once ``t kappa`` reaches one, which a
    blade refuses with a :class:`ValueError`. On, the pressure side shares
    its thickness between the camber normal and the circumferential direction
    as the :mod:`turbigen.blade` notes describe, which cannot fold; but the
    circumferential direction is fixed to the machine, so the pressure side
    then thins against the suction side as a section is restaggered.
    """

    def _check_round_TE(self, t_TE):
        """Raise if a round trailing edge is asked of a closed one."""
        if self.round_TE and t_TE <= 0.0:
            raise ValueError(
                f"A round trailing edge closes a blunt one, so needs t_TE > 0, "
                f"got t_TE={t_TE}."
            )

    def thick(self, s):
        """Return half-thickness at normalised arc length `s` along the camber line.

        For a distribution that is the same both sides of the camber line. A
        distribution that is not implements :meth:`thick_both` instead, and
        has no one number to answer with here.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement thick(s)")

    def thick_both(self, s):
        """Return the half-thickness of each surface, suction first.

        The order :meth:`~turbigen.blade.Blade.evaluate_section` returns the
        surfaces in, so a two-sided distribution and the section it produces
        index the same way with no permutation between them.

        **A distribution cannot check this about itself.** Which side of a
        camber line is the suction one is a property of the camber, and a
        thickness has none --- so "suction first" is a promise the *blade*
        keeps when it hangs these two numbers off its camber line (see
        :attr:`~turbigen.blade.Blade.suction_is_upper`), and a claim about
        intent when it is written in a config file. Evaluated on its own, a
        distribution can only say that its first answer goes on whichever
        surface a blade would call suction.

        The same number twice unless a distribution says otherwise, so a
        symmetric one need only write :meth:`thick`.
        """
        t = self.thick(s)
        return t, t

    def ramp_TE(self, s):
        """Return the trailing edge ramp within each surface's half-thickness.

        The part of :meth:`thick_both` that a blade always hangs perpendicular
        to the camber line, the rest being blended toward circumferential on
        the pressure surface when :attr:`blend_circum` is set --- see
        :mod:`turbigen.blade`. The same on both
        surfaces, since a trailing edge thickness is split evenly between
        them.

        Zero unless a distribution says otherwise: one with no ramp of its own
        has all of its thickness blended, which is still perpendicular at both
        ends.
        """
        return np.zeros_like(np.asarray(s, dtype=float))

    def scaled(self, factor):
        """Return this distribution with each of its lengths times `factor`.

        Its lengths are fractions of some length, and this re-expresses them as
        fractions of another: a blade writes them against a reference length
        and evaluates them against the length of the camber line of the
        section they are put on. Ratios, positions along the camber line and
        angles are left alone, so those come out as written at any section
        length; the shape between them changes with the camber line's length,
        since the lengths do not.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement scaled()")


class Taylor(ThicknessDesign):
    """Two cubic splines in shape space, after :cite:`Taylor2016`.

    The splines meet at the point of maximum thickness, where the value, slope
    and curvature are all continuous.

    With :attr:`fac_nose` above one, the front spline is evaluated at a
    squashed arc length ``g(s)`` rather than at `s`, for a blunter front
    behind the same nose radius: ``g(s) = s (1 + (fac_nose - 1) (1 - x)^3)``
    with ``x = s / s_tmax`` ahead of maximum thickness, and ``g(s) = s``
    behind it.
    """

    type: ClassVar[str] = "taylor"

    R_LE: float
    """Leading edge radius, normalised by camber line length [--]."""

    t_max: float
    """Maximum thickness, normalised by camber line length [--]."""

    s_tmax: float
    """Position of maximum thickness, as a fraction of camber line length [--]."""

    kappa_max: float = 0.0
    """Curvature in shape space at maximum thickness [--]."""

    t_TE: float = 0.0
    """Trailing edge thickness, the total due to both sides [--]."""

    tanwedge: float = 0.0
    """Tangent of the trailing edge wedge angle [--]."""

    fac_nose: float = 1.0
    """Squash of arc length at the leading edge, faded out by maximum thickness [--].

    The front spline is evaluated at ``g(s)``, which runs `fac_nose` times as
    fast as `s` at the leading edge, so the thickness rises more steeply
    behind the nose: a blunter leading edge, for the same `R_LE`, which stays
    the true radius of the nose. One leaves the distribution as it was, and
    less than one sharpens the front instead; it must be between zero and
    five for ``g`` to stay one-to-one.
    """

    def _squash(self, s):
        """Return the squashed arc length ``g(s)`` the splines are evaluated at.

        Ahead of maximum thickness, with ``x = s / s_tmax``,

            g(s) = s (1 + (fac_nose - 1) (1 - x)^3)

        and ``g(s) = s`` behind it. At the leading edge ``g' = fac_nose``. At
        maximum thickness ``g = s_tmax``, ``g' = 1`` and ``g'' = 0``, so the
        thickness, its slope and its curvature there are those of the splines
        themselves, and `t_max`, `s_tmax` and `kappa_max` mean what they did;
        the third derivative of ``g`` jumps there, as the splines' already do.
        ``g`` maps the domain onto itself, so the distribution takes the same
        values as the unsquashed splines and :meth:`_peak` holds for both. It
        runs slowest, ``g' = 1 - (fac_nose - 1) / 4``, at ``x = 1/2`` for
        `fac_nose` above one, and at the nose, ``g' = fac_nose``, below.
        """
        s = np.asarray(s, dtype=float)
        x = np.minimum(s / self.s_tmax, 1.0)
        return s * (1.0 + (self.fac_nose - 1.0) * (1.0 - x) ** 3)

    @property
    def _coeff(self):
        """Coefficients of the front and rear cubics in shape space."""
        s_tmax = self.s_tmax
        t_TE = self.t_TE

        # Control points in shape space; near the nose the thickness is
        # tau_LE * sqrt(g) = tau_LE * sqrt(fac_nose * s), so the splines' own
        # radius is R_LE / fac_nose for the squashed one to be R_LE
        s_LE = shapespace.tau_LE(self.R_LE / self.fac_nose)
        s_max = (self.t_max - s_tmax * t_TE / 2.0) / np.sqrt(s_tmax) / (1.0 - s_tmax)
        ds_max = (
            (
                s_max * (np.sqrt(s_tmax) - (1.0 - s_tmax) / 2.0 / np.sqrt(s_tmax))
                - t_TE / 2.0
            )
            / np.sqrt(s_tmax)
            / (1.0 - s_tmax)
        )
        s_TE = shapespace.tau_TE(t_TE, self.tanwedge)

        x1 = s_tmax
        x2 = s_tmax**2.0
        x3 = s_tmax**3.0

        # The front cubic is set by the leading edge radius, and by the value,
        # slope and curvature at maximum thickness
        A = np.array(
            [
                [0.0, 0.0, 0.0, 1.0],
                [x3, x2, x1, 1.0],
                [3.0 * x2, 2.0 * x1, 1.0, 0.0],
                [6.0 * x1, 2.0, 0.0, 0.0],
            ]
        )
        b = np.array([s_LE, s_max, ds_max, self.kappa_max])
        coeff_front = np.linalg.solve(A, b.reshape(-1, 1)).reshape(-1)

        # The rear cubic shares the maximum thickness conditions, with the
        # leading edge radius replaced by the trailing edge thickness and wedge
        A[0] = [1.0, 1.0, 1.0, 1.0]
        b[0] = s_TE
        coeff_rear = np.linalg.solve(A, b.reshape(-1, 1)).reshape(-1)

        return coeff_front, coeff_rear

    def __post_init__(self):
        self._check_round_TE(self.t_TE)
        if not 0.0 < self.fac_nose < 5.0:
            raise ValueError(
                f"fac_nose must be between zero and five for the squashed arc "
                f"length to stay one-to-one, got fac_nose={self.fac_nose}."
            )
        peak = self._peak()
        if peak > self.t_max + _PEAK_TOL:
            raise ValueError(
                f"This thickness distribution peaks at {peak:.4g}, above the "
                f"t_max={self.t_max} it declares. Its cubic bulges between the "
                f"leading edge and the point of maximum thickness; try a "
                f"smaller R_LE, a larger s_tmax, or a different kappa_max."
            )

    def _peak(self):
        """Return the largest half-thickness anywhere in ``0 <= s <= 1`` [--].

        Exact rather than sampled. The square root in :meth:`thick` is what
        makes it awkward, and substituting ``s = u**2`` removes it: for a cubic
        ``tau = a s^3 + b s^2 + c s + d`` the half-thickness becomes a
        polynomial in ``u``,

            t(u) = -a u^9 + (a-b) u^7 + (b-c) u^5 + (c-d) u^3
                   + (t_TE/2) u^2 + d u

        so the stationary points are the real roots of a degree-8 derivative
        and the maximum is the largest of ``t`` at those and at the ends of the
        interval. Sampling instead would need a point count chosen by taste: a
        coarse grid misses shallow excursions, and there is no density that is
        obviously enough.

        The ends are always included, so the peak location can never be missed
        outright; and because ``s_tmax`` is an end of both pieces, ``t_max``
        itself is always a candidate. The comparison is therefore always
        "does it exceed its declared peak", never "did we happen to find it".

        The squash of :attr:`fac_nose` maps the domain onto itself, so it
        changes where values are taken but not which, and the unsquashed
        splines' peak is the distribution's.
        """
        coeff_front, coeff_rear = self._coeff

        best = -np.inf
        for coeff, s_lim in (
            (coeff_front, (0.0, self.s_tmax)),
            (coeff_rear, (self.s_tmax, 1.0)),
        ):
            a, b, c, d = coeff
            poly = np.array(
                [-a, 0.0, a - b, 0.0, b - c, 0.0, c - d, self.t_TE / 2.0, d, 0.0]
            )

            u_lo, u_hi = np.sqrt(s_lim[0]), np.sqrt(s_lim[1])
            roots = np.roots(np.polyder(poly))
            real = roots[np.abs(roots.imag) < _ROOT_TOL].real
            candidates = np.concatenate(
                [real[(real >= u_lo) & (real <= u_hi)], [u_lo, u_hi]]
            )
            best = max(best, np.polyval(poly, candidates).max())

        return float(best)

    def _tau(self, s):
        """Return thickness in shape space at squashed arc length `s`.

        The splines themselves, before the squash of :attr:`fac_nose`: the
        distribution at arc length `s` is this at ``_squash(s)``.
        """
        s = np.asarray(s, dtype=float)
        coeff_front, coeff_rear = self._coeff
        front = s <= self.s_tmax
        tau = np.zeros_like(s)
        tau[front] = np.polyval(coeff_front, s[front])
        tau[~front] = np.polyval(coeff_rear, s[~front])
        return tau

    def thick(self, s):
        """Return half-thickness at normalised arc length `s` along the camber line.

        The trailing edge thickness is specified as the total due to both
        sides, so half of it is returned at the trailing edge.
        """
        shapespace.validate_domain(s)

        g = self._squash(s)
        t = shapespace.thickness_from_tau(g, self._tau(g), self.t_TE)

        # No bound check here. Whether the distribution stays under its own
        # t_max is a property of the parameters, not of the points asked for,
        # so `__post_init__` settles it once -- and settles it for the whole
        # domain, where checking here could only ever cover the samples given.
        return float(t.item()) if np.isscalar(s) else t

    def ramp_TE(self, s):
        return shapespace.ramp_TE(self._squash(s), self.t_TE)

    def scaled(self, factor):
        # Shape space is a half-thickness over a dimensionless class function,
        # so it is a length, and so is its curvature in `s`
        return dataclasses.replace(
            self,
            R_LE=self.R_LE * factor,
            t_max=self.t_max * factor,
            t_TE=self.t_TE * factor,
            kappa_max=self.kappa_max * factor,
        )


class ClarkThickness(ThicknessDesign):
    """A Bernstein polynomial in shape space per surface, after Clark (2019).

    Where :class:`Taylor` describes one thickness reflected in the camber
    line, this describes each surface separately, which is what lets a
    section be shaped to a loading distribution rather than to a thickness
    parameter. The camber line stays where it was put: only the two surfaces
    move.

    Two things are shared rather than written per surface. The leading edge
    radius, so that the nose is one curvature rather than two meeting at a
    point --- Clark's own reason, and the one sharing that cannot be undone.
    And the trailing edge thickness, split evenly, so a blunt trailing edge
    stays centred on the camber line however the surfaces arrive at it.

    And the wedge angle, so that the two surfaces depart symmetrically about
    the camber line and the camber's exit angle is the section's --- see
    :attr:`tanwedge` for why that sharing is worth a degree of freedom.

    What is left is the interior of each surface, and only the interior: each
    is the straight line in shape space between the two shared endpoints plus
    a Bernstein perturbation pinned at zero at both ends. So the leading edge
    radius and the wedge angle are exactly what they say however the
    coefficients move, and all-zero coefficients give a section symmetric
    about the camber line.
    """

    type: ClassVar[str] = "clark"

    R_LE: float
    """Leading edge radius, normalised by camber line length [--]. Shared by
    both surfaces, so that the nose is a single curvature."""

    coeff: tuple[tuple[float, ...], ...] = ((), ())
    """Interior Bernstein coefficients in shape space, one row per surface
    [--].

    The suction surface first, which is the order
    :meth:`~turbigen.blade.Blade.evaluate_section` returns the surfaces in and
    the order :meth:`thick_both` answers in --- so a row here and the surface
    it shapes line up by index, with nothing in between to get backwards.

    Which side that is comes from the camber line, not from here: see
    :meth:`ThicknessDesign.thick_both` for why a thickness distribution cannot
    check its own row ordering, and
    :attr:`~turbigen.blade.Blade.suction_is_upper` for where it is decided.

    The two rows are the same length, and that length sets the order of the
    curve --- `order - 1` interior coefficients, the two endpoint ones being
    the leading edge radius and the wedge angle rather than free. Empty rows
    are the straight line in shape space between them, and a section
    symmetric about its camber line.
    """

    tanwedge: float = 0.0
    """Tangent of the trailing edge wedge angle [--].

    One number, shared by both surfaces, so the two depart symmetrically about
    the camber line.

    **Why shared.** A different wedge on each surface rotates the direction
    the aerofoil leaves in, which gives the thickness a second say over the
    exit angle. :class:`~turbigen.iterate.Deviation` then fights it through
    ``dchi_TE`` and the two need not settle. So the exit angle belongs to the
    camber line alone, and the rear of each surface is left to the interior
    coefficients, which need a higher order to reach as far aft.
    """

    t_TE: float = 0.0
    """Trailing edge thickness, the total due to both sides [--]."""

    R_LE_lim: tuple[float, float] = (0.01, 0.15)
    """Bounds on the leading edge radius, normalised by camber line length [--].

    Carried by the thickness rather than by whatever moves it, so that every
    route to a nose answers to the same numbers: a section written in a config
    is refused outside them, an iterator stepping the nose clamps to them, and
    a section interpolated between others is pulled back inside them by
    :meth:`bounded_fields`. The last is the one no section-wise check can
    cover, since a spline through three valid noses can dip below all of them.

    **Why bounds at all.** A nose radius of a tenth of a chord is a cylinder
    rather than a leading edge, and one of a hundredth or less is asking for
    no nose at all; see
    :class:`~turbigen.iterate.ClarkProfile` for the run that walked from one
    towards the other.
    """

    def __post_init__(self):
        self._check_round_TE(self.t_TE)
        if len(self.coeff) != 2:
            raise ValueError(
                f"A two-sided thickness takes one row of coefficients per "
                f"surface, so two rows, got {len(self.coeff)}."
            )

        widths = [len(row) for row in self.coeff]
        if widths[0] != widths[1]:
            raise ValueError(
                f"Both surfaces must carry the same number of coefficients, "
                f"which is what sets the order of the curve, got {widths}."
            )

        if self.R_LE <= 0.0:
            raise ValueError(
                f"A leading edge radius must be positive, got R_LE={self.R_LE}."
            )

        lo, hi = self.R_LE_lim
        if not 0.0 < lo < hi:
            raise ValueError(
                f"Leading edge radius bounds must satisfy 0 < lower < upper, "
                f"got R_LE_lim={self.R_LE_lim}."
            )

        # A relative slack, because a nose clamped in shape space comes back
        # through a square root and need not land on the bound to the last bit.
        if not lo * (1.0 - 1e-9) <= self.R_LE <= hi * (1.0 + 1e-9):
            raise ValueError(
                f"Leading edge radius R_LE={self.R_LE} is outside its bounds "
                f"R_LE_lim={self.R_LE_lim}."
            )

    @classmethod
    def bounded_fields(cls, fields):
        """Return constructor `fields` with the nose radius clamped to its bounds.

        For :func:`turbigen.blade._interpolate`, which builds a section from
        fields blended between others and has no section to clamp until it is
        built --- by which time a blended radius below zero has already been
        refused. On the field rather than on the shape-space coefficient, which
        leaves the interior perturbations as blended and moves only the
        straight line under them, so the surfaces away from the nose barely
        notice.
        """
        lo, hi = fields.get("R_LE_lim", cls.R_LE_lim)
        R_LE = float(fields["R_LE"])
        return fields | {"R_LE": min(max(R_LE, lo), hi)}

    @property
    def order(self):
        """Degree of the shape-space curve on each surface [--].

        One more than the number of interior coefficients, the two endpoint
        ones being the leading edge radius and the wedge angle. Read off
        :attr:`coeff` rather than declared, so there is no second place for it
        to be written down and disagree.
        """
        return len(self.coeff[0]) + 1

    @property
    def s_ctl(self):
        """Return where each control point moves this section most, shape (order+1,).

        One array, not one per surface: it is a property of the basis, and both
        rows carry the same number of coefficients by construction. See
        :func:`turbigen._curves.shapespace.control_m` for why these sit strictly inside
        the ends.

        Public because an iterator shaping this distribution against a loading
        distribution has to sample the achieved curve at the points its knobs
        actually act on, and a sampler guessing at its own positions would be
        reading somewhere no coefficient answers for.
        """
        return shapespace.control_m(self.order)

    @property
    def tau_coeff(self):
        """Return the full shape-space coefficients of each surface, shape (2, order+1).

        :attr:`coeff` holds only the interior *perturbation*, on a straight line
        between two endpoints the physics fixes. A straight line is exactly
        representable in the Bernstein basis, though, so the whole curve is one
        Bernstein polynomial whose coefficients are

        .. math::
            c_k = \\tau_{LE} + (\\tau_{TE} - \\tau_{LE}) k / n + p_k

        with `p_0` and `p_n` zero. That makes ``c[0]`` exactly
        :func:`~turbigen._curves.shapespace.tau_LE` of the leading edge radius and
        ``c[-1]`` exactly :func:`~turbigen._curves.shapespace.tau_TE` of the trailing
        edge --- the two ends are not special cases of the curve, they *are* its
        first and last coefficients.

        Why anything wants this: in these coordinates every coefficient does the
        same kind of thing, which is to raise `tau` and thicken the surface
        locally. A knob per coefficient therefore has one sensitivity sign
        rather than one for the interior and something else for the ends, and a
        positive `R_LE` comes for free since it is `c[0]**2 / 2`.

        **The two rows share both end entries.** The first is the one leading
        edge radius and the last the one wedge angle, each returned duplicated
        rather than split out so that a row lines up index for index with
        :attr:`s_ctl`; :meth:`with_tau_coeff` checks that a caller writing them
        back has kept both pairs equal.
        """
        n = self.order
        tau_LE = shapespace.tau_LE(self.R_LE)
        tau_TE = shapespace.tau_TE(self.t_TE, self.tanwedge)
        k = np.arange(n + 1) / n
        line = tau_LE + (tau_TE - tau_LE) * k

        return np.array([[0.0, *row, 0.0] for row in self.coeff]) + line

    def with_tau_coeff(self, c):
        """Return this thickness rebuilt from full shape-space coefficients.

        The inverse of :attr:`tau_coeff`, and the only supported way to write
        through it. **Not because the arithmetic is hard, but because it does
        not decompose**: moving `c[0]` moves the straight line under the whole
        curve, so every interior perturbation has to be recomputed to leave its
        own coefficient where the caller put it. Setting `R_LE` and then the
        interior coefficients one at a time --- the obvious thing for a caller
        holding the fields --- silently drags the interior along behind the
        nose.

        Parameters
        ----------
        c : array_like, shape (2, order + 1)
            Full shape-space coefficients of each surface, suction first. The
            two rows must agree at both ends, those being the one radius the
            nose has and the one angle the surfaces leave at.

        """
        c = np.asarray(c, dtype=float)
        if c.shape != (2, self.order + 1):
            raise ValueError(
                f"An order {self.order} two-sided thickness takes coefficients "
                f"of shape {(2, self.order + 1)}, got {c.shape}."
            )

        # Not defaulted to row zero: the surfaces sharing one nose and one
        # wedge is the whole of what those two numbers mean here, and a caller
        # who has broken either is asking for a section this class cannot
        # represent rather than one it should quietly round off.
        for end, name in ((0, "leading"), (-1, "trailing")):
            if c[0][end] != c[1][end]:
                raise ValueError(
                    f"Both surfaces share one {name} edge, so their "
                    f"coefficients there must be equal, got {c[0][end]} and "
                    f"{c[1][end]}."
                )

        tau_LE, tau_TE = c[0][0], c[0][-1]
        k = np.arange(self.order + 1) / self.order
        line = tau_LE + (tau_TE - tau_LE) * k

        # Back to plain floats in plain tuples, which is what a Node holds and
        # what a config file has to be able to carry: `dataclasses.replace`
        # writes whatever it is handed, and numpy scalars survive as far as
        # `to_dict` and the YAML it is written to.
        return dataclasses.replace(
            self,
            R_LE=float(shapespace.R_LE_from_tau(tau_LE)),
            tanwedge=float(shapespace.tanwedge_from_tau(tau_TE, self.t_TE)),
            coeff=tuple(tuple(float(v) for v in row[1:-1]) for row in (c - line)),
        )

    def _tau(self, s):
        """Return shape space of each surface at normalised arc length `s`.

        Suction first, as :meth:`thick_both` returns them.
        """
        s = np.asarray(s, dtype=float)

        # The straight line between the two endpoints the physics fixes. It is
        # added to the evaluated perturbation rather than to its coefficients,
        # which is what keeps the coefficients purely the perturbation --- see
        # `turbigen._curves.shapespace`.
        tau_LE = shapespace.tau_LE(self.R_LE)

        # One line for both surfaces: they leave the same nose and arrive at
        # the same wedge, so all that separates them is the perturbation.
        line = tau_LE + (shapespace.tau_TE(self.t_TE, self.tanwedge) - tau_LE) * s

        # Both surfaces on one basis, which is most of the cost
        rows = np.array([(0.0, *row, 0.0) for row in self.coeff])
        basis = shapespace.bernstein_basis(self.order, np.atleast_1d(s))
        perturbation = (rows @ basis).reshape(2, *np.shape(s))
        return tuple(line + perturbation)

    def thick_both(self, s):
        """Return the half-thickness of each surface, suction first.

        The trailing edge thickness is the total due to both sides, so half of
        it is left on each surface at the trailing edge.
        """
        shapespace.validate_domain(s)

        s_array = np.asarray(s, dtype=float)
        t = tuple(
            shapespace.thickness_from_tau(
                s_array, np.stack(self._tau(s_array)), self.t_TE
            )
        )

        if np.isscalar(s):
            return tuple(float(side.item()) for side in t)
        return t

    def ramp_TE(self, s):
        return shapespace.ramp_TE(s, self.t_TE)

    def scaled(self, factor):
        # The coefficients are a perturbation in shape space, which is a length
        return dataclasses.replace(
            self,
            R_LE=self.R_LE * factor,
            R_LE_lim=tuple(lim * factor for lim in self.R_LE_lim),
            t_TE=self.t_TE * factor,
            coeff=tuple(tuple(c * factor for c in row) for row in self.coeff),
        )


class Impeller(ThicknessDesign):
    """An elliptic nose, a constant thickness, and a parabolic taper.

    The shape of a radial compressor impeller blade, after
    :cite:`Brind2024`: a nose approximating an ellipse of the stated axis
    ratio, then the maximum thickness held constant, then a parabola down to
    a blunt trailing edge from :attr:`s_taper` of chord.

    The nose is ``sqrt(1 - (1 - x)^3 (1 + x))`` over its length ``x`` from 0
    to 1. Against a true ellipse, ``sqrt(1 - (1 - x)^2)``, it has the same
    length and the same leading edge radius, but its slope and curvature both
    fall to zero where it meets the constant thickness, rather than leaving a
    step in curvature there. It thickens monotonically all the way.

    The parabola leaves the constant thickness with zero slope, as the paper
    states it, so curvature steps there rather than at the nose.
    """

    type: ClassVar[str] = "impeller"

    t_max: float
    """Maximum thickness, normalised by camber line length [--]."""

    ellipse_ratio: float = 4.0
    """Length of the nose over its half thickness, being the axis ratio of
    the ellipse it approximates [--]."""

    s_taper: float = 0.6
    """Position the thickness starts to fall, as a fraction of camber line
    length [--]."""

    TE_ratio: float = 0.35
    """Trailing edge thickness as a fraction of :attr:`t_max` [--]."""

    @property
    def t_TE(self):
        """Trailing edge thickness, the total due to both sides [--]."""
        return self.TE_ratio * self.t_max

    @property
    def s_nose(self):
        """Length of the nose, as a fraction of camber line length [--]."""
        return 0.5 * self.ellipse_ratio * self.t_max

    @property
    def R_LE(self):
        """Leading edge radius, normalised by camber line length [--].

        The same as the ellipse's, the square of its half thickness over its
        length.
        """
        return 0.5 * self.t_max / self.ellipse_ratio

    def __post_init__(self):
        if self.t_max <= 0.0 or self.ellipse_ratio <= 0.0:
            raise ValueError(
                f"t_max={self.t_max} and ellipse_ratio={self.ellipse_ratio} "
                f"must both be positive."
            )
        if not 0.0 < self.TE_ratio <= 1.0:
            raise ValueError(f"TE_ratio={self.TE_ratio} must lie in (0, 1].")
        if not self.s_nose <= self.s_taper < 1.0:
            raise ValueError(
                f"The nose ends at s={self.s_nose:.4g}, so s_taper="
                f"{self.s_taper} must lie between there and 1; try a thinner "
                f"blade, a smaller ellipse_ratio or a later s_taper."
            )
        self._check_round_TE(self.t_TE)

    def thick(self, s):
        """Return half-thickness at normalised arc length `s` along the camber line.

        The trailing edge thickness is the total due to both sides, so half of
        it is returned at the trailing edge.
        """
        shapespace.validate_domain(s)

        s_array = np.asarray(s, dtype=float)
        x = np.clip(s_array / self.s_nose, 0.0, 1.0)
        u = np.clip((s_array - self.s_taper) / (1.0 - self.s_taper), 0.0, 1.0)
        # Cubes multiplied out, which numpy does an order faster than `**`
        nose = np.sqrt(1.0 - (1.0 - x) * (1.0 - x) * (1.0 - x) * (1.0 + x))
        taper = 1.0 - (1.0 - self.TE_ratio) * u * u
        t = 0.5 * self.t_max * nose * taper

        return float(t.item()) if np.isscalar(s) else t

    def ramp_TE(self, s):
        return shapespace.ramp_TE(s, self.t_TE)

    def scaled(self, factor):
        return dataclasses.replace(self, t_max=self.t_max * factor)
