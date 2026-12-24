"""Camber, thickness, and how blade sections stack into a row.

A :class:`BladeDesign` is the blade row specification as it appears in the
input file under :ref:`blades: <config-blades>`, but is not in itself a shape:
it defines recamber angles measured from a flow that is not known until the
mean line is built. Combining a :class:`BladeDesign` with a
:class:`~turbigen.meanline.MeanLine` and a :class:`~turbigen.annulus.RowAnnulus`
produces a :class:`Row` with a full blade shape, a blade count, and a tip gap.

The :doc:`/tutorial` builds a blade in a complete design; this page documents
the classes in more detail. The mean line a blade turns against is documented
at :doc:`/meanline` and the annulus it sits in at :doc:`/annulus`.


.. _blade-shapes:

Built-in shapes
^^^^^^^^^^^^^^^

A :class:`SectionDesign` names a span fraction, a recamber at each end, and a
camber and a thickness design. A :class:`BladeDesign` holds one or more sections
in increasing span fraction, together with a blade count, a tip clearance and a
stacking position. Each of these is again a design paired
with a result, the same split the rest of :program:`turbigen` makes at machine
level:

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - Design (config)
     - Combined with
     - Result
   * - :class:`~turbigen.camber.CamberDesign`
     - leading and trailing metal angles
     - :class:`~turbigen.camber.CamberLine`
   * - :class:`~turbigen.thickness.ThicknessDesign`
     - nothing; normalised by chord
     - evaluated directly, no result type
   * - :class:`SectionDesign`, :class:`BladeDesign`
     - a mean-line row, a :class:`~turbigen.annulus.RowAnnulus`
     - :class:`Row` --- a :class:`Blade`, ``n_blade``, ``tip_gap``

:class:`~turbigen.camber.Quadratic`, :class:`~turbigen.camber.BernsteinCamber`,
:class:`~turbigen.camber.ClarkCamber`, :class:`~turbigen.camber.CircularArc`
and :class:`~turbigen.camber.IntrinsicCamber` are the built-in camber shapes. :class:`~turbigen.thickness.Taylor` is the built-in
thickness distribution and :class:`~turbigen.thickness.ClarkThickness` the
two-sided alternative, which gives each surface its own thickness about the
same camber line. All are documented in the sections below.

The number of blades comes from a :class:`BladeCount` rule on the design:

* :class:`FixedCount` (``Nb``) states it directly;
* :class:`Circulation` (``Co``) sets it from a circulation coefficient and the
  surface length;
* :class:`DiffusionFactor` (``DFL``) sets it from the Lieblein diffusion factor
  and the chord.

A blade's sizes are fractions of reference lengths, named in its
:class:`ReferenceLength`: the thickness of every section against one, and the
tip clearance (:attr:`~BladeDesign.tip`) against another. Each is the mid-span
meridional chord, the mean, inlet or outlet span of the row, or a metre.

Every section is stacked so that its camber line passes through the same
angular position at the fraction :attr:`~BladeDesign.m_stack` of its chord,
whatever the recambers do to it. On top of that, each section may be placed:

* :attr:`~SectionDesign.dtheta` turns the section about the machine axis.
  Differing values lean the blade circumferentially, and the same value on
  every section turns the whole blade.
* :attr:`~SectionDesign.dm_LE` and :attr:`~SectionDesign.dm_TE` move its
  leading and trailing edges off the row's stations, in meridional chords at
  that span, positive downstream. Differing values sweep the edges. Points
  between move by an amount varying linearly from one edge's offset to the
  other's, measured along the span line, and the aerofoil stretches with the
  section; see :meth:`~turbigen.annulus.RowAnnulus.evaluate_swept_m`. Both
  the H and the passage meshers place swept edges, and the initial guess and
  the cut planes follow them.


.. _blade-process:

Design process
^^^^^^^^^^^^^^

:program:`turbigen` converts each entry of :ref:`blades: <config-blades>` into
a row :class:`BladeDesign` and, once the mean line and annulus are built, passes
them :meth:`~BladeDesign.design` which:

#. Collects the recambers :attr:`~SectionDesign.dchi_LE` and
   :attr:`~SectionDesign.dchi_TE` of each section, together with the mean-line
   row and the :mod:`spanwise design <turbigen.spanwise>` the local flow angle
   they are measured off is evaluated with. The two are added when a metal
   angle is asked for rather than here, so a blade defined by one section still
   varies over the span with the spanwise flow;
#. Camber and thickness designs, the recambers, the stacking
   position and each section's placement are collected across all sections into a
   :class:`Blade` for each row;
#. The :class:`BladeCount` rule reads the finished :class:`Blade` to fix the
   number of blades.

.. _blade-evaluate:

Evaluating a blade
^^^^^^^^^^^^^^^^^^

A :class:`Blade` is addressed by span fraction, and every geometric quantity is
read off it with an ``evaluate_`` method that interpolates the section designs
field by field, and beyond the outermost sections holds their values, continues
their slopes or continues their end cubics, as
:attr:`BladeDesign.extrapolate_section` says, or for the placement
:attr:`BladeDesign.extrapolate_sweep`. The metal angles are the exception: only
the recamber is interpolated, and the flow angle it is added to is evaluated at
the span fraction asked for.
:meth:`~Blade.evaluate_section` gives the axial, radial and angular coordinates
of the two surfaces and :meth:`~Blade.evaluate_camber` those of the camber line
they are hung off; :meth:`~Blade.evaluate_chi` the leading and trailing metal
angles; and :meth:`~Blade.evaluate_chord` and
:meth:`~Blade.evaluate_surface_length` the meridional chord and the surface
lengths the count rules read.

**Thickness is laid out along the camber line.** A distribution is evaluated
against the camber line's own normalised arc length, not meridional distance,
and its lengths are re-expressed from the blade's reference length as fractions
of the camber line's length, the section included as it is fitted onto its row.
So the leading edge radius is the true radius of the nose and the wedge the true
angle between the surfaces, in metres, at any stagger; restaggering a section
changes it only through its camber line's length, its nose radius, maximum
thickness and trailing edge thickness staying the metres they were written as
while the camber line between them lengthens. :meth:`~Blade.evaluate_s` and
:meth:`~Blade.evaluate_m_of_s` convert between that arc length and meridional
distance, and :meth:`~Blade.evaluate_camber_length` gives the camber line's
length, which turns a distribution's lengths into metres.

**Each surface is the camber line offset perpendicular to itself**, by default,
so the whole aerofoil turns with its camber line when a section is
restaggered. A perpendicular offset hands back the camber's own curvature
amplified by ``1 / (1 - t kappa)`` on the concave side, so a thick section on a
tightly curved camber line over-curves that surface --- a spike in surface
curvature, and a kink in the Mach distribution over it --- and folds it
outright once ``t kappa`` reaches one, which is refused with a
:class:`ValueError`. Setting
:attr:`~turbigen.thickness.ThicknessDesign.blend_circum` instead splits the
pressure surface's thickness, and only that one's, between the camber normal
and the circumferential direction, after :cite:`Clark2019`: a fraction
:math:`(1 - m)^6 + m^4` of it goes on perpendicular, one at both ends and near
zero over mid-chord, and the rest goes on circumferentially, which cannot fold
because it moves no point along the chord. The nose and the trailing edge are
then still exactly the perpendicular offset's, but the circumferential
direction is fixed to the machine, so the pressure side thins against the
suction side as a section is restaggered.

**A round trailing edge** is the blunt one closed off by the blade, not by
the thickness distribution, which still arrives at the thickness and wedge it
declares: :attr:`~turbigen.thickness.ThicknessDesign.round_TE` asks for it.
Over the last per cent or so of chord each surface is scaled down onto the arc
of a circle centred on the camber line, tangent to the surface and closing
where the camber line ends --- a circle in the camber line's own frame, drawn
against its arc length, so the blade is where it can be drawn. The two arcs
meet square to the camber line, and the section is rescaled onto the row with
them as for a blunt one, so the aerofoil, cap included, spans the meridional
chord.

**Every pair of surfaces is ordered suction first**, and this is the only place
that is said: :meth:`~Blade.evaluate_section`,
:meth:`~Blade.evaluate_arc_length`, :meth:`~Blade.evaluate_surface_length` and
:meth:`~turbigen.thickness.ThicknessDesign.thick_both` all index the same way,
so a thickness coefficient and the surface it shapes line up without a
permutation anywhere between them. Which side that is comes from the camber
alone --- the suction surface is the convex one, so it is the upper surface when
the metal angle falls from leading to trailing edge --- and is decided once per
blade rather than per span fraction; see :attr:`~Blade.suction_is_upper`. The
angular ordering still exists and the mesher wants it, but it is a fact a
consumer reads off `theta` itself rather than one this module promises.
"""

import dataclasses
import functools
import logging
from typing import ClassVar

import ember.util
import numpy as np
import scipy.interpolate

import turbigen._util
from turbigen.annulus import RowAnnulus
from turbigen.camber import CamberDesign, CamberLine
from turbigen.meanline import MeanLine
from turbigen.node import Node
from turbigen.spanwise import SpanwiseDesign, VortexExpon
from turbigen.thickness import ThicknessDesign

logger = logging.getLogger("turbigen")


def _is_sequence(value):
    """Whether a design parameter is several numbers rather than one."""
    return isinstance(value, (tuple, list, np.ndarray))


FLAT_TURNING = 1.0
"""Turning below which a blade has no suction side to speak of [deg].

The suction surface is read off the sign of the turning, which says nothing at
all when there is no turning: a blade this flat has two surfaces that are alike
to within the noise on the comparison, and their order is then arbitrary rather
than wrong. Falling back to the angular ordering makes it arbitrary *and
stable*, which is what a design being iterated needs --- a shape that swapped
its two thickness distributions between iterations would be a different blade
each time, not a converging one.
"""


_NORMAL_EXPONENT_LE = 6.0
"""Power the perpendicular fraction falls away from the leading edge with [--]."""

_NORMAL_EXPONENT_TE = 4.0
"""Power the perpendicular fraction returns to the trailing edge with [--]."""


def _normal_fraction(m):
    """Return the fraction of pressure-side thickness applied perpendicular.

    ``(1 - m)^6 + m^4``: one at both ends, never above one, and under a fifth
    between about a quarter and two thirds of chord, with its least, 7 per
    cent, at 44 per cent of chord. The rest of the thickness, bar the
    trailing edge ramp, goes on circumferentially.

    **A linear split, not a rotation.** The thickness is shared between two
    fixed directions, the camber normal and the circumferential one. Turning
    one direction part of the way instead adds a term in its rate of turn,
    which re-curves the surface wherever the weight changes and can fold a
    thick section; the circumferential share cannot fold, since it moves no
    point along the chord.

    **Pressure surface only.** A perpendicular offset amplifies the camber
    curvature by ``1 / (1 - t kappa)`` on the concave side and divides it by
    ``1 + t kappa`` on the convex one, which has nothing to remove.

    **Perpendicular at the leading edge,** so the nose is a circle of the
    radius the thickness asks for. The power there is steep so that the share
    has gone by the time the camber curvature peaks, which is where a
    perpendicular offset folds: :cite:`Clark2019` falls as ``(1 - m)^2``, which
    leaves a third of the thickness perpendicular at 40 per cent of chord and
    still folds the thick sections this exists for.

    **Perpendicular at the trailing edge,** unlike Clark's, which ends
    circumferential, so the surfaces leave symmetrically about the camber line
    and the exit angle is the camber line's alone; a circumferential pressure
    side would lose most of its share of the wedge on a staggered blade. The
    return is no faster than fourth power: squared it cusps, linear it folds.

    Parameters
    ----------
    m : array_like
        Normalised meridional positions.

    """
    m = np.asarray(m, dtype=float)
    return (1.0 - m) ** _NORMAL_EXPONENT_LE + m**_NORMAL_EXPONENT_TE


_N_CAP = 201
"""Samples over the rear half of the camber line on which the round trailing
edge's tangent point is first bracketed."""

_N_CAP_FINE = 401
"""Samples across that bracket on which the tangent point is then found."""

_N_FIT = 20
"""Most secant steps :func:`_fit_onto_row` takes before giving up."""

_FIT_STRIDE = 8
"""Every how many of :attr:`~Blade.M_EVAL` :func:`_fit_onto_row` lays the
section out on; it must divide ``len(Blade.M_EVAL) - 1`` so the trailing edge
is one."""

_FIT_TOL = 1e-10
"""Change in the aerofoil's extent over its camber line's at which
:func:`_fit_onto_row` stops."""

_FIT_WINDOW = 32
"""Points either side of each end of the aerofoil that :func:`_fit_onto_row`
lays out after its first step."""

_N_SPF_KEPT = 1024
"""Span fractions a blade keeps its sections' parameters at, before it forgets
them all: a mesh of a few hundred spanwise planes fits."""

N_SPF_TABLE = 21
"""Span fractions the surface angles are tabulated at, for looking a point up
across the passage."""

N_M_TABLE = 201
"""Meridional positions the surface angles are tabulated at, likewise: every
tenth of the points a section is evaluated at."""

_N_CHORD = 2001
"""Chordwise points every section is evaluated at, clustered at both edges.

One number for every caller, so that a point's position never depends on what
else was asked for alongside it: the aerofoil is rescaled to span its row by
its own extent, which is found from the points evaluated. Odd, so that every
fourth point is :func:`ember.util.cosine_cluster` of 501 points, for a
caller that wants fewer. Two thousand cells put the surfaces within two
millionths of chord of a section evaluated five times as finely."""

_CHORD_FRACTION = ember.util.cosine_cluster(_N_CHORD, dtype=np.float64)
"""Chordwise position along the camber line of each point a section is
evaluated at, 0 at its start and 1 at its end [--]."""
_CHORD_FRACTION.setflags(write=False)


def _derivative_weights(m):
    """Return the weights `np.gradient` applies at the interior of `m`."""
    h0, h1 = np.diff(m)[:-1], np.diff(m)[1:]
    return (
        -h1 / (h0 * (h0 + h1)),
        (h1 - h0) / (h0 * h1),
        h0 / (h1 * (h0 + h1)),
    )


_CHORD_DERIVATIVE = _derivative_weights(_CHORD_FRACTION)
"""Interior weights of :func:`_derivative` on :attr:`~Blade.M_EVAL`."""

_N_SWEPT_SPF_TABLE = 101
"""Span fractions a swept blade's maps between row and section coordinates are
tabulated at, for :meth:`Blade.interpolate_swept_m` and its inverse."""

_N_SWEPT_M_TABLE = 3001
"""Meridional positions those maps are tabulated at, over the row and the
segment either side."""


def _TE_caps(thickness, near=None):
    """Return the circle that rounds off each surface's trailing edge.

    In the camber line's own frame, with `thickness` in fractions of the
    camber line's length and evaluated against arc length `s` along it, so
    the camber line is unit speed and a circle is `(s - s_c)^2 + t^2 = r^2`
    near a trailing edge straight enough to offset perpendicular from. For
    each surface the circle is centred on the camber line, tangent to the
    blunt surface, and closes where the camber line ends, `s_c + r = 1`. A
    tangent point `s_t` on a surface `t(s)` puts the centre where the normal
    there meets the camber line,

        s_c = s_t + t t',    r = t sqrt(1 + t'^2),

    so the closing condition is one equation in `s_t`, solved by bracketing
    on the rear half of the camber line, where the surface is still thinning.

    `near`, the tangent points of a thickness scaled a little differently,
    saves most of the coarse search: the coarse cell each lies in is taken as
    the bracket, and the coarse points behind it checked for a later crossing
    in the same evaluation, so the answer is the one the full search gives,
    falling back to that search if the tangent point has moved cells.

    Returns
    -------
    list of tuple
        `(s_t, s_c, r)` for each surface, suction first: where the arc starts,
        where its centre is, and its radius, all in fractions of camber line
        length.

    """

    def last_crossing(s, t):
        """Where on `s` the closing condition is last met, and the surface's
        thickness and slope there, by linear interpolation; or None. Every
        `s` it is handed is evenly spaced, which `np.gradient` is quicker
        told as a spacing than as coordinates."""
        dt = np.gradient(t, s[1] - s[0])
        r = t * np.sqrt(1.0 + dt**2)
        miss = s + t * dt + r - 1.0
        # Positive at the trailing edge, where the blunt surface has not yet
        # closed; the last sign change ahead of it is the tangent point.
        below = np.flatnonzero(miss[:-1] < 0.0)
        if not len(below):
            return None
        i = below[-1]
        w = miss[i] / (miss[i] - miss[i + 1])
        return i, (
            s[i] + w * (s[i + 1] - s[i]),
            *(a[i] + w * (a[i + 1] - a[i]) for a in (t, dt)),
        )

    def refine(brackets):
        """The tangent point of each surface, found across its bracket on a
        fine grid, both in one evaluation of the distribution; or None."""
        fine = np.stack([np.linspace(*b, _N_CAP_FINE) for b in brackets])
        t_fine = thickness.thick_both(fine.ravel())
        found = [
            last_crossing(fine[side], t_fine[side].reshape(fine.shape)[side])
            for side in (0, 1)
        ]
        return None if any(f is None for f in found) else [f[1] for f in found]

    def cap(s_t, t_t, dt_t):
        return s_t, s_t + t_t * dt_t, t_t * np.sqrt(1.0 + dt_t**2)

    s = np.linspace(0.5, 1.0, _N_CAP)
    h = s[1] - s[0]
    if near is not None:
        i = np.clip(np.searchsorted(s, near, side="right") - 1, 0, _N_CAP - 2)
        fine = np.stack(
            [
                np.linspace(max(s[j] - h, 0.5), min(s[j + 1] + h, 1.0), _N_CAP_FINE)
                for j in i
            ]
        )
        # The coarse points from each bracket's start on, as the full search
        # sees them, so its last crossing can be checked to be in this cell
        tails = [s[j:] for j in i]
        t = thickness.thick_both(np.concatenate([fine.ravel(), *tails]))
        found = []
        for side, j in enumerate(i):
            t_side = t[side]
            t_fine = t_side[: fine.size].reshape(fine.shape)[side]
            start = fine.size + sum(len(tail) for tail in tails[:side])
            t_tail = t_side[start : start + len(tails[side])]
            coarse = last_crossing(tails[side], t_tail)
            if coarse is None or coarse[0] != 0:
                break
            refined = last_crossing(fine[side], t_fine)
            found.append(coarse[1] if refined is None else refined[1])
        else:
            return [cap(*f) for f in found]

    # Bracketed on a coarse grid, then found on a fine one across the bracket,
    # a cell either side, which costs a fraction of one fine grid throughout.
    coarse = [last_crossing(s, t) for t in thickness.thick_both(s)]
    if any(f is None for f in coarse):
        raise ValueError(
            "No circle tangent to the surface closes the trailing edge "
            "within the rear half of the camber line; the trailing edge is "
            "too thick to round off."
        )
    found = refine(
        [(max(s[f[0]] - h, 0.5), min(s[f[0] + 1] + h, 1.0)) for f in coarse]
    ) or [f[1] for f in coarse]
    return [cap(*f) for f in found]


def _round_factor(s, t, cap):
    """Return the factor that takes a blunt surface `t(s)` onto its round cap.

    One ahead of the tangent point, and the ratio of the circle to the blunt
    surface behind it, falling to zero where the camber line ends. All in
    fractions of camber line length, as :func:`_TE_caps` works in.
    """
    s_t, s_c, r = cap
    on = s > s_t
    factor = np.ones_like(s)
    circle = np.sqrt(np.clip(r**2 - (s[on] - s_c) ** 2, 0.0, None))
    factor[on] = circle / t[on]
    return factor


def _cumulative_quadratic(y, x):
    """Return the cumulative integral of `y` over `x`, zero at the start.

    Each interval integrates the quadratic through its two ends and the next
    point along, the last one the point before, which is Simpson's rule
    generalised to unequal intervals and costs a few array operations, where
    :func:`scipy.integrate.cumulative_simpson` takes ten times as long on the
    two thousand points of a section.
    """
    h = np.diff(x)
    a, b = h[:-1], h[1:]
    c = a + b
    inc = np.empty_like(h)
    # The first interval of each pair of neighbours, `a` long and `b` before
    # the third point
    inc[:-1] = (
        a * (3.0 - a / c) / 6.0 * y[:-2]
        + a * (3.0 * c - 2.0 * a) / (6.0 * b) * y[1:-1]
        - a * a * a / (6.0 * b * c) * y[2:]
    )
    # The last interval, as the second of the final pair
    a, b = h[-2], h[-1]
    c = a + b
    inc[-1] = (
        -(b**3) / (6.0 * a * c) * y[-3]
        + b * (3.0 * c - 2.0 * b) / (6.0 * a) * y[-2]
        + b * (3.0 - b / c) / 6.0 * y[-1]
    )
    return np.concatenate(([0.0], np.cumsum(inc)))


def _arc_fraction(m, dydm):
    """Return normalised arc length along a camber line, and its length.

    By :func:`_cumulative_quadratic` over `m`, normalised meridional distance,
    in the frame the slope `dydm` is written in, so the length `lam` is the
    camber line's over the section's meridional length. Higher order than the
    trapezoid because a thickness distribution is laid out against this, and
    the trapezoid's error in it, a part in ten billion, is enough to stop a
    restaggered section being the same one rotated to that precision. The
    fraction is zero and one at the ends exactly.
    """
    # `sqrt` of the sum rather than `np.hypot`, which is ten times slower and
    # whose care over overflow a slope below ninety degrees does not need
    arc = _cumulative_quadratic(np.sqrt(1.0 + dydm * dydm), m)
    return arc / arc[-1], arc[-1]


def _offsets(m, chi, s, lam, thickness, caps, sgn, spf, check=True):
    """Return each surface's offset from the camber line, `Dm` then `Dy`.

    In the normalised meridional frame, as fractions of the section's
    meridional length, at normalised meridional distances `m` along a camber
    line at angle `chi` [rad], whose normalised arc length there is `s` and
    whose length is `lam` meridional lengths. `thickness` is in fractions of
    the camber line's length, and `caps` its round trailing edges, None if
    blunt. `sgn` is one if the suction surface is on the higher-angle side,
    minus one if not, and `spf` names the section in an error. `check` false
    skips looking for a fold, for a caller that will lay the section out again.

    Returns
    -------
    Dm_s, Dm_p, Dy_s, Dy_p : ndarray
        Meridional then tangential offset of each surface, suction first.

    """
    # Each surface carries its own thickness, the same number twice unless
    # the distribution says otherwise, so the two are offset independently
    # rather than one being the other reflected in the camber line. Laid out
    # along the camber line, at its arc length `s`, in fractions of its
    # length; turned into fractions of the section's meridional length, which
    # the offsets are made in, once the caps are on.
    t_s, t_p = thickness.thick_both(s)

    # The camber normal (-sin chi, cos chi) points to the higher-angle side,
    # and `sgn` turns it to point at the suction surface, which is the whole
    # suction-first convention. With `blend_circum` the pressure surface
    # shares its thickness between that normal and the circumferential
    # direction, `(0, 1)` turned the same way: the trailing edge ramp and a
    # `_normal_fraction` of the rest go on perpendicular, and what is left
    # circumferentially. See `_normal_fraction` for why.
    ramp = thickness.ramp_TE(s)
    sin_chi, cos_chi = np.sin(chi), np.cos(chi)

    # A round trailing edge scales each blunt surface down onto its circle
    # over the last part of chord, the pressure side's ramp with it, so the
    # share of it that goes on circumferentially closes too.
    if thickness.round_TE:
        f_s = _round_factor(s, t_s, caps[0])
        f_p = _round_factor(s, t_p, caps[1])
        t_s, t_p, ramp = t_s * f_s, t_p * f_p, ramp * f_p
    t_s, t_p, ramp = lam * t_s, lam * t_p, lam * ramp

    if thickness.blend_circum:
        f_n = _normal_fraction(s)
        t_normal = (t_p - ramp) * f_n + ramp
        t_circ = (t_p - ramp) * (1.0 - f_n)
    else:
        t_normal, t_circ = t_p, 0.0
        if check:
            _check_fold(spf, m, chi, sgn, t_s, t_p, cos_chi)

    return (
        -sgn * t_s * sin_chi,
        sgn * t_normal * sin_chi,
        sgn * t_s * cos_chi,
        -sgn * (t_normal * cos_chi + t_circ),
    )


def _fit_onto_row(
    thickness, factor, m, chi, s, lam, sgn, spf, p_guess=1.0, near_guess=None
):
    """Return the thickness scaled so the aerofoil spans its row exactly.

    A section is laid out with its camber line spanning `m` from zero to one,
    and then shrunk, whole, so that the aerofoil rather than the camber line
    spans the section's meridional length; the surfaces overhang the camber
    line by an `extent` over one, so the camber line is that many times
    shorter than the section. For the thickness's lengths to be the metres
    they were written as, it is scaled by `factor`, the reference length over
    the camber line's length were it the section's, times that extent. The
    extent depends on the thickness, the overhang being made of it, so the two
    are solved together, by secant iteration on `extent(p) = p` from
    `p_guess`, which a caller fitting neighbouring sections one after another
    sets to the last one's extent, and `near_guess` to its round trailing
    edge's tangent points. The overhang is a few hundredths of the
    camber line, so each step gains at least a factor of that. On every
    :data:`_FIT_STRIDE` th point, which the ends of the aerofoil are resolved
    well enough on to place the extent within a part in ten million of the
    full section's.

    Parameters
    ----------
    thickness : ThicknessDesign
        As written, in fractions of the reference length.
    factor : float
        Reference length over the camber line's length were it to span the
        section, `lam` meridional lengths.
    m, chi, s, lam, sgn, spf
        As for :func:`_offsets`.

    Returns
    -------
    thickness : ThicknessDesign
        Scaled to fractions of the camber line's length.
    caps : list of tuple or None
        Its round trailing edge caps, from :func:`_TE_caps`, None if blunt.
    extent : float
        The aerofoil's meridional extent over its camber line's.

    """

    m, chi, s = m[::_FIT_STRIDE], chi[::_FIT_STRIDE], s[::_FIT_STRIDE]

    def layout(p, idx, near):
        """The surfaces' meridional positions at `idx`, thickness scaled by
        `p` more, and the thickness and caps that were."""
        th = thickness.scaled(factor * p)
        caps = _TE_caps(th, near) if th.round_TE else None
        Dm = _offsets(m[idx], chi[idx], s[idx], lam, th, caps, sgn, spf, check=False)
        return np.stack(Dm[:2]) + m[idx], th, caps

    # The extent is set at the two ends of the aerofoil, which hardly move as
    # the thickness is scaled by a few per cent, so after the first step only
    # the points round them are laid out, and a round trailing edge's tangent
    # points are refined from where they were
    ms, th, caps = layout(p_guess, slice(None), near_guess)
    i_lo, i_hi = (np.unravel_index(f(ms), ms.shape)[1] for f in (np.argmin, np.argmax))
    window = np.unique(
        np.clip(
            np.concatenate(
                [i + np.arange(-_FIT_WINDOW, _FIT_WINDOW + 1) for i in (i_lo, i_hi)]
            ),
            0,
            len(m) - 1,
        )
    )
    near = None if caps is None else [c[0] for c in caps]

    def extent(p):
        ms, th, _ = layout(p, window, near)
        return np.ptp(ms), th

    p0, e0 = p_guess, np.ptp(ms)
    p1, (e1, th) = e0, extent(e0)
    for _ in range(_N_FIT):
        g0, g1 = e0 - p0, e1 - p1
        if abs(p1 - p0) < _FIT_TOL or g1 == g0:
            break
        p2 = p1 - g1 * (p1 - p0) / (g1 - g0)
        p0, e0 = p1, e1
        p1, (e1, th) = p2, extent(p2)
    else:
        raise ValueError(
            f"The section at spf={float(spf):.4g} could not be fitted onto its "
            f"row: its overhang did not settle in {_N_FIT} steps."
        )

    # The caps of the section as fitted, which come out as the full search's
    # whatever they are refined from, so they depend on the section alone
    caps = _TE_caps(th, near) if th.round_TE else None
    return th, caps, e1


def _derivative(f, m):
    """Return `df/dm`, second order, as `np.gradient` gives it.

    With its weights worked out once for :attr:`~Blade.M_EVAL`, which every
    section is laid out on and which `np.gradient` would otherwise work them
    out for again on every call, at several times the cost of applying them.
    """
    if m is not _CHORD_FRACTION:
        return np.gradient(f, m)
    lo, mid, hi = _CHORD_DERIVATIVE
    df = np.empty_like(f)
    df[1:-1] = lo * f[:-2] + mid * f[1:-1] + hi * f[2:]
    df[0] = (f[1] - f[0]) / (m[1] - m[0])
    df[-1] = (f[-1] - f[-2]) / (m[-1] - m[-2])
    return df


def _check_fold(spf, m, chi, sgn, t_s, t_p, cos_chi=None):
    """Raise if a perpendicular offset folds either surface of a section.

    An offset by `t` along a normal toward which the camber line curves at
    `kappa` moves along the camber line at `1 - t kappa` of its speed, so it
    runs backwards, folding the surface, once `t kappa` reaches one. Checked
    on both surfaces, since a camber line that inflects is concave on each
    side somewhere. All in the normalised meridional frame the offsets are
    made in, with `kappa = dchi/dm cos chi` the curvature toward the normal
    `(-sin chi, cos chi)`, whose cosine a caller that has it can pass.
    """
    if cos_chi is None:
        cos_chi = np.cos(chi)
    kappa = _derivative(chi, m) * cos_chi
    for name, t_kappa in (
        ("suction", sgn * t_s * kappa),
        ("pressure", -sgn * t_p * kappa),
    ):
        i = np.argmax(t_kappa)
        if t_kappa[i] >= 1.0:
            raise ValueError(
                f"The {name} surface folds at spf={float(spf):.4g}, m={m[i]:.4g}: "
                f"its thickness times the camber line's curvature reaches "
                f"{t_kappa[i]:.3g}, and a perpendicular offset folds at one. "
                f"Thin the section there, curve its camber line less, or set "
                f"blend_circum on the thickness."
            )


def _nested(values):
    """Return an array as nested tuples, however many dimensions it has.

    What puts an interpolated parameter back into the shape its field was
    declared with. Tuples rather than arrays, because a :class:`Node` holds
    its sequences as tuples so that it stays hashable.
    """
    if values.ndim == 0:
        return float(values)
    return tuple(_nested(value) for value in values)


def _interpolate(nodes, spf_sections, spf, extrapolate):
    """Interpolate like-typed Nodes field-wise onto a span fraction.

    See :func:`_interpolator`, which this builds and evaluates once.
    """
    return _interpolator(nodes, spf_sections, extrapolate)(spf)


def _interpolator(nodes, spf_sections, extrapolate):
    """Return a function interpolating like-typed Nodes field-wise onto a
    span fraction, checked and fitted once for every span it is asked for.

    Every section must use the same design, because there is no meaning to
    blending a quadratic camber line into a quartic one. The parameters of one
    design are interpolated between the sections, and carried beyond them as
    `extrapolate` says (:func:`ember.util.interp1d`).

    The design's ``bounded_fields`` classmethod is handed the interpolated
    fields before it is built, to pull back inside its bounds whatever the
    spline between valid sections overshot to. A cubic through three noses can
    dip below the smallest of them.
    """
    cls = type(nodes[0])
    if any(type(node) is not cls for node in nodes):
        raise ValueError(
            f"Every section must use the same design to interpolate between, "
            f"got {sorted({type(node).__name__ for node in nodes})}."
        )

    names = [field.name for field in dataclasses.fields(cls)]
    if len(nodes) == 1 or not names:
        return lambda spf: nodes[0]

    # A switch has no value between on and off, so the sections must agree.
    for name in names:
        values = {
            getattr(node, name)
            for node in nodes
            if isinstance(getattr(node, name), bool)
        }
        if len(values) > 1:
            raise ValueError(
                f"Every section must set {name} the same way to interpolate "
                f"between, got both."
            )

    # A parameter is not always one number: a Bernstein-perturbed camber line
    # carries a tuple of coefficients and a two-sided thickness one row of them
    # per surface, so each section is flattened to one row and the shapes are
    # put back afterwards. Sections whose parameters are different shapes describe
    # different designs and cannot be blended, which is the same objection as
    # blending a quadratic into a quartic.
    rows = [
        [np.atleast_1d(np.asarray(getattr(node, name), dtype=float)) for name in names]
        for node in nodes
    ]
    shapes = [part.shape for part in rows[0]]
    for row in rows:
        if [part.shape for part in row] != shapes:
            raise ValueError(
                f"Every section must carry the same shape of parameters to "
                f"interpolate between, and a {cls.__name__} section has "
                f"{[part.shape for part in row]} against {shapes}."
            )
    widths = [int(np.prod(shape)) for shape in shapes]

    # A parameter every section agrees on is carried over untouched rather than
    # interpolated onto itself. Same number either way, but it keeps whatever
    # type the field was declared with -- a Bernstein order is an integer, and
    # a float in its place is not a valid one.
    values = np.array([np.concatenate([part.ravel() for part in row]) for row in rows])
    spline = ember.util.interp1d(spf_sections, values, extrapolate)
    starts = np.cumsum([0, *widths])
    # `array_equal` rather than `==`, which on an array field would give an
    # array of answers and no way to reduce it.
    agreed = [
        all(
            np.array_equal(getattr(node, name), getattr(nodes[0], name))
            for node in nodes
        )
        for name in names
    ]

    def at(spf):
        interpolated = np.asarray(spline(spf)).reshape(-1)
        moved = {}
        for name, shape, width, start, same in zip(
            names, shapes, widths, starts, agreed
        ):
            original = getattr(nodes[0], name)
            if same:
                moved[name] = original
                continue
            chunk = interpolated[start : start + width]
            if width > 1 or _is_sequence(original):
                moved[name] = type(original)(_nested(chunk.reshape(shape)))
            else:
                moved[name] = chunk[0]

        moved = cls.bounded_fields(moved)

        try:
            return cls(**moved)
        except ValueError as err:
            # Interpolating between two valid sections can land on an invalid
            # one, since nothing constrains the path between them. Say where,
            # or the message describes parameters that appear nowhere in the
            # config file.
            raise ValueError(
                f"Interpolating the {cls.__name__} sections onto spf={spf} gives "
                f"a section that is not valid: {err}"
            ) from err

    return at


class SectionDesign(Node):
    """One spanwise section of a blade.

    The :doc:`/blade` page covers how the sections stack into a shape.
    """

    spf: float
    """Span fraction this section is defined at, 0 at hub and 1 at casing."""

    dchi_LE: float
    """Recamber of the leading edge from the local flow angle [deg]."""

    dchi_TE: float
    """Recamber of the trailing edge from the local flow angle [deg]."""

    camber: CamberDesign
    """Shape of the camber line between the end angles."""

    thickness: ThicknessDesign
    """Thickness distribution, its lengths fractions of
    :attr:`ReferenceLength.thickness`."""

    dm_LE: float = 0.0
    """Offset of the leading edge from the row's leading edge station, as a
    fraction of the row's meridional chord at this span fraction, positive
    downstream [--]. Differing values sweep the edge. See
    :meth:`~turbigen.annulus.RowAnnulus.evaluate_swept_m`."""

    dm_TE: float = 0.0
    """Offset of the trailing edge from the row's trailing edge station, in the
    same terms as :attr:`dm_LE` [--]."""

    dtheta: float = 0.0
    """Rotation of this section about the machine axis, after stacking [rad].
    Differing values lean the blade circumferentially; the same value on every
    section turns the whole blade."""


class ReferenceLength(Node):
    """The lengths a blade's sizes are fractions of.

    Each field names one of ``chord_mid``, the mid-span meridional chord of
    the row, ``span_avg``, the mean of its inlet and outlet spans, ``span_in``
    or ``span_out``, either one alone, or ``metre``. A thickness is one length at
    every section, so the same number means the same thickness at hub and
    tip; the shape it is put into is laid out on each section's own length.
    """

    _LENGTHS: ClassVar[tuple[str, ...]] = (
        "chord_mid",
        "span_avg",
        "span_in",
        "span_out",
        "metre",
    )
    """The mid-span meridional chord of the row, the mean of its inlet and
    outlet spans, either one alone, or a metre."""

    thickness: str = "chord_mid"
    """What every section's thickness distribution is a fraction of."""

    tip: str = "span_avg"
    """What :attr:`BladeDesign.tip` is a fraction of."""

    def __post_init__(self):
        for name, value in dict(thickness=self.thickness, tip=self.tip).items():
            if value not in self._LENGTHS:
                raise ValueError(
                    f"reference_length.{name}={value!r} must be "
                    f"one of {list(self._LENGTHS)}."
                )

    @staticmethod
    def _metres(name, mean_line_row, row_annulus):
        """Return the reference length `name` for one row [m]."""
        span = np.asarray(mean_line_row.span, dtype=float)
        return float(
            {
                "chord_mid": row_annulus.chord,
                "span_avg": span.mean(),
                "span_in": span[0],
                "span_out": span[-1],
                "metre": 1.0,
            }[name]
        )


class BladeCount(Node):
    """Base for rules setting the number of blades in a row.

    The implementations sit after :class:`BladeDesign`, since each reads a
    finished :class:`Blade` to work.
    """

    def count(self, mean_line_row, blade) -> int:
        """Return the number of blades for `blade` in `mean_line_row`."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement count(self, mean_line_row, blade)"
        )


class BladeDesign(Node):
    """Design variables for one blade row.

    The :doc:`/blade` page covers how the sections, count and clearance become
    a shape.
    """

    sections: tuple[SectionDesign, ...]
    """Spanwise sections, in increasing span fraction."""

    count: BladeCount
    """How many blades this row has."""

    tip: float = 0.0
    """Tip clearance, as a fraction of :attr:`ReferenceLength.tip` [--]."""

    reference_length: ReferenceLength = dataclasses.field(
        default_factory=ReferenceLength
    )
    """What the thickness and the tip clearance are fractions of."""

    m_stack: float = 0.5
    """Normalised meridional position the sections are stacked at [--]."""

    extrapolate_section: str = "const"
    """How the sections' parameters carry beyond the outermost sections,
    towards the endwalls: camber, thickness, recambers and edge positions
    alike. ``"const"`` holds the end sections' values, ``"linear"`` continues
    their slopes across the span, and ``"cubic"`` continues the end cubics of
    the spline through them. Between the sections it is the same natural
    cubic whichever is chosen.

    Only ``"const"`` keeps every parameter inside what some section said.
    Carried on, a thickness can fall to zero or below at an endwall; the nose
    radius alone is clamped to its bounds, and nothing else is pulled back."""

    extrapolate_sweep: str | None = None
    """How what places a section alone, its edge offsets
    :attr:`~SectionDesign.dm_LE` and :attr:`~SectionDesign.dm_TE` and its
    rotation :attr:`~SectionDesign.dtheta`, carries beyond the outermost
    sections, in the same terms; null for as :attr:`extrapolate_section` says. A swept
    edge held constant towards an endwall stays swept all the way to it."""

    def __post_init__(self):
        if not self.sections:
            raise ValueError("A blade needs at least one section.")

        modes = dict(extrapolate_section=self.extrapolate_section)
        if self.extrapolate_sweep is not None:
            modes["extrapolate_sweep"] = self.extrapolate_sweep
        for name, mode in modes.items():
            # Checked by the interpolator itself, so the modes are listed once,
            # but here rather than when the blade is first evaluated, so the
            # message names the key to change
            try:
                ember.util.interp1d([0.0], [0.0], mode)
            except ValueError as err:
                raise ValueError(f"blade {name}: {err}") from None

        spf = np.array([section.spf for section in self.sections])
        if np.any(np.diff(spf) <= 0.0):
            raise ValueError(
                f"Blade sections must be in increasing span fraction, got {list(spf)}."
            )

        # Sections are interpolated field-wise, which is only meaningful
        # between like designs. Caught here so that a config that cannot work
        # fails when it is read, rather than part-way through a design.
        for attribute, parts in (
            ("camber", [section.camber for section in self.sections]),
            ("thickness", [section.thickness for section in self.sections]),
        ):
            designs = {type(part).__name__ for part in parts}
            if len(designs) > 1:
                raise ValueError(
                    f"Every section must use the same design to interpolate "
                    f"between, but the {attribute} designs are {sorted(designs)}."
                )

        if self.tip < 0.0:
            raise ValueError(f"Tip clearance tip={self.tip} must not be negative.")

    def design(self, mean_line_row, row_annulus, spanwise=None, i_row=0):
        """Return the blade this design describes.

        Parameters
        ----------
        mean_line_row : MeanLine
            Inlet and outlet stations of this row, shape (2,).
        row_annulus : RowAnnulus
            The annulus within this row, from :meth:`Annulus.extract_row`.
        spanwise : SpanwiseDesign, optional
            How the flow varies over the span; a free vortex if omitted.
        i_row : int
            Index of this row, which says which of `spanwise`'s stations are
            its own.

        """
        spf = np.array([section.spf for section in self.sections])

        # The recambers are carried as they were configured, not resolved into
        # metal angles here: the flow angle they are measured from varies over
        # the span, and a blade defined by one section would freeze it at that
        # section's own span if the sum were taken now.
        dchi = np.array(
            [(section.dchi_LE, section.dchi_TE) for section in self.sections]
        )

        ref = self.reference_length
        tip_gap = self.tip * ref._metres(ref.tip, mean_line_row, row_annulus)
        ends = row_annulus.evaluate_xr(np.linspace(0.0, 1.0)[:, None], [0.0, 1.0])
        span = float(ember.util.vecnorm(ends[:, 1] - ends[:, 0]).min())
        if tip_gap >= span:
            raise ValueError(
                f"Tip clearance tip={self.tip} is a gap of {tip_gap:.4g} m, which "
                f"leaves no blade in a row whose least span is {span:.4g} m."
            )

        blade = Blade(
            row_annulus=row_annulus,
            thickness_ref=ref._metres(ref.thickness, mean_line_row, row_annulus),
            spf=spf,
            dchi=dchi,
            mean_line_row=mean_line_row,
            spanwise=VortexExpon() if spanwise is None else spanwise,
            i_row=i_row,
            cambers=tuple(section.camber for section in self.sections),
            thicknesses=tuple(section.thickness for section in self.sections),
            m_stack=self.m_stack,
            extrapolate_section=self.extrapolate_section,
            extrapolate_sweep=self.extrapolate_sweep,
            placement=np.array(
                [
                    (section.dm_LE, section.dm_TE, section.dtheta)
                    for section in self.sections
                ]
            ),
        )

        # Where the edges go is checked once here, at every section and both
        # endwalls, so an offset that puts an edge out of reach fails at design
        # rather than when the blade is first meshed
        for spf_check in (0.0, *spf, 1.0):
            blade.evaluate_swept_m([0.0, 1.0], spf_check)

        # Read at the endwalls, which is where the spanwise flow is most
        # extreme and so where an unbuildable angle appears first. A blade with
        # sections short of the endwalls has none of its own there, so this is
        # a statement about what will be meshed rather than about what was
        # written in the config file.
        chi = np.array([blade.evaluate_chi(0.0), blade.evaluate_chi(1.0)])
        if np.any(np.abs(chi) > 80.0):
            logger.warning(f"WARNING: high blade angles may hinder meshing, chi={chi}")

        # The shape is complete before anything is counted, which is what lets
        # the count be read off it rather than written onto it. A circulation
        # coefficient is set against surface length, so counting needs a shape
        # -- but a shape never needs a count.
        return Row(
            blade=blade,
            n_blade=self.count.count(mean_line_row, blade),
            tip_gap=tip_gap,
        )


class FixedCount(BladeCount):
    """Directly specify the number of blades."""

    type: ClassVar[str] = "Nb"

    Nb: int
    """Number of blades [--]."""

    def __post_init__(self):
        if self.Nb < 1:
            raise ValueError(f"A row needs at least one blade, got Nb={self.Nb}.")

    def count(self, mean_line_row, blade):
        del mean_line_row, blade
        return int(self.Nb)


class Circulation(BladeCount):
    """Set the number of blades using a circulation coefficient.

    The circulation coefficient is the blade circulation over an ideal one
    that carries the exit velocity along the whole suction surface and
    stagnated flow along the pressure surface, Coull and Hodson (2013) eqn.
    (21). A typical value is 0.7; the loss correlations it was fitted against
    begin to extrapolate above about 0.8.

    Coull and Hodson write it for an axial row. What is evaluated here is the
    generalisation to a changing radius, Kaufmann (2020) eqn. (F.6).
    """

    type: ClassVar[str] = "Co"

    Co: float
    """Circulation coefficient [--]."""

    spf: float = 0.5
    """Span fraction to take the surface length from."""

    def count(self, mean_line_row, blade):
        ml = mean_line_row

        # Ratios across the row
        VmR = ml.Vm[1] / ml.Vm[0]
        RR = ml.r[1] / ml.r[0]
        tanAlpha = np.tan(np.radians(ml.Alpha))
        tanAlpha_rel = np.tan(np.radians(ml.Alpha_rel))
        cosAlpha_rel = np.cos(np.radians(ml.Alpha_rel))

        # Circulation from the change in angular momentum, split into the part
        # due to a change in radius and the part due to a change in swirl. For
        # an irrotational inlet flow the two together are the circulation bound
        # to the blade, the centrifugal term being the relative eddy that a
        # changing radius sweeps out; on an axial row it drops out entirely.
        centrifugal = (1.0 - RR**2.0) * (tanAlpha[0] - tanAlpha_rel[0])
        tangential = tanAlpha_rel[0] - RR * VmR * tanAlpha_rel[1]

        # Normalise by inlet or outlet dynamic head, whichever is the larger
        A_flow = ml.Am * cosAlpha_rel
        total_in = cosAlpha_rel[0] * (centrifugal + tangential)
        total_out = cosAlpha_rel[1] / VmR * (centrifugal + tangential)
        total = total_in if A_flow[1] / A_flow[0] > 1.0 else total_out

        # Pitch that delivers the requested circulation coefficient, written
        # against the suction surface: it is the one the boundary layer the
        # coefficient is about actually runs along.
        pitch = np.abs(self.Co / total) * blade.evaluate_surface_length(self.spf)[0]

        # The coefficient is written in the inlet pitch, so it is the inlet
        # radius that turns a pitch into a count; the count being the same all
        # the way through then fixes the pitch at every other radius.
        return int(np.round(2.0 * np.pi * ml.r[0] / pitch).item())


class DiffusionFactor(BladeCount):
    """Set the number of blades using the Lieblein diffusion factor."""

    type: ClassVar[str] = "DFL"

    DFL: float
    """Lieblein diffusion factor [--]. A typical value is 0.45; the flow
    separates above about 0.6."""

    spf: float = 0.5
    """Span fraction to take the chord from."""

    def count(self, mean_line_row, blade):
        ml = mean_line_row

        # Pitch to true chord ratio, Dixon and Hall eqn. (3.32)
        V1, V2 = ml.V_rel
        DVt = np.abs(np.diff(ml.Vt_rel).item())
        excess = self.DFL + V2 / V1 - 1.0
        if excess < 0.0:
            raise ValueError(
                f"A velocity ratio V2/V1={V2 / V1} is too low for a diffusion "
                f"factor DFL={self.DFL}; they must satisfy DFL + V2/V1 > 1."
            )
        s_c = 2.0 * V1 / DVt * excess

        # Against the true chord of the blade as built, which carries its
        # recamber, rather than one inferred from the flow angles
        pitch = s_c * blade.evaluate_true_chord(self.spf)

        r_ref = np.mean(ml.r)
        return int(np.round(2.0 * np.pi * r_ref / pitch).item())


@dataclasses.dataclass(frozen=True, eq=False)
class Blade:
    """The shape of one blade.

    Frozen, like every other result: it is what the design produced against a
    mean line, and nothing downstream has any business changing it.
    """

    M_EVAL: ClassVar[np.ndarray] = _CHORD_FRACTION
    """Chordwise positions every section is evaluated at, 0 at the leading edge
    and 1 at the trailing edge, along the camber line [--].

    The same for every blade and every span fraction: the points
    :meth:`evaluate_section` and :meth:`evaluate_camber` return, and the `m`
    that the other ``evaluate_*`` methods return values at. Clustered towards
    both edges, with 2001 points, so the surfaces are within two millionths
    of chord of a section evaluated five times as finely. Read-only."""

    row_annulus: RowAnnulus = dataclasses.field(repr=False)
    """The annulus within this row."""

    spf: np.ndarray = dataclasses.field(repr=False)
    """Span fraction of each section, shape (n_section,)."""

    dchi: np.ndarray = dataclasses.field(repr=False)
    """Recamber of each section off the local flow angle, shape (n_section, 2) [deg]."""

    mean_line_row: MeanLine = dataclasses.field(repr=False)
    """Inlet and outlet stations of this row, shape (2,).

    Held so that the metal angle can be resolved wherever the blade is asked
    for one. A metal angle is a function of the design and the mean line
    together, and the flow angle half of that sum varies over the span --- on a
    rotor by tens of degrees --- so it cannot be reduced to a per-section
    number without losing the variation between the sections and beyond them.
    """

    spanwise: SpanwiseDesign = dataclasses.field(repr=False)
    """Spanwise flow the flow angle is evaluated with, whose knots for this row
    are :attr:`spf`."""

    i_row: int = dataclasses.field(repr=False)
    """Index of this row in the machine, for its stations of :attr:`spanwise`."""

    cambers: tuple = dataclasses.field(repr=False)
    """Camber shape of each section."""

    thicknesses: tuple = dataclasses.field(repr=False)
    """Thickness distribution of each section."""

    m_stack: float
    """Normalised meridional position the sections are stacked at [--]."""

    placement: np.ndarray = dataclasses.field(repr=False)
    """Edge offsets and rotation of each section, ``(dm_LE, dm_TE, dtheta)``,
    shape (n_section, 3); see :class:`SectionDesign`."""

    thickness_ref: float = dataclasses.field(repr=False)
    """Length the thickness distributions are written as fractions of [m].

    One for the whole blade, so a thickness means the same length at every
    section; see :class:`ReferenceLength`.
    """

    extrapolate_section: str
    """How the sections' parameters carry beyond the outermost sections; see
    :attr:`BladeDesign.extrapolate_section`."""

    extrapolate_sweep: str | None
    """How the edge offsets and rotation carry beyond them, null for as
    :attr:`extrapolate_section` says; see :attr:`BladeDesign.extrapolate_sweep`."""

    def __post_init__(self):
        # Frozen stops a field being reassigned; this stops one being written
        turbigen._util.lock_fields(self)

    @property
    def n_section(self):
        """Number of sections this blade was defined by."""
        return len(self.spf)

    @property
    def swept(self):
        """Whether any section's edges are off the row's stations."""
        return bool(np.any(self.placement[:, :2] != 0.0))

    @property
    def round_TE(self):
        """Whether the trailing edge is rounded off rather than blunt.

        One answer for the whole blade: sections that disagree cannot be
        interpolated between.
        """
        return any(thickness.round_TE for thickness in self.thicknesses)

    def evaluate_TE_cap(self, spf):
        """Return where each surface's round trailing edge begins, suction first.

        As normalised chordwise positions along the camber line, on the scale
        of :attr:`~Blade.M_EVAL` that :meth:`evaluate_section` is evaluated
        at, so a caller can split the surfaces there. None if the trailing
        edge is blunt.
        """
        _, _, caps, _, (s_of_m, *_) = self._at_spf(spf)
        if caps is None:
            return None
        # The caps are found in arc length along the camber line
        return tuple(float(np.interp(cap[0], s_of_m, _CHORD_FRACTION)) for cap in caps)

    def evaluate_camber_length(self, spf):
        """Return the length of the camber line at `spf` [m].

        What the thickness distribution's lengths are fractions of once the
        blade has re-expressed them from its reference length, so the length to
        multiply by to turn one of them into metres: the true nose radius is
        `R_LE` times this, for example, where the section's meridional length
        would give the wrong answer on a staggered section.
        """
        _, _, _, (_, _, _, length), (_, ratio, *_) = self._at_spf(spf)
        return ratio * length

    def evaluate_s(self, spf, m):
        """Return normalised arc length along the camber line at `m`, at `spf`.

        The coordinate a thickness distribution is laid out against, zero at
        the leading edge and one at the trailing edge of the camber line, from
        normalised meridional distance `m` along it. Interpolated between
        :attr:`~Blade.M_EVAL`. :meth:`evaluate_m_of_s` is the inverse.
        """
        s_of_m = self._at_spf(spf)[4][0]
        return np.interp(m, _CHORD_FRACTION, s_of_m)

    def evaluate_m_of_s(self, spf, s):
        """Return normalised meridional distance at arc length fraction `s`.

        The inverse of :meth:`evaluate_s`: where along the camber line, in
        the chordwise coordinate :meth:`evaluate_section` is evaluated against,
        a position in a thickness distribution lies. What turns
        :attr:`~turbigen.thickness.ClarkThickness.s_ctl` into somewhere to
        measure the flow.
        """
        s_of_m = self._at_spf(spf)[4][0]
        return np.interp(s, s_of_m, _CHORD_FRACTION)

    def _get_cam_thick(self, spf):
        """Return the camber line and thickness at span fraction `spf`.

        Interpolated between the sections, and beyond them as
        :attr:`extrapolate_section` says. The thickness as written, against
        :attr:`thickness_ref`.
        """
        return self._at_spf(spf)[0], self._interpolators[1](spf)

    def __getstate__(self):
        """Return what pickles a blade: all but its fitted interpolants, which
        are functions that do not pickle and are fitted again when used."""
        state = self.__dict__.copy()
        for name in (
            "_interpolators",
            "_dchi_at",
            "_placement_at",
            "_swept_tables",
            "_surface_theta",
        ):
            state.pop(name, None)
        return state

    @functools.cached_property
    def _interpolators(self):
        """The sections' camber lines and thicknesses as functions of span
        fraction, fitted once; safe to keep because a blade is frozen."""
        return (
            _interpolator(self.cambers, self.spf, self.extrapolate_section),
            _interpolator(self.thicknesses, self.spf, self.extrapolate_section),
        )

    @functools.cached_property
    def _dchi_at(self):
        """The sections' recambers as a function of span fraction, fitted once."""
        return ember.util.interp1d(self.spf, self.dchi, self.extrapolate_section)

    @functools.cached_property
    def _placement_at(self):
        """The sections' edge offsets and rotation as a function of span
        fraction, fitted once, carried beyond the end sections as
        :attr:`extrapolate_sweep` says, or failing that :attr:`extrapolate_section`."""
        if self.n_section == 1:
            return lambda spf: self.placement[0]
        return ember.util.interp1d(
            self.spf, self.placement, self.extrapolate_sweep or self.extrapolate_section
        )

    def _placement(self, spf):
        """Return the edge offsets and rotation at `spf`, ``(dm_LE, dm_TE,
        dtheta)``, interpolated between the sections like the recambers."""
        dm_LE, dm_TE, dtheta = np.asarray(self._placement_at(spf), float).reshape(-1)
        return float(dm_LE), float(dm_TE), float(dtheta)

    def evaluate_swept_m(self, m, spf):
        """Return the row meridional coordinate of chordwise positions `m` on
        the section at `spf`, 0 at its leading edge and 1 at its trailing edge.

        `m` itself where the section is not swept; see
        :meth:`~turbigen.annulus.RowAnnulus.evaluate_swept_m`.
        """
        dm_LE, dm_TE, _ = self._placement(spf)
        return self.row_annulus.evaluate_swept_m(m, spf, dm_LE, dm_TE)

    def evaluate_unswept_m(self, m, spf):
        """Return where row meridional coordinates `m` lie along the section
        at `spf`, 0 at its leading edge and 1 at its trailing edge.

        The inverse of :meth:`evaluate_swept_m`, below 0 upstream of the
        section and above 1 downstream of it; `m` itself where the section is
        not swept. See
        :meth:`~turbigen.annulus.RowAnnulus.evaluate_unswept_m`.
        """
        dm_LE, dm_TE, _ = self._placement(spf)
        return self.row_annulus.evaluate_unswept_m(m, spf, dm_LE, dm_TE)

    def evaluate_arc_fraction(self, m, spf):
        """Return how far along the section at `spf` row meridional coordinates
        `m` lie, as a fraction of its meridional length.

        0 at the section's leading edge and 1 at its trailing edge, below and
        above those off its ends. What a section is laid out in, and not its
        chordwise coordinate :meth:`evaluate_unswept_m` even where it is not
        swept: equal steps in ``m`` are not equal distances along an annulus
        whose lines are curved.
        """
        s_line, m_line, s_LE, length = self._at_spf(spf)[3]
        return (np.interp(m, m_line, s_line) - s_LE) / length

    def evaluate_m_at_fraction(self, frac, spf):
        """Return the row meridional coordinate `frac` of the way along the
        section at `spf`: the inverse of :meth:`evaluate_arc_fraction`."""
        s_line, m_line, s_LE, length = self._at_spf(spf)[3]
        return np.interp(s_LE + np.asarray(frac) * length, s_line, m_line)

    @functools.cached_property
    def _swept_tables(self):
        """Both maps between row and section coordinates, exact at a grid of
        span fractions, as interpolants of ``(spf, m)``: section to row first,
        then row to section. Over the row and the segment either side."""
        spf = np.linspace(0.0, 1.0, _N_SWEPT_SPF_TABLE)
        m = np.linspace(-1.0, 2.0, _N_SWEPT_M_TABLE)
        swept = np.stack([self.evaluate_swept_m(m, s) for s in spf])
        unswept = np.stack([self.evaluate_unswept_m(m, s) for s in spf])
        return tuple(
            scipy.interpolate.RegularGridInterpolator((spf, m), table)
            for table in (swept, unswept)
        )

    def _interpolate(self, i_table, m, spf):
        """Look `m` up at span fractions `spf` in one of :attr:`_swept_tables`,
        broadcast together; the identity, exactly, where the blade is not
        swept. Span fractions are held at the endwalls, and `m` where it is not
        finite is passed through."""
        m, spf = np.broadcast_arrays(
            np.asarray(m, dtype=float), np.asarray(spf, dtype=float)
        )
        if not self.swept:
            return m.copy()
        finite = np.isfinite(m)
        points = np.stack(
            (np.clip(spf, 0.0, 1.0), np.clip(np.where(finite, m, 0.0), -1.0, 2.0)),
            axis=-1,
        )
        return np.where(finite, self._swept_tables[i_table](points), m)

    def interpolate_swept_m(self, m, spf):
        """Return :meth:`evaluate_swept_m` at many span fractions at once.

        `m` and `spf` are broadcast together, and the map is interpolated
        between exact ones at a fixed table of span fractions, which
        is what lets a grid of nodes, each at a span of its own, be placed at
        the cost of one table. `m` itself, exactly, where the blade is not
        swept. Within the row and the segment either side of it.
        """
        return self._interpolate(0, m, spf)

    def interpolate_unswept_m(self, m, spf):
        """Return :meth:`evaluate_unswept_m` at many span fractions at once,
        as :meth:`interpolate_swept_m` does its inverse."""
        return self._interpolate(1, m, spf)

    @functools.cached_property
    def _surface_theta(self):
        """Angular coordinate of each surface, suction first, as a function of
        span fraction and chordwise position along the section, the
        coordinate of :meth:`evaluate_unswept_m`.

        Tabulated once and interpolated, so that a whole grid can be looked up
        without building a section for every node. A surface folds back on
        itself in ``m`` round a thick leading edge, so its points are sorted
        before being put on the table's ``m``; there the two surfaces are within
        a leading edge radius of each other, which is all a lookup needs.
        """

        # Every so many of the section's own points, which are the table's: a
        # surface folds back round the nose, and interpolating the dense
        # points there onto coarser ones mixes the two sides of the fold
        stride = (_N_CHORD - 1) // (N_M_TABLE - 1)
        spf = np.linspace(0.0, 1.0, N_SPF_TABLE)
        m = _CHORD_FRACTION[::stride]
        theta = np.empty((N_SPF_TABLE, N_M_TABLE, 2))
        for i, spf_now in enumerate(spf):
            sections = (surf[::stride] for surf in self.evaluate_section(spf_now))
            for side, surf in enumerate(sections):
                m_surf = self.evaluate_unswept_m(
                    surf[:, 3] - self.row_annulus.m_LE, spf_now
                )
                order = np.argsort(m_surf)
                theta[i, :, side] = np.interp(m, m_surf[order], surf[order, 2])
        return scipy.interpolate.RegularGridInterpolator((spf, m), theta)

    @functools.cached_property
    def _fit_guess(self):
        """The last section's fitted extent and round trailing edge tangent
        points, to start the next one's from; see :func:`_fit_onto_row`."""
        return {}

    @functools.cached_property
    def _by_spf(self):
        """What :meth:`_at_spf` has worked out, by span fraction."""
        return {}

    def _at_spf(self, spf):
        """Return the camber line, thickness and round trailing edge caps,
        None if blunt, at span fraction `spf`, the line the section is laid
        out on, and the camber line's arc length.

        The section runs along its own constant-span line, and is laid out in
        arc length along it: the line is arc length and row meridional
        coordinate at points along it, from
        :meth:`~turbigen.annulus.RowAnnulus.section_line`, the arc length of
        the section's leading edge, and its length.
        The camber line's arc length is the normalised arc length `s_of_m` at
        each of :attr:`~Blade.M_EVAL`, and its length over the section's,
        which is shorter than the camber line's own by the overhang of the
        aerofoil at its ends. The thickness is re-expressed as fractions of the
        camber line's length, from the blade's reference length, so its lengths
        are the lengths they were written as however the section is staggered,
        and its positions fractions of the camber line; see
        :func:`_fit_onto_row`.

        Kept once worked out, as a mesher asks for the same span again and
        again, for the surfaces, their trailing edge, and the camber line;
        safe to keep because a blade is frozen, as for
        :attr:`suction_is_upper`. Keyed by precision as well as value, which
        the interpolation is carried out in.
        """
        key = (np.asarray(spf).dtype.str, float(spf))
        if key not in self._by_spf:
            if len(self._by_spf) >= _N_SPF_KEPT:
                self._by_spf.clear()
            camber = self._interpolators[0](spf)
            thickness = self._interpolators[1](spf)
            camber = CamberLine(camber, *np.tan(np.radians(self.evaluate_chi(spf))))
            dm_LE, dm_TE, _ = self._placement(spf)
            m_line, s_line, _, s_sec = self.row_annulus.section_line(spf, dm_LE, dm_TE)
            s_LE, length = s_sec[0], s_sec[-1] - s_sec[0]
            # Arc length along the camber line, over the same dense points
            # the section is laid out on
            dydm = camber.dydm(_CHORD_FRACTION)
            s_of_m, lam = _arc_fraction(_CHORD_FRACTION, dydm)
            s_of_m.setflags(write=False)
            sgn = 1.0 if self.suction_is_upper else -1.0
            chi = np.arctan(dydm)
            for array in (dydm, chi):
                array.setflags(write=False)
            thickness, caps, extent = _fit_onto_row(
                thickness,
                self.thickness_ref / (lam * length),
                _CHORD_FRACTION,
                chi,
                s_of_m,
                lam,
                sgn,
                spf,
                self._fit_guess.get("extent", 1.0),
                self._fit_guess.get("near"),
            )
            self._fit_guess["extent"] = extent
            self._fit_guess["near"] = None if caps is None else [c[0] for c in caps]
            line = (s_line, m_line, s_LE, length)
            # Locked, as the fields are: every caller shares these
            self._by_spf[key] = turbigen._util.lock_arrays(
                (
                    camber,
                    thickness,
                    caps,
                    line,
                    (s_of_m, lam / extent, lam, dydm, chi),
                )
            )
        return self._by_spf[key]

    def evaluate_chi(self, spf):
        """Return the metal angles at the leading and trailing edges [deg].

        The recamber the sections declare, applied to the flow angle *here*:
        the spanwise flow is evaluated at `spf` rather than at the
        sections, so a blade defined by one section still turns with the span
        it stands in.
        """
        if self.n_section == 1:
            dchi = self.dchi[0]
        else:
            dchi = self._dchi_at(spf).reshape(-1)

        flow = self.spanwise.Alpha_rel(self.mean_line_row, self.i_row, self.spf, [spf])
        chi = flow[0] + dchi

        # Checked here rather than at design time, because here is where a span
        # fraction is named: the sections do not bound the angles any more, and
        # a blade is meshed and cut at spans no section was written at.
        if np.any(np.abs(chi) > 90.0):
            raise ValueError(
                f"Cannot set a blade angle over 90 degrees, chi={chi} at spf={spf}."
            )

        return chi

    @functools.cached_property
    def suction_is_upper(self):
        """Whether the higher-angle surface is the suction one.

        The suction surface is the convex side of the camber line --- it wraps
        a larger radius than the concave side for the same turning, and so
        sweeps a longer path --- and a camber line whose metal angle *falls*
        from leading to trailing edge is convex on the upper side. Read off the
        angles rather than by comparing the two surface lengths, because the
        assignment is needed while the section is laid out, *before* either
        surface exists: it is what tells the thickness distribution's two answers which
        side of the camber line to sit on. Checked against the length
        comparison on both rows of the example machine, which turn opposite
        ways, at three span fractions apiece; the two agree everywhere.

        Decided once for the whole blade rather than at each span fraction,
        from mid-span. The metal angles vary over the span, so a lightly loaded
        blade with enough twist could have the sign differ between its hub and
        its tip, and a per-section answer would then put the same thickness
        coefficient on physically opposite surfaces at different heights. That
        is a mis-shaped blade rather than a mis-read measurement, which is a
        much worse thing to be uncertain about than the one span the answer is
        taken from.

        Cached because it is read for every section of every evaluation, and
        safe to cache because a blade is frozen --- see
        `RowAnnulus._xr_stations`, which caches for the same reason and by the
        same mechanism.
        """
        chi_LE, chi_TE = self.evaluate_chi(0.5)
        if abs(chi_TE - chi_LE) < FLAT_TURNING:
            return True
        return chi_TE < chi_LE

    @functools.cached_property
    def _section_by_spf(self):
        """What :meth:`_section_at` has worked out, by span fraction."""
        return {}

    def _section_at(self, spf):
        """Return the camber line at `spf` and the two surfaces hung off it,
        at the chordwise positions :attr:`~Blade.M_EVAL`.

        Kept once worked out, as :meth:`_at_spf` is and for the same reasons:
        a mesher asks for the surfaces and the camber line at every span it
        meshes, from each step that places nodes on them. The arrays are the
        cached ones, locked, so callers copy what they hand on.

        The one place the camber line and the surfaces are built together, so
        :meth:`evaluate_camber` and :meth:`evaluate_section` cannot answer with
        different curves.

        Returns
        -------
        xrt : ndarray, shape (n, 3)
            Axial, radial and angular coordinates of the camber line.
        surfaces : tuple of ndarray, shape (n, 4)
            The suction then the pressure surface, as
            :meth:`evaluate_section` returns them.

        """
        key = (np.asarray(spf).dtype.str, float(spf))
        if key not in self._section_by_spf:
            if len(self._section_by_spf) >= _N_SPF_KEPT:
                self._section_by_spf.clear()
            layout = self._lay_out(spf)
            self._section_by_spf[key] = turbigen._util.lock_arrays(
                (layout[0], self._lift_surfaces(spf, *layout))
            )
        return self._section_by_spf[key]

    def _lay_out(self, spf):
        """Return the camber line at `spf`, and what hangs the surfaces off it,
        at the chordwise positions :attr:`~Blade.M_EVAL`.

        The one place a surface is put on a side of the camber line, so nothing
        downstream has to know which side that was.

        Stops just short of a section: what it returns is the camber line and
        each surface's displacement from it, still in the normalised frame.
        Lifting those displacements onto the surfaces' own radii is
        :meth:`_lift_surfaces`'s job and the only thing it adds.

        Returns
        -------
        xrt : ndarray, shape (n, 3)
            Axial, radial and angular coordinates of the camber line.
        m_LTE : ndarray, shape (2, n)
            Row meridional coordinate of each surface, which is on the
            leading-to-trailing edge scale of the aerofoil unless the section
            is swept. Suction first.
        Dy : ndarray, shape (2, n)
            Thickness offset of each surface from the camber line,
            normalised by the section's meridional length. Suction first, and
            normal to the camber line, unless the thickness sets
            ``blend_circum``, when a fraction :math:`(1 - m)^6 + m^4` of the
            pressure surface's is and the rest is circumferential.
        length : float
            Meridional length of the section, leading to trailing edge, along
            its own constant-span line [m].

        """
        _, thickness, caps, line, (s, _, lam, dydm, chi) = self._at_spf(spf)
        s_line, m_line, s_LE, length = line
        m = _CHORD_FRACTION

        # Laid out with the camber line spanning `m` from zero to one, in
        # fractions of its own meridional length, `lam` times which is its
        # length; the thickness was fitted to this in `_at_spf`
        sgn = 1.0 if self.suction_is_upper else -1.0
        Dm_s, Dm_p, Dy_s, Dy_p = _offsets(m, chi, s, lam, thickness, caps, sgn, spf)

        ms = m + Dm_s
        mp = m + Dm_p

        # The surfaces overhang the camber line at the ends, so rescale onto
        # the row so that the aerofoil, not its camber line, spans leading to
        # trailing edge. The whole section, so the tangential offsets too,
        # which keeps them perpendicular to the camber line in metres.
        mcam_LE = np.min((ms.min(), mp.min()))
        mcam_TE = np.max((ms.max(), mp.max()))
        mcam_ptp = mcam_TE - mcam_LE
        mcam = (m - mcam_LE) / mcam_ptp
        Dy_s, Dy_p = Dy_s / mcam_ptp, Dy_p / mcam_ptp

        # Those are fractions of the section's length along its line, so the
        # camber line and the surfaces are placed where that much of the
        # length has been run, swept or not
        def to_m(frac):
            return np.interp(s_LE + frac * length, s_line, m_line)

        m_LTE = to_m(np.stack((ms - mcam_LE, mp - mcam_LE)) / mcam_ptp)
        xr = self.row_annulus.evaluate_xr(to_m(mcam), spf)

        # Project the camber angle onto the annulus, along the true arc length,
        # so the built angle is the camber line's at every point
        theta = ember.util.cumtrapz0(dydm / xr[..., 1], mcam * length)

        # Stack the sections, then turn each about the axis
        theta -= np.interp(self.m_stack, mcam, theta)
        theta += self._placement(spf)[2]

        xrt = np.stack((xr[..., 0], xr[..., 1], theta), axis=-1)
        return xrt, m_LTE, np.stack((Dy_s, Dy_p)), length

    def evaluate_camber(self, spf, m=None):
        """Return coordinates of the camber line at `spf`.

        The curve the surfaces are hung off, not a curve fitted back out of
        them: it is shorter than the aerofoil, because the thickness
        overhangs it at both ends, and it is only the mean of the two
        surfaces while they carry the same thickness as each other. Taking
        the mean is therefore an approximation that a thickness free to
        differ side to side would make a worse one; asking the blade is
        exact either way.

        Parameters
        ----------
        spf : float
            Span fraction to take the camber line at.
        m : array_like, optional
            Chordwise positions along the camber line, 0 at its start and 1 at
            its end, interpolated between :attr:`~Blade.M_EVAL`, at which it
            is evaluated if not given. The line is built over all of those
            whatever is asked for, so a point is where it is whatever else is.

        Returns
        -------
        xrt : ndarray, shape (..., 3)
            Axial, radial and angular coordinates of the camber line, the
            leading axes the shape of `m`.

        """
        xrt = self._section_at(spf)[0]
        if m is None:
            return xrt.copy()
        m = np.asarray(m, dtype=float)
        return np.stack(
            [np.interp(m, _CHORD_FRACTION, xrt[:, i]) for i in range(3)], axis=-1
        )

    def evaluate_section(self, spf):
        """Return coordinates of the two surfaces at `spf`, suction first.

        Evaluated at the chordwise positions :attr:`~Blade.M_EVAL` along the
        camber line the surfaces are hung off, the same for every caller.

        Parameters
        ----------
        spf : float
            Span fraction to take the section at.

        Returns
        -------
        xrtm_suction, xrtm_pressure : ndarray, shape (len(M_EVAL), 4)
            Axial, radial and angular coordinates of each surface, then the
            annulus meridional coordinate each point was placed at, which
            locates it exactly where a search for it in `x, r` only nearly
            would. Suction first, as every pair in this module is --- see the
            module docstring, and :attr:`suction_is_upper` for how that is
            decided. Which of them carries the higher angular coordinate is a
            question for whoever needs it, answered by looking at the third
            component.

        """
        return tuple(surface.copy() for surface in self._section_at(spf)[1])

    def _lift_surfaces(self, spf, xrt, m_LTE, Dy, length):
        """Return the two surfaces at `spf`, from the camber line and the
        displacements :meth:`_lay_out` hangs off it, lifted onto the surfaces'
        own radii."""
        r, theta = xrt[:, 1], xrt[:, 2]

        # Meridional coordinates of both surfaces, in one evaluation
        xr_both = self.row_annulus.evaluate_xr(m_LTE, spf)

        surfaces = []
        for m_surf, Dy_surf, xr_surf in zip(m_LTE, Dy, xr_both):
            # Angular offset to it, at the mean radius between the camber line
            # and the surface
            dt = Dy_surf * length / r
            drt = dt * 0.5 * (r + xr_surf[..., 1])

            surfaces.append(
                np.stack(
                    (
                        xr_surf[..., 0],
                        xr_surf[..., 1],
                        (theta * xr_surf[..., 1] + drt) / xr_surf[..., 1],
                        self.row_annulus.m_LE + m_surf,
                    ),
                    axis=-1,
                )
            )

        return tuple(surfaces)

    def evaluate_surface_length(self, spf):
        """Return the length of each surface at `spf`, suction first [m], shape (2,)."""
        return self.evaluate_arc_length(spf)[1][:, -1]

    def evaluate_chord(self, spf):
        """Return the meridional length of the camber line at `spf` [m]."""
        xr = np.stack(self.evaluate_section(spf)).mean(axis=0)[:, :2]
        return ember.util.arc_length(xr)

    def evaluate_true_chord(self, spf):
        """Return the straight distance from leading to trailing edge at `spf` [m].

        Measured in the blade-to-blade surface, meridional distance against
        tangential, between the ends of the camber line: the chord a cascade
        is drawn with, and so the one its solidity is written against. The
        tangential distance is integrated as `r dtheta` along the camber, so
        it stays a length when the radius changes through the row.
        """
        xrt = np.stack(self.evaluate_section(spf)).mean(axis=0)
        dm = ember.util.arc_length(xrt[:, :2])
        r = xrt[:, 1]
        drt = np.sum(0.5 * (r[1:] + r[:-1]) * np.diff(xrt[:, 2]))
        return float(np.hypot(dm, drt))

    def evaluate_arc_length(self, spf):
        """Return arc length along each surface, as a function of `m`, at `spf`.

        Zero at the leading edge, where the two surfaces meet, and suction
        first as everything in this module is. The suction surface is the
        longer of the two --- it is the convex side of the camber, which wraps
        a larger radius than the concave one for the same turning and so
        sweeps a longer path --- but that is a consequence of the ordering
        rather than what sets it; see :attr:`suction_is_upper`, which reads
        the camber angles because the assignment is needed before either
        surface exists.

        Parameters
        ----------
        spf : float
            Span fraction to evaluate at.

        Returns
        -------
        m : ndarray, shape (len(M_EVAL),)
            The chordwise positions evaluated at, :attr:`~Blade.M_EVAL`,
            dense enough that inverting the curve back from a measured arc
            length lands within microns of the true `m`.
        s : ndarray, shape (2, len(M_EVAL))
            Cumulative arc length along each surface to every one of them,
            suction first [m].

        """
        s = np.stack(
            [
                ember.util.cum_arc_length(turbigen._util.to_xrrt(xrt))
                for xrt in self.evaluate_section(spf)
            ]
        )
        return _CHORD_FRACTION, s


@dataclasses.dataclass(frozen=True, eq=False)
class Row:
    """A number of blades installed in an annulus.

    Separate from the shape it holds, because the two are independent: how a
    blade is shaped says nothing about how many of them there are, and every
    consumer wants one or the other, never both. That separation is also what
    makes the shape constructible in one go, since counting reads a shape but a
    shape never reads a count. Paired rather than parallel, though, so a row and
    its count cannot get out of step.
    """

    blade: Blade = dataclasses.field(repr=False)
    """Shape of one blade."""

    n_blade: int
    """Number of blades in this row [--]."""

    tip_gap: float
    """Tip clearance [m]. A property of how the blade sits in its annulus,
    rather than of its shape."""

    @property
    def pitch(self):
        """Angular pitch between blades [rad]."""
        return 2.0 * np.pi / self.n_blade

    def pitch_fraction_between(self, upper, lower, t, snap=False):
        """Return how far across the passage points lie, given its surfaces.

        Zero on the suction surface of one blade, one on the pressure surface
        of its neighbour, whichever pitch the point was given in. The caller
        finds the blade's `upper` and `lower` surface angles at the points;
        there is no test for the points being between the blade's edges.

        Parameters
        ----------
        upper, lower : array_like
            Angular coordinates of the blade's upper and lower surfaces at
            the points [rad].
        t : array_like
            Angular coordinate [rad].
        snap : bool
            Give a point inside a blade the fraction of the nearer surface, 0
            or 1, rather than NaN. A grid node on a surface lies a rounding
            error to either side of it, and a caller that wants a value there
            wants the surface's.

        Returns
        -------
        frac : ndarray
            Pitch fraction [--], NaN inside a blade unless `snap`.

        """
        # The passage runs from the upper surface of one blade to the lower
        # surface of the next one up.
        width = self.pitch - (upper - lower)
        across = np.mod(t - upper, self.pitch)
        frac = across / width
        inside = frac > 1.0
        if snap:
            # Past the next blade's lower surface by less than half the
            # blade's thickness is nearer that surface than this one's upper
            nearer_lower = across - width < 0.5 * (upper - lower)
            frac = np.where(inside, np.where(nearer_lower, 1.0, 0.0), frac)
            inside = np.zeros_like(inside)
        if not self.blade.suction_is_upper:
            frac = 1.0 - frac
        return np.where(inside, np.nan, frac)
