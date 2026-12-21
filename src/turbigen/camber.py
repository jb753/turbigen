"""
.. _camber:

Camber lines
^^^^^^^^^^^^

A :class:`CamberDesign` describes the *shape* of a camber line between its end
angles; pairing it with those angles gives a :class:`CamberLine`, which can be
evaluated. The end angles are not design variables but a result --- the local
flow angle plus the recamber asked for by a
:class:`~turbigen.blade.SectionDesign` --- so the split here is the same one made
everywhere else, one level down.

A shape states one thing: the camber line slope, between the end tangents it is
handed. Everything else about a shape is a statement about *which function of
the camber angle* runs smoothly along the chord, and the built-in shapes do not
agree on that, which is why the slope itself is the protocol:

:class:`Quadratic` (``quadratic``) is the built-in shape: the camber line slope
varies quadratically along the chord, with :attr:`~Quadratic.aft_loading`
shifting the turning towards the trailing edge.

:class:`BernsteinCamber` (``bernstein``) is the flexible alternative: a linear
angle-tangent ramp plus :attr:`~BernsteinCamber.order` ``- 1`` interior
Bernstein coefficients that perturb it. The endpoint coefficients are pinned
at zero so the ends stay put, and all-zero coefficients recover
:class:`Quadratic` with zero aft loading.

:class:`ClarkCamber` (``clark``) is the shape after :cite:`Clark2019`, the
companion of the thickness distribution of the same name: the end tangents
faded along the chord by a common power, whose :attr:`~ClarkCamber.exponent`
is the one parameter. An exponent of two is :class:`Quadratic` with no aft
loading; above that the chord flattens and the turning moves towards the more
turned end. The stagger it lands on is a *result*, which
:meth:`~ClarkCamber.stagger` reports.

:class:`CircularArc` (``circular_arc``) is the shape with no parameters at all:
constant curvature, which the end angles alone fix. The polynomial shapes
above distribute ``tan chi`` along the chord, and so normalise into a curve
that is the same whatever the end angles are; an arc distributes ``sin chi``,
and does not.

:class:`IntrinsicCamber` (``intrinsic``) is the arc perturbed: the camber
angle runs linearly with *arc length* from one end angle to the other, plus
:attr:`~IntrinsicCamber.order` ``- 1`` interior Bernstein coefficients in
degrees. Written against arc length rather than meridional distance, it is
the one shape with a perturbation that survives a rotation: adding the same
angle to both ends turns the same curve, rescaled to unit meridional chord,
by that angle. Like the arc, it has no normalised form in meridional
distance either. Those two are the whole reason a shape is asked for a slope
between two known tangents rather than for a normalised camber it could
state on its own.

:class:`BernsteinShape` is the base the two Bernstein-perturbed shapes share,
holding the order and coefficients and their checks but not what the
coefficients mean; a further shape of that kind subclasses it. It has no
``type`` of its own, so a config cannot select it.
"""

import dataclasses
import functools
import logging
from typing import ClassVar

import numpy as np

from turbigen._curves import shapespace
from turbigen.node import Node

logger = logging.getLogger("turbigen")


class CamberDesign(Node):
    """Base for camber line shapes.

    The :doc:`/blade` page covers where the end angles come from.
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

    def dydm(self, m, tanchi_LE, tanchi_TE):
        """Return camber line slope at normalised meridional distance `m`.

        Running between `tanchi_LE` at the leading edge and `tanchi_TE` at the
        trailing edge, which a shape is handed rather than choosing: they are
        the mean line's business, and only the path between them is the
        shape's.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement dydm(...)")


class Quadratic(CamberDesign):
    """Quadratic variation of camber line slope."""

    type: ClassVar[str] = "quadratic"

    aft_loading: float = 0.0
    """Shift of the camber towards the trailing edge [--].

    Zero gives a linear slope distribution, positive values move the turning
    aft, negative values forward.
    """

    def dydm(self, m, tanchi_LE, tanchi_TE):
        shapespace.validate_domain(m)
        a = self.aft_loading
        m = np.asarray(m, dtype=float)
        return tanchi_LE + m * (a * m + (1.0 - a)) * (tanchi_TE - tanchi_LE)


class BernsteinShape(CamberDesign):
    """Base for camber shapes perturbed by an interior Bernstein polynomial.

    Holds the :attr:`order` and :attr:`coeff` and checks they agree. What the
    coefficients perturb, and so their units, is each subclass's to say.

    A lower-order design can be read as a higher-order one by degree
    elevation of its Bernstein coefficients, which leaves the curve unchanged.
    """

    order: int = 3
    """Degree of the Bernstein polynomial; one more than the coefficient count."""

    coeff: tuple[float, ...] = ()
    """Interior Bernstein coefficients, all :attr:`order` ``- 1`` or none."""

    def __post_init__(self):
        n = self.order
        name = type(self).__name__
        if n < 2:
            raise ValueError(f"{name} order must be at least 2, got {n}.")
        if self.coeff and len(self.coeff) != n - 1:
            raise ValueError(
                f"{name} of order {n} needs all {n - 1} interior "
                f"coefficients or none, got {len(self.coeff)}. A shorter set "
                f"from a lower-order curve can be raised to order {n} exactly "
                f"with shapespace.elevate_bernstein."
            )

    def _perturbation(self):
        """Return every coefficient of the perturbation, the pinned ends too."""
        c = self.coeff if self.coeff else (0.0,) * (self.order - 1)
        return np.array((0.0, *c, 0.0))


class BernsteinCamber(BernsteinShape):
    """Bernstein-polynomial perturbation of a quadratic camber line."""

    type: ClassVar[str] = "bernstein"

    coeff: tuple[float, ...] = ()
    """Interior Bernstein coefficients, local changes about a linear ramp [--].

    In fractions of the change in camber angle tangent between the ends. The
    two endpoint coefficients are fixed at zero so the camber line ends stay
    put; supply all :attr:`order` ``- 1`` interior values here, or none at
    all to recover a quadratic camber line.
    """

    def dydm(self, m, tanchi_LE, tanchi_TE):
        shapespace.validate_domain(m)
        m = np.asarray(m, dtype=float)

        # The ramp is added to the evaluated curve rather than to the
        # coefficients, which leaves the coefficients purely the perturbation
        # and its ends pinned at zero.
        chi_hat = m + shapespace.evaluate_bernstein(self._perturbation(), m)
        return tanchi_LE + chi_hat * (tanchi_TE - tanchi_LE)


class CircularArc(CamberDesign):
    """Camber line of constant curvature between the end angles.

    The shape with nothing to state: the end angles fix the arc, so there is
    no parameter here and nothing for an iterator to move. Constant curvature
    means the camber angle turns uniformly with arc length, or
    ``sin chi = (1 - m) sin chi_LE + m sin chi_TE`` against meridional
    distance --- closed form, so the arc costs no more to evaluate than the
    polynomial shapes do.

    The curvature is constant in the unwrapped meridional-tangential plane the
    other shapes are written in, before
    :meth:`~turbigen.blade.Blade.evaluate_section` projects onto the annulus.
    On a constant-radius annulus that is a true circle in ``(m, r theta)``;
    where the radius changes it is not, which is the same approximation every
    shape here already makes.
    """

    type: ClassVar[str] = "circular_arc"

    def dydm(self, m, tanchi_LE, tanchi_TE):
        shapespace.validate_domain(m)
        # No guard on the square root: the interior sine is a convex
        # combination of the two end sines, and a metal angle at or beyond 90
        # degrees is refused by `Blade.evaluate_chi` long before it reaches a
        # shape, so the magnitude here is strictly below one.
        s_LE, s_TE = (t / np.hypot(1.0, t) for t in (tanchi_LE, tanchi_TE))
        s = s_LE + np.asarray(m, dtype=float) * (s_TE - s_LE)
        return s / np.sqrt(1.0 - s * s)


_N_SIGMA = 512
"""Intervals in arc length on which :class:`IntrinsicCamber` tabulates its
angle before inverting for meridional distance. Set by the convergence test
in ``test_camber.py``."""

# Three-point Gauss-Legendre on [0, 1].
_GAUSS_X = 0.5 + 0.5 * np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)])
_GAUSS_W = np.array([5.0, 8.0, 5.0]) / 18.0


@functools.lru_cache(maxsize=256)
def _intrinsic_table(perturbation, tanchi_LE, tanchi_TE, n_sigma):
    """Return the intrinsic camber line as a piecewise cubic in `m`.

    The camber angle is tabulated at uniform arc length, and ``sin chi`` is
    fitted between the table points by cubic Hermite interpolation against
    meridional distance, with exact slopes. Cached because the table depends
    only on the shape and the end angles, which a section keeps fixed over
    the many times it is evaluated. The arrays are made read-only, as every
    caller shares them.

    Returns
    -------
    m : ndarray, shape (n_sigma + 1,)
        Normalised meridional distance at each tabulated arc length fraction,
        zero and one at the ends exactly.
    cubic : ndarray, shape (n_sigma, 5)
        For each interval, the reciprocal of its length in `m`, then the
        coefficients of ``sin chi`` as a cubic in the fraction along it.

    """
    b = np.asarray(perturbation)
    db = (len(b) - 1) * np.diff(b)
    chi_LE, chi_TE = np.degrees(np.arctan((tanchi_LE, tanchi_TE)))
    turn = chi_TE - chi_LE

    def chi(sigma):
        return chi_LE + turn * sigma + shapespace.evaluate_bernstein(b, sigma)

    sigma = np.linspace(0.0, 1.0, n_sigma + 1)
    h = 1.0 / n_sigma
    sigma_gauss = (sigma[:-1, None] + h * _GAUSS_X).ravel()
    chi_k = chi(sigma)
    chi_gauss = chi(sigma_gauss)

    # Checked before integrating: past 90 degrees the line doubles back in
    # meridional distance and is no longer a slope against it.
    worst = max(np.max(np.abs(chi_k)), np.max(np.abs(chi_gauss)))
    if worst >= 90.0:
        raise ValueError(
            f"An intrinsic camber line between {chi_LE:.2f} and {chi_TE:.2f} "
            f"degrees reaches {worst:.2f} degrees along its length; it must "
            f"stay below 90 to be a slope against meridional distance."
        )

    # Meridional distance is the integral of cos chi along the arc. Per
    # interval by three-point Gauss, whose error is sixth order in `h`, so
    # well below the fourth-order interpolation it feeds.
    cos_gauss = np.cos(np.radians(chi_gauss)).reshape(n_sigma, 3)
    dm_k = h * (cos_gauss @ _GAUSS_W)
    length = dm_k.sum()
    m = np.concatenate(([0.0], np.cumsum(dm_k) / length))
    m[-1] = 1.0

    # The sine of the angle is what is interpolated, not the angle: with
    # dm/dsigma = cos chi / length, its slope d(sin chi)/dm is dchi/dsigma
    # times the length, a polynomial in arc length with no 1 / cos chi in it
    # to grow as the angle nears 90 degrees. For the arc it is constant, so
    # the arc is reproduced exactly at any table size. The derivative of the
    # perturbation is another Bernstein polynomial an order lower.
    y = np.sin(np.radians(chi_k))
    dydm = np.radians(turn + shapespace.evaluate_bernstein(db, sigma)) * length

    # Hermite basis gathered into one cubic per interval, so an evaluation
    # is one lookup and Horner's rule.
    dm = np.diff(m)
    d0, d1 = dm * dydm[:-1], dm * dydm[1:]
    y0, y1 = y[:-1], y[1:]
    cubic = np.stack(
        (1.0 / dm, y0, d0, 3.0 * (y1 - y0) - 2.0 * d0 - d1, 2.0 * (y0 - y1) + d0 + d1),
        axis=1,
    )

    m.setflags(write=False)
    cubic.setflags(write=False)
    return m, cubic


def _interval(m, m_k):
    """Return the index of the table interval each of `m` lies in.

    The last interval takes ``m = 1``. Sorted `m`, as every caller's
    chordwise positions are, places the few table points among the many
    positions rather than each position in the table, which is quicker.
    """
    n = len(m_k) - 1
    if m.ndim == 1 and m.size > n and np.all(m[1:] >= m[:-1]):
        starts = np.searchsorted(m, m_k[1:-1], side="left")
        counts = np.diff(starts, prepend=0, append=m.size)
        return np.repeat(np.arange(n), counts)
    return np.clip(np.searchsorted(m_k, m, side="right") - 1, 0, n - 1)


class IntrinsicCamber(BernsteinShape):
    """Bernstein perturbation of a circular arc, written against arc length.

    The camber angle runs linearly in normalised arc length `sigma` between
    the end angles, plus a perturbation in degrees,

    ``chi(sigma) = chi_LE + (chi_TE - chi_LE) sigma + B(sigma)``,

    with ``B`` a Bernstein polynomial of :attr:`order` whose end coefficients
    are pinned at zero. All-zero coefficients are a :class:`CircularArc`.

    **Invariant to rotation.** Arc length does not move when the curve is
    turned, so adding the same angle to both ends adds it to the camber
    angle everywhere: the same curve, rotated, and rescaled to unit
    meridional chord. A shape written against meridional distance, as every
    other one here is, cannot do this with a perturbation, because turning
    the line moves the meridional position of every point on it.

    The slope against meridional distance is had by tabulating the angle at
    uniform arc length, integrating ``cos chi`` for the meridional distance
    of each table point, and interpolating ``sin chi`` back with a cubic
    Hermite spline whose slopes are exact. Constant curvature makes
    ``sin chi`` linear in meridional distance, so the unperturbed arc comes
    out exactly whatever the table size. The angle must stay below 90 degrees all along,
    or the line doubles back in meridional distance; a shape that does not is
    refused with a :class:`ValueError` when it is evaluated.

    As for :class:`CircularArc`, the rotation is in the unwrapped
    meridional-tangential plane, before
    :meth:`~turbigen.blade.Blade.evaluate_section` projects onto the annulus.
    """

    type: ClassVar[str] = "intrinsic"

    coeff: tuple[float, ...] = ()
    """Interior Bernstein coefficients, local changes in camber angle [deg].

    About the angle running linearly in arc length between the ends. In
    degrees rather than in fractions of the turning, so they keep their
    effect on a section with little camber. The two endpoint coefficients
    are fixed at zero so the end angles stay put; supply all :attr:`order`
    ``- 1`` interior values here, or none at all for a circular arc.
    """

    def dydm(self, m, tanchi_LE, tanchi_TE, n_sigma=_N_SIGMA):
        shapespace.validate_domain(m)
        m = np.asarray(m, dtype=float)
        m_k, cubic = _intrinsic_table(
            tuple(self._perturbation()), float(tanchi_LE), float(tanchi_TE), n_sigma
        )
        i = _interval(m, m_k)
        inv_dm, a0, a1, a2, a3 = cubic[i].T
        t = (m - m_k[i]) * inv_dm
        s = a0 + t * (a1 + t * (a2 + t * a3))
        return s / np.sqrt(1.0 - s * s)


class ClarkCamber(CamberDesign):
    """Power-law camber line after :cite:`Clark2019`.

    The camber line paired with :class:`~turbigen.thickness.ClarkThickness`.
    Clark states the camber itself,

    ``zeta = a m^n + b (1 - m)^n``, with ``a = tanchi_TE / n`` and
    ``b = -tanchi_LE / n``,

    whose slope is ``tanchi_TE m^(n-1) + tanchi_LE (1 - m)^(n-1)``: the two end
    tangents, each faded along the chord by the same power. The end angles are
    exact for any :attr:`exponent` above one, and the stagger follows from the
    exponent.

    **The exponent is the parameter, not the stagger.** Clark specifies
    stagger, but the reachable staggers depend on the end angles, so the same
    number would mean different curves at hub and casing and could become
    unreachable as an iterator moves the angles. The exponent is a normalised
    shape independent of the ends. :meth:`stagger` reports the resulting angle.

    An exponent of two is :class:`Quadratic` with zero aft loading. The
    paper's converged designs have exponents of about 1.9 to 3.2.

    **The exponent concentrates turning at the ends.** Raising it pushes the
    mid-chord camber angle towards axial. On a typical turbine section, where
    the leading edge is near axial, this looks like aft loading; on a section
    turned the other way it front-loads instead.

    **Above two, end tangents of the same sign inflect the camber line**, so
    the angle overshoots the exit angle and comes back. A section that turns
    through axial is monotonic at any exponent.
    """

    type: ClassVar[str] = "clark"

    exponent: float = 2.0
    """Power the end tangents are faded along the chord by [--].

    Strictly greater than one, or the camber line does not reach the tangents
    it is placed between: the fading factors ``m^(n-1)`` and ``(1 - m)^(n-1)``
    only vanish at the far end for a positive power. Two is the quadratic
    camber line.
    """

    def __post_init__(self):
        if not self.exponent > 1.0:
            raise ValueError(
                f"A clark camber line needs an exponent greater than one to "
                f"reach the metal angles it is placed between, got "
                f"{self.exponent}. Two is the quadratic camber line."
            )

    def stagger(self, tanchi_LE, tanchi_TE):
        """Return the stagger angle between these end tangents [deg].

        The rise of the camber line over its chord, which is what
        :cite:`Clark2019` states and solves the exponent from. Here it is the
        other way round and this is a result, so it is a method taking the end
        angles rather than a field: a shape is not handed them until it is
        evaluated.
        """
        return np.degrees(np.arctan((tanchi_LE + tanchi_TE) / self.exponent))

    def dydm(self, m, tanchi_LE, tanchi_TE):
        shapespace.validate_domain(m)
        m = np.asarray(m, dtype=float)
        power = self.exponent - 1.0
        return tanchi_TE * m**power + tanchi_LE * (1.0 - m) ** power


@dataclasses.dataclass(frozen=True, eq=False)
class CamberLine:
    """A camber shape placed between known metal angles.

    Not a :class:`~turbigen.node.Node`: the end angles come from the mean line
    handed to a blade design, so a camber line is a result and never appears in
    a config file. Frozen for the same reason every result is.
    """

    shape: CamberDesign
    """Normalised camber distribution between the end angles."""

    tanchi_LE: float
    """Tangent of the metal angle at the leading edge."""

    tanchi_TE: float
    """Tangent of the metal angle at the trailing edge."""

    def dydm(self, m):
        """Return camber line slope at normalised meridional distance `m`."""
        return self.shape.dydm(m, self.tanchi_LE, self.tanchi_TE)

    def chi(self, m):
        """Return camber angle at normalised meridional distance `m` [deg]."""
        return np.degrees(np.arctan(self.dydm(m)))
