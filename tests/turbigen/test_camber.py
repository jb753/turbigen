"""Tests for camber line shapes.

A :class:`~turbigen.camber.CamberDesign` states the camber line slope between
the end tangents it is handed; these check the built-in shapes evaluate
correctly, that the ``bernstein`` shape reduces to ``quadratic`` when it is not
perturbed, matching the Bernstein camber line carried by the package this
replaces, that ``clark`` is the power law of the stated exponent, that
``circular_arc`` is the constant-curvature line the end angles alone fix, and
that ``intrinsic`` is the perturbed arc that a rotation leaves alone.

The polynomial shapes are evaluated between tangents of 0 and 1, where the
slope is exactly the normalised camber the old protocol stated, so the
reference comparison is the same comparison it always was.

Test cases:
- test_zero_coefficients_match_quadratic: an unperturbed Bernstein is quadratic
- test_endpoints_are_pinned: the slope is the end tangent at either end
- test_short_coefficients_is_an_error: a short coeff tuple is refused
- test_upsample_is_refused: the removed upsample key is an unknown one
- test_elevated_coefficients_leave_the_curve_alone: raising the order is exact
- test_too_many_coefficients_is_an_error: a long one is refused
- test_bad_order_is_an_error: order below 2 is refused
- test_selected_from_a_config_dict: it round-trips through the Node protocol
- test_matches_reference_bernstein: the port agrees with the old maths
- test_wraps_into_a_camber_line: it drives a CamberLine to the end tangents
- test_clark_matches_quadratic: an exponent of two is the quadratic line
- test_clark_reaches_the_end_tangents: any exponent above one keeps the ends
- test_clark_rises_by_its_stagger: the reported stagger is the chord it lands on
- test_clark_bad_exponent_is_an_error: an exponent of one or less is refused
- test_clark_selected_from_a_config_dict: it round-trips through the Node protocol
- test_arc_reaches_the_end_tangents: the arc starts and ends where it is told
- test_arc_turns_uniformly: sin of the arc's camber angle is linear in m
- test_arc_of_equal_angles_is_straight: no turning gives a straight line
- test_arc_selected_from_a_config_dict: the arc round-trips with no parameters
- test_arc_wraps_into_a_camber_line: its angle runs monotonically between ends
- test_shared_base_is_not_a_type: BernsteinShape is selectable by no config
- test_intrinsic_zero_coefficients_match_arc: unperturbed, it is circular_arc
- test_intrinsic_reaches_the_end_tangents: ends exact for any coefficients
- test_intrinsic_is_invariant_to_rotation: equal end shifts rotate the curve
- test_bernstein_is_not_invariant_to_rotation: the check above discriminates
- test_intrinsic_obeys_its_defining_law: angle against arc length, independently
- test_intrinsic_coefficients_are_degrees: one coefficient moves mid-arc by half
- test_intrinsic_table_is_converged: the default table against a finer one
- test_intrinsic_past_ninety_degrees_is_an_error: a line doubling back is refused
- test_intrinsic_selected_from_a_config_dict: it round-trips through Node
- test_intrinsic_wraps_into_a_camber_line: it drives a CamberLine to the ends
"""

import numpy as np
import pytest
import scipy.integrate
import scipy.interpolate
import turbigen_ref.new_geometry

from turbigen.camber import (
    BernsteinCamber,
    CircularArc,
    ClarkCamber,
    IntrinsicCamber,
    Quadratic,
)
from turbigen import _shapespace as shapespace
from turbigen.blade import CHORD_FRACTION
from turbigen.camber import _N_SIGMA, BernsteinShape, CamberDesign, CamberLine

M = np.linspace(0.0, 1.0, 51)


def test_zero_coefficients_match_quadratic():
    """All-zero coefficients recover a quadratic camber line."""
    quad = Quadratic(aft_loading=0.0).dydm(M, 0.0, 1.0)
    assert np.allclose(BernsteinCamber(order=3).dydm(M, 0.0, 1.0), quad)
    assert np.allclose(
        BernsteinCamber(order=4, coeff=(0.0, 0.0, 0.0)).dydm(M, 0.0, 1.0), quad
    )


def test_endpoints_are_pinned():
    """The camber line ends stay put whatever the coefficients."""
    shape = BernsteinCamber(order=5, coeff=(0.3, -0.2, 0.4, 0.1))
    assert shape.dydm(0.0, 0.2, 1.3) == pytest.approx(0.2)
    assert shape.dydm(1.0, 0.2, 1.3) == pytest.approx(1.3)


@pytest.mark.parametrize("cls", (BernsteinCamber, IntrinsicCamber))
def test_short_coefficients_is_an_error(cls):
    """A non-empty coeff shorter than order - 1 is refused, with no way round."""
    with pytest.raises(ValueError, match="elevate_bernstein"):
        cls(order=4, coeff=(0.3,))


def test_upsample_is_refused():
    """The removed upsample key is refused like any other unknown key."""
    data = {"type": "bernstein", "order": 3, "coeff": [0.1, 0.2], "upsample": False}
    with pytest.raises(ValueError, match="upsample"):
        CamberDesign.from_dict(data)


@pytest.mark.parametrize(
    ("cls", "coeff", "tanchi"),
    [
        (BernsteinCamber, (0.3, -0.2), (0.0, 1.0)),
        (IntrinsicCamber, (4.0, -3.0), (np.tan(np.radians(-20.0)), 1.0)),
    ],
)
def test_elevated_coefficients_leave_the_curve_alone(cls, coeff, tanchi):
    """Raising the order with elevate_bernstein leaves the slope unchanged."""
    low = cls(order=len(coeff) + 1, coeff=coeff)
    c = shapespace.elevate_bernstein((0.0, *coeff, 0.0), 6)[1:-1]
    high = cls(order=6, coeff=tuple(c))
    assert np.allclose(high.dydm(M, *tanchi), low.dydm(M, *tanchi), atol=1e-12)


def test_too_many_coefficients_is_an_error():
    with pytest.raises(ValueError):
        BernsteinCamber(order=3, coeff=(0.1, 0.2, 0.3)).dydm(M, 0.0, 1.0)


def test_bad_order_is_an_error():
    with pytest.raises(ValueError):
        BernsteinCamber(order=1).dydm(M, 0.0, 1.0)


def test_selected_from_a_config_dict():
    """A config mapping builds a BernsteinCamber and dumps it back the same."""
    data = {"type": "bernstein", "order": 4, "coeff": [0.1, -0.2, 0.05]}
    shape = CamberDesign.from_dict(data)
    assert isinstance(shape, BernsteinCamber)
    assert shape.order == 4
    assert shape.coeff == (0.1, -0.2, 0.05)
    assert shape.to_dict() == data


@pytest.mark.parametrize(
    "coeff",
    [(), (0.25,), (0.3, -0.1, 0.2), (0.0, 0.5, 0.0, -0.4)],
)
def test_matches_reference_bernstein(coeff):
    """The port agrees with the old package's Bernstein camber line."""
    order = len(coeff) + 1 if coeff else 3
    q = list(coeff) + [0.0] * (order - 1 - len(coeff))
    reference = turbigen_ref.new_geometry.Camber.from_design_vector(q).evaluate(M)
    assert np.allclose(
        BernsteinCamber(order=order, coeff=coeff).dydm(M, 0.0, 1.0), reference
    )


def test_wraps_into_a_camber_line():
    """Placed between end tangents, it reaches them at the ends."""
    line = CamberLine(BernsteinCamber(order=4, coeff=(0.2, -0.1, 0.3)), 0.1, 1.4)
    assert line.dydm(0.0) == pytest.approx(0.1)
    assert line.dydm(1.0) == pytest.approx(1.4)
    assert np.all(np.isfinite(line.chi(M)))


TANCHI = (np.tan(np.radians(20.0)), np.tan(np.radians(-70.0)))
"""End tangents of a turbine section, whose ends turn opposite ways."""

EXPONENTS = (1.5, 2.0, 3.0, 4.0)
"""Exponents to check the power law over, spanning the range Clark (2019) used."""


def test_clark_matches_quadratic():
    """An exponent of two is the quadratic camber line, exactly."""
    clark = ClarkCamber(exponent=2.0).dydm(M, *TANCHI)
    assert np.allclose(clark, Quadratic(aft_loading=0.0).dydm(M, *TANCHI))
    assert ClarkCamber().exponent == 2.0


@pytest.mark.parametrize("exponent", EXPONENTS)
def test_clark_reaches_the_end_tangents(exponent):
    """Whatever the exponent, the power law starts and ends on the tangents."""
    shape = ClarkCamber(exponent=exponent)
    assert shape.dydm(0.0, *TANCHI) == pytest.approx(TANCHI[0])
    assert shape.dydm(1.0, *TANCHI) == pytest.approx(TANCHI[1])


@pytest.mark.parametrize("exponent", EXPONENTS)
def test_clark_rises_by_its_stagger(exponent):
    """Integrating the slope gives the chord line the shape says it lands on."""
    shape = ClarkCamber(exponent=exponent)
    m = np.linspace(0.0, 1.0, 20001)
    rise = np.trapezoid(shape.dydm(m, *TANCHI), m)
    assert rise == pytest.approx(np.tan(np.radians(shape.stagger(*TANCHI))), rel=1e-6)


@pytest.mark.parametrize("exponent", (1.0, 0.5, -2.0))
def test_clark_bad_exponent_is_an_error(exponent):
    """At an exponent of one or below the ends are not reached, so it is refused."""
    with pytest.raises(ValueError, match="exponent greater than one"):
        ClarkCamber(exponent=exponent)


def test_clark_selected_from_a_config_dict():
    """A config mapping builds the power law and carries its exponent."""
    shape = CamberDesign.from_dict({"type": "clark", "exponent": 3.0})
    assert isinstance(shape, ClarkCamber)
    assert shape.to_dict() == {"type": "clark", "exponent": 3.0}


def test_arc_reaches_the_end_tangents():
    """The arc is placed between the end angles like any other shape."""
    shape = CircularArc()
    assert shape.dydm(0.0, -0.4, 1.7) == pytest.approx(-0.4)
    assert shape.dydm(1.0, -0.4, 1.7) == pytest.approx(1.7)


def test_arc_turns_uniformly():
    """Constant curvature: the sine of the camber angle is linear in m."""
    tanchi = (-0.4, 1.7)
    s = np.sin(np.arctan(CircularArc().dydm(M, *tanchi)))
    s_ends = [t / np.hypot(1.0, t) for t in tanchi]
    assert np.allclose(s, s_ends[0] + M * (s_ends[1] - s_ends[0]))


def test_arc_of_equal_angles_is_straight():
    """Equal end angles give a straight line, not a divided-by-zero one."""
    dydm = CircularArc().dydm(M, 0.8, 0.8)
    assert np.allclose(dydm, 0.8)


def test_arc_selected_from_a_config_dict():
    """A config mapping builds an arc, which carries no parameters at all."""
    shape = CamberDesign.from_dict({"type": "circular_arc"})
    assert isinstance(shape, CircularArc)
    assert shape.to_dict() == {"type": "circular_arc"}


def test_arc_wraps_into_a_camber_line():
    """Its angle runs monotonically from one metal angle to the other."""
    line = CamberLine(
        CircularArc(), np.tan(np.radians(-20.0)), np.tan(np.radians(65.0))
    )
    chi = line.chi(M)
    assert chi[0] == pytest.approx(-20.0)
    assert chi[-1] == pytest.approx(65.0)
    assert np.all(np.diff(chi) > 0.0)


def test_shared_base_is_not_a_type():
    """The base holds parameters, not a shape, so no config selects it."""
    assert BernsteinShape not in CamberDesign.options().values()
    shape = IntrinsicCamber(order=3, coeff=(1.0, -1.0))
    assert isinstance(shape, BernsteinShape)
    assert not isinstance(shape, BernsteinCamber)
    assert not isinstance(BernsteinCamber(), IntrinsicCamber)


ENDS = ((-30.0, 70.0), (20.0, -70.0), (-50.0, -10.0), (60.0, 75.0), (0.0, 0.0))
"""End angles [deg]: negative, through zero, either way, up to 70 stagger."""

ORDERS = (2, 3, 5, 8)
"""Orders of perturbation to check over."""


def _tan(ends):
    return tuple(np.tan(np.radians(ends)))


def _coeff(order):
    """Random interior coefficients of a few degrees, the same every run."""
    return tuple(np.random.default_rng(order).uniform(-4.0, 4.0, order - 1))


def _chi(dydm):
    return np.degrees(np.arctan(dydm))


M_DENSE = np.linspace(0.0, 1.0, 20001)
"""Meridional positions to integrate the produced curve on."""


def _curve(shape, ends):
    """Return the curve a shape lays out, and its arc length fraction.

    Integrated from the slope the shape produces by Simpson's rule, which
    knows nothing of how the shape got there.
    """
    dydm = shape.dydm(M_DENSE, *_tan(ends))
    y = scipy.integrate.cumulative_simpson(dydm, x=M_DENSE, initial=0.0)
    s = scipy.integrate.cumulative_simpson(np.hypot(1.0, dydm), x=M_DENSE, initial=0.0)
    return np.stack((M_DENSE, y)), s / s[-1], dydm


def _rotation_error(shape, ends, delta):
    """Largest distance between a rotated curve and the one with shifted ends.

    The first curve is turned by `delta` and rescaled to unit meridional
    chord, then compared with the second at the same arc length fractions.
    """
    xy, sigma, _ = _curve(shape, ends)
    xy_shift, sigma_shift, _ = _curve(shape, tuple(e + delta for e in ends))

    c, s = np.cos(np.radians(delta)), np.sin(np.radians(delta))
    turned = np.array([[c, -s], [s, c]]) @ xy
    turned /= turned[0, -1] - turned[0, 0]

    at_sigma = scipy.interpolate.CubicSpline(sigma, turned, axis=1)(sigma_shift)
    return np.max(np.hypot(*(at_sigma - xy_shift)))


@pytest.mark.parametrize("ends", ENDS)
def test_intrinsic_zero_coefficients_match_arc(ends):
    """Unperturbed, the angle runs linearly with arc length: the arc."""
    arc = _chi(CircularArc().dydm(CHORD_FRACTION, *_tan(ends)))
    for shape in (IntrinsicCamber(order=2), IntrinsicCamber(order=5, coeff=(0.0,) * 4)):
        chi = _chi(shape.dydm(CHORD_FRACTION, *_tan(ends)))
        assert np.max(np.abs(chi - arc)) < 1e-10


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("ends", ENDS)
def test_intrinsic_reaches_the_end_tangents(order, ends):
    """The end angles are exact whatever the coefficients."""
    shape = IntrinsicCamber(order=order, coeff=_coeff(order))
    tanchi = _tan(ends)
    assert shape.dydm(0.0, *tanchi) == pytest.approx(tanchi[0], rel=1e-12, abs=1e-14)
    assert shape.dydm(1.0, *tanchi) == pytest.approx(tanchi[1], rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("ends", ENDS)
def test_intrinsic_is_invariant_to_rotation(order, ends):
    """Shifting both ends equally rotates the same curve, the point of it."""
    shape = IntrinsicCamber(order=order, coeff=_coeff(order))
    assert _rotation_error(shape, ends, -15.0) < 1e-8


def test_bernstein_is_not_invariant_to_rotation():
    """The same check fails on a shape written against meridional distance.

    So that the check above is shown to discriminate, rather than passing
    whatever it is handed.
    """
    shape = BernsteinCamber(order=4, coeff=(0.2, -0.1, 0.15))
    assert _rotation_error(shape, (-30.0, 70.0), -15.0) > 1e-4


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("ends", ENDS)
def test_intrinsic_obeys_its_defining_law(order, ends):
    """The produced curve's angle is linear in its arc length plus B(sigma).

    Arc length measured off the curve the slope integrates to, so this checks
    the inversion through meridional distance without using the shape's own
    table.
    """
    coeff = _coeff(order)
    _, sigma, dydm = _curve(IntrinsicCamber(order=order, coeff=coeff), ends)
    law = (
        ends[0]
        + (ends[1] - ends[0]) * sigma
        + shapespace.evaluate_bernstein((0.0, *coeff, 0.0), sigma)
    )
    assert np.max(np.abs(_chi(dydm) - law)) < 1e-8


@pytest.mark.parametrize("c", (-6.0, 3.0))
def test_intrinsic_coefficients_are_degrees(c):
    """One coefficient at order 2 moves the mid-arc angle by half of it."""
    ends = (-20.0, 50.0)
    _, sigma, dydm = _curve(IntrinsicCamber(order=2, coeff=(c,)), ends)
    chi_mid = np.interp(0.5, sigma, _chi(dydm))
    assert chi_mid == pytest.approx(0.5 * (ends[0] + ends[1]) + 0.5 * c, abs=1e-7)


@pytest.mark.parametrize("ends", ENDS)
def test_intrinsic_table_is_converged(ends):
    """The default table is within 1e-8 degrees of one 64 times finer."""
    shape = IntrinsicCamber(order=8, coeff=_coeff(8))
    tanchi = _tan(ends)
    coarse = _chi(shape.dydm(CHORD_FRACTION, *tanchi))
    fine = _chi(shape.dydm(CHORD_FRACTION, *tanchi, n_sigma=64 * _N_SIGMA))
    assert np.max(np.abs(coarse - fine)) < 1e-8


def test_intrinsic_past_ninety_degrees_is_an_error():
    """A perturbation taking the angle past 90 degrees is refused."""
    shape = IntrinsicCamber(order=2, coeff=(80.0,))
    with pytest.raises(ValueError, match="90"):
        shape.dydm(M, *_tan((40.0, 60.0)))


def test_intrinsic_selected_from_a_config_dict():
    """A config mapping builds an intrinsic shape and dumps back the same."""
    data = {"type": "intrinsic", "order": 4, "coeff": [2.0, -1.5, 0.5]}
    shape = CamberDesign.from_dict(data)
    assert isinstance(shape, IntrinsicCamber)
    assert shape.coeff == (2.0, -1.5, 0.5)
    assert shape.to_dict() == data


def test_intrinsic_wraps_into_a_camber_line():
    """Placed between end tangents, it reaches them at the ends."""
    line = CamberLine(IntrinsicCamber(order=4, coeff=(2.0, -1.0, 3.0)), 0.1, 1.4)
    assert line.dydm(0.0) == pytest.approx(0.1)
    assert line.dydm(1.0) == pytest.approx(1.4)
    assert np.all(np.isfinite(line.chi(M)))
