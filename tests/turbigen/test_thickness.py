"""Tests for the two-sided thickness distribution.

`ClarkThickness` is the first distribution that is not symmetric about the
camber line, so besides its own shape these check what that costs the rest of
the package: a section of two rows has to interpolate over the span, and a
blade built from one has to count, shape and mesh like any other.

`Taylor` is tested through `test_blade.py`, where it was written.
"""

import ember.util
import numpy as np
import pytest
from test_blade import SPF, blade, build

import turbigen.blade
from turbigen import ThicknessDesign
from turbigen.thickness import ClarkThickness, Impeller
from turbigen._curves import shapespace

CLARK = {
    "type": "clark",
    "R_LE": 0.01,
    "tanwedge": 0.25,
    "t_TE": 0.02,
    "coeff": [[0.3, 0.1], [-0.1, 0.05]],
}
"""A deliberately lopsided section: a fatter suction surface than pressure."""

SIX = [[0.1, 0.3, 0.2, 0.05, 0.1], [0.0, 0.1, 0.1, 0.05, 0.0]]
"""Interior coefficients of an order six curve, as a loading is iterated with."""

MESH = {"type": "h", "resolution_factor": 0.5, "dspf_mid": 0.1}
"""A coarse mesh, so that meshing a blade costs about a second."""

M = np.linspace(0.0, 1.0, 201)


def design(**kwargs):
    """A ClarkThickness, with the parameters overridden as asked.

    Built the way a config file builds one, so that the coefficients arrive
    as the nested tuples a Node holds rather than as whatever was typed here.
    """
    return ClarkThickness.from_dict({**CLARK, **kwargs})


def blades(thicknesses=None):
    """A two-row config whose first row carries Clark sections.

    One thickness per section when `thicknesses` is given, so that a blade can
    be built with a distribution that changes over the span.
    """
    row = blade()
    for i, section in enumerate(row["sections"]):
        section["thickness"] = CLARK if thicknesses is None else thicknesses[i]
    return [row, blade()]


#
# SHAPE
#


def test_zero_coefficients_are_symmetric():
    """With nothing perturbing the interior, the two sides are the same.

    The endpoints are shared, so the coefficients are the only thing that can
    make an aerofoil lopsided --- and none of them is the default.
    """
    upper, lower = design(coeff=((), ())).thick_both(M)
    np.testing.assert_allclose(upper, lower, atol=1e-15)


def test_the_leading_edge_closes_on_both_surfaces():
    upper, lower = design().thick_both(0.0)
    assert upper == pytest.approx(0.0, abs=1e-15)
    assert lower == pytest.approx(0.0, abs=1e-15)


def test_each_surface_carries_half_the_trailing_edge():
    """`t_TE` is the total due to both sides, so it splits evenly.

    Which is what keeps a blunt trailing edge centred on the camber line even
    when the surfaces ahead of it are nothing alike.
    """
    upper, lower = design().thick_both(1.0)
    assert upper == pytest.approx(CLARK["t_TE"] / 2.0, abs=1e-15)
    assert lower == pytest.approx(CLARK["t_TE"] / 2.0, abs=1e-15)


def test_the_trailing_edge_ramp_is_linear():
    """Half the trailing edge at `m = 1`, nothing at the nose, straight between."""
    np.testing.assert_allclose(design().ramp_TE(M), M * CLARK["t_TE"] / 2.0)


def test_the_trailing_edge_ramp_is_all_that_is_left_at_the_trailing_edge():
    """What the ramp does not cover closes there, on both surfaces.

    So a blade that hangs the ramp perpendicular and blends the rest leaves
    the trailing edge the thickness it says whatever the blend.
    """
    thickness = design()
    for t in thickness.thick_both(M):
        rest = t - thickness.ramp_TE(M)
        assert rest[0] == pytest.approx(0.0, abs=1e-15)
        assert rest[-1] == pytest.approx(0.0, abs=1e-15)


def test_a_distribution_with_no_ramp_of_its_own_has_none():
    """The base answer: all of its thickness is blended."""

    class Plain(ThicknessDesign):
        def thick(self, m):
            return np.sqrt(m) * (1.0 - m)

    np.testing.assert_array_equal(Plain().ramp_TE(M), np.zeros_like(M))


def test_both_surfaces_share_the_nose_radius():
    """One radius, so the nose is a single curvature rather than two.

    Checked against the circle: a nose of radius `R_LE` has half-thickness
    `sqrt(2 R_LE m)` near `m=0`, and both surfaces have to land on it however
    different they are further back.
    """
    # Close enough to the nose that the terms growing with `m` -- the line
    # in shape space, and the perturbation on it -- have not yet arrived.
    m = np.array([1e-10, 4e-10, 9e-10])
    circle = np.sqrt(2.0 * CLARK["R_LE"] * m)

    for side in design().thick_both(m):
        np.testing.assert_allclose(side, circle, rtol=1e-5)


def test_the_wedge_is_the_closing_slope_of_both_surfaces():
    """Both surfaces close at the one angle written, and no other.

    Read on a closed trailing edge, where the wedge is the only thing setting
    the slope --- a finite `t_TE` steepens it by a further `t_TE / 2`. One
    angle for the pair is what keeps the surfaces symmetric about the camber
    line there, so the camber's exit angle is the section's.
    """
    tanwedge = 0.25
    m = 1.0 - np.array([1e-7, 2e-7])

    for side in design(tanwedge=tanwedge, t_TE=0.0).thick_both(m):
        slope = np.diff(side) / np.diff(m)
        np.testing.assert_allclose(slope, -tanwedge, rtol=1e-5)


def test_coefficients_move_only_the_interior():
    """The pinned ends are what make `R_LE` and the wedge mean anything.

    Read in shape space, where the claim is exact: the perturbation is zero
    at both ends whatever its coefficients, so both surfaces start at the
    value the leading edge radius sets and finish at the one the trailing
    edge thickness and wedge angle set. In thickness the same statement is
    only a limit, the class function having taken both ends to zero.
    """
    ends = np.array([0.0, 1.0])
    expected = (
        shapespace.tau_LE(CLARK["R_LE"]),
        shapespace.tau_TE(CLARK["t_TE"], CLARK["tanwedge"]),
    )

    for coeff in (((), ()), ((2.0, -1.5), (-1.0, 3.0)), ((0.0, 9.0), (9.0, 0.0))):
        for side in design(coeff=coeff)._tau(ends):
            np.testing.assert_allclose(side, expected, atol=1e-15)


def test_a_positive_coefficient_thickens_its_own_surface():
    """Which row is which surface: the first is the suction one.

    All a distribution on its own can say --- which side of a camber line is
    the suction side is the blade's to decide, and there is no blade here. What
    is checkable without one is that the rows do not cross over on the way to
    the answer.
    """
    suction, pressure = design(coeff=((0.5, 0.5), (0.0, 0.0))).thick_both(0.5)
    assert suction > pressure

    suction, pressure = design(coeff=((0.0, 0.0), (0.5, 0.5))).thick_both(0.5)
    assert pressure > suction


def test_a_scalar_position_gives_scalars_back():
    both = design().thick_both(0.5)
    assert all(isinstance(side, float) for side in both)


def test_there_is_no_single_thickness_to_ask_for():
    """A two-sided distribution has no one number, and says so."""
    with pytest.raises(NotImplementedError, match="Clark"):
        design().thick(0.5)


#
# VALIDITY
#


def test_coefficients_need_a_row_for_each_surface():
    with pytest.raises(ValueError, match="two rows"):
        design(coeff=((0.1, 0.2),))


def test_both_surfaces_need_the_same_number_of_coefficients():
    """Their length is the order of the curve, which is one curve family."""
    with pytest.raises(ValueError, match="same number of coefficients"):
        design(coeff=((0.1, 0.2), (0.3,)))


@pytest.mark.parametrize("R_LE", (0.0, -0.01))
def test_the_nose_needs_a_positive_radius(R_LE):
    with pytest.raises(ValueError, match="must be positive"):
        design(R_LE=R_LE)


@pytest.mark.parametrize("R_LE", (0.005, 0.2))
def test_the_nose_is_refused_outside_its_bounds(R_LE):
    """A config is checked against the bounds, not clamped to them."""
    with pytest.raises(ValueError, match="outside its bounds"):
        design(R_LE=R_LE)


@pytest.mark.parametrize("R_LE_lim", ((0.0, 0.1), (0.1, 0.05)))
def test_the_nose_bounds_must_be_ordered_and_positive(R_LE_lim):
    with pytest.raises(ValueError, match="0 < lower < upper"):
        design(R_LE=0.05, R_LE_lim=R_LE_lim)


def test_an_interpolated_nose_is_held_inside_its_bounds():
    """A spline through valid noses can dip below all of them; the blade
    clamps the blended radius rather than refusing the section.

    Three sections, the middle one blunt, so the natural cubic through them
    undershoots between the two sharp ones near the hub.
    """
    lo, hi = 0.01, 0.15
    sections = [design(R_LE=0.011), design(R_LE=0.01), design(R_LE=0.14)]
    spf = np.array([0.0, 0.3, 1.0])

    # The blend itself does dip, or this would test nothing.
    raw = ember.util.interp1d(spf, np.array([s.R_LE for s in sections]), "const")
    assert raw(np.linspace(0.0, 1.0, 101)).min() < lo

    R_LE = [
        turbigen.blade._interpolate(sections, spf, x, "const").R_LE
        for x in np.linspace(-0.5, 1.5, 81)
    ]
    assert min(R_LE) == pytest.approx(lo)
    assert max(R_LE) <= hi


def test_bounded_fields_clamps_only_the_nose():
    fields = {**CLARK, "R_LE": -0.02}
    bounded = ClarkThickness.bounded_fields(fields)
    assert bounded["R_LE"] == ClarkThickness.R_LE_lim[0]
    assert {k: v for k, v in bounded.items() if k != "R_LE"} == {
        k: v for k, v in fields.items() if k != "R_LE"
    }


#
# CONFIG
#


def test_selected_from_a_config_dict():
    thickness = ThicknessDesign.from_dict(dict(CLARK))
    assert isinstance(thickness, ClarkThickness)
    assert thickness.coeff == ((0.3, 0.1), (-0.1, 0.05))


def test_round_trips_through_a_config_dict():
    """Including the nested coefficients, which YAML holds as lists of lists."""
    thickness = design()
    assert ThicknessDesign.from_dict(thickness.to_dict()) == thickness
    assert thickness.to_dict()["coeff"] == [[0.3, 0.1], [-0.1, 0.05]]


#
# ON A BLADE
#


def test_a_clark_blade_is_shaped_and_counted():
    """A row of these is a row like any other, as far as the rest goes.

    Built on the default perpendicular offset, which is what leaves the
    lopsidedness below a statement about the thickness. The pressure-side
    blend, `blend_circum`, puts most of that side's thickness on
    circumferentially and so lengthens its `theta` departure without changing
    how thick that side is --- see `turbigen.blade._normal_fraction`.
    """
    machine = build(blades=blades()).design()
    row = machine.rows[0]

    assert row.n_blade > 0
    for spf in SPF:
        suction, pressure = row.blade.evaluate_section(spf)
        assert np.all(np.isfinite(suction))
        assert np.all(np.isfinite(pressure))

        # Lopsided, so the surfaces are not reflections of one another about
        # the camber line the blade was built on. Measured as a distance from
        # it rather than as a signed angle, since which side of the camber the
        # suction surface falls on is the blade's business, not this test's.
        # Laid out along a camber line longer than the reference, the nose,
        # shared by both sides, is a larger share of the thickness than the
        # lopsided coefficients, so the ratio is less than the coefficients'.
        xrt = row.blade.evaluate_camber(spf)
        assert np.max(np.abs(suction[:, 2] - xrt[:, 2])) > 1.5 * np.max(
            np.abs(pressure[:, 2] - xrt[:, 2])
        )


def test_clark_sections_interpolate_over_the_span():
    """Two rows of coefficients blend element by element, like any parameter."""
    ends = [
        {**CLARK, "coeff": [[0.0, 0.0], [0.0, 0.0]]},
        {**CLARK, "coeff": [[0.4, 0.2], [0.2, 0.6]]},
        {**CLARK, "coeff": [[0.8, 0.4], [0.4, 1.2]]},
    ]
    machine = build(blades=blades(ends)).design()

    # SPF is (0.2, 0.5, 0.8), so the middle section is the mean of the ends
    # and the blade should read the same thing there.
    _, thickness = machine.rows[0].blade._get_cam_thick(SPF[1])
    assert thickness.coeff == ((0.4, 0.2), (0.2, 0.6))


@pytest.mark.parametrize("i_surface", [0, 1])
def test_each_coefficient_acts_where_it_is_sampled(i_surface):
    """A coefficient moves its surface most near its own control point.

    What `turbigen.iterate.ClarkProfile` relies on: it reads the loading at
    `s_ctl`, a fraction of camber line arc length, mapped to meridional
    distance by the blade and then onto each surface's fraction of length, as
    the error for the coefficient that acts there. Checked on a finished
    blade, so the arc length layout, the annulus lift and the
    leading-to-trailing edge rescaling are all in it.
    """
    order = design().order
    m = turbigen.blade.Blade.M_EVAL

    def surface(coeff):
        thickness = {**CLARK, "coeff": coeff}
        blade = build(blades=blades([thickness] * len(SPF))).design().rows[0].blade
        xrt = blade.evaluate_section(0.5)[i_surface]
        return blade, np.stack((xrt[:, 0], xrt[:, 1] * xrt[:, 2]), axis=-1)

    blade, plain = surface(CLARK["coeff"])
    _, s = blade.evaluate_arc_length(0.5)
    z = s[i_surface] / s[i_surface][-1]

    tangent = np.gradient(plain, axis=0)
    t0, t1 = tangent[:, 0], tangent[:, 1]
    normal = np.stack((-t1, t0), axis=-1) / np.hypot(t0, t1)[:, None]

    for k in range(1, order):
        coeff = [list(row) for row in CLARK["coeff"]]
        coeff[i_surface][k - 1] += 1e-3
        _, moved = surface(coeff)
        push = np.abs(np.sum((moved - plain) * normal, axis=-1))
        z_peak = z[np.argmax(push)]
        m_ctl = blade.evaluate_m_of_s(0.5, design().s_ctl[k])
        z_ctl = np.interp(m_ctl, m, z)
        assert abs(z_peak - z_ctl) < 0.05


def test_each_spline_coefficient_acts_where_it_is_sampled():
    """And only near there: far fewer points move than on the Bernstein curve."""
    s = np.linspace(0.0, 1.0, 2001)
    reach = {}
    for spline in (False, True):
        plain = design(coeff=SIX, spline=spline)
        reach[spline] = []
        for k in range(1, plain.order):
            c = plain.tau_coeff.copy()
            c[0, k] += 1e-3
            push = plain.with_tau_coeff(c).thick_both(s)[0] - plain.thick_both(s)[0]
            assert np.all(push > -1e-12)
            assert abs(s[np.argmax(push)] - plain.s_ctl[k]) < 2e-3
            reach[spline].append(np.mean(push > 0.05 * push.max()))
    assert np.mean(reach[True]) < 0.75 * np.mean(reach[False])


def test_a_spline_keeps_the_nose_and_the_wedge():
    """The ends mean what they do on the Bernstein curve."""
    ends = np.array([0.0, 1.0])
    spline, bernstein = (design(coeff=SIX, spline=on) for on in (True, False))
    np.testing.assert_allclose(spline._tau(ends), bernstein._tau(ends), atol=1e-14)
    np.testing.assert_allclose(
        spline.tau_coeff[:, [0, -1]], bernstein.tau_coeff[:, [0, -1]], atol=1e-14
    )


def test_a_spline_round_trips():
    thickness = design(coeff=SIX, spline=True)
    assert ClarkThickness.from_dict(thickness.to_dict()) == thickness
    back = thickness.with_tau_coeff(thickness.tau_coeff)
    assert back.spline
    np.testing.assert_allclose(back.coeff, thickness.coeff, atol=1e-14)


def test_a_spline_scales_as_a_length():
    """At a fixed nose length, twice the size is twice the thickness."""
    thickness = design(coeff=SIX, spline=True)
    s = np.array([0.3, 0.6])
    c = thickness.scaled(2.0).tau_coeff - design(
        coeff=np.zeros((2, 5)).tolist(), spline=True
    ).scaled(2.0).tau_coeff
    np.testing.assert_allclose(c[:, 1:-1], 2.0 * np.array(SIX), atol=1e-14)
    assert np.all(np.isfinite(thickness.scaled(2.0).thick_both(s)))


def test_a_spline_needs_two_coefficients():
    with pytest.raises(ValueError, match="at least two"):
        design(coeff=[[0.1], [0.1]], spline=True)


def test_a_clark_blade_meshes():
    """The mesher reads surfaces, and never asked for a symmetric section."""
    config = build(blades=blades(), mesh=MESH)
    grid = config.mesh.mesh(config.design())

    assert len(grid) > 0
    assert all(np.all(np.isfinite(block.xrt)) for block in grid)


#
# SHAPE SPACE COEFFICIENTS
#
# The interior perturbation and the two endpoint values are one Bernstein
# curve written three ways round, which is the form an iterator drives: in it
# every coefficient does the same kind of thing, so one sensitivity sign
# covers all of them.
#


def test_the_order_is_the_length_of_a_coefficient_row():
    """Not declared, so there is no second place for it to disagree."""
    assert design(coeff=((0.1, 0.2), (0.3, 0.4))).order == 3
    assert design(coeff=((0.1, 0.2, 0.3), (0.4, 0.5, 0.6))).order == 4


def test_control_points_come_from_the_shared_basis():
    """One array for both surfaces, which carry the same number of coefficients."""
    thickness = design()
    np.testing.assert_allclose(thickness.s_ctl, shapespace.control_m(thickness.order))
    assert thickness.s_ctl.shape == (thickness.order + 1,)


def test_the_end_coefficients_are_the_nose_and_the_wedge():
    """The two ends are not special cases of the curve; they *are* its ends."""
    c = design().tau_coeff

    assert c.shape == (2, design().order + 1)
    for row in c:
        assert row[0] == pytest.approx(shapespace.tau_LE(CLARK["R_LE"]))
        assert row[-1] == pytest.approx(
            shapespace.tau_TE(CLARK["t_TE"], CLARK["tanwedge"])
        )


def test_zero_perturbation_is_the_straight_line():
    """What `coeff` is a perturbation *of*, made explicit."""
    thickness = design(coeff=((0.0, 0.0), (0.0, 0.0)))
    line = np.linspace(
        shapespace.tau_LE(CLARK["R_LE"]),
        shapespace.tau_TE(CLARK["t_TE"], CLARK["tanwedge"]),
        thickness.order + 1,
    )

    for row in thickness.tau_coeff:
        np.testing.assert_allclose(row, line, atol=1e-15)


def test_coefficients_evaluate_the_same_curve():
    """The two forms are one polynomial, so they had better agree everywhere.

    `tau` builds it as a line plus a pinned perturbation; this reads it as a
    single Bernstein curve. If those disagreed, an iterator moving coefficients
    would be shaping a different aerofoil from the one that gets meshed.
    """
    thickness = design()
    for row, side in zip(thickness.tau_coeff, thickness._tau(M)):
        np.testing.assert_allclose(
            shapespace.evaluate_bernstein(row, M), side, atol=1e-14
        )


def test_coefficients_round_trip_through_the_fields():
    thickness = design()
    back = thickness.with_tau_coeff(thickness.tau_coeff)

    assert back.R_LE == pytest.approx(thickness.R_LE)
    assert back.tanwedge == pytest.approx(thickness.tanwedge)
    np.testing.assert_allclose(back.coeff, thickness.coeff, atol=1e-15)


def test_the_fields_round_trip_through_the_coefficients():
    """The other way round, which is the direction an iterator writes in."""
    thickness = design()
    c = thickness.tau_coeff.copy()
    c[:, 0] += 0.03
    c[0, 1] -= 0.10
    c[:, -1] += 0.05

    np.testing.assert_allclose(thickness.with_tau_coeff(c).tau_coeff, c, atol=1e-14)


def test_writing_coefficients_gives_back_plain_numbers():
    """A Node is written to a config file, and numpy scalars do not survive that."""
    back = design().with_tau_coeff(design().tau_coeff)

    assert isinstance(back.R_LE, float)
    assert isinstance(back.tanwedge, float)
    assert all(isinstance(value, float) for row in back.coeff for value in row)


def test_moving_the_nose_leaves_the_interior_where_it_was():
    """The trap this method exists to absorb.

    `R_LE` sets one end of the straight line the perturbation is measured
    from, so moving it moves the line under the whole curve. A caller holding
    the fields and setting `R_LE` alone would drag every interior coefficient
    along behind the nose without meaning to; moving `c[0]` here changes the
    nose and nothing else.
    """
    thickness = design()
    c = thickness.tau_coeff.copy()
    c[:, 0] += 0.07

    moved = thickness.with_tau_coeff(c).tau_coeff

    assert moved[0][0] == pytest.approx(thickness.tau_coeff[0][0] + 0.07)
    np.testing.assert_allclose(moved[:, 1:], thickness.tau_coeff[:, 1:], atol=1e-14)


def test_the_two_surfaces_have_to_agree_at_the_nose():
    """One nose radius is what this class cannot do without.

    A caller who has broken it is asking for a section this cannot represent,
    so it says so rather than quietly taking the first row and discarding the
    other. The trailing edge is the opposite case --- see below.
    """
    thickness = design()
    c = thickness.tau_coeff.copy()
    c[1, 0] += 0.1

    with pytest.raises(ValueError, match="share one leading edge"):
        thickness.with_tau_coeff(c)


def test_coefficients_have_to_be_shaped_like_the_curve():
    with pytest.raises(ValueError, match="takes coefficients of shape"):
        design().with_tau_coeff(np.zeros((2, 7)))


#
# IMPELLER
#

IMPELLER = {"type": "impeller", "t_max": 0.04}
"""The paper's shape: a 4:1 nose, flat to 60 per cent, 35 per cent at the TE."""


def impeller(**kwargs):
    return Impeller.from_dict({**IMPELLER, **kwargs})


def test_impeller_is_flat_between_the_nose_and_the_taper():
    thickness = impeller()
    m = np.linspace(thickness.s_nose, thickness.s_taper, 50)
    np.testing.assert_allclose(thickness.thick(m), 0.02, rtol=1e-14)


def test_impeller_trailing_edge_is_its_ratio_of_the_maximum():
    thickness = impeller()
    assert thickness.thick(1.0) == pytest.approx(0.5 * 0.35 * 0.04, rel=1e-14)
    assert thickness.t_TE == pytest.approx(0.35 * 0.04)


def test_impeller_nose_is_as_long_and_as_round_as_its_ellipse():
    """The nose ends at ellipse_ratio half-thicknesses, and its leading edge
    radius is the ellipse's, half-thickness squared over length."""
    thickness = impeller()
    assert thickness.s_nose == pytest.approx(4.0 * 0.02)
    m = np.array([1e-8, 1e-7])
    R = thickness.thick(m) ** 2 / (2.0 * m)
    np.testing.assert_allclose(R, 0.02**2 / 0.08, rtol=1e-5)
    assert thickness.R_LE == pytest.approx(0.02**2 / 0.08)


def test_impeller_nose_meets_the_flat_with_no_step_in_curvature():
    """Just inside the join the nose is all but flat, where an ellipse would
    still curve at half-thickness over length squared."""
    thickness = impeller()
    dm = 1e-4
    t = thickness.thick(thickness.s_nose + dm * np.array([-3.0, -2.0, -1.0]))
    curvature = abs(t[0] - 2.0 * t[1] + t[2]) / dm**2
    assert curvature < 0.02 * 0.02 / thickness.s_nose**2


def test_impeller_thickens_then_thins_monotonically():
    thickness = impeller()
    t = thickness.thick(M)
    front = M <= thickness.s_taper
    assert np.all(np.diff(t[front]) >= 0.0)
    assert np.all(np.diff(t[~front]) <= 0.0)


def test_impeller_scalar_in_scalar_out():
    assert isinstance(impeller().thick(0.5), float)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"t_max": 0.0},
        {"TE_ratio": 0.0},
        {"TE_ratio": 1.5},
        {"s_taper": 1.0},
        {"t_max": 0.4},  # a nose of 0.8 runs past the taper
    ],
)
def test_impeller_refuses_impossible_shapes(kwargs):
    with pytest.raises(ValueError):
        impeller(**kwargs)


def test_impeller_round_trips_through_a_config_dict():
    thickness = ThicknessDesign.from_dict(dict(IMPELLER))
    assert isinstance(thickness, Impeller)
    assert ThicknessDesign.from_dict(thickness.to_dict()) == thickness


@pytest.mark.parametrize("round_TE", [False, True])
def test_an_impeller_blade_is_shaped_and_meshes(round_TE):
    row = blade()
    for section in row["sections"]:
        section["thickness"] = {**IMPELLER, "round_TE": round_TE}
    config = build(blades=[row, blade()], **({} if round_TE else {"mesh": MESH}))
    machine = config.design()
    for spf in SPF:
        for surface in machine.rows[0].blade.evaluate_section(spf):
            assert np.all(np.isfinite(surface))
    if not round_TE:
        grid = config.mesh.mesh(machine)
        assert all(np.all(np.isfinite(block.xrt)) for block in grid)
