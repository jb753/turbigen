"""Tests for blade design.

The blade is the stage that most needed the config/result split, because the
package this replaces reaches its geometry by mutating the designer three times
over: a stream surface and a thickness scale are written onto it, the recamber
angles are overwritten in place with metal angles, and an ``is_recambered``
flag is toggled on and off by post-processors. So besides the geometry, these
check that none of that state exists any more.
"""

import dataclasses
import pickle

import ember.util
import numpy as np
import pytest
import scipy.integrate
import scipy.interpolate
import turbigen_ref.annulus
import turbigen_ref.blade

import turbigen.blade
from turbigen import Config, ThicknessDesign
from turbigen.blade import (
    Blade,
    BladeDesign,
    DiffusionFactor,
    FixedCount,
    ReferenceLength,
    Row,
    SectionDesign,
)
from turbigen.camber import CircularArc, IntrinsicCamber, Quadratic
from turbigen.thickness import Taylor
from turbigen._util import to_xrrt
from turbigen.blade import _interpolate


def _free_vortex(mean_line_row, spf, n=-1.0):
    """Relative flow angle at inlet and outlet for a power-law swirl and
    uniform meridional velocity, written out independently of the code."""
    ml = mean_line_row
    r = ml.r_hub * (1.0 - spf) + ml.r_cas * spf
    Vt = ml.Vt * (r / ml.r) ** n
    return np.degrees(np.arctan((Vt - ml.Omega * r) / ml.Vm))


FLUID = {"type": "perfect", "cp": 1005.0, "gamma": 1.4, "mu": 1.8e-5}
MEAN_LINE = {
    "type": "axial_turbine",
    "psi": 1.6,
    "phi2": 0.8,
    "Ma2": 0.9,
    "fac_Ma3_rel": 0.8,
    "mdot": 10.0,
    "Ys": [0.05, 0.05],
    "r_rms": 0.3,
}
ANNULUS = {
    "type": "fixed_axial_chord",
    "cx_row": [0.04, 0.04],
    "cx_gap": [0.06, 0.02, 0.08],
    # Through every station, as the tests here take it to be
    "merge_weight": 0.0,
}
SPF = (0.2, 0.5, 0.8)
CAMBER = {"type": "quadratic", "aft_loading": 0.0}
THICKNESS = {
    "type": "taylor",
    "R_LE": 0.04,
    "t_max": 0.24,
    "s_tmax": 0.35,
    "kappa_max": 0.0,
    "t_TE": 0.02,
    "tanwedge": 0.25,
}


def blade(dchi_LE=-8.0, dchi_TE=0.0, section=None, **kwargs):
    """A three-section blade, with the design overridden as asked.

    `section` is merged into every section, for the fields that are the
    section's rather than the blade's; `kwargs` go on the blade itself.
    """
    return {
        "sections": [
            {
                "spf": spf,
                "dchi_LE": dchi_LE,
                "dchi_TE": dchi_TE,
                "camber": CAMBER,
                "thickness": THICKNESS,
                **(section or {}),
            }
            for spf in SPF
        ],
        "count": {"type": "Co", "Co": 0.6},
        **kwargs,
    }


def build(blades=None, **kwargs):
    """A two-row config carrying blades, unless told otherwise."""
    if blades is None:
        blades = [blade(), blade(dchi_LE=2.0)]
    return Config.from_dict(
        {
            "fluid": FLUID,
            "mean_line": MEAN_LINE,
            "annulus": ANNULUS,
            "blades": blades,
            **kwargs,
        }
    )


@pytest.fixture
def machine():
    return build().design()


BLENDED = {**THICKNESS, "blend_circum": True}
"""The default thickness with the pressure-side blend on."""


@pytest.fixture
def machine_blended():
    """The same machine with the pressure-side blend on."""
    return build(
        blades=[
            blade(section={"thickness": BLENDED}),
            blade(dchi_LE=2.0, section={"thickness": BLENDED}),
        ]
    ).design()


class OldRow:
    """The old package's mean-line interface, over a turbigen mean line.

    The two mean lines name the root-mean-square radius differently, `r_rms`
    against `r`, so comparing against the old blade code needs this much of a
    shim and no more.
    """

    def __init__(self, mean_line_row):
        ml = mean_line_row
        self.r_hub = np.asarray(ml.r_hub, dtype=float)
        self.r_cas = np.asarray(ml.r_cas, dtype=float)
        self.r_rms = np.asarray(ml.r, dtype=float)
        self.Vt = np.asarray(ml.Vt, dtype=float)
        self.Vm = np.asarray(ml.Vm, dtype=float)
        self.Omega = np.asarray(ml.Omega, dtype=float)
        self.Alpha = np.asarray(ml.Alpha, dtype=float)
        self.Alpha_rel = np.asarray(ml.Alpha_rel, dtype=float)
        self.Am = np.asarray(ml.Am, dtype=float)
        self.V_rel = np.asarray(ml.V_rel, dtype=float)
        self.Vt_rel = np.asarray(ml.Vt_rel, dtype=float)


def old_blade(machine, i_row, dchi_LE=-8.0, dchi_TE=0.0):
    """The same blade, built and recambered through the old package."""
    flat = machine.mean_line.flat
    cx_row = np.array(ANNULUS["cx_row"])
    cx_gap = np.array(ANNULUS["cx_gap"])
    annulus = turbigen_ref.annulus.MergedFixedAxialChord(
        {"cx_row": cx_row, "cx_gap": cx_gap}
    )
    annulus.forward(
        np.asarray(flat.r_mid, dtype=float),
        np.asarray(flat.span, dtype=float),
        np.asarray(flat.Beta, dtype=float),
        cx_row=cx_row,
        cx_gap=cx_gap,
        merge_weight=0.0,
    )

    designer = turbigen_ref.blade.BladeDesigner(
        spf=np.array(SPF),
        camber=np.tile([dchi_LE, dchi_TE, CAMBER["aft_loading"]], (len(SPF), 1)),
        thick=np.tile(
            [
                # The old package's `t_max` is the thickness of one side, and
                # its `m_tmax` is in the place of `s_tmax`
                THICKNESS[key] / (2.0 if key == "t_max" else 1.0)
                for key in ("R_LE", "t_max", "s_tmax", "kappa_max", "t_TE", "tanwedge")
            ],
            (len(SPF), 1),
        ),
        camber_type="quadratic",
        thick_type="taylor",
    )
    designer.set_streamsurface(annulus.xr_row(i_row))
    designer.apply_recamber(OldRow(machine.mean_line[:, i_row]))
    return designer


#
# THE STAGE INTERFACE
#


def test_design_returns_a_machine_holding_every_stage(machine):
    assert len(machine.rows) == machine.mean_line.n_row
    assert all(isinstance(r, Row) for r in machine.rows)
    assert all(isinstance(r.blade, Blade) for r in machine.rows)


def test_a_config_without_blades_designs_the_annulus_alone():
    config = Config.from_dict(
        {"fluid": FLUID, "mean_line": MEAN_LINE, "annulus": ANNULUS}
    )

    machine = config.design()

    assert machine.rows == ()
    assert machine.annulus is not None


def test_the_design_stores_nothing_on_itself(machine):
    """No stream surface, no thickness scale, no recambered flag.

    All three are attributes the old designer grows during a design, which is
    what makes it unable to hold more than one.
    """
    config = build()
    before = dataclasses.asdict(config.blades[0])

    config.design()

    assert dataclasses.asdict(config.blades[0]) == before
    for name in ("streamsurface", "_thick_scale", "is_recambered"):
        assert not hasattr(config.blades[0], name)


def test_designing_twice_gives_two_independent_blades():
    config = build()
    mean_line = config.design().mean_line
    annulus = config.annulus.design(mean_line)

    first = config.blades[0].design(mean_line[:, 0], annulus.extract_row(0))
    second = config.blades[0].design(mean_line[:, 0], annulus.extract_row(0))

    assert first is not second
    np.testing.assert_allclose(
        first.blade.evaluate_chi(0.5), second.blade.evaluate_chi(0.5)
    )


def test_wrong_number_of_blades_is_rejected():
    with pytest.raises(ValueError, match="one blade per row"):
        build(blades=[blade()]).design()


def test_blades_without_an_annulus_are_rejected():
    config = Config.from_dict(
        {"fluid": FLUID, "mean_line": MEAN_LINE, "blades": [blade(), blade()]}
    )

    with pytest.raises(ValueError, match="need an annulus"):
        config.design()


#
# GEOMETRY
#


def test_recamber_is_measured_from_the_local_flow_angle(machine):
    """Metal angle is flow angle plus recamber, resolved once at design time."""
    mean_line = machine.mean_line[:, 0]
    chi = machine.rows[0].blade.evaluate_chi(0.5)

    # At mid-span of a free vortex the radius is not the rms radius, so this
    # is only approximately the mean-line angle, but it is much closer to it
    # than the eight degrees of recamber.
    np.testing.assert_allclose(chi[0] - (-8.0), mean_line.Alpha_rel[0], atol=1.0)
    np.testing.assert_allclose(chi[1], mean_line.Alpha_rel[1], atol=1.0)


def test_metal_angles_over_ninety_degrees_are_rejected():
    with pytest.raises(ValueError, match="over 90 degrees"):
        build(blades=[blade(dchi_LE=120.0), blade()]).design()


def test_sections_are_stacked_at_the_stacking_point():
    """Every section passes through theta=0 at m_stack, by definition."""
    machine = build(blades=[blade(m_stack=0.25), blade()]).design()

    m = turbigen.blade.Blade.M_EVAL
    for spf in (0.0, 0.5, 1.0):
        xrtu, xrtl = machine.rows[0].blade.evaluate_section(spf)
        theta_camber = 0.5 * (xrtu[:, 2] + xrtl[:, 2])
        assert abs(np.interp(0.25, m, theta_camber)) < 1e-3


def test_a_single_section_blade_still_follows_the_vortex():
    """One section is one recamber, not one metal angle.

    The recamber is measured off the local flow angle, and on a rotor that
    angle swings tens of degrees from hub to tip. A blade defined by a single
    section therefore varies over the span like the vortex distribution does,
    with its one recamber added everywhere.
    """
    config = build(
        blades=[
            {
                "sections": [
                    {
                        "spf": 0.5,
                        "dchi_LE": -8.0,
                        "dchi_TE": 0.0,
                        "camber": CAMBER,
                        "thickness": THICKNESS,
                    }
                ],
                "count": {"type": "Nb", "Nb": 40},
            },
            blade(),
        ]
    )

    machine = config.design()
    bld = machine.rows[0].blade

    dchi = np.array([-8.0, 0.0])
    for spf in (0.0, 0.5, 1.0):
        Alpha_rel = _free_vortex(machine.mean_line[:, 0], spf)
        np.testing.assert_allclose(bld.evaluate_chi(spf), Alpha_rel + dchi, atol=1e-12)

    # A stator turns less over the span than a rotor, so the row that has to
    # move is the one whose flow angle carries the blade speed.
    rotor = machine.rows[1].blade
    assert abs(rotor.evaluate_chi(1.0)[0] - rotor.evaluate_chi(0.0)[0]) > 10.0


def test_sections_of_different_design_cannot_be_interpolated():
    """There is no meaning to blending one camber shape into another."""
    sections = (
        SectionDesign(
            spf=0.0,
            dchi_LE=0.0,
            dchi_TE=0.0,
            camber=Quadratic(aft_loading=0.0),
            thickness=Taylor(**{k: v for k, v in THICKNESS.items() if k != "type"}),
        ),
        SectionDesign(
            spf=1.0,
            dchi_LE=0.0,
            dchi_TE=0.0,
            camber=OtherCamber(),
            thickness=Taylor(**{k: v for k, v in THICKNESS.items() if k != "type"}),
        ),
    )
    with pytest.raises(ValueError, match="same design"):
        dataclasses.replace(build().blades[0], sections=sections)


class OtherCamber(Quadratic):
    """A second camber shape, to check that mixing them is refused."""

    type = "other_for_testing"


class TwoRowThickness(ThicknessDesign):
    """A thickness carrying a row of coefficients per surface.

    What a distribution free to differ side to side looks like to the
    interpolation: one field holding a row per surface, rather than a field
    per surface. No `type`, so it is never selectable from a config file --
    this is here to be interpolated and nothing else.
    """

    coeff: tuple[tuple[float, ...], ...]
    R_LE: float = 0.02

    def thick(self, m):
        del m
        raise NotImplementedError


def test_a_parameter_of_rows_interpolates_element_by_element():
    """A field holding a row per surface blends like any other.

    Element by element, and back into the shape it was declared with -- a
    two-sided thickness is one field of two rows, so the interpolation has to
    carry a shape rather than a length.
    """
    ends = [
        TwoRowThickness(coeff=((0.0, 0.0), (1.0, 3.0))),
        TwoRowThickness(coeff=((2.0, 4.0), (3.0, 5.0))),
    ]

    middle = _interpolate(ends, np.array([0.0, 1.0]), 0.5, "const")
    assert middle.coeff == ((1.0, 2.0), (2.0, 4.0))

    # Held at the nearest end section beyond them, as every other parameter is.
    beyond = _interpolate(ends, np.array([0.0, 1.0]), 2.0, "const")
    assert beyond.coeff == ((2.0, 4.0), (3.0, 5.0))
    below = _interpolate(ends, np.array([0.0, 1.0]), -1.0, "const")
    assert below.coeff == ((0.0, 0.0), (1.0, 3.0))


def test_an_interpolated_parameter_comes_back_as_tuples():
    """Tuples, not arrays: a Node holds its sequences that way to stay hashable."""
    ends = [
        TwoRowThickness(coeff=((0.0, 0.0), (1.0, 3.0))),
        TwoRowThickness(coeff=((2.0, 4.0), (3.0, 5.0))),
    ]

    middle = _interpolate(ends, np.array([0.0, 1.0]), 0.5, "const")
    assert isinstance(middle.coeff, tuple)
    assert all(isinstance(row, tuple) for row in middle.coeff)
    assert all(isinstance(value, float) for row in middle.coeff for value in row)
    hash(middle)


def test_parameters_of_different_shape_cannot_be_interpolated():
    """Two rows against three is a different design, not a blendable one."""
    ends = [
        TwoRowThickness(coeff=((0.0, 0.0), (1.0, 3.0))),
        TwoRowThickness(coeff=((2.0, 4.0, 6.0), (3.0, 5.0, 7.0))),
    ]

    with pytest.raises(ValueError, match="same shape"):
        _interpolate(ends, np.array([0.0, 1.0]), 0.5, "const")


def _intrinsic(coeff):
    return {"type": "intrinsic", "order": len(coeff) + 1, "coeff": list(coeff)}


def test_a_single_intrinsic_section_builds_and_evaluates():
    """A blade with an intrinsic camber line lays out like any other."""
    config = build(
        blades=[
            blade(section={"camber": _intrinsic((3.0, -2.0, 1.0))}),
            blade(dchi_LE=2.0),
        ]
    )
    bld = config.design().rows[0].blade
    for spf in (0.0, 0.5, 1.0):
        surfaces = bld.evaluate_section(spf)
        assert all(np.all(np.isfinite(surface)) for surface in surfaces)


def test_intrinsic_sections_interpolate_spanwise():
    """Two intrinsic sections blend their coefficients to a valid one between."""
    sections = [
        {
            "spf": spf,
            "dchi_LE": -8.0,
            "dchi_TE": 0.0,
            "camber": _intrinsic(coeff),
            "thickness": THICKNESS,
        }
        for spf, coeff in ((0.0, (4.0, -2.0, 0.0)), (1.0, (0.0, 2.0, 4.0)))
    ]
    config = build(
        blades=[
            {"sections": sections, "count": {"type": "Co", "Co": 0.6}},
            blade(dchi_LE=2.0),
        ]
    )
    bld = config.design().rows[0].blade

    middle = bld._interpolators[0](0.5)
    assert type(middle).type == "intrinsic"
    assert middle.coeff == pytest.approx((2.0, 0.0, 2.0))
    surfaces = bld.evaluate_section(0.5)
    assert all(np.all(np.isfinite(surface)) for surface in surfaces)


#
# BLADE NUMBER AND TIP GAP
#


def test_fixed_count_returns_what_it_was_given():
    config = build(blades=[blade(count={"type": "Nb", "Nb": 37}), blade()])
    assert isinstance(config.blades[0].count, FixedCount)

    assert config.design().rows[0].n_blade == 37


@pytest.mark.parametrize("Nb", [0, -3])
def test_a_row_of_no_blades_is_rejected(Nb):
    with pytest.raises(ValueError, match="at least one blade"):
        FixedCount(Nb=Nb)


def test_diffusion_factor_count_delivers_the_factor_on_the_true_chord():
    """Lieblein's factor, worked back from the count, is the one asked for.

    The pitch is written against the blade's own true chord, recamber and
    all, so the only error left is that of rounding to a whole blade: the
    factor lands within the change one blade more or fewer would make.
    """
    count = {"type": "DFL", "DFL": 0.45}
    machine = build(
        blades=[blade(count=count), blade(dchi_LE=2.0, count=count)]
    ).design()

    for i_row in range(2):
        row = machine.rows[i_row]
        ml = machine.mean_line[:, i_row]
        V1, V2 = np.asarray(ml.V_rel, dtype=float).ravel()
        DVt = abs(float(np.diff(np.asarray(ml.Vt_rel, dtype=float).ravel())[0]))
        chord = row.blade.evaluate_true_chord(0.5)
        r_ref = float(np.mean(ml.r))

        def DF(n_blade, V1=V1, V2=V2, DVt=DVt, chord=chord, r_ref=r_ref):
            s_c = 2.0 * np.pi * r_ref / n_blade / chord
            return 1.0 - V2 / V1 + DVt / (2.0 * V1) * s_c

        one_blade = DF(row.n_blade - 1) - DF(row.n_blade)
        assert abs(DF(row.n_blade) - 0.45) <= one_blade


def test_true_chord_lies_between_the_meridional_and_camber_lengths(machine):
    bld = machine.rows[0].blade

    true = bld.evaluate_true_chord(0.5)

    assert bld.evaluate_chord(0.5) <= true <= bld.evaluate_camber_length(0.5)


def test_diffusion_factor_refuses_a_velocity_ratio_it_cannot_meet(machine):
    # A row that diffuses less than the requested factor asks for has no
    # pitch that delivers it, however many blades are fitted.
    mean_line_row = machine.mean_line[:, 0]
    V2_V1 = (mean_line_row.V_rel[1] / mean_line_row.V_rel[0]).item()
    count = DiffusionFactor(DFL=2.0 * (1.0 - V2_V1))

    with pytest.raises(ValueError, match="too low for a diffusion factor"):
        count.count(mean_line_row, machine.rows[0].blade)


@pytest.mark.parametrize("name", ReferenceLength._LENGTHS)
def test_each_tip_reference_gives_the_expected_gap(name):
    row = blade(tip=0.02, reference_length={"tip": name})
    machine = build(blades=[row, blade()]).design()
    span = np.asarray(machine.mean_line[:, 0].span, dtype=float)

    reference = {
        "chord_mid": machine.annulus.evaluate_chords(0.5)[1],
        "span_avg": span.mean(),
        "span_in": span[0],
        "span_out": span[1],
        "metre": 1.0,
    }[name]

    assert machine.rows[0].tip_gap == pytest.approx(0.02 * reference)


def test_no_tip_clearance_by_default(machine):
    assert machine.rows[0].tip_gap == 0.0


@pytest.mark.parametrize("field", ["thickness", "tip"])
def test_an_unknown_reference_length_is_rejected(field):
    with pytest.raises(ValueError, match=f"reference_length.{field}"):
        BladeDesign.from_dict(blade(reference_length={field: "chord_tip"}))


def test_a_negative_tip_clearance_is_rejected():
    with pytest.raises(ValueError, match="must not be negative"):
        BladeDesign.from_dict(blade(tip=-0.01))


def test_a_tip_clearance_of_the_whole_span_is_rejected():
    with pytest.raises(ValueError, match="leaves no blade"):
        build(blades=[blade(), blade(tip=1.0)]).design()


#
# SERIALISATION
#


def test_config_with_blades_round_trips():
    config = build()

    assert Config.from_dict(config.to_dict()) == config


def test_blade_defaults_are_written_out():
    data = build().to_dict()["blades"][0]

    assert "vortex_exponent" not in data
    assert data["m_stack"] == 0.5
    assert data["tip"] == 0.0
    assert data["reference_length"] == {"thickness": "chord_mid", "tip": "span_avg"}
    assert data["sections"][0]["camber"]["type"] == "quadratic"


def test_sections_must_increase_in_span_fraction():
    reversed_sections = blade()
    reversed_sections["sections"] = reversed_sections["sections"][::-1]

    with pytest.raises(ValueError, match="increasing span fraction"):
        BladeDesign.from_dict(reversed_sections)


def test_a_blade_needs_a_section():
    with pytest.raises(ValueError, match="at least one section"):
        BladeDesign.from_dict({"sections": [], "count": {"type": "Nb", "Nb": 1}})


#
# AGREEMENT WITH THE PACKAGE THIS REPLACES
#


@pytest.mark.parametrize("i_row, dchi_LE", [(0, -8.0), (1, 2.0)])
def test_matches_the_turbigen_implementation(machine, i_row, dchi_LE):
    """Metal angles agree with the old package.

    The surface coordinates, lengths, chord and so blade count no longer do:
    sections are laid out along their line in arc length, and thickness along
    the camber line's, which moves the overhang of the nose and trailing edge
    that the chord includes. See `test_sections_match_their_snapshot`.

    Compared at the section span fractions, which is everywhere the two are
    meant to agree. The old package resolves the metal angles onto the sections
    and interpolates *those*, so between and beyond them it interpolates the
    flow angle as well as the recamber; here the flow angle is evaluated where
    it is asked for, which is the whole point of `evaluate_chi`. The two are
    the same design and differ by a fifth of a degree at the endwalls.
    """
    old = old_blade(machine, i_row, dchi_LE=dchi_LE)
    new = machine.rows[i_row].blade

    for spf in SPF:
        np.testing.assert_allclose(new.evaluate_chi(spf), old.get_chi(spf), atol=1e-7)


@pytest.mark.parametrize("i_row", [0, 1])
def test_sections_match_their_snapshot(machine, i_row, snapshot):
    """The one test that exercises the whole blade at once.

    Camber, thickness, recamber, stacking and the stream surface all feed
    `evaluate_section`, so agreeing with the stored surfaces here is agreement
    everywhere. The machine of `test_matches_the_turbigen_implementation`,
    against stored output, since laying sections out in arc length moves them
    off the old package's.
    """
    blade = machine.rows[i_row].blade
    # Every second chordwise point, the cosine set of 1001, which keeps the
    # stored file small and still spans the edges and the whole chord between
    new = {
        # LAYOUT-REF: the snapshot is stored with coordinates first
        f"spf{spf}_{side}": np.moveaxis(surface[::2, :3], -1, 0)
        for spf in SPF
        for side, surface in zip(("upper", "lower"), blade.evaluate_section(spf))
    }
    for spf in SPF:
        new[f"spf{spf}_length"] = blade.evaluate_surface_length(spf)
    stored = snapshot(f"blade_sections_row{i_row}", **new)
    for key, value in new.items():
        np.testing.assert_allclose(
            value,
            stored[key],
            rtol=1e-12,
            atol=1e-7,
            err_msg=f"differs from the snapshot at {key}",
        )


#
# The curve the surfaces are hung off. What wants it today takes the mean of
# the two surfaces instead, which is the camber line only while both sides
# carry the same thickness as each other -- so these check `evaluate_camber`
# against the surfaces it produced, and record how far the mean is from it.
#


def _by_theta(surfaces):
    """Return a pair of surfaces with the higher-angle one first.

    This module orders its pair by surface; read off `theta` so that a test
    nesting the camber line between them need not assume which is which.
    """
    upper, lower = surfaces
    if upper[:, 2].mean() >= lower[:, 2].mean():
        return upper, lower
    return lower, upper


def _xrrt(xrt):
    """A section with its angle turned into a distance, for measuring with."""
    r = xrt[..., 1]
    return np.stack((xrt[..., 0], r, r * xrt[..., 2]), axis=-1)


def test_camber_line_lies_between_the_surfaces(machine):
    """Strictly inside the aerofoil, everywhere the aerofoil has thickness."""
    blade = machine.rows[0].blade
    m = turbigen.blade.Blade.M_EVAL
    for spf in SPF:
        xrt = blade.evaluate_camber(spf, m=m)
        xrtu, xrtl = _by_theta(blade.evaluate_section(spf))

        # The ends are excluded: the thickness vanishes at the nose, so there
        # the three curves meet rather than nest.
        assert np.all(xrt[1:-1, 2] > xrtl[1:-1, 2])
        assert np.all(xrt[1:-1, 2] < xrtu[1:-1, 2])


def _laid_out(blade, spf, m):
    """Each surface's offset from the camber line at `m` as laid out [m].

    The distribution the blade scaled to its camber line, evaluated at the
    camber line's arc length fraction there, times its length.
    """
    thickness = blade._at_spf(spf)[1]
    s = blade.evaluate_s(spf, m)
    length = blade.evaluate_camber_length(spf)
    return [length * t for t in thickness.thick_both(s)]


def test_camber_line_is_offset_by_the_thickness(machine):
    """Each surface stands off it by the thickness the section declares.

    Not exactly, and not claimed to be: the offset is applied normal to the
    camber line in the normalised meridional plane and then wrapped onto a
    radius, so an annulus that changes radius stretches it slightly. Within a
    thousandth of chord against a thickness a hundred times that.

    With the pressure-side blend off, as by default. Sharing a thickness
    between two directions that are not at right angles puts the surface less
    than that thickness from the camber line, so the blend is a statement
    about where the thickness goes, not about this distance.
    """
    blade = machine.rows[0].blade
    m = turbigen.blade.Blade.M_EVAL
    for spf in SPF:
        xrt = blade.evaluate_camber(spf, m=m)
        surfaces = blade.evaluate_section(spf)
        chord = ember.util.arc_length(xrt[:, :2])

        for surface, expected in zip(surfaces, _laid_out(blade, spf, m)):
            offset = ember.util.vecnorm(_xrrt(surface) - _xrrt(xrt))
            np.testing.assert_allclose(offset, expected, atol=2e-3 * chord)


def test_camber_line_is_equidistant_from_a_symmetric_section(machine):
    """The two surfaces stand off it equally, carrying equal thickness.

    Which is what makes it the *camber* line rather than any other curve
    drawn down the middle of the aerofoil. With the pressure-side blend off,
    as by default, for the reason `test_camber_line_is_offset_by_the_thickness`
    gives.
    """
    blade = machine.rows[0].blade
    m = turbigen.blade.Blade.M_EVAL
    for spf in SPF:
        xrt = blade.evaluate_camber(spf, m=m)
        xrtu, xrtl = blade.evaluate_section(spf)
        chord = ember.util.arc_length(xrt[:, :2])

        upper = ember.util.vecnorm(_xrrt(xrtu) - _xrrt(xrt))
        lower = ember.util.vecnorm(_xrrt(xrtl) - _xrrt(xrt))
        assert np.max(np.abs(upper - lower)) < 1e-3 * chord


def test_camber_line_stops_short_of_the_aerofoil(machine):
    """It is shorter than the blade, the thickness overhanging both ends.

    The one property that stops the camber line being read as a leading- to
    trailing-edge curve: `m=0` on it is behind the nose, not at it.
    """
    blade = machine.rows[0].blade
    for spf in SPF:
        xrt = blade.evaluate_camber(spf)
        xrtu, xrtl = blade.evaluate_section(spf)

        x_LE = min(xrtu[:, 0].min(), xrtl[:, 0].min())
        x_TE = max(xrtu[:, 0].max(), xrtl[:, 0].max())
        assert x_LE < xrt[0, 0] < xrt[-1, 0] < x_TE


def test_camber_line_leaves_at_the_metal_angles(machine):
    """Its direction at each end is the metal angle there.

    A direction check, not an identity: the angle is set against a meridional
    distance taken at midspan, and read back here against the true arc length
    of the curve at the span asked for.
    """
    blade = machine.rows[0].blade
    for spf in SPF:
        xrt = blade.evaluate_camber(spf)
        s = ember.util.cum_arc_length(xrt[:, :2])
        rt = xrt[:, 1] * xrt[:, 2]
        chi = np.degrees(np.arctan(np.gradient(rt, s)))

        np.testing.assert_allclose((chi[0], chi[-1]), blade.evaluate_chi(spf), atol=0.5)


def test_camber_line_is_near_the_mean_of_the_surfaces(machine_blended):
    """How good the approximation that everything else makes today is.

    **The mean of the two surfaces is not the camber line.** It was within a
    thousandth of chord when both surfaces were offset perpendicular, and it
    is three and a half hundredths of chord with the pressure-side blend,
    because only the pressure surface puts thickness on circumferentially and
    nothing on the suction side moves to cancel it.

    Which matters outside this file. `turbigen.post` draws its meridional
    camber line as the mean of the two surfaces, and now carries that error;
    anything else that wants the curve the surfaces were hung off should ask
    `evaluate_camber` for it rather than take a mean.
    """
    blade = machine_blended.rows[0].blade
    m = turbigen.blade.Blade.M_EVAL
    for spf in SPF:
        xrt = blade.evaluate_camber(spf, m=m)
        mean = np.mean(blade.evaluate_section(spf), axis=0)
        chord = ember.util.arc_length(xrt[:, :2])

        assert np.max(ember.util.vecnorm(_xrrt(mean) - _xrrt(xrt))) < 5e-2 * chord


def test_camber_line_is_where_it_is_whatever_is_asked(machine):
    """At the section's own chordwise points with no `m`; at any `m` the same
    curve, exactly at those points and interpolated between them, however few
    are asked for at once."""
    blade = machine.rows[0].blade
    xrt = blade.evaluate_camber(0.5)
    assert xrt.shape == (turbigen.blade.Blade.M_EVAL.size, 3)

    m = turbigen.blade.Blade.M_EVAL
    own = [0, 500, -1]
    np.testing.assert_array_equal(blade.evaluate_camber(0.5, m=m[own]), xrt[own])
    one = blade.evaluate_camber(0.5, m=[0.37])[0]
    three = blade.evaluate_camber(0.5, m=[0.0, 0.37, 1.0])
    np.testing.assert_array_equal(one, three[1])
    np.testing.assert_allclose(
        one, [np.interp(0.37, m, row) for row in np.moveaxis(xrt, -1, 0)]
    )
    assert blade.evaluate_camber(0.5, m=np.linspace(0.0, 1.0, 101)).shape == (101, 3)


def test_camber_line_is_stacked_at_the_stacking_point():
    """It passes through theta=0 at m_stack, as the sections do."""
    machine = build(blades=[blade(m_stack=0.25), blade()]).design()

    m = np.linspace(0.0, 1.0, 101)
    for spf in (0.0, 0.5, 1.0):
        xrt = machine.rows[0].blade.evaluate_camber(spf, m=m)
        assert abs(np.interp(0.25, m, xrt[:, 2])) < 1e-3


def test_camber_line_is_rotated_by_dtheta():
    """The whole blade turns, camber line included."""
    offset = 0.1
    plain = build().design().rows[0].blade
    rotated = (
        build(blades=[blade(section={"dtheta": offset}), blade()])
        .design()
        .rows[0]
        .blade
    )

    for spf in (0.0, 1.0):
        turned = rotated.evaluate_camber(spf)
        still = plain.evaluate_camber(spf)
        np.testing.assert_allclose(turned[:, :2], still[:, :2], atol=1e-12)
        np.testing.assert_allclose(turned[:, 2] - still[:, 2], offset, atol=1e-9)


#
# THICKNESS THAT DIFFERS SIDE TO SIDE
#
# A distribution answers with a half-thickness per surface, so the two are
# offset from the camber line independently rather than one being the other
# reflected in it.
#


class LopsidedThickness(ThicknessDesign):
    """A thickness several times heavier on one surface than the other.

    Closing at both ends like a real distribution, so the aerofoil it makes
    is one a blade could have; deliberately far from symmetric, so that a
    surface offset by the wrong side's thickness could not pass. No `type`,
    so it is never selectable from a config file.
    """

    t_upper: float = 0.10
    t_lower: float = 0.02

    def thick_both(self, m):
        m = np.asarray(m, dtype=float)
        close = np.sqrt(m) * (1.0 - m)
        return self.t_upper * close, self.t_lower * close

    def scaled(self, factor):
        return dataclasses.replace(
            self, t_upper=self.t_upper * factor, t_lower=self.t_lower * factor
        )


def _lopsided(machine, i_row=0):
    """Return the row's blade with its thickness swapped for a lopsided one."""
    blade = machine.rows[i_row].blade
    return dataclasses.replace(
        blade, thicknesses=(LopsidedThickness(),) * blade.n_section
    )


def test_a_symmetric_thickness_answers_with_the_same_number_twice():
    """A distribution that says nothing about sides is the same both sides."""
    thickness = Taylor(**{k: v for k, v in THICKNESS.items() if k != "type"})

    m = ember.util.cosine_cluster(101, dtype=np.float64)
    upper, lower = thickness.thick_both(m)
    np.testing.assert_array_equal(upper, thickness.thick(m))
    np.testing.assert_array_equal(lower, thickness.thick(m))


def test_a_taylor_thickness_carries_the_trailing_edge_ramp():
    """Half the trailing edge at `m = 1`, and nothing else left there."""
    thickness = Taylor(**{k: v for k, v in THICKNESS.items() if k != "type"})
    m = np.linspace(0.0, 1.0, 101)

    np.testing.assert_allclose(thickness.ramp_TE(m), m * THICKNESS["t_TE"] / 2.0)
    rest = thickness.thick(1.0) - thickness.ramp_TE(1.0)
    assert rest == pytest.approx(0.0, abs=1e-15)


def test_each_surface_is_offset_by_its_own_thickness(machine):
    """The point of the pair: the two sides need not agree.

    Measured against the blade's own camber line rather than the mean of the
    surfaces, which on a section like this is not the camber line at all --
    which is why `evaluate_camber` had to exist first.
    """
    blade = _lopsided(machine)
    m = turbigen.blade.Blade.M_EVAL

    for spf in SPF:
        xrt = blade.evaluate_camber(spf, m=m)
        surfaces = blade.evaluate_section(spf)
        chord = ember.util.arc_length(xrt[:, :2])

        for surface, expected in zip(surfaces, _laid_out(blade, spf, m)):
            offset = ember.util.vecnorm(_xrrt(surface) - _xrrt(xrt))
            np.testing.assert_allclose(offset, expected, atol=2e-3 * chord)


def test_the_thicker_side_stands_further_off(machine):
    """Which surface got which thickness, stated the crude way.

    The offsets above could both be right and still be swapped, if the two
    sides happened to be measured symmetrically; this cannot pass that way.
    """
    blade = _lopsided(machine)
    m = turbigen.blade.Blade.M_EVAL

    xrt = blade.evaluate_camber(0.5, m=m)
    xrtu, xrtl = blade.evaluate_section(0.5)

    upper = ember.util.vecnorm(_xrrt(xrtu) - _xrrt(xrt)).max()
    lower = ember.util.vecnorm(_xrrt(xrtl) - _xrrt(xrt)).max()
    assert upper > 4.0 * lower


def test_a_lopsided_section_is_not_the_mean_of_its_surfaces(machine):
    """What the pair breaks, recorded: the old shortcut is now wrong.

    On a symmetric section the mean of the two surfaces is within a
    thousandth of chord of the camber line. Here it is nowhere near, being
    off by about half the difference between the two thicknesses.
    """
    blade = _lopsided(machine)
    m = turbigen.blade.Blade.M_EVAL

    xrt = blade.evaluate_camber(0.5, m=m)
    mean = np.mean(blade.evaluate_section(0.5), axis=0)
    chord = ember.util.arc_length(xrt[:, :2])

    assert np.max(ember.util.vecnorm(_xrrt(mean) - _xrrt(xrt))) > 0.01 * chord


#
# THE PRESSURE-SIDE BLEND
#
# The pressure surface shares its thickness between the camber normal and the
# circumferential direction, perpendicular at both ends and mostly
# circumferential over mid-chord. These check what that buys -- a concave
# surface that is neither over-curved nor folded -- and what it must not cost:
# the suction surface, both ends and the nose radius.
#


def _curvature(c):
    """Signed curvature of a plane curve sampled at `c`, shape (n, 2)."""
    d1 = np.gradient(c, axis=0)
    d2 = np.gradient(d1, axis=0)
    x1, y1 = d1[:, 0], d1[:, 1]
    return (x1 * d2[:, 1] - y1 * d2[:, 0]) / (x1**2 + y1**2) ** 1.5


def _plane(blade, spf=0.5):
    """Both surfaces of a section in the (x, r theta) plane, normalised by chord."""
    surfaces = [
        np.stack((s[:, 0], s[:, 1] * s[:, 2]), axis=-1)
        for s in blade.evaluate_section(spf)
    ]
    chord = max(s[:, 0].max() for s in surfaces) - min(s[:, 0].min() for s in surfaces)
    return [s / chord for s in surfaces]


def _thick_blade(t_max=0.60, blend=False):
    """A section thick enough on a camber curved enough to over-curve.

    The failure needs `t * kappa` to approach one, which the default section is
    nowhere near; this is the turning and the thickness that get there. At the
    default the perpendicular offset spikes, and by 0.8 it folds.
    """
    thickness = {**THICKNESS, "t_max": t_max, "s_tmax": 0.35, "blend_circum": blend}
    return (
        build(
            blades=[
                blade(dchi_LE=-30.0, section={"thickness": thickness}),
                blade(dchi_LE=2.0),
            ]
        )
        .design()
        .rows[0]
        .blade
    )


def _peak_curvature(surface):
    """Largest curvature magnitude over the middle of a surface.

    Resampled on arc length, so the window is the same piece of blade whichever
    way the offset moved the nodes. A magnitude, since which sign the spike
    takes is the section's business, not the blend's.
    """
    z = np.linspace(0.0, 1.0, 4001)
    d = np.diff(surface, axis=0)
    s = np.concatenate(([0.0], np.cumsum(np.hypot(d[:, 0], d[:, 1]))))
    resampled = np.stack(
        [np.interp(z, s / s[-1], surface[:, i]) for i in range(2)], axis=-1
    )
    mid = (z > 0.15) & (z < 0.60)
    return np.abs(_curvature(resampled)[mid]).max()


def test_the_perpendicular_fraction_is_one_at_both_ends():
    np.testing.assert_allclose(turbigen.blade._normal_fraction([0.0, 1.0]), 1.0)


def test_the_perpendicular_fraction_is_a_fraction():
    f = turbigen.blade._normal_fraction(np.linspace(0.0, 1.0, 1001))
    assert np.all(f >= 0.0) and np.all(f <= 1.0)


def test_the_perpendicular_fraction_has_gone_by_mid_chord():
    """Where the camber curvature peaks, which is where the offset folds."""
    f = turbigen.blade._normal_fraction(np.linspace(0.3, 0.6, 31))
    assert np.all(f < 0.15)


def test_the_blend_takes_the_spike_out_of_the_concave_surface():
    """What the blend is for: a perpendicular offset over-curves that side.

    An offset surface carries the camber's curvature amplified by
    `1 / (1 - t kappa)`, so a thick section on a curved camber line grows a
    curvature spike well before the offset folds at `t kappa = 1`, and the
    Mach distribution kinks over it. It falls by about seven times here.
    """
    blended = _peak_curvature(_plane(_thick_blade(blend=True))[1])
    plain = _peak_curvature(_plane(_thick_blade())[1])
    assert blended < 0.25 * plain


def test_the_blend_unfolds_a_section_the_offset_folds():
    """Past `t kappa = 1` the perpendicular offset folds; the blend does not.

    The folded section is refused, naming where. The blended one is measured
    as its pressure surface never running backwards in `x` over the middle
    nine tenths of its points, clear of the nose, where it wraps round.
    """
    with pytest.raises(ValueError, match="pressure surface folds at spf=0.5"):
        _plane(_thick_blade(t_max=0.90))

    x = _plane(_thick_blade(t_max=0.90, blend=True))[1][:, 0]
    inner = slice(len(x) // 20, -len(x) // 20)
    assert np.diff(x[inner]).min() > 0.0


def test_the_blend_leaves_the_convex_surface_alone():
    """Only the pressure surface is blended, and this is what says so.

    The amplification is a concave-side effect --- the convex side has its
    curvature divided by `1 + t kappa` rather than multiplied --- so there is
    nothing on the suction surface for the blend to take out.

    Exact, not just close. The aerofoil is rescaled onto the row by how far
    either surface overhangs the camber line, which could carry the blend
    across as a rescaling --- but the overhang is set at the ends, where the
    blend is perpendicular.
    """
    np.testing.assert_allclose(
        _plane(_thick_blade(blend=True))[0], _plane(_thick_blade())[0], atol=1e-12
    )


def test_the_blend_leaves_both_ends_alone():
    """The trailing edge and the leading edge point are exactly the offset's.

    Perpendicular at both ends, so the trailing edge is the thickness it says
    and leaves symmetrically about the camber line, and the wedge angle keeps
    its meaning.
    """
    blended = _plane(_thick_blade(blend=True))
    plain = _plane(_thick_blade())
    for i_surface in (0, 1):
        np.testing.assert_allclose(
            blended[i_surface][[0, -1]], plain[i_surface][[0, -1]], atol=1e-12
        )


def test_the_blend_keeps_the_nose_radius():
    """The pressure side's curvature tends to the perpendicular offset's at the nose.

    Only in the limit. The perpendicular fraction falls away from the leading
    edge at once, so the pressure side's shoulder flattens a little sooner
    than the plain offset's: by a per cent a hundred-thousandth of chord
    behind the nose, five per cent at five ten-thousandths. The radius at the
    leading edge itself, which is what `R_LE` states, is unchanged.
    """
    blended = _curvature(_plane(_thick_blade(blend=True))[1])
    plain = _curvature(_plane(_thick_blade())[1])
    # Within a hundred-thousandth of chord of the nose, past the two points
    # whose differences reach the leading edge itself
    m = turbigen.blade.Blade.M_EVAL
    nose = np.flatnonzero(m < 1e-5)[2:]
    np.testing.assert_allclose(blended[nose], plain[nose], rtol=1e-2)


def test_no_blend_is_the_perpendicular_offset(machine):
    """By default, the surfaces are exactly where the plain offset puts them."""
    blade = machine.rows[0].blade
    m = turbigen.blade.Blade.M_EVAL

    camber = blade.evaluate_camber(0.5, m=m)
    chord = ember.util.arc_length(camber[:, :2])

    for surface, expected in zip(blade.evaluate_section(0.5), _laid_out(blade, 0.5, m)):
        offset = ember.util.vecnorm(_xrrt(surface) - _xrrt(camber))
        np.testing.assert_allclose(offset, expected, atol=2e-3 * chord)


@pytest.mark.parametrize("sgn, side", [(1.0, "suction"), (-1.0, "pressure")])
def test_the_fold_is_found_on_either_surface(sgn, side):
    """Whichever surface the camber line curves towards is the one that folds.

    Checked on both, since a camber line that inflects is concave on each side
    somewhere. A camber angle rising from -60 to 60 degrees curves toward the
    normal `(-sin chi, cos chi)`, which `sgn` puts on the suction or the
    pressure side; thick enough, that side folds and the other is left alone.
    """
    m = np.linspace(0.0, 1.0, 201)
    chi = np.radians(-60.0 + 120.0 * m)
    thick, thin = np.full_like(m, 0.7), np.full_like(m, 0.01)
    t_s, t_p = (thick, thin) if side == "suction" else (thin, thick)
    with pytest.raises(ValueError, match=f"{side} surface folds at spf=0.5"):
        turbigen.blade._check_fold(0.5, m, chi, sgn, t_s, t_p)

    # The same thickness on the convex side is no fold at all.
    turbigen.blade._check_fold(0.5, m, chi, -sgn, t_s, t_p)


def test_blend_circum_round_trips():
    """The switch is written out, and read back, whichever way it is set."""
    for value in (False, True):
        data = {**THICKNESS, "blend_circum": value}
        thickness = ThicknessDesign.from_dict(data)
        assert thickness.blend_circum is value
        assert thickness.to_dict() == {**data, "round_TE": False, "fac_nose": 1.0}
    assert ThicknessDesign.from_dict(THICKNESS).blend_circum is False


def test_sections_blending_differently_cannot_be_interpolated():
    """A switch has no value between on and off."""
    sections = [
        {
            "spf": spf,
            "dchi_LE": -8.0,
            "dchi_TE": 0.0,
            "camber": CAMBER,
            "thickness": thickness,
        }
        for spf, thickness in ((0.0, THICKNESS), (1.0, BLENDED))
    ]
    with pytest.raises(ValueError, match="blend_circum the same way"):
        build(
            blades=[
                {"sections": sections, "count": {"type": "Co", "Co": 0.6}},
                blade(dchi_LE=2.0),
            ]
        ).design().rows[0].blade.evaluate_section(0.5)


#
# THICKNESS LAID OUT ALONG THE CAMBER LINE
#
# In the unwrapped meridional-tangential plane, where a section is exactly the
# camber line and its offsets, through the same functions `_lay_out` uses, so
# no annulus is involved. Thickness is evaluated against the camber line's
# arc length and its lengths are fractions of the camber line's length, so a
# section depends on its stagger only through that length.
#


REF = 0.1
"""Reference length the thickness is written against in these [m]."""


def _unwrapped(shape, ends, L_m, thickness, old=False):
    """Return the camber line and both surfaces of a section, in metres.

    `shape` a camber design between `ends` [deg], over meridional length
    `L_m`, with `thickness` a config mapping written against :data:`REF`.
    With `old`, laid out as before thickness followed the camber line: against
    meridional distance, in fractions of meridional length.

    Also returns the scaled thickness, the camber line's length [m], and its
    normalised arc length by Simpson's rule on its slope, independently of the
    blade's own trapezoid.
    """
    m = turbigen.blade.Blade.M_EVAL
    dydm = shape.dydm(m, *np.tan(np.radians(ends)))
    chi = np.arctan(dydm)
    s, lam = turbigen.blade._arc_fraction(m, dydm)
    if old:
        s, lam = m, 1.0
    th = ThicknessDesign.from_dict(thickness).scaled(REF / (lam * L_m))
    caps = turbigen.blade._TE_caps(th) if th.round_TE else None
    Dm_s, Dm_p, Dy_s, Dy_p = turbigen.blade._offsets(m, chi, s, lam, th, caps, 1.0, 0.5)
    y = scipy.integrate.cumulative_simpson(dydm, x=m, initial=0.0)
    camber = L_m * np.stack((m, y))
    surfaces = [
        L_m * np.stack((m + Dm, y + Dy)) for Dm, Dy in ((Dm_s, Dy_s), (Dm_p, Dy_p))
    ]
    arc = scipy.integrate.cumulative_simpson(np.hypot(1.0, dydm), x=m, initial=0.0)
    return camber, surfaces, th, lam * L_m, arc / arc[-1]


def _rotate(curve, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s], [s, c]]) @ curve


STRAIGHT = IntrinsicCamber(order=2)
"""A straight camber line between equal end angles."""

CURVED = IntrinsicCamber(order=4, coeff=(3.0, -2.0, 4.0))
"""A perturbed camber line that rotates exactly with its end angles."""

ROUND = {**THICKNESS, "round_TE": True}
"""The default thickness with a round trailing edge."""


def test_a_straight_unstaggered_section_is_laid_out_as_before():
    """Straight at zero stagger, arc length is meridional distance."""
    new = _unwrapped(STRAIGHT, (0.0, 0.0), 0.2, THICKNESS)
    old = _unwrapped(STRAIGHT, (0.0, 0.0), 0.2, THICKNESS, old=True)
    for a, b in zip(new[1], old[1]):
        np.testing.assert_allclose(a, b, atol=1e-14)


@pytest.mark.parametrize("xi", (0.0, 30.0, 60.0))
@pytest.mark.parametrize("shape", ("straight", "arc"))
def test_thickness_is_laid_out_along_the_camber_line(xi, shape):
    """Normal to the camber line, the thickness its distribution gives at `s`.

    In metres, at each arc length fraction measured off the camber line
    itself, for a straight line and an arc turned through the same staggers.
    """
    shape, ends = {
        "straight": (STRAIGHT, (xi, xi)),
        "arc": (CircularArc(), (xi - 20.0, xi + 15.0)),
    }[shape]
    camber, surfaces, th, length, s = _unwrapped(shape, ends, 0.2, THICKNESS)
    for surface, t in zip(surfaces, th.thick_both(s)):
        offset = np.hypot(*(surface - camber))
        np.testing.assert_allclose(offset, length * t, atol=1e-8 * REF)


def _rotation_error(shape, ends, xi, thickness, old=False):
    """Distance between a section turned by `xi` and the one at `ends + xi`.

    The second is given a meridional length that keeps its camber line the
    same length as the first's, so the two should be the same aerofoil; they
    are compared at matched arc length fractions along their camber lines,
    interpolated in `arccos(1 - 2 s)`, in which both the nose and a round
    trailing edge, each going as a square root of distance from its end, are
    smooth.
    """
    L_m = 0.2
    _, surfaces, _, length, s = _unwrapped(shape, ends, L_m, thickness, old)
    turned_ends = tuple(e + xi for e in ends)
    m = turbigen.blade.Blade.M_EVAL
    dydm = shape.dydm(m, *np.tan(np.radians(turned_ends)))
    lam_turned = turbigen.blade._arc_fraction(m, dydm)[1]
    _, surfaces_t, _, _, s_t = _unwrapped(
        shape, turned_ends, length / lam_turned, thickness, old
    )
    error = 0.0
    for a, b in zip(surfaces, surfaces_t):
        u, u_t = np.arccos(1.0 - 2.0 * s), np.arccos(1.0 - 2.0 * s_t)
        at = scipy.interpolate.CubicSpline(u, _rotate(a, xi), axis=1)(u_t)
        error = max(error, np.max(np.hypot(*(at - b))))
    return error


@pytest.mark.parametrize("thickness", (THICKNESS, ROUND), ids=("blunt", "round"))
@pytest.mark.parametrize(
    ("shape", "ends"), ((STRAIGHT, (0.0, 0.0)), (CURVED, (-30.0, 20.0)))
)
@pytest.mark.parametrize("xi", (30.0, 55.0))
def test_a_restagger_at_equal_camber_length_rotates_the_section(
    shape, ends, xi, thickness
):
    """Same camber line length and shape, same aerofoil, rotated."""
    assert _rotation_error(shape, ends, xi, thickness) < 1e-7 * REF


@pytest.mark.parametrize(
    ("shape", "ends"), ((STRAIGHT, (0.0, 0.0)), (CURVED, (-30.0, 20.0)))
)
def test_the_rotation_check_discriminates(shape, ends):
    """The blend, and the layout before this one, both fail it."""
    blended = {**THICKNESS, "blend_circum": True}
    if shape is CURVED:
        assert _rotation_error(shape, ends, 30.0, blended) > 1e-4 * REF
    assert _rotation_error(shape, ends, 30.0, THICKNESS, old=True) > 1e-4 * REF


def _nose_radius(surfaces, camber, window):
    """Radius of a circle fitted to both surfaces within `window` of the nose."""
    pts = np.concatenate([s[:, s[0] - camber[0, 0] < window] for s in surfaces], axis=1)
    pts = np.concatenate(  # The nose is turned to point along x first
        [pts], axis=1
    )
    x, y = pts
    A = np.stack((x, y, np.ones_like(x)), axis=1)
    a, b, c = np.linalg.lstsq(A, x**2 + y**2, rcond=None)[0]
    return np.sqrt(c + (a / 2) ** 2 + (b / 2) ** 2)


@pytest.mark.parametrize("xi", (0.0, 30.0, 60.0))
def test_the_nose_radius_is_true_at_any_stagger(xi):
    """A circle fitted to the nose has the radius asked for, in metres.

    Where before it fell as the cosine of the leading edge angle.
    """
    R = THICKNESS["R_LE"] * REF
    for old, expected in ((False, R), (True, R * np.cos(np.radians(xi)))):
        camber, surfaces, _, _, _ = _unwrapped(STRAIGHT, (xi, xi), 0.2, THICKNESS, old)
        unturned = [_rotate(s, -xi) for s in surfaces]
        radius = _nose_radius(unturned, _rotate(camber, -xi), 1e-3 * R)
        assert radius == pytest.approx(expected, rel=1e-2)


@pytest.mark.parametrize("xi", (0.0, 30.0, 60.0))
def test_the_wedge_is_the_distributions_own_slope(xi):
    """At a blunt trailing edge each surface leaves at the slope `dt/ds`.

    Against the camber line, in metres along it, so a true angle; before, the
    slope came out as `dt/ds cos chi_TE`.
    """
    _, surfaces, th, _, _ = _unwrapped(STRAIGHT, (xi, xi), 0.2, THICKNESS)
    h = 1e-6
    slope = (th.thick(1.0) - th.thick(1.0 - h)) / h
    for surface in surfaces:
        x, y = _rotate(surface[:, -3:], -xi)
        assert abs(np.polyfit(x, y, 1)[0]) == pytest.approx(abs(slope), rel=1e-3)


@pytest.mark.parametrize("xi", (0.0, 60.0))
def test_the_thickest_point_is_at_s_tmax(xi):
    """The total thickness peaks at the fraction of camber line it says."""
    _, surfaces, _, _, s = _unwrapped(STRAIGHT, (xi, xi), 0.2, THICKNESS)
    total = np.hypot(*(surfaces[0] - surfaces[1]))
    assert s[np.argmax(total)] == pytest.approx(THICKNESS["s_tmax"], abs=1e-3)


@pytest.mark.parametrize("xi", (0.0, 30.0, 60.0))
def test_a_round_trailing_edge_is_a_circle_on_the_camber_line(xi):
    """Behind its tangent point each surface lies on its circle, in metres.

    Centred on the camber line where `_TE_caps` puts it, of the radius it
    says, both in fractions of camber line length, and closing at the camber
    line's end.
    """
    camber, surfaces, th, length, s = _unwrapped(STRAIGHT, (xi, xi), 0.2, ROUND)
    for surface, (s_t, s_c, r) in zip(surfaces, turbigen.blade._TE_caps(th)):
        centre = np.array([np.interp(s_c, s, row) for row in camber])
        on = s > s_t
        distance = np.hypot(*(surface[:, on] - centre[:, None]))
        np.testing.assert_allclose(distance, r * length, atol=1e-8 * REF)
        np.testing.assert_allclose(surface[:, -1], camber[:, -1], atol=1e-12)


def test_the_blade_converts_between_arc_length_and_m(machine):
    """`evaluate_m_of_s` inverts `evaluate_s`, and the length is the line's."""
    blade = machine.rows[0].blade
    m = np.linspace(0.0, 1.0, 101)
    for spf in SPF:
        s = blade.evaluate_s(spf, m)
        assert s[0] == 0.0 and s[-1] == 1.0 and np.all(np.diff(s) > 0.0)
        np.testing.assert_allclose(blade.evaluate_m_of_s(spf, s), m, atol=1e-9)

        # The camber line in metres, in the unwrapped plane it is built in
        camber = to_xrrt(blade.evaluate_camber(spf))
        length = ember.util.arc_length(camber)
        assert blade.evaluate_camber_length(spf) == pytest.approx(length, rel=1e-3)


#
# ARC LENGTH AS A FUNCTION OF M
#
# What a loading iterator would use to place a point measured on the flow back
# onto the camber line that produced it -- see `evaluate_surface_length`, which
# now gets its answer from here instead of duplicating the arc-length work.
#


def test_arc_length_starts_at_the_leading_edge(machine):
    """Zero at m=0 on both surfaces, since that is where the two meet."""
    for spf in SPF:
        _, s = machine.rows[0].blade.evaluate_arc_length(spf)
        np.testing.assert_allclose(s[:, 0], 0.0, atol=1e-12)


def test_arc_length_agrees_with_the_surface_length(machine):
    """Its last points are what `evaluate_surface_length` reports.

    Two different reductions of the same curves, so they had better agree: one
    keeps the whole thing, the other keeps only the number a report wants.
    """
    blade = machine.rows[0].blade
    for spf in SPF:
        _, s = blade.evaluate_arc_length(spf)
        np.testing.assert_allclose(
            s[:, -1], blade.evaluate_surface_length(spf), rtol=1e-9
        )


def test_arc_length_is_monotonic(machine):
    """A cumulative length can only grow, on either surface."""
    _, s = machine.rows[0].blade.evaluate_arc_length(0.5)
    assert np.all(np.diff(s, axis=1) >= 0.0)


@pytest.mark.parametrize("i_row", [0, 1])
def test_the_suction_surface_is_the_longer_one(machine, i_row):
    """The two ways of telling the surfaces apart agree.

    The blade picks its suction surface off the camber angles, because it has
    to make the choice before either surface exists --- it is what tells the
    thickness distribution which side of the camber line to sit on. The reason
    that works is geometric: the suction surface is the convex side, which
    wraps a larger radius for the same turning and so sweeps a longer path.
    This is the test that the derived fact and the measurable one do not part
    company, on rows turning opposite ways.
    """
    blade = machine.rows[i_row].blade
    for spf in SPF:
        suction, pressure = blade.evaluate_section(spf)
        length_suction = ember.util.arc_length(to_xrrt(suction))
        length_pressure = ember.util.arc_length(to_xrrt(pressure))
        assert length_suction > length_pressure

        chi_LE, chi_TE = blade.evaluate_chi(spf)
        assert (suction[:, 2].mean() >= pressure[:, 2].mean()) == (chi_TE < chi_LE)


def test_a_flat_blade_keeps_a_stable_surface_order(machine):
    """With no turning to read, the angular order stands in for the physics.

    Not because it is right --- a blade this flat has no suction side to be
    right about --- but because it is the same answer every time. A design
    being iterated must not swap its two thickness distributions over between
    iterations on the strength of a sign that is measuring noise.
    """
    blade = machine.rows[0].blade
    chi_LE, chi_TE = blade.evaluate_chi(0.5)
    assert abs(chi_TE - chi_LE) > turbigen.blade.FLAT_TURNING

    # Recamber the trailing edge back onto the leading edge angle, since it is
    # the flow the sections are measured from that does most of the turning.
    turning = np.diff(blade.evaluate_chi(0.5)).item()
    dchi = blade.dchi - np.array((0.0, turning))
    flat = dataclasses.replace(blade, dchi=dchi)

    assert abs(np.diff(flat.evaluate_chi(0.5)).item()) < turbigen.blade.FLAT_TURNING
    assert flat.suction_is_upper


def test_arc_length_is_at_the_sections_own_points(machine):
    """Index-paired with the chordwise positions every section is taken at."""
    m, s = machine.rows[0].blade.evaluate_arc_length(0.5)
    np.testing.assert_array_equal(m, turbigen.blade.Blade.M_EVAL)
    assert s.shape == (2, turbigen.blade.Blade.M_EVAL.size)


def test_arc_length_places_a_point_measured_off_the_surface(machine):
    """Round trip: a point placed by arc length lands back near where it was.

    The whole reason this exists -- a loading iterator measures a point on the
    flow, not on `m`, and has to place it back onto the camber line it came
    from. Inverting the curve this returns is how, and it has to stand up to
    a curve coarser than the one it was built at: the section's own points
    stand in for "the true answer", and every fifth of them, a cosine
    clustering of 2001, for one five times coarser.
    """
    blade = machine.rows[0].blade
    spf = 0.5
    m_fine, s_fine = blade.evaluate_arc_length(spf)
    m_coarse = m_fine[::5]
    s_coarse = [
        ember.util.cum_arc_length(to_xrrt(surface[::5]))
        for surface in blade.evaluate_section(spf)
    ]

    m_true = 0.37
    for fine, coarse in zip(s_fine, s_coarse):
        s_true = np.interp(m_true, m_fine, fine)
        m_back = np.interp(s_true, coarse, m_coarse)
        assert m_back == pytest.approx(m_true, abs=1e-3)


#
# REPORTING
#


def test_machine_reports_the_blades(machine):
    report = machine.to_string()

    assert "Blades:" in report
    assert "N_blade" in report


def test_machine_reports_only_what_was_designed():
    machine = Config.from_dict(
        {"fluid": FLUID, "mean_line": MEAN_LINE, "annulus": ANNULUS}
    ).design()

    assert "Blades:" not in machine.to_string()


#
# IMMUTABILITY
#


def test_blade_cannot_be_rebound():
    """A result is frozen, so the mutation the old designer relied on -- writing
    a stream surface and then metal angles onto itself -- has nowhere to happen.
    """
    bld = build().design().rows[0].blade

    with pytest.raises(dataclasses.FrozenInstanceError):
        bld.n_blade = 1

    with pytest.raises(dataclasses.FrozenInstanceError):
        bld.tanchi = None


def test_camber_line_cannot_be_rebound():
    camber, _ = build().design().rows[0].blade._get_cam_thick(0.5)

    with pytest.raises(dataclasses.FrozenInstanceError):
        camber.tanchi_LE = 0.0


def test_repr_stays_readable():
    """The bulky fields are kept out of the generated repr, which would
    otherwise print every section, both arrays and the whole annulus."""
    bld = build().design().rows[0].blade

    assert repr(bld).startswith("Blade(m_stack=")
    assert "PchipInterpolator" not in repr(bld)


#
# SHAPE AND COUNT ARE SEPARATE
#


def test_a_shape_carries_no_count():
    """How a blade is shaped says nothing about how many of them there are.

    That independence is what lets the shape be built in one go: counting reads
    a shape, but a shape never reads a count, so there is no point at which a
    half-built object has to exist. The old code built the blade twice, passing
    one with `n_blade=None` to the counting rule.
    """
    row = build().design().rows[0]

    assert not hasattr(row.blade, "n_blade")
    assert not hasattr(row.blade, "tip_gap")
    assert isinstance(row.n_blade, int)


def test_a_count_cannot_get_out_of_step_with_its_shape():
    """Separate concerns, but held together rather than indexed apart.

    The package this replaces keeps counts in a second list indexed by row, so
    the two can disagree; `config.get_nblade()` calls `sys.exit(1)` when they
    do. There is no second list here to disagree with.
    """
    machine = build().design()

    assert len(machine.rows) == machine.mean_line.n_row
    assert all(isinstance(r.blade, Blade) for r in machine.rows)


def test_recounting_reuses_the_shape():
    """A different count over the same geometry is a field replacement, not a
    redesign -- which is the practical benefit of keeping the two apart."""
    row = build().design().rows[0]

    recounted = dataclasses.replace(row, n_blade=row.n_blade + 4)

    assert recounted.blade is row.blade
    assert recounted.n_blade == row.n_blade + 4


#
# THICKNESS VALIDITY
#


def test_an_overshooting_thickness_is_refused_when_it_is_built():
    """A distribution that exceeds its own t_max is invalid on construction.

    The parameters decide it, not the points anyone later evaluates, so it is
    settled once here rather than checked inside thick() -- where it could only
    ever cover the samples a caller happened to ask for, and would surface
    part-way through meshing a blade.
    """
    # A nose blunter than the blade is thick: the cubic has to bulge above
    # t_max to get from the leading edge radius down to the declared peak.
    with pytest.raises(ValueError, match="peaks at"):
        Taylor(R_LE=0.02, t_max=0.06, s_tmax=0.35)


def test_a_valid_thickness_evaluates_without_bound_checks():
    """thick() is pure evaluation, so a caller may sample it however it likes."""
    thickness = Taylor(**{k: v for k, v in THICKNESS.items() if k != "type"})

    t = thickness.thick(np.linspace(0.0, 1.0, 501))

    assert t.max() <= thickness.t_max / 2.0 + 1e-10
    assert thickness._peak() == pytest.approx(t.max(), abs=1e-6)


def test_the_peak_is_found_exactly_not_sampled():
    """`peak()` substitutes m = u**2 to get a polynomial, so it is exact.

    Dense sampling is the reference here; the point is that `peak` matches it
    without anyone having chosen a sample count.
    """
    thickness = Taylor(**{k: v for k, v in THICKNESS.items() if k != "type"})

    dense = thickness.thick(np.linspace(0.0, 1.0, 200001)).max()

    assert thickness._peak() == pytest.approx(dense, abs=1e-9)
    # Built to hit t_max at s_tmax, so the peak is half the declared total.
    assert thickness._peak() == pytest.approx(thickness.t_max / 2.0, abs=1e-9)


def test_an_invalid_interpolated_section_names_the_span_fraction():
    """Two valid sections can interpolate to an invalid one in between.

    Nothing constrains the path between them, so the failure has to name where
    it happened -- the offending parameters appear in no config file.
    """
    # Both ends are valid; their midpoint is a blunter nose on a thinner
    # blade than either, which is not.
    ends = [
        Taylor(R_LE=0.002, t_max=0.06, s_tmax=0.35),
        Taylor(R_LE=0.080, t_max=0.16, s_tmax=0.35),
    ]

    with pytest.raises(ValueError, match=r"spf=0\.5"):
        _interpolate(ends, np.array([0.0, 1.0]), 0.5, "const")


#
# ROUND TRAILING EDGE
#

ROUND = {**THICKNESS, "round_TE": True}


@pytest.fixture(scope="module")
def round_machine():
    return build(blades=[blade(section={"thickness": ROUND})] * 2).design()


def _rtheta(surfaces):
    """Both surfaces in (x, r theta) at their mean radius, suction first."""
    r_ref = surfaces[0][:, 1].mean()
    return [np.stack((s[:, 0], r_ref * s[:, 2]), axis=-1) for s in surfaces]


def test_a_blunt_trailing_edge_has_no_cap(machine):
    assert not machine.rows[0].blade.round_TE
    assert machine.rows[0].blade.evaluate_TE_cap(0.5) is None


@pytest.mark.parametrize("spf", [0.0, 0.5, 1.0])
def test_a_round_trailing_edge_closes_the_section(round_machine, spf):
    b = round_machine.rows[0].blade
    suction, pressure = _rtheta(b.evaluate_section(spf))
    chord = b.evaluate_chord(spf)
    assert np.linalg.norm(suction[-1] - pressure[-1]) < 1e-5 * chord


def test_a_round_trailing_edge_is_a_circle_of_half_its_thickness(round_machine):
    b = round_machine.rows[0].blade
    m = turbigen.blade.Blade.M_EVAL
    chord = b.evaluate_chord(0.5)
    for surf, m_t in zip(_rtheta(b.evaluate_section(0.5)), b.evaluate_TE_cap(0.5)):
        # Radius of curvature over the middle of the arc, clear of its ends.
        on = (m > m_t + 0.2 * (1.0 - m_t)) & (m < 1.0 - 0.2 * (1.0 - m_t))
        d1 = np.gradient(surf, axis=0)
        d2 = np.gradient(d1, axis=0)
        cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        kappa = cross / np.linalg.norm(d1, axis=1) ** 3
        R = 1.0 / np.abs(kappa[on]) / chord
        assert R.max() / R.min() < 1.1
        # Tangent to a surface that is still thinning, so a little more than
        # half the blunt thickness.
        assert 0.5 * THICKNESS["t_TE"] < np.median(R) < 0.8 * THICKNESS["t_TE"]


def test_a_round_trailing_edge_meets_the_surface_without_a_kink(round_machine):
    b = round_machine.rows[0].blade
    m = turbigen.blade.Blade.M_EVAL
    for surf, m_t in zip(_rtheta(b.evaluate_section(0.5)), b.evaluate_TE_cap(0.5)):
        d = np.diff(surf, axis=0)
        turn = np.abs(np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0]))))
        i = int(np.searchsorted(m, m_t))
        # The turn from one sample to the next at the tangent point is no
        # bigger than its neighbours', where a corner would be a spike.
        assert turn[i - 2 : i + 2].max() < 3.0 * turn[i - 20 : i + 20].mean()


def test_a_round_trailing_edge_needs_a_blunt_one_to_round():
    with pytest.raises(ValueError, match="t_TE"):
        Taylor.from_dict({**ROUND, "t_TE": 0.0})


def test_sections_must_agree_on_a_round_trailing_edge():
    sections = [{**THICKNESS, "round_TE": spf > 0.5} for spf in SPF]
    config = build(
        blades=[
            {
                **blade(),
                "sections": [
                    {**sec, "thickness": t}
                    for sec, t in zip(blade()["sections"], sections)
                ],
            },
            blade(),
        ]
    )
    with pytest.raises(ValueError, match="round_TE"):
        config.design().rows[0].blade.evaluate_section(0.5)


def test_a_blade_pickles_once_evaluated_and_evaluates_alike_after():
    # A blade keeps what it has fitted to its sections, and some of that is
    # functions, which do not pickle: they are left out and fitted again.
    machine = build().design()
    before = machine.rows[0].blade
    section, chi = before.evaluate_section(0.3), before.evaluate_chi(0.3)
    after = pickle.loads(pickle.dumps(machine)).rows[0].blade
    for a, b in zip(section, after.evaluate_section(0.3)):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(chi, after.evaluate_chi(0.3))


def _pitch_fraction(row, m, spf, t, snap=False):
    """Pitch fraction at points given by row m, span fraction and angle,
    with the surface angles looked up as the initial guess does."""
    m, spf, t = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (m, spf, t))
    )
    m_sec = np.clip(row.blade.interpolate_unswept_m(m, spf), 0.0, 1.0)
    theta = row.blade._surface_theta(
        np.stack((np.clip(spf, 0.0, 1.0), m_sec), axis=-1)
    )
    return row.pitch_fraction_between(
        theta.max(axis=-1), theta.min(axis=-1), t, snap
    )


def _surfaces_at(machine, spf=0.5, m=0.5):
    """Row 0's surfaces at one chordwise position: row m, spf and theta of
    each, suction first."""
    row = machine.rows[0]
    # The section's point nearest `m`
    i = np.argmin(np.abs(turbigen.blade.Blade.M_EVAL - m))
    out = []
    for surf in row.blade.evaluate_section(spf):
        out.append((surf[i, 3] - row.blade.row_annulus.m_LE, surf[i, 2]))
    return row, out


def test_pitch_fraction_runs_suction_to_pressure(machine):
    """Zero just off the suction surface, one just off the neighbouring
    pressure surface, a half midway between them."""
    row, ((m_s, t_s), (m_p, t_p)) = _surfaces_at(machine)
    eps = 1e-3 * row.pitch

    # Off each surface into the passage it bounds: away from the other one
    away = np.sign(t_s - t_p)
    near_suction = _pitch_fraction(row, m_s, 0.5, t_s + away * eps)
    near_pressure = _pitch_fraction(row, m_p, 0.5, t_p - away * eps)

    assert near_suction == pytest.approx(0.0, abs=0.02)
    assert near_pressure == pytest.approx(1.0, abs=0.02)

    # Midway across the passage, from the suction surface to the neighbour's
    # pressure surface a pitch away
    t_mid = 0.5 * (t_s + t_p + away * row.pitch)
    m_mid = 0.5 * (m_s + m_p)
    assert _pitch_fraction(row, m_mid, 0.5, t_mid) == pytest.approx(0.5, abs=0.02)


def test_pitch_fraction_is_the_same_in_every_passage(machine):
    row = machine.rows[0]
    m = np.full(5, 0.4)
    _, ((_, t_s), (_, t_p)) = _surfaces_at(machine, m=0.4)
    t = 0.5 * (t_s + t_p) + 0.5 * row.pitch
    t = t + row.pitch * np.arange(-2, 3)

    frac = _pitch_fraction(row, m, 0.5, t)

    assert np.isfinite(frac).all()
    np.testing.assert_allclose(frac, frac[2], atol=1e-9)


def test_pitch_fraction_is_nan_inside_the_blade(machine):
    row, ((m_s, t_s), (m_p, t_p)) = _surfaces_at(machine)
    t_camber = 0.5 * (t_s + t_p)

    assert np.isnan(_pitch_fraction(row, 0.5, 0.5, t_camber))


def test_a_blade_with_its_surface_table_still_pickles(machine):
    row = machine.rows[0]
    _pitch_fraction(row, 0.5, 0.5, 0.0)

    again = pickle.loads(pickle.dumps(row))

    assert _pitch_fraction(again, 0.5, 0.5, 0.0) == pytest.approx(
        _pitch_fraction(row, 0.5, 0.5, 0.0), nan_ok=True
    )


def test_pitch_fraction_snaps_a_point_inside_the_blade_to_the_nearer_surface(machine):
    row, ((m_s, t_s), (m_p, t_p)) = _surfaces_at(machine)
    inward = 0.05 * (t_p - t_s)

    just_inside_suction = _pitch_fraction(row, m_s, 0.5, t_s + inward, snap=True)
    just_inside_pressure = _pitch_fraction(row, m_p, 0.5, t_p - inward, snap=True)

    assert just_inside_suction == 0.0
    assert just_inside_pressure == 1.0


@pytest.mark.parametrize("mode", ["const", "linear", "cubic"])
def test_extrapolate_carries_every_section_parameter_to_the_endwalls(mode):
    """Camber, thickness, recamber and edge positions alike, beyond the
    outermost sections, as the blade's `extrapolate_section` says."""
    t_max = (0.20, 0.24, 0.32)
    dchi = (-8.0, -4.0, -3.0)
    dm_LE = (0.0, 0.01, 0.04)
    sections = [
        {
            "spf": spf,
            "dchi_LE": d,
            "dchi_TE": 0.0,
            "dm_LE": m,
            "camber": CAMBER,
            "thickness": {**THICKNESS, "t_max": t},
        }
        for spf, d, m, t in zip(SPF, dchi, dm_LE, t_max)
    ]
    design = {
        "sections": sections,
        "count": {"type": "Co", "Co": 0.6},
        "extrapolate_section": mode,
    }
    machine = build([design, blade(dchi_LE=2.0)]).design()
    bld = machine.rows[0].blade

    walls = np.array([0.0, 1.0])
    expect = {
        name: ember.util.interp1d(np.array(SPF), np.array(values), mode)(
            walls
        )
        for name, values in (("t_max", t_max), ("dchi", dchi), ("dm_LE", dm_LE))
    }
    got_t = [bld._interpolators[1](spf).t_max for spf in walls]
    got_dchi = [bld._dchi_at(spf).reshape(-1)[0] for spf in walls]
    got_dm = [bld._placement(spf)[0] for spf in walls]
    np.testing.assert_allclose(got_t, expect["t_max"])
    np.testing.assert_allclose(got_dchi, expect["dchi"])
    np.testing.assert_allclose(got_dm, expect["dm_LE"])
    if mode == "const":
        np.testing.assert_allclose(got_t, [t_max[0], t_max[-1]])


def test_extrapolate_must_be_a_known_mode():
    with pytest.raises(ValueError, match="extrapolate"):
        build([blade(extrapolate_section="quadratic"), blade()])
    with pytest.raises(ValueError, match="extrapolate_sweep"):
        build([blade(extrapolate_sweep="quadratic"), blade()])


def test_extrapolate_sweep_carries_the_placement_alone():
    """The edges and rotation along their slopes, and the thickness and
    recamber held at the outermost sections."""
    t_max = (0.20, 0.24, 0.32)
    dchi = (-8.0, -4.0, -3.0)
    dm_LE = (0.0, 0.01, 0.04)
    dm_TE = (0.03, 0.01, 0.0)
    dtheta = (0.0, 0.01, 0.03)
    sections = [
        {
            "spf": spf,
            "dchi_LE": d,
            "dchi_TE": 0.0,
            "dm_LE": le,
            "dm_TE": te,
            "dtheta": th,
            "camber": CAMBER,
            "thickness": {**THICKNESS, "t_max": t},
        }
        for spf, d, le, te, th, t in zip(SPF, dchi, dm_LE, dm_TE, dtheta, t_max)
    ]
    design = {
        "sections": sections,
        "count": {"type": "Co", "Co": 0.6},
        "extrapolate_sweep": "linear",
    }
    bld = build([design, blade(dchi_LE=2.0)]).design().rows[0].blade

    walls = np.array([0.0, 1.0])
    placement = np.column_stack((dm_LE, dm_TE, dtheta))
    expect = ember.util.interp1d(np.array(SPF), placement, "linear")(walls)
    np.testing.assert_allclose([bld._placement(spf) for spf in walls], expect)
    np.testing.assert_allclose(
        [bld._interpolators[1](s).t_max for s in walls], [t_max[0], t_max[-1]]
    )
    np.testing.assert_allclose(
        [bld._dchi_at(s).reshape(-1)[0] for s in walls], [dchi[0], dchi[-1]]
    )
