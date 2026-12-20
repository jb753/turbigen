"""The axial compressor mean-line design.

Test cases:
- Every design variable comes back out, with and without axial velocity change
- The stage repeats, conserves mass, and does the work its swirl says it does
- At constant axial velocity the loading is the closed form, and the swirls the
  usual stage relations
- A reaction of a half gives both rows the same diffusion
- A reaction of 1 - psi/2 has an axial inlet
- Variables no stage has are refused
- The example's blades are C4 sections of the thickness they say
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from turbigen.config import Config
from turbigen.design import DesignError, _check_round_trip

FLUID = {"type": "perfect", "cp": 1005.0, "gamma": 1.4, "mu": 1.8e-5, "Pr": 0.72}

DATUM = {
    "phi1": 0.6,
    "DH": 0.72,
    "Lam": 0.5,
    "Ma1_rel": 0.7,
    "htr1": 0.8,
    "mdot": 20.0,
    "Ys": [0.015, 0.035],
}


def build(**kwargs):
    return Config.from_dict(
        {"fluid": FLUID, "mean_line": {"type": "axial_compressor", **DATUM, **kwargs}}
    )


def invert(**kwargs):
    """The design, and everything its mean line reports as plain numbers."""
    config = build(**kwargs)
    ml = config.design().mean_line
    out = config.mean_line.backward(ml)
    return config, ml, {k: np.squeeze(np.asarray(v, float)) for k, v in out.items()}


def closed_form_loading(phi1, DH, Lam):
    """Loading of a repeating stage with constant axial velocity and radius."""
    k = (1.0 + DH**2) / (1.0 - DH**2)
    return 2.0 * (k * Lam - np.sqrt((k * Lam) ** 2 - phi1**2 - Lam**2))


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"dzeta": 0.1}, {"dzeta": -0.1}, {"Lam": 0.8}, {"phi1": 0.4, "DH": 0.75}],
    ids=str,
)
def test_round_trips(kwargs):
    config, ml, out = invert(**kwargs)
    _check_round_trip(config.mean_line, ml)
    for field in dataclasses.fields(config.mean_line):
        np.testing.assert_allclose(
            out[field.name],
            getattr(config.mean_line, field.name),
            rtol=1e-3,
            atol=1e-5,
            err_msg=field.name,
        )


@pytest.mark.parametrize("dzeta", [0.0, 0.1, -0.1])
def test_is_a_repeating_stage(dzeta):
    _, ml, out = invert(dzeta=dzeta)
    flat = ml.flat
    assert out["Alpha1"] == pytest.approx(out["Alpha3"], abs=1e-3)
    np.testing.assert_allclose(flat.mdot, DATUM["mdot"], rtol=1e-4)
    np.testing.assert_allclose(flat.r, flat.r[0])
    # The rotor turns and the stator does not
    assert flat.Omega[0] == flat.Omega[1] > 0.0
    assert flat.Omega[2] == flat.Omega[3] == 0.0
    # Euler's work equation, and none across the stator
    work = flat.U[0] * (flat.Vt[1] - flat.Vt[0])
    np.testing.assert_allclose(flat.ho[1:] - flat.ho[0], work, rtol=1e-3)
    assert out["PR_tt"] > 1.0
    assert 0.0 < out["eta_tt"] < 1.0


@pytest.mark.parametrize("phi1", [0.4, 0.6, 0.8])
@pytest.mark.parametrize("Lam", [0.5, 0.7])
def test_matches_the_stage_relations(phi1, Lam):
    _, ml, out = invert(phi1=phi1, Lam=Lam)
    psi = closed_form_loading(phi1, DATUM["DH"], Lam)
    assert out["psi"] == pytest.approx(psi, rel=1e-3)
    np.testing.assert_allclose(
        ml.flat.Vt[:2] / ml.flat.U[0],
        [1.0 - Lam - psi / 2.0, 1.0 - Lam + psi / 2.0],
        atol=1e-4,
    )


def test_half_reaction_shares_the_diffusion():
    _, _, out = invert()
    assert out["DH_stator"] == pytest.approx(DATUM["DH"], rel=1e-4)
    # Below it the stator has the more to do
    assert invert(Lam=0.45)[2]["DH_stator"] < DATUM["DH"]


def test_reaction_can_make_the_inlet_axial():
    # Where Lam = 1 - psi/2, so the relative swirl into the rotor is U
    phi1, DH = 0.6, DATUM["DH"]
    psi = 1.0 - np.sqrt(DH**2 * (phi1**2 + 1.0) - phi1**2)
    _, _, out = invert(Lam=1.0 - psi / 2.0)
    assert out["Alpha1"] == pytest.approx(0.0, abs=1e-2)
    assert out["psi"] == pytest.approx(psi, rel=1e-3)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"phi1": 0.0},
        {"DH": 1.0},
        {"DH": 0.0},
        {"Lam": 0.0},
        {"Lam": 1.0},
        {"Ma1_rel": 0.0},
        {"htr1": 1.0},
        {"mdot": 0.0},
        {"dzeta": 1.0},
        {"Ys": [0.05]},
    ],
    ids=str,
)
def test_refuses_unphysical_variables(kwargs):
    with pytest.raises(DesignError, match=next(iter(kwargs))):
        build(**kwargs).design()


def test_refuses_diffusion_no_triangles_have():
    with pytest.raises(DesignError, match="no velocity triangles"):
        build(phi1=0.9, Lam=0.2).design()


# Half-thickness of the C4 section 10% thick, against distance along the camber
# line, both in percent of chord
C4 = np.array(
    [
        [1.25, 1.65],
        [2.5, 2.27],
        [5.0, 3.08],
        [10.0, 4.02],
        [20.0, 4.83],
        [30.0, 5.00],
        [40.0, 4.89],
        [50.0, 4.57],
        [60.0, 4.05],
        [70.0, 3.37],
        [80.0, 2.54],
        [90.0, 1.60],
    ]
)


@pytest.mark.parametrize(
    "i_row, spf, t_c",
    [(0, 0.1, 0.10), (0, 0.5, 0.08), (0, 0.9, 0.06), (1, 0.5, 0.10)],
)
def test_example_blades_are_c4(i_row, spf, t_c):
    path = Path(__file__).resolve().parents[2] / "examples" / "axial_compressor.yaml"
    blade = Config.from_file(path).design().rows[i_row].blade
    suction, pressure = (
        np.stack([side[:, 0], side[:, 1] * side[:, 2]], axis=-1)
        for side in blade.evaluate_section(spf)
    )
    camber = 0.5 * (suction + pressure)
    s = np.append(0.0, np.cumsum(np.hypot(*np.diff(camber, axis=0).T)))
    half = 0.5 * np.hypot(*(suction - pressure).T) / s[-1]
    np.testing.assert_allclose(
        np.interp(C4[:, 0] / 100.0, s / s[-1], half),
        C4[:, 1] / 100.0 * t_c / 0.1,
        atol=1.5e-3,
    )
