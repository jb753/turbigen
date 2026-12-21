"""The radial turbine mean-line design."""

import dataclasses
import logging

import numpy as np
import pytest

from turbigen.config import Config
from turbigen.design import DesignError, _check_round_trip

FLUID = {"type": "perfect", "cp": 1005.0, "gamma": 1.4, "mu": 1.8e-5, "Pr": 0.72}

DATUM = {
    "PR_tt": 1.8,
    "phi2": 0.5,
    "Ma2_rel": 0.5,
    "htr2": 0.4,
    "DH": 2.5,
    "Alpha1_rel": -25.0,
    "mdot": 1.0,
    "Ys": 0.1,
    "Po1": 2e5,
    "To1": 400.0,
}


def build(**kwargs):
    return Config.from_dict(
        {"fluid": FLUID, "mean_line": {"type": "radial_turbine", **DATUM, **kwargs}}
    )


def scalar(x):
    return float(np.squeeze(x))


@pytest.fixture(scope="module")
def datum():
    config = build()
    return config, config.design().mean_line


def test_round_trips(datum):
    config, ml = datum
    _check_round_trip(config.mean_line, ml)
    inverted = config.mean_line.backward(ml)
    for field in dataclasses.fields(config.mean_line):
        np.testing.assert_allclose(
            np.asarray(inverted[field.name], dtype=float),
            getattr(config.mean_line, field.name),
            rtol=1e-3,
            atol=1e-6,
            err_msg=field.name,
        )


def test_round_trips_with_exit_swirl():
    config = build(Alpha2=10.0)
    ml = config.design().mean_line
    _check_round_trip(config.mean_line, ml)
    assert scalar(ml.outlet.Alpha) == pytest.approx(10.0, abs=1e-6)


def test_conserves_mass(datum):
    _, ml = datum
    np.testing.assert_allclose(ml.flat.mdot, DATUM["mdot"], rtol=1e-4)


def test_inlet_is_radially_inward_and_exit_axial(datum):
    _, ml = datum
    assert scalar(ml.inlet.Vr) < 0.0
    assert scalar(ml.inlet.Vx) == pytest.approx(0.0, abs=1e-9)
    assert scalar(ml.outlet.Vr) == pytest.approx(0.0, abs=1e-9)
    assert abs(scalar(ml.inlet.Beta)) == pytest.approx(90.0, abs=1e-6)
    assert scalar(ml.outlet.Beta) == pytest.approx(0.0, abs=1e-6)


def test_expands(datum):
    _, ml = datum
    assert scalar(ml.outlet.Po / ml.inlet.Po) < 1.0
    assert scalar(ml.outlet.ho) < scalar(ml.inlet.ho)
    assert 0.0 < scalar(ml.eta_tt) < 1.0


@pytest.mark.parametrize("Alpha2", [0.0, 10.0, -10.0])
def test_euler_work(Alpha2):
    """The work out is the change in blade speed times swirl, with or
    without swirl at the exit."""
    ml = build(Alpha2=Alpha2).design().mean_line
    work = scalar(ml.inlet.ho - ml.outlet.ho)
    euler = scalar(ml.inlet.U * ml.inlet.Vt - ml.outlet.U * ml.outlet.Vt)
    assert work == pytest.approx(euler, rel=1e-4)


def test_inlet_lies_outside_the_exit_shroud(datum):
    config, ml = datum
    out = config.mean_line.backward(ml)
    assert scalar(out["r2s"]) < scalar(out["r1"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"PR_tt": 0.9},
        {"phi2": 0.0},
        {"Ma2_rel": 0.0},
        {"htr2": 1.0},
        {"DH": -1.0},
        {"Alpha1_rel": 90.0},
        {"Alpha2": -90.0},
        {"mdot": 0.0},
    ],
)
def test_refuses_unphysical_variables(kwargs):
    with pytest.raises(DesignError):
        build(**kwargs).design()


def test_refuses_an_inlet_inside_the_exit_shroud():
    with pytest.raises(DesignError, match="shroud radius"):
        build(DH=1.0, htr2=0.1, Ma2_rel=0.8).design()


def test_warns_of_a_supersonic_inlet(caplog):
    with caplog.at_level(logging.WARNING, logger="turbigen"):
        build(PR_tt=4.0, DH=1.2, Alpha1_rel=0.0).design()
    assert "supersonic" in caplog.text
