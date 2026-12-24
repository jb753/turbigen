"""Tests for reducing a solved grid back to a mean line.

The mixing itself is ember's, and it verifies its own conservation: the Newton
solve balances mass, both momentum components, angular momentum and energy to a
tolerance, and raises if it cannot. So what is worth testing here is the part
that is ours -- where the cuts are taken, how the mixed states are assembled
into a mean line, and that the equation of state is not lost on the way.

The solution these run on is a short march, so it is a transient rather than a
converged answer. That is enough: none of this depends on the flow being
settled, only on it being a valid field.

Test cases:
- test_actual_has_the_shape_of_the_nominal: assembled per station
- test_actual_keeps_the_design_annulus_area: what the AR contraction is for
- test_actual_reports_the_speed_the_grid_ran_at: and Omega, which does not
- test_actual_is_a_plausible_flow: finite, positive, roughly the design
- test_actual_is_not_reinterpreted_by_the_datum: the P/T/V transfer
- test_actual_carries_the_mass_flow_through_the_cut: flow oblique to station
- test_actual_is_at_the_design_radius: angular momentum held from the cut's
- test_mixing_loss_has_the_shape_of_the_mean_line: one value per station
- test_mixing_loss_is_a_real_entropy_rise: positive through the wake
- test_mixing_loss_builds_through_the_row: exit lossier than inlet
- test_mixing_loss_averages_the_structured_traverse_cut: one regrid for both
- test_a_cut_that_misses_the_grid_is_reported: names the station
"""

import types

import ember.average
import ember.cut
import numpy as np
import pytest

from turbigen._solution import mixout
from turbigen._solution import cuts
from turbigen._run import pipeline
from turbigen.config import Config

CASCADE = {
    "fluid": {"type": "perfect", "cp": 1005.0, "gamma": 1.4, "mu": 1.8e-5},
    "mean_line": {
        "type": "axial_row",
        "rotor": False,
        "phi": 0.766,
        "psi": -2.285,
        "Lam": 0.5,
        "Ma_blade": 0.3198,
        "htr": 0.99,
        "r_rms": 0.995,
        "Ys": 0.029,
    },
    "annulus": {
        "type": "fixed_axial_chord",
        "cx_row": [0.00525],
        "cx_gap": [0.0105, 0.0105],
    },
    "blades": [
        {
            "count": {"type": "Co", "Co": 0.7},
            "sections": [
                {
                    "spf": 0.5,
                    "dchi_LE": -10.0,
                    "dchi_TE": 2.0,
                    "camber": {"type": "quadratic"},
                    "thickness": {
                        "type": "taylor",
                        "R_LE": 0.05,
                        "t_max": 0.24,
                        "s_tmax": 0.3,
                        "t_TE": 0.03,
                        "tanwedge": 0.18,
                    },
                }
            ],
        }
    ],
    "mesh": {
        "type": "h",
        "resolution_factor": 0.25,
        "dm_LE": 0.001,
    },
    # A march too gentle to move the guess far in so few steps
    "solver": {
        "type": "ember",
        "n_step": 10,
        "n_step_log": 10,
        "n_stage": 0,
        "cfl": 0.4,
        "n_levels": 0,
        "sf_resid": 0.0,
        "sf2": 0.5,
        "dampin": 0.0,
    },
}
"""The single-row cascade from examples/turbine_cascade.yaml.

One row, so no mixing planes, and it holds together for long enough to give a
valid field -- unlike the two-row case elsewhere in these tests, which diverges
within a handful of steps.
"""



def mean_line(grid, machine):
    """Mix out `grid` at the design stations, as a run does off its cuts."""
    return mixout.mean_line(
        cuts.cut_planes(grid, machine), cuts.shaft_speeds(grid), machine
    )

@pytest.fixture(scope="module")
def solved():
    """A machine and a short march on it, enough to have a valid field."""
    config = Config.from_dict(CASCADE)
    _, machine, grid = pipeline.prepare(config)
    config.solver.solve(grid)
    return machine, grid


#
# WHAT COMES BACK
#


def test_actual_has_the_shape_of_the_nominal(solved):
    machine, grid = solved

    actual, _ = mean_line(grid, machine)

    assert actual.shape == machine.mean_line.shape
    assert actual.n_row == machine.mean_line.n_row


def test_actual_keeps_the_design_annulus_area(solved):
    """Which is what the AR contraction in the mix-out is for.

    Each cut is offset into a gap, where the annulus area differs from the
    station's, so the mixed state is contracted back to the design area. That
    makes the actual mean line comparable with the nominal station by station.
    """
    machine, grid = solved

    actual, _ = mean_line(grid, machine)

    np.testing.assert_allclose(
        np.asarray(actual.flat.Am, dtype=float),
        np.asarray(machine.mean_line.flat.Am, dtype=float),
        rtol=1e-12,
    )


def test_actual_reports_the_speed_the_grid_ran_at(solved):
    """Shaft speed comes from the grid, not from the design it was meshed from.

    It is the one quantity here that a cut genuinely cannot measure but the
    blocks were told, and what they were told is what the solver used. Copied
    from the design instead, an operating point that changed the speed would
    archive the speed it did *not* run at -- and `Ma_rel`, `Alpha_rel` and
    `V_rel` are all derived from it, so the whole relative frame would be wrong
    while every number stayed plausible.
    """
    machine, grid = solved

    # Stand in for an operating point: spin the grid after it was meshed.
    for block in grid:
        block.set_Omega(100.0)

    actual, _ = mean_line(grid, machine)

    assert np.all(np.asarray(actual.flat.Omega, dtype=float) == pytest.approx(100.0))
    # And the design it came from is untouched, this being a cascade at rest.
    assert np.all(np.asarray(machine.mean_line.flat.Omega, dtype=float) == 0.0)

    for block in grid:
        block.set_Omega(0.0)


def test_actual_is_a_plausible_flow(solved):
    machine, grid = solved

    actual, _ = mean_line(grid, machine)

    assert np.all(np.isfinite(np.asarray(actual.flat.P)))
    assert np.all(np.asarray(actual.flat.P) > 0.0)
    assert np.all(np.asarray(actual.flat.T) > 0.0)

    # Loosely in the region of the design; this is ten steps of a transient,
    # so the assertion is that it is the same machine, not that it is right.
    nominal = machine.mean_line.flat
    np.testing.assert_allclose(
        np.asarray(actual.flat.P, dtype=float),
        np.asarray(nominal.P, dtype=float),
        rtol=0.5,
    )


def test_actual_is_not_reinterpreted_by_the_datum(solved):
    """State crosses from the grid as P, T and velocity, not as conserved.

    A design and the grid meshed from it share one datum, so today the transfer
    would survive being written the wrong way. That is a property of the
    pipeline rather than of `mean_line`, and it can be taken away by any change
    upstream --- so the grid is put on a deliberately different datum here and
    the mixed-out temperature has to come across unchanged anyway. Conserved
    energy is measured from a datum and would arrive displaced by the gap
    between the two; pressure, temperature and velocity are not and do not.
    """
    machine, grid = solved

    grid = grid.copy()
    fluid = grid[0].fluid
    grid.set_fluid(fluid.change_datum(P_dtm=0.5 * fluid.P_dtm, T_dtm=0.5 * fluid.T_dtm))
    assert grid[0].fluid.T_dtm != machine.mean_line.fluid.T_dtm

    actual, _ = mean_line(grid, machine)

    T = np.asarray(actual.flat.T, dtype=float)
    T_nominal = np.asarray(machine.mean_line.flat.T, dtype=float)
    assert np.all(np.abs(T - T_nominal) < 0.25 * T_nominal)


def test_actual_carries_the_mass_flow_through_the_cut(solved):
    """The mean line's mass flow is the flux through the cut, however the flow
    is pitched to the station line.

    A uniform state, its velocity pitched at 10 deg to the cascade's radial
    station lines. The solver and the mixing conserve the flux normal to the
    cut, rho (V.n) A; the mean line's continuity is rho Vm Am. Holding the
    flow's own pitch, rho Vm Am over-reads that flux by 1 / cos(10 deg).
    """
    machine, grid = solved

    pitch = np.radians(10.0)
    grid = grid.copy()
    for block in grid:
        shape = block.shape
        block.set_P_T(np.full(shape, 1e5), np.full(shape, 300.0))
        V = np.zeros((*shape, 3))
        V[..., 0] = 100.0 * np.cos(pitch)
        V[..., 1] = 100.0 * np.sin(pitch)
        V[..., 2] = 30.0
        block.set_Vxrt(V)

    actual, _ = mean_line(grid, machine)

    for i_station, xr in enumerate(machine.cut_planes()):
        cut = ember.cut.structured_traverse(grid, xr)
        mdot_cut = float(ember.average.flow_mass(cut)) * cut.Nb
        assert float(actual.flat[i_station].mdot) == pytest.approx(
            mdot_cut, rel=1e-5
        ), f"station {i_station}"


#
# THE MIXING LOSS
#


def test_actual_is_at_the_design_radius(solved):
    """A cut stands off the blade, which in a radial duct puts it at another
    radius. The flow is carried to the station's as it would go there on its
    own: the same angular momentum, stagnation enthalpy, entropy and mass flow,
    so the swirl velocity is not the same.

    The cascade's cuts are at its stations' radius, so the stations are moved
    instead, at the same annulus area.
    """
    machine, grid = solved
    planes = cuts.cut_planes(grid, machine)
    Omega = cuts.shaft_speeds(grid)

    moved = machine.mean_line.copy()
    for station in moved.flat:
        station.set_r(0.96 * float(station.r))
    at_moved = types.SimpleNamespace(mean_line=moved, annulus=machine.annulus)

    here, Ds_here = mixout.mean_line(planes, Omega, machine)
    there, Ds_there = mixout.mean_line(planes, Omega, at_moved)

    np.testing.assert_allclose(there.r, moved.r, rtol=1e-6)
    np.testing.assert_allclose(there.Am, here.Am, rtol=1e-6)
    np.testing.assert_allclose(there.r * there.Vt, here.r * here.Vt, rtol=1e-5)
    np.testing.assert_allclose(there.Vt, here.Vt / 0.96, rtol=1e-5)
    np.testing.assert_allclose(there.rho * there.Vm, here.rho * here.Vm, rtol=1e-5)
    np.testing.assert_allclose(there.Po, here.Po, rtol=1e-5)
    np.testing.assert_allclose(there.To, here.To, rtol=1e-5)
    np.testing.assert_allclose(Ds_there, Ds_here)


def test_mixing_loss_has_the_shape_of_the_mean_line(solved):
    """One entropy rise per station, laid out like every other mean-line field."""
    machine, grid = solved

    actual, Ds_mix = mean_line(grid, machine)

    assert Ds_mix.shape == actual.shape
    assert np.all(np.isfinite(Ds_mix))


def test_mixing_loss_is_a_real_entropy_rise(solved):
    """Mixing a non-uniform wake to uniformity generates entropy.

    The trailing-edge cuts carry a wake, so their loss is unambiguously
    positive. The inlet cuts are not compared with them: they sit in a nearly
    uniform inflow whose fluxes a ten-step transient has not made
    conservative, so the mixing inequality can be off there by as much as the
    wake's rise is, which a percent change in pitch swings by thirty times.
    """
    machine, grid = solved

    _, Ds_mix = mean_line(grid, machine)

    assert np.all(Ds_mix[1] > 0.0)


def test_mixing_loss_builds_through_the_row(solved):
    """The trailing-edge cut carries a wake; the inlet cut is nearly uniform.

    So the outlet station's mixing loss must exceed the inlet's, even on a
    ten-step transient -- the wake is a geometric feature, not a converged one.
    """
    machine, grid = solved

    _, Ds_mix = mean_line(grid, machine)

    assert np.all(Ds_mix[1] > Ds_mix[0])


def test_mixing_loss_averages_the_structured_traverse_cut(solved):
    """The mass-averaged entropy behind the mixing loss is that of the
    structured traverse cut, so band averages taken on the same plane add up
    to it rather than to a different cut's."""
    machine, grid = solved

    _, Ds_mix = mean_line(grid, machine)

    nominal = machine.mean_line.flat
    for i_station, xr in enumerate(machine.cut_planes()):
        # Mixed out to the same area as mixout does, so only the averages
        # differ if the cuts do.
        cut = ember.cut.structured_traverse(grid, xr)
        A_cut = float(np.linalg.norm(ember.average.total_area(cut)[:2]) * cut.Nb)
        mixed = ember.average.mix_out(cut, AR=float(nominal[i_station].Am) / A_cut)
        s_cut = float(ember.average.mass_average(cut.s, cut))
        assert float(mixed.s) - s_cut == pytest.approx(
            Ds_mix.T.flat[i_station], rel=1e-6, abs=1e-9
        )


def test_a_cut_that_misses_the_grid_is_reported(solved, monkeypatch):
    """Which station failed, since ember's own error does not say."""
    machine, grid = solved

    # An offset does not do it: the annulus clamps a cut to its own inlet,
    # which lies on the grid's inlet face. Move the first plane well clear.
    x_min = min(float(block.x.min()) for block in grid)
    planes = [np.array(xr, dtype=float) for xr in machine.cut_planes()]
    planes[0][:, 0] = x_min - 1.0
    monkeypatch.setattr(type(machine), "cut_planes", lambda self, offset=None: planes)

    with pytest.raises(ValueError, match="station 0"):
        mean_line(grid, machine)
