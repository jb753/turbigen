"""Tests for putting the design's operating point onto a meshed grid.

No solve anywhere: `bconds.apply` is a pure function of a grid and the machine
it was meshed from, so every assertion here reads a patch or a block back.

Rotation gets most of the attention because it is the half that fails quietly.
A wall takes its block's angular velocity unless a `RotatingPatch` overrides
it, so a rotor with no patches is a *shrouded* rotor and one whose casing is
meant to stand still needs that saying. Get it backwards and the wall boundary
condition is wrong while every number on the page looks reasonable, which is
why the ember semantics this rests on are pinned here directly rather than
assumed.

Test cases:
- test_inlet_gets_the_design_stagnation_state: Po, To and both angles
- test_outlet_gets_the_design_static_pressure: the other end
- test_a_grid_without_an_inlet_is_refused: and one without an outlet
- test_each_row_turns_at_its_design_speed: the stator stationary, the rotor not
- test_a_shrouded_rotor_turns_every_wall: no patch means the block speed
- test_a_tip_gap_leaves_the_casing_standing_still: five walls turn, not six
- test_a_stator_turns_nothing: including its casing patch, if it has one
- test_speed_can_be_changed_without_re-meshing: what bconds is for
- test_a_placed_patch_is_unvalued_until_bconds_runs: nan, not a silent zero
- test_the_row_count_must_match: a mean line and a grid that disagree
- test_no_operating_point_is_the_design_point: what an absent section means
- test_the_pressure_change_scales_linearly: what DP_adjust exists for
- test_a_machine_that_raises_pressure_gets_more_rise: the sign convention
- test_a_turbine_and_a_compressor_move_oppositely: in pressure, not in duty
- test_an_adjustment_past_vacuum_is_refused: an exit pressure that is not one
- test_the_operating_point_reaches_the_outlet_patches: and nothing else moves
- test_the_operating_point_round_trips: an ordinary config node
- test_the_operating_point_is_not_a_design_variable: outside database.SUBTREE
- test_no_operating_point_leaves_the_exit_unthrottled: the default
- test_zero_adjustment_throttles_to_the_design_mass_flow: what zero means
- test_the_target_scales_with_the_adjustment: the same rule DP_adjust follows
- test_the_target_reaching_the_patch_is_per_passage: annulus over Nb
- test_a_throttled_exit_still_starts_from_the_design_pressure: both are set
- test_a_throttle_can_be_cleared_without_re_meshing: no state left behind
- test_only_one_outlet_patch_can_be_throttled: refused here, not at the march
- test_a_pressure_and_a_mass_flow_can_be_stated_together: a start and a target
- test_a_target_that_is_not_a_flow_is_refused: an adjustment of -1 or below
- test_the_throttle_round_trips: an ordinary config node
- test_a_characteristic_sweep_takes_the_throttle_off: a swept point is a pressure
- test_each_iteration_starts_from_where_the_last_settled: a field holds no pressure
- test_a_restart_starts_the_throttle_from_the_run_beside_it: and only when it can
- test_an_unthrottled_run_has_nothing_to_read_back: the pressure was an input
- test_the_pressure_a_throttle_settled_at_comes_back_as_DP_adjust: the inverse
- test_the_datum_is_the_nominal_pressure_change: one scale, the design's
- test_a_starting_guess_does_not_bias_what_is_read_back: in is not out
- test_a_throttle_that_has_not_arrived_is_read_back_all_the_same: nearer
- test_the_mass_flow_error_is_rebuilt_from_the_result: no field of its own
"""

import dataclasses
import types

import numpy as np
import pytest
from test_blade import blade, build

from turbigen import bconds
from turbigen._run import bconds as run_bconds
from turbigen._run import guess
from turbigen.config import Config

MESH = {"type": "h", "resolution_factor": 0.5, "dspf_mid": 0.1}
"""Coarse, because none of this depends on the mesh being fine."""

TIP = [blade(), blade(dchi_LE=2.0, tip=0.02)]
"""A two-row machine whose rotor has tip clearance."""


def meshed(blades=None):
    """Return the machine and grid for a two-row turbine, meshed but bare."""
    config = build(blades=blades, mesh=MESH)
    machine = config.design()
    return machine, config.mesh.mesh(machine)


@pytest.fixture(scope="module")
def shrouded():
    return meshed()


@pytest.fixture(scope="module")
def gapped():
    return meshed(blades=TIP)


def wall_speeds(block):
    """Return the wall angular velocity on each face, non-dimensional."""
    return {
        key.replace("omega_wall", "").replace("_nd", ""): float(np.max(value))
        for key, value in block.Omega_wall_nd.items()
    }


#
# INLET AND OUTLET
#


def test_inlet_gets_the_design_stagnation_state(shrouded):
    machine, grid = shrouded
    run_bconds.apply(grid, machine)

    inlet = machine.mean_line.inlet
    for patch in grid.patches.inlet:
        assert patch.Po == pytest.approx(float(inlet.Po), rel=1e-6)
        assert patch.To == pytest.approx(float(inlet.To), rel=1e-6)
        assert patch.Alpha == pytest.approx(float(inlet.Alpha), abs=1e-4)


def test_the_inlet_flow_is_carried_back_along_a_radial_duct():
    """Ahead of a radial turbine the flow speeds up and thins on its way in, so
    the angle that delivers the design's swirl to the rotor is steeper at the
    domain inlet than at the leading edge."""
    from test_radial_turbine import DATUM

    machine = Config.from_dict(
        {
            "fluid": {"type": "perfect", "cp": 1005.0, "gamma": 1.4, "mu": 1.8e-5},
            "mean_line": {"type": "radial_turbine", **DATUM},
            "annulus": {"type": "impeller", "AR_row": [0.35], "AR_gap": [0.5, 0.5]},
        }
    ).design()
    edge = machine.mean_line.inlet

    inlet = run_bconds.design_inlet(machine)

    assert inlet.r > 1.1 * edge.r
    assert inlet.r * inlet.Vt == pytest.approx(float(edge.r * edge.Vt), rel=1e-5)
    assert inlet.rho * inlet.Vm * inlet.Am == pytest.approx(
        float(edge.rho * edge.Vm * edge.Am), rel=1e-4
    )
    assert inlet.Po == pytest.approx(float(edge.Po), rel=1e-5)
    assert inlet.Alpha > edge.Alpha + 0.5


@pytest.mark.parametrize("DAlpha", [None, (3.0, 3.0)])
def test_the_inlet_patch_gets_the_domain_inlet_angle(shrouded, monkeypatch, DAlpha):
    """The angle the flow has at the domain inlet, not at the leading edge, and
    an inlet profile's perturbation on top of that."""
    machine, grid = shrouded
    edge = float(machine.mean_line.inlet.Alpha)
    monkeypatch.setattr(
        run_bconds, "design_inlet", lambda _: types.SimpleNamespace(Alpha=edge + 2.0)
    )
    profile = DAlpha and bconds.Sampled(spf=(0.0, 1.0), DAlpha=DAlpha)

    run_bconds.apply(grid, machine, inlet_profile=profile)

    expected = edge + 2.0 + (3.0 if DAlpha else 0.0)
    for patch in grid.patches.inlet:
        np.testing.assert_allclose(np.asarray(patch.Alpha), expected, atol=1e-3)


def test_outlet_gets_the_design_static_pressure(shrouded):
    machine, grid = shrouded
    run_bconds.apply(grid, machine)

    for patch in grid.patches.outlet:
        assert patch.P == pytest.approx(float(machine.mean_line.outlet.P), rel=1e-6)


def test_a_grid_without_an_inlet_is_refused(shrouded):
    machine, _grid = shrouded

    class Bare:
        patches = type("P", (), {"inlet": (), "outlet": ()})()

    with pytest.raises(ValueError, match="at least one of each"):
        run_bconds.apply(Bare(), machine)


#
# ROTATION
#


def test_each_row_turns_at_its_design_speed(shrouded):
    machine, grid = shrouded
    run_bconds.apply(grid, machine)

    Omega = np.asarray(machine.mean_line.Omega, dtype=float)[0]
    for blocks, Omega_row in zip(grid.rows, Omega):
        for block in blocks:
            assert float(block.Omega) == pytest.approx(Omega_row, rel=1e-6)

    # The stator stands still and the rotor does not, or nothing above is
    # testing anything.
    assert float(grid[0].Omega) == 0.0
    assert float(grid[1].Omega) > 1.0


def test_a_shrouded_rotor_turns_every_wall(shrouded):
    """The ember semantics this design rests on, asserted rather than assumed.

    Every face defaults to the block's own angular velocity, so a rotor needs
    no rotating patch at all to be shrouded. If that ever stopped being true,
    every rotor here would silently acquire a stationary casing.
    """
    machine, grid = shrouded
    run_bconds.apply(grid, machine)

    assert not grid.patches.rotating

    rotor = grid[1]
    speeds = wall_speeds(rotor)
    assert list(speeds.values()) == pytest.approx([float(rotor.Omega_nd)] * 6)


def test_a_tip_gap_leaves_the_casing_standing_still(gapped):
    """Five walls turn with the blade; the casing over the gap does not."""
    machine, grid = gapped
    run_bconds.apply(grid, machine)

    rotor = grid[1]
    speeds = wall_speeds(rotor)

    assert speeds["nj"] == pytest.approx(0.0)
    turning = [value for face, value in speeds.items() if face != "nj"]
    assert turning == pytest.approx([float(rotor.Omega_nd)] * 5)


def test_a_stator_turns_nothing(gapped):
    machine, grid = gapped
    run_bconds.apply(grid, machine)

    assert list(wall_speeds(grid[0]).values()) == pytest.approx([0.0] * 6)


def test_speed_can_be_changed_without_re_meshing(gapped):
    """What putting this in bconds rather than the mesher buys.

    A speedline varies one number over a fixed grid; if rotation were applied
    while meshing it would cost a mesh per point.
    """
    machine, grid = gapped

    slower = dataclasses.replace(machine, mean_line=machine.mean_line.copy())
    Omega = np.asarray(machine.mean_line.Omega, dtype=float)[0]
    slower.mean_line.set_Omega(0.5 * Omega)

    run_bconds.apply(grid, slower)

    assert float(grid[1].Omega) == pytest.approx(0.5 * Omega[1], rel=1e-5)
    # The casing is still stationary, not scaled with the shaft.
    assert wall_speeds(grid[1])["nj"] == pytest.approx(0.0)


def test_a_placed_patch_is_unvalued_until_bconds_runs():
    """Placement and value are separate steps, and the gap between them is
    loud.

    `RotatingPatch` defaults to `Omega = nan` rather than zero, so a grid that
    skipped this module would turn the solution to NaN rather than quietly run
    a rotor as though it were stationary -- which is exactly the failure the
    package had while nothing set rotation at all. There is no check for it in
    `apply_rotation` because there is no way to miss a patch: `grid.rows` puts
    every block in a row, so the loop reaches all of them.
    """
    machine, grid = meshed(blades=TIP)

    casing = grid.patches.rotating
    assert len(casing) == 1
    assert np.isnan(casing[0].Omega)

    run_bconds.apply(grid, machine)

    assert np.isfinite(grid.patches.rotating[0].Omega)


def test_the_row_count_must_match(shrouded):
    machine, grid = shrouded

    with pytest.raises(ValueError, match="one speed per row"):
        run_bconds.apply_rotation(grid, machine.mean_line.Omega[0, :1])


#
# THE OPERATING POINT
#
# A design states one condition; a machine has a whole characteristic. Reaching
# the rest of it changes the boundary conditions and nothing else, which is why
# this lives here and not in any design stage.
#


class Stub:
    """The two numbers `exit_pressure` reads, and nothing else.

    Lets the compressor case be tested without a compressor design: only the
    *sign* of the design pressure change distinguishes one, and that is exactly
    what the formula turns on.
    """

    def __init__(self, Po_in, P_out):
        end = lambda value: type("S", (), {"Po": value, "P": value})()
        self.mean_line = type("M", (), {"inlet": end(Po_in), "outlet": end(P_out)})()
        # No annulus, so the exit is the last station as given
        self.annulus = None
        self.design_inlet = self.mean_line.inlet
        self.design_exit = self.mean_line.outlet


def test_no_operating_point_is_the_design_point(shrouded):
    machine, _ = shrouded

    assert run_bconds.exit_pressure(machine, None) == pytest.approx(
        float(machine.mean_line.outlet.P)
    )
    assert run_bconds.exit_pressure(machine, bconds.OperatingPoint()) == pytest.approx(
        float(machine.mean_line.outlet.P)
    )


@pytest.mark.parametrize("adjust", [0.05, -0.1, 0.5])
def test_the_pressure_change_scales_linearly(shrouded, adjust):
    """The property the field exists for, and the one a pressure ratio does not
    have: the same number means the same fractional change at any Mach number.
    """
    machine, _ = shrouded
    Po_in = float(machine.mean_line.inlet.Po)
    DP_design = Po_in - float(machine.mean_line.outlet.P)

    P_out = run_bconds.exit_pressure(machine, bconds.OperatingPoint(DP_adjust=adjust))

    assert (Po_in - P_out) / DP_design == pytest.approx(1.0 + adjust)


def test_a_machine_that_raises_pressure_gets_more_rise():
    """The sign convention, which is the subtle half.

    A compressor's design pressure change is negative, so scaling it makes it
    more negative and the exit pressure higher. One formula, both machine
    types, and no machine type named anywhere.
    """
    compressor = Stub(Po_in=1.0e5, P_out=1.3e5)

    raised = run_bconds.exit_pressure(compressor, bconds.OperatingPoint(DP_adjust=0.5))

    assert raised > 1.3e5
    assert (1.0e5 - raised) / (1.0e5 - 1.3e5) == pytest.approx(1.5)


def test_a_turbine_and_a_compressor_move_oppositely():
    """Positive always means *more* pressure change, which is opposite
    directions in exit pressure and the same direction in duty."""
    turbine = run_bconds.exit_pressure(
        Stub(1.0e5, 0.7e5), bconds.OperatingPoint(DP_adjust=0.1)
    )
    compressor = run_bconds.exit_pressure(
        Stub(1.0e5, 1.3e5), bconds.OperatingPoint(DP_adjust=0.1)
    )

    assert turbine < 0.7e5
    assert compressor > 1.3e5


def test_an_adjustment_past_vacuum_is_refused():
    with pytest.raises(ValueError, match="not a pressure"):
        run_bconds.exit_pressure(Stub(1.0e5, 0.7e5), bconds.OperatingPoint(DP_adjust=3.0))


def test_the_operating_point_reaches_the_outlet_patches(shrouded):
    machine, grid = shrouded
    point = bconds.OperatingPoint(DP_adjust=0.1)

    run_bconds.apply(grid, machine, point)

    expected = run_bconds.exit_pressure(machine, point)
    for patch in grid.patches.outlet:
        assert patch.P == pytest.approx(expected, rel=1e-6)

    # And nothing else moved: the inlet is the design's whatever the exit does.
    for patch in grid.patches.inlet:
        assert patch.Po == pytest.approx(float(machine.mean_line.inlet.Po), rel=1e-6)


def test_the_operating_point_round_trips():
    from turbigen import Config

    config = build(mesh=MESH)
    config = dataclasses.replace(
        config, operating_point=bconds.OperatingPoint(DP_adjust=0.05)
    )

    assert Config.from_dict(config.to_dict()) == config
    assert config.to_dict()["operating_point"]["DP_adjust"] == 0.05


def test_the_operating_point_is_not_a_design_variable():
    """Outside `database.SUBTREE`, so two runs of one machine at different back
    pressures are one design run twice rather than two designs."""
    from turbigen._run import database

    assert "operating_point" not in database.SUBTREE


#
# THROTTLING TO A MASS FLOW
#
# The other way to state an operating point. A prescribed pressure lets the
# mass flow be whatever it draws; a throttle states the mass flow and lets the
# pressure be whatever holds it. The controller itself is ember's and is tested
# there --- what is checked here is that the target reaching it is the design's
# mass flow, through one passage rather than the whole annulus, and that a grid
# says the same thing when the operating point is applied to it twice.
#


def throttled(grid):
    """Return the mass flow target on each outlet patch, per passage [kg/s]."""
    return [patch.mdot_target for patch in grid.patches.outlet]


def test_no_operating_point_leaves_the_exit_unthrottled(shrouded):
    """The default, and what every config written before this said."""
    machine, grid = shrouded

    run_bconds.apply(grid, machine)
    assert throttled(grid) == [None]

    run_bconds.apply(grid, machine, bconds.OperatingPoint())
    assert throttled(grid) == [None]

    assert run_bconds.exit_mdot(machine, None) is None
    assert run_bconds.exit_mdot(machine, bconds.OperatingPoint()) is None


def test_zero_adjustment_throttles_to_the_design_mass_flow(shrouded):
    machine, _ = shrouded
    point = bconds.OperatingPoint(mdot_adjust=0.0)

    assert run_bconds.exit_mdot(machine, point) == pytest.approx(
        float(machine.mean_line.outlet.mdot)
    )


@pytest.mark.parametrize("adjust", [0.05, -0.1, 0.5])
def test_the_target_scales_with_the_adjustment(shrouded, adjust):
    """The same rule DP_adjust follows: a fraction of the design value, so
    zero is the design point and the number means the same thing anywhere."""
    machine, _ = shrouded
    mdot_design = float(machine.mean_line.outlet.mdot)

    mdot = run_bconds.exit_mdot(machine, bconds.OperatingPoint(mdot_adjust=adjust))

    assert mdot / mdot_design == pytest.approx(1.0 + adjust)


def test_the_throttle_gains_reach_the_patch(shrouded):
    """Its own defaults unless the operating point says otherwise."""
    machine, grid = shrouded
    (patch,) = grid.patches.outlet

    run_bconds.apply(grid, machine, bconds.OperatingPoint(mdot_adjust=0.0))
    assert (patch.Kp, patch.Ki) == pytest.approx((0.5, 0.002))

    point = bconds.OperatingPoint(mdot_adjust=0.0, throttle_Kp=25.0, throttle_Ki=0.1)
    run_bconds.apply(grid, machine, point)
    assert (patch.Kp, patch.Ki) == pytest.approx((25.0, 0.1))


def test_the_target_reaching_the_patch_is_per_passage(shrouded):
    """The one unit conversion in this, and the one that fails quietly: ember
    integrates the faces the mesh has, which is one passage, while the mean
    line's mass flow is the whole annulus."""
    machine, grid = shrouded
    run_bconds.apply(grid, machine, bconds.OperatingPoint(mdot_adjust=0.0))

    (patch,) = grid.patches.outlet
    Nb = int(patch.block.Nb)

    assert Nb > 1, "a per-passage target is indistinguishable from an annulus one"
    assert patch.mdot_target * Nb == pytest.approx(
        float(machine.mean_line.outlet.mdot), rel=1e-6
    )


def test_a_throttled_exit_still_starts_from_the_design_pressure(shrouded):
    """The throttle chooses which pressure, not whether one is imposed, so the
    patch must leave here with a pressure on it as well as a target."""
    machine, grid = shrouded

    run_bconds.apply(grid, machine, bconds.OperatingPoint(mdot_adjust=0.1))

    for patch in grid.patches.outlet:
        assert patch.P == pytest.approx(float(machine.mean_line.outlet.P), rel=1e-6)


def test_a_throttle_can_be_cleared_without_re_meshing(shrouded):
    """What `bconds` is for, applied to the piece of state that is not a
    number on a patch: a controller left wound up from the previous operating
    point would be the one thing that did not come back."""
    machine, grid = shrouded

    run_bconds.apply(grid, machine, bconds.OperatingPoint(mdot_adjust=0.2))
    assert throttled(grid) != [None]

    run_bconds.apply(grid, machine, bconds.OperatingPoint(DP_adjust=0.1))
    assert throttled(grid) == [None]


def test_only_one_outlet_patch_can_be_throttled(shrouded):
    """Refused where the exit is known to be several patches, rather than at
    the march, where ember would refuse it several stages later."""
    machine, grid = shrouded
    (patch,) = grid.patches.outlet

    with pytest.raises(ValueError, match="only be throttled through one"):
        run_bconds.apply_throttle(
            [patch, patch], machine, bconds.OperatingPoint(mdot_adjust=0.0)
        )


def test_a_pressure_and_a_mass_flow_can_be_stated_together(shrouded):
    """Not two answers to one question: the pressure is where the controller
    starts and the mass flow is what it steers to."""
    machine, grid = shrouded
    point = bconds.OperatingPoint(DP_adjust=0.1, mdot_adjust=0.0)

    run_bconds.apply(grid, machine, point)

    (patch,) = grid.patches.outlet
    assert patch.P == pytest.approx(run_bconds.exit_pressure(machine, point), rel=1e-6)
    assert patch.mdot_target is not None


@pytest.mark.parametrize("adjust", [-1.0, -1.5])
def test_a_target_that_is_not_a_flow_is_refused(adjust):
    with pytest.raises(ValueError, match="not a flow"):
        bconds.OperatingPoint(mdot_adjust=adjust)


def test_the_throttle_round_trips():
    from turbigen import Config

    config = build(mesh=MESH)
    config = dataclasses.replace(
        config, operating_point=bconds.OperatingPoint(mdot_adjust=0.05)
    )

    assert Config.from_dict(config.to_dict()) == config
    assert config.to_dict()["operating_point"]["mdot_adjust"] == 0.05


def test_a_characteristic_sweep_takes_the_throttle_off():
    """A swept point is a pressure, so the controller comes off at each one:
    left on, it would hold one mass flow and tabulate it as a map."""
    from turbigen._run import chic

    config = dataclasses.replace(
        build(mesh=MESH),
        operating_point=bconds.OperatingPoint(DP_adjust=0.05, mdot_adjust=0.0),
    )

    swept = chic.at(config, 0.1)

    assert swept.operating_point.mdot_adjust is None
    assert swept.operating_point.DP_adjust == 0.1


def test_each_iteration_starts_from_where_the_last_settled(tmp_path, monkeypatch):
    """A pass whose throttle recorded nothing leaves the last pressure standing,
    and what an iteration's input states is what it started from."""
    from turbigen import Result
    from turbigen._run import loop

    point = bconds.OperatingPoint(DP_adjust=0.05, mdot_adjust=0.0)
    config = dataclasses.replace(build(mesh=MESH), operating_point=point)
    settled = iter([0.2, None, 0.3])
    written, solved = [], []

    def solve(config_now, *_, **__):
        solved.append(config_now.operating_point.DP_adjust)
        DP_adjust = next(settled)
        reached = None
        if DP_adjust is not None:
            reached = dataclasses.replace(point, DP_adjust=DP_adjust)
        return Result(converged=True, operating_point=reached)

    monkeypatch.setattr(loop.pipeline, "solve", solve)
    monkeypatch.setattr(
        loop,
        "write_input",
        lambda cfg, *_: written.append(cfg.operating_point.DP_adjust),
    )

    runner = loop._Chain(out_dir=tmp_path)
    for i_iter in range(3):
        runner(config, i_iter)

    assert solved == [0.05, 0.2, 0.2]
    assert written == solved
    assert runner.DP_adjust == 0.3


@pytest.mark.parametrize(
    "point, stored, converged, expected",
    [
        ((0.05, 0.0), dict(DP_adjust=-0.5), True, -0.5),
        ((0.05, None), dict(DP_adjust=-0.5), True, None),
        ((0.05, 0.0), dict(DP_adjust=-0.5), False, None),
        ((0.05, 0.0), dict(DP_adjust=-0.5, nozzle_area=0.5), True, None),
    ],
)
def test_a_restart_starts_the_throttle_from_the_run_beside_it(
    monkeypatch, point, stored, converged, expected
):
    from turbigen import Result
    from turbigen._run import loop

    DP_adjust, mdot_adjust = point
    config = dataclasses.replace(
        build(mesh=MESH),
        operating_point=bconds.OperatingPoint(
            DP_adjust=DP_adjust, mdot_adjust=mdot_adjust
        ),
    )
    beside = dataclasses.replace(
        config, operating_point=bconds.OperatingPoint(**stored)
    )
    monkeypatch.setattr(
        loop, "_stored", lambda _: (beside, Result(converged=converged))
    )

    assert loop._field_DP_adjust(config, "run/restart.npz") == expected
    assert loop._field_DP_adjust(config, None) is None


#
# READING BACK WHERE A THROTTLE ENDED UP
#
# The pressure a throttled run reached is an outcome, not an input, and it is
# the one thing about the operating point that a solve can change. `achieved`
# is the inverse of `exit_pressure`: it reports where the controller put the
# exit, in the units the config states a pressure in, so the point can be
# archived, re-run, and swept from.
#


def settle(grid, machine, level, ratio=1.0):
    """Put the throttle at `level` [Pa], as a converged march would leave it.

    Through the patch's public interface only. The exit is prescribed at
    `level` and the target set to the mass flow the face carries, divided by
    `ratio`; one controller step then measures that flow, so with `ratio` one
    the error is exactly zero, nothing moves, and the throttle reads as arrived
    at `level`. The guess gives the face a flow to measure.
    """
    guess.apply(grid, machine)
    (patch,) = grid.patches.outlet
    Kp, Ki = patch.Kp, patch.Ki
    patch.set_P(level)

    # One step against any target, to measure the flow through the face
    patch.set_throttle(1.0, Kp=Kp, Ki=Ki)
    patch.update_target()
    mdot = patch.get_throttle_stats()["mdot_throttle"]

    # Setting the throttle clears the error sum, so this step starts afresh
    patch.set_throttle(mdot / ratio, Kp=Kp, Ki=Ki)
    patch.update_target()


def test_an_unthrottled_run_has_nothing_to_read_back(shrouded):
    """The exit pressure was an input, so there is nothing the run decided."""
    machine, grid = shrouded

    run_bconds.apply(grid, machine)
    assert run_bconds.achieved(grid, machine, None) is None
    assert run_bconds.achieved(grid, machine, bconds.OperatingPoint()) is None
    assert run_bconds.achieved(grid, machine, bconds.OperatingPoint(DP_adjust=0.1)) is None


def test_the_pressure_a_throttle_settled_at_comes_back_as_DP_adjust(shrouded):
    """The inverse of `exit_pressure`, so prescribing the answer reproduces the
    run --- which is the whole reason for recording it."""
    machine, grid = shrouded
    point = bconds.OperatingPoint(mdot_adjust=0.0)
    run_bconds.apply(grid, machine, point)

    design = run_bconds.exit_pressure(machine, point)
    settle(grid, machine, design - 1000.0)

    now = run_bconds.achieved(grid, machine, point)

    assert run_bconds.exit_pressure(machine, now) == pytest.approx(
        design - 1000.0, rel=1e-6
    )
    # And it is still the same run: the throttle is not cleared by reading it.
    assert now.mdot_adjust == 0.0


def test_the_datum_is_the_nominal_pressure_change(shrouded):
    """Measured against the design's own pressure change, like every other
    DP_adjust, so a sweep reads on one scale rather than a moving one."""
    machine, grid = shrouded
    point = bconds.OperatingPoint(mdot_adjust=0.0)
    run_bconds.apply(grid, machine, point)

    Po_in = float(machine.mean_line.inlet.Po)
    DP_design = Po_in - float(machine.mean_line.outlet.P)
    settle(grid, machine, Po_in - 1.1 * DP_design)

    now = run_bconds.achieved(grid, machine, point)

    assert now.DP_adjust == pytest.approx(0.1, rel=1e-4)


def test_a_starting_guess_does_not_bias_what_is_read_back(shrouded):
    """DP_adjust going in is where the controller starts; coming out it is
    where the controller finished, and the same finish reads the same way
    whatever it started from."""
    machine, grid = shrouded
    Po_in = float(machine.mean_line.inlet.Po)
    DP_design = Po_in - float(machine.mean_line.outlet.P)
    target = Po_in - 1.1 * DP_design

    seen = []
    for guess in (0.0, 0.08):
        point = bconds.OperatingPoint(DP_adjust=guess, mdot_adjust=0.0)
        run_bconds.apply(grid, machine, point)
        settle(grid, machine, target)
        seen.append(run_bconds.achieved(grid, machine, point).DP_adjust)

    assert seen[0] == pytest.approx(seen[1], rel=1e-6)


def test_a_throttle_that_has_not_arrived_is_read_back_all_the_same(shrouded):
    """Where a controller still moving got to is nearer the answer than the
    guess it started from, the only other value to record; whether it arrived
    is judged apart, on the result."""
    machine, grid = shrouded
    point = bconds.OperatingPoint(mdot_adjust=0.0)
    run_bconds.apply(grid, machine, point)

    settle(grid, machine, run_bconds.exit_pressure(machine, point) - 1000.0, ratio=1.05)
    (patch,) = grid.patches.outlet

    now = run_bconds.achieved(grid, machine, point)

    assert now.DP_adjust == pytest.approx(
        run_bconds.DP_adjust_at(machine, float(patch.P_throttle))
    )
    assert now.DP_adjust != 0.0


def test_the_mass_flow_error_is_rebuilt_from_the_result(shrouded):
    """The mixed-out flow against the target, so a stored result, read back
    without its machine, is judged as the run that wrote it was."""
    from turbigen import Result

    machine, _ = shrouded
    config = build(mesh=MESH)

    def error(point, **result):
        return run_bconds.mdot_error(
            dataclasses.replace(config, operating_point=point), Result(**result)
        )

    # A design run at its own mass flow is on target, and one asking for 5%
    # more is short of it by 1/1.05, with or without a machine to hand.
    designed = dict(machine=machine, mixed_out=machine.mean_line)
    assert error(bconds.OperatingPoint(mdot_adjust=0.0), **designed) == pytest.approx(
        0.0, abs=1e-6
    )
    more = bconds.OperatingPoint(mdot_adjust=0.05)
    assert error(more, **designed) == pytest.approx(1.0 / 1.05 - 1.0, rel=1e-5)
    assert error(more, mixed_out=machine.mean_line) == pytest.approx(
        1.0 / 1.05 - 1.0, rel=1e-5
    )

    # Nothing to say without a throttle or without an answer
    assert error(None, **designed) is None
    assert error(bconds.OperatingPoint(DP_adjust=0.1), **designed) is None
    assert error(more, machine=machine) is None


#
# A NON-UNIFORM INLET
#
# Perturbations from the mean line, so zero is uniform and an absent section is
# what this package did before there was one. The normalisation is the point:
# `DPo` is a fraction of inlet dynamic head, which is what a boundary layer is
# naturally measured in and what stays meaningful as a machine slows down.
#


def entropy(Po, To, cp=1005.0, gamma=1.4):
    """Specific entropy of a perfect gas, to within a constant [J/kg/K]."""
    return cp * np.log(To) - cp * (gamma - 1.0) / gamma * np.log(Po)


def spanwise(patch, name):
    """Return one prescribed quantity along the span, hub to casing.

    An inlet patch stores its prescription with the pitch dimension collapsed,
    since only the pitchwise mean is imposed, so this is a flatten rather than
    an average.
    """
    return np.asarray(getattr(patch, name)).ravel()


def with_profile(**profile):
    """A sampled inlet profile, as `bconds.apply` takes it."""
    return bconds.Sampled(**profile)


BOUNDARY_LAYER = {"spf": (0.0, 0.05, 0.95, 1.0), "DPo": (-1.0, 0.0, 0.0, -1.0)}
"""A hub and casing layer five per cent of span deep, losing all of the head."""


def test_no_profile_leaves_the_inlet_uniform(shrouded):
    """The regression test for the whole change."""
    machine, grid = shrouded

    run_bconds.apply(grid, machine, bconds.OperatingPoint(DP_adjust=0.1))

    for patch in grid.patches.inlet:
        assert np.ptp(np.asarray(patch.Po)) == pytest.approx(0.0)
        assert np.ptp(np.asarray(patch.Alpha)) == pytest.approx(0.0, abs=1e-4)


def test_a_deficit_of_one_loses_the_whole_dynamic_head(shrouded):
    """Which is what makes `DPo` a number that carries between machines."""
    machine, grid = shrouded
    inlet = machine.mean_line.inlet

    run_bconds.apply(grid, machine, None, with_profile(**BOUNDARY_LAYER))

    Po = spanwise(grid.patches.inlet[0], "Po")

    # At the walls the stagnation pressure has fallen to the static pressure:
    # all of the dynamic head, which is what a deficit of one means.
    assert Po[0] == pytest.approx(float(inlet.P), rel=1e-5)
    assert Po[-1] == pytest.approx(float(inlet.P), rel=1e-5)
    # And in the free stream it is the design value, untouched.
    assert Po.max() == pytest.approx(float(inlet.Po), rel=1e-5)


def test_a_deficit_past_the_whole_dynamic_head_is_clipped(shrouded):
    """More would leave nothing to drive the flow in, and reverse it."""
    machine, grid = shrouded
    inlet = machine.mean_line.inlet
    q = float(inlet.Po) - float(inlet.P)
    profile = with_profile(spf=(0.0, 0.5, 1.0), DPo=(-2.0, 0.0, 0.5))

    run_bconds.apply(grid, machine, None, profile)

    patch = grid.patches.inlet[0]
    DPo = (spanwise(patch, "Po") - float(inlet.Po)) / q
    wanted = profile.column("DPo", np.asarray(patch.spf).ravel())
    assert wanted.min() == pytest.approx(-2.0)
    # Held where it asks for too little, and as written everywhere else
    assert DPo == pytest.approx(np.maximum(wanted, -1.0), abs=1e-3)


@pytest.mark.parametrize("Alpha", [-35.0, 0.0, 77.0])
def test_a_yaw_angle_is_clipped_unless_the_design_is_as_steep(Alpha):
    """A profile that runs away stops short of ninety degrees; the inlet of a
    radial turbine, past the limit by design, is left as it was asked for."""
    inlet = types.SimpleNamespace(Po=1.2e5, P=1e5, To=310.0, T=300.0, Alpha=Alpha, Beta=0.0)
    spf = np.linspace(0.0, 1.0, 5)
    profile = bconds.Sampled(spf=tuple(spf), DAlpha=(-50.0, -5.0, 0.0, 5.0, 10.0))

    wanted = Alpha + profile.column("DAlpha", spf)
    if abs(Alpha) < 60.0:
        wanted = np.clip(wanted, -60.0, 60.0)
    assert profile.state(spf, inlet)["Alpha"] == pytest.approx(wanted)


def test_an_omitted_column_stays_uniform(shrouded):
    machine, grid = shrouded

    run_bconds.apply(grid, machine, None, with_profile(**BOUNDARY_LAYER))

    patch = grid.patches.inlet[0]
    assert np.ptp(np.asarray(patch.Po)) > 1.0
    assert np.ptp(np.asarray(patch.To)) == pytest.approx(0.0, abs=1e-4)
    assert np.ptp(np.asarray(patch.Alpha)) == pytest.approx(0.0, abs=1e-4)


def test_an_angle_perturbation_is_added_in_degrees(shrouded):
    machine, grid = shrouded
    nominal = float(machine.mean_line.inlet.Alpha)

    run_bconds.apply(grid, machine, None, with_profile(spf=(0.0, 1.0), DAlpha=(-2.0, 3.0)))

    Alpha = np.asarray(grid.patches.inlet[0].Alpha)
    assert Alpha.min() == pytest.approx(nominal - 2.0, abs=1e-3)
    assert Alpha.max() == pytest.approx(nominal + 3.0, abs=1e-3)


def test_equal_perturbations_in_Po_and_To_are_isentropic(shrouded):
    """The property the normalisation was chosen for.

    `(Po-P)/P` and `(To-T)/T` differ only by a factor of gamma, so perturbing
    both by the same fraction changes the velocity and not the entropy. It is
    what makes a clean distortion and a lossy one different statements rather
    than the same one with different numbers -- and it would rot silently if
    the two scales were ever changed independently.
    """
    machine, grid = shrouded
    shape = (0.0, -0.3, -0.3, 0.0)
    spf = (0.0, 0.2, 0.8, 1.0)

    run_bconds.apply(grid, machine, None, with_profile(spf=spf, DPo=shape, DTo=shape))

    patch = grid.patches.inlet[0]
    s = entropy(np.asarray(patch.Po), np.asarray(patch.To))

    # Second order in the perturbation, so small against cp rather than zero.
    assert np.ptp(s) / 1005.0 < 1e-3
    # And it really did perturb something.
    assert np.ptp(np.asarray(patch.Po)) > 100.0


def test_a_loss_alone_is_not_isentropic(shrouded):
    """The counterpart, or the test above would pass on a uniform inlet."""
    machine, grid = shrouded

    run_bconds.apply(grid, machine, None, with_profile(**BOUNDARY_LAYER))

    patch = grid.patches.inlet[0]
    s = entropy(np.asarray(patch.Po), np.asarray(patch.To))

    assert np.ptp(s) / 1005.0 > 1e-3


def test_the_profile_is_interpolated_onto_the_patch(shrouded):
    """A profile states the annulus, not the mesh, so it is evaluated wherever
    the patch's own span fractions happen to fall."""
    machine, grid = shrouded
    inlet = machine.mean_line.inlet
    q = float(inlet.Po) - float(inlet.P)

    run_bconds.apply(grid, machine, None, with_profile(spf=(0.0, 1.0), DPo=(-1.0, 0.0)))

    patch = grid.patches.inlet[0]
    expected = float(inlet.Po) + (patch.spf - 1.0) * q

    Po = np.asarray(patch.Po)
    for i_span, want in enumerate(expected):
        assert np.mean(Po[..., i_span, :]) == pytest.approx(want, rel=1e-5)


#
# WHAT A PROFILE MAY NOT BE
#


def test_a_profile_must_span_the_whole_annulus():
    """np.interp clamps, so a partial profile would hold its ends instead of
    saying it was incomplete."""
    with pytest.raises(ValueError, match="span the whole annulus"):
        bconds.Sampled(spf=(0.1, 0.9), DPo=(0.0, 0.0))


def test_a_profile_must_increase_from_hub_to_casing():
    with pytest.raises(ValueError, match="must increase"):
        bconds.Sampled(spf=(0.0, 0.6, 0.4, 1.0), DPo=(0.0,) * 4)


def test_a_column_must_match_the_span_fractions():
    with pytest.raises(ValueError, match="2 value.* against 3 span"):
        bconds.Sampled(spf=(0.0, 0.5, 1.0), DPo=(0.0, -1.0))


def test_a_profile_that_perturbs_nothing_is_refused():
    with pytest.raises(ValueError, match="perturbs nothing"):
        bconds.Sampled(spf=(0.0, 1.0))


def test_one_station_is_not_a_profile():
    with pytest.raises(ValueError, match="at least two span fractions"):
        bconds.Sampled(spf=(0.0,), DPo=(0.0,))


def test_the_profile_round_trips():
    from turbigen import Config

    config = dataclasses.replace(
        build(mesh=MESH), inlet_profile=with_profile(**BOUNDARY_LAYER)
    )

    assert Config.from_dict(config.to_dict()) == config
    assert config.to_dict()["inlet_profile"]["DPo"] == [-1.0, 0.0, 0.0, -1.0]


def test_the_profile_is_not_part_of_the_operating_point():
    """The same profile applies at every point of a characteristic.

    What feeds a machine --- a rig's intake, the stage upstream --- does not
    change because you moved along its map, so nesting the profile inside the
    operating point would say something false, and a `batch` over `DP_adjust`
    would copy the whole thing into every member.
    """
    from turbigen import Config

    with pytest.raises(ValueError, match="Unknown key"):
        Config.from_dict(
            {
                **build(mesh=MESH).to_dict(),
                "operating_point": {"DP_adjust": 0.1, "inlet": {"spf": [0.0, 1.0]}},
            }
        )


def test_a_profile_survives_a_characteristic_sweep():
    """`chic` replaces the operating point alone, so a top-level profile is
    carried through untouched -- by design now, rather than by luck."""
    from turbigen._run.chic import Chic
    from turbigen._run import chic

    config = dataclasses.replace(
        build(mesh=MESH),
        chic=Chic(),
        inlet_profile=with_profile(**BOUNDARY_LAYER),
    )

    moved = chic.at(config, 0.2)

    assert moved.operating_point.DP_adjust == pytest.approx(0.2)
    assert moved.inlet_profile == config.inlet_profile


#
# THE LEGENDRE FORM
#
# The same profile written as a series rather than as samples. It exists so
# that anything producing a profile analytically -- the repeating-stage
# iterator above all -- need not write it out as samples and lose accuracy
# doing so.
#


def test_a_legendre_profile_is_the_series_it_says():
    """Evaluated, not interpolated, so the patch's own resolution is what it
    is applied at."""
    from numpy.polynomial import legendre

    profile = bconds.Legendre(DPo=(0.4, -0.25, 0.10))
    spf = np.linspace(0.0, 1.0, 37)

    # The leading zero is the constant term this node refuses to carry.
    expected = legendre.legval(2.0 * spf - 1.0, [0.0, 0.4, -0.25, 0.10])

    assert profile.column("DPo", spf) == pytest.approx(expected)
    assert profile.order == 3


def test_a_legendre_profile_carries_no_level():
    """A profile redistributes; a level is the mean line's business, and one
    here would fight the design it is meant to perturb."""
    profile = bconds.Legendre(DPo=(0.4, -0.25, 0.10))
    spf = np.linspace(0.0, 1.0, 2001)

    # Legendre modes 1 upwards are orthogonal to the constant, so the span
    # average of any of them is zero.
    assert np.trapezoid(profile.column("DPo", spf), spf) == pytest.approx(0.0, abs=1e-6)


def test_an_omitted_legendre_column_is_zero():
    profile = bconds.Legendre(DAlpha=(1.0, 0.5))
    spf = np.linspace(0.0, 1.0, 11)

    assert profile.column("DPo", spf) == pytest.approx(np.zeros(11))
    assert np.ptp(profile.column("DAlpha", spf)) > 0.1


def test_the_two_forms_are_one_idea(shrouded):
    """A Legendre profile sampled densely and handed over as `sampled` gives
    the same boundary condition, which is what makes them a family rather than
    two features."""
    machine, grid = shrouded
    series = bconds.Legendre(DPo=(0.3, -0.2, 0.05))

    spf = np.linspace(0.0, 1.0, 401)
    samples = bconds.Sampled(spf=tuple(spf), DPo=tuple(series.column("DPo", spf)))

    run_bconds.apply(grid, machine, None, series)
    from_series = spanwise(grid.patches.inlet[0], "Po").copy()

    run_bconds.apply(grid, machine, None, samples)
    from_samples = spanwise(grid.patches.inlet[0], "Po")

    assert from_series == pytest.approx(from_samples, rel=1e-5)


def test_columns_of_different_order_are_refused():
    """One order for the whole profile, so a column cannot silently be fitted
    at a different resolution from its neighbours."""
    with pytest.raises(ValueError, match="same number of coefficients"):
        bconds.Legendre(DPo=(0.1, 0.2, 0.3), DAlpha=(1.0,))


def test_a_legendre_profile_that_perturbs_nothing_is_refused():
    with pytest.raises(ValueError, match="perturbs nothing"):
        bconds.Legendre()


def test_the_legendre_profile_round_trips():
    from turbigen import Config

    config = dataclasses.replace(
        build(mesh=MESH), inlet_profile=bconds.Legendre(DPo=(0.4, -0.25, 0.10))
    )

    assert Config.from_dict(config.to_dict()) == config
    assert config.to_dict()["inlet_profile"]["type"] == "legendre"


def test_a_profile_must_name_its_form():
    """A family, so `type:` chooses; there is no default form because neither
    is more obviously right than the other."""
    from turbigen import Config

    with pytest.raises(ValueError, match="type"):
        Config.from_dict(
            {**build(mesh=MESH).to_dict(), "inlet_profile": {"DPo": [0.1, 0.2]}}
        )


#
# MODAL PROFILES
#
# Legendre and POD profiles are one family: coefficients times modes, fitted
# by span rather than by however the stations were clustered.
#


def test_face_weights_cover_the_span():
    spf = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 41)))

    assert bconds.face_weights(spf).sum() == pytest.approx(1.0)
    assert np.all(bconds.face_weights(spf) > 0.0)


def test_a_modal_fit_drops_the_level_and_recovers_the_coefficients():
    spf = 0.5 * (1.0 - np.cos(np.pi * (np.arange(137) + 0.5) / 137))
    coefficients = (0.4, -0.25, 0.10)
    values = 0.3 + bconds.Legendre(DPo=coefficients).column("DPo", spf)

    fitted = bconds.LegendreModes().fit("DPo", spf, values, 3)

    assert fitted == pytest.approx(coefficients)


def test_the_weighted_fit_does_not_depend_on_how_the_span_is_sampled():
    """Clustering stations buys resolution; weighting stops it buying emphasis.
    The unweighted fit this replaced moved its coefficients by a quarter."""
    from numpy.polynomial import legendre

    def profile(spf):
        return (
            -np.exp(-spf / 0.08)
            - 0.5 * np.exp(-(1 - spf) / 0.05)
            + 0.2 * np.sin(np.pi * spf)
        )

    n = 137
    uniform = (np.arange(n) + 0.5) / n
    clustered = 0.5 * (1.0 - np.cos(np.pi * (np.arange(n) + 0.5) / n))

    def spread(a, b):
        return np.max(np.abs(np.asarray(a) - np.asarray(b))) / np.max(np.abs(a))

    modes = bconds.LegendreModes()
    weighted = spread(
        modes.fit("DPo", uniform, profile(uniform), 3),
        modes.fit("DPo", clustered, profile(clustered), 3),
    )
    unweighted = spread(
        legendre.legfit(2 * uniform - 1, profile(uniform), 3)[1:],
        legendre.legfit(2 * clustered - 1, profile(clustered), 3)[1:],
    )

    assert weighted < 0.01
    assert unweighted > 0.05


def test_a_pod_profile_is_its_modes(tmp_path):
    from test_pod import basis_file

    path, sha = basis_file(tmp_path)
    profile = bconds.Pod(basis=path, sha256=sha, DPo=(0.0, 2.0))
    modes = bconds.PodModes(path, sha)

    assert profile.column("DPo", modes.spf) == pytest.approx(
        2.0 * modes.table["DPo"][1]
    )
    assert profile.column("DTo", modes.spf) == pytest.approx(np.zeros(modes.spf.size))
    assert profile.identity == sha


def test_a_pod_profile_carries_no_level(tmp_path):
    from test_pod import basis_file

    path, sha = basis_file(tmp_path)
    profile = bconds.Pod(basis=path, sha256=sha, DPo=(0.4, -0.3, 0.2))
    spf = np.linspace(0.0, 1.0, 2001)
    column = profile.column("DPo", spf)

    rms = np.sqrt(np.trapezoid(column**2, spf))
    assert abs(np.trapezoid(column, spf)) < 1e-3 * rms


def test_a_pod_basis_needs_an_absolute_path(tmp_path, monkeypatch):
    from test_pod import basis_file

    _, sha = basis_file(tmp_path)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="absolute path"):
        bconds.Pod(basis="basis.npz", sha256=sha, DPo=(0.1,))


def test_a_rewritten_pod_basis_is_refused(tmp_path):
    from test_pod import basis_file

    path, _ = basis_file(tmp_path)

    with pytest.raises(ValueError, match="has changed"):
        bconds.Pod(basis=path, sha256="0" * 64, DPo=(0.1,))


def test_a_missing_pod_basis_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no POD basis"):
        bconds.Pod(basis=str(tmp_path / "absent.npz"), sha256="0" * 64, DPo=(0.1,))


def test_more_coefficients_than_modes_are_refused(tmp_path):
    from test_pod import N_MODE, basis_file

    path, sha = basis_file(tmp_path)

    with pytest.raises(ValueError, match="mode"):
        bconds.Pod(basis=path, sha256=sha, DPo=(0.1,) * (N_MODE + 1))


def test_the_pod_profile_round_trips(tmp_path):
    from test_pod import basis_file

    from turbigen import Config

    path, sha = basis_file(tmp_path)
    config = dataclasses.replace(
        build(mesh=MESH),
        inlet_profile=bconds.Pod(basis=path, sha256=sha, DPo=(0.4, -0.25)),
    )

    assert Config.from_dict(config.to_dict()) == config
    assert config.to_dict()["inlet_profile"]["type"] == "pod"


def test_a_pod_profile_is_one_idea_with_the_others(shrouded, tmp_path):
    """Sampled densely and handed over as `sampled`, a POD profile gives the
    same boundary condition, as a Legendre one does."""
    from test_pod import basis_file

    machine, grid = shrouded
    path, sha = basis_file(tmp_path)
    series = bconds.Pod(basis=path, sha256=sha, DPo=(0.3, -0.2, 0.05))

    spf = np.linspace(0.0, 1.0, 2001)
    samples = bconds.Sampled(spf=tuple(spf), DPo=tuple(series.column("DPo", spf)))

    run_bconds.apply(grid, machine, None, series)
    from_series = spanwise(grid.patches.inlet[0], "Po").copy()

    run_bconds.apply(grid, machine, None, samples)
    from_samples = spanwise(grid.patches.inlet[0], "Po")

    assert from_series == pytest.approx(from_samples, rel=1e-5)
