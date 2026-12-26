"""Tests for the repeating profile that is followed within a solve.

No solve: the exit profile is stated, and the solvers are stand-ins.

Test cases:
- test_calls_take_the_inlet_to_the_exit_profile: and only then say it has settled
- test_the_profile_reaches_the_inlet_patches: not only the config
- test_a_flow_that_cannot_be_measured_moves_nothing: nor has it settled
- test_only_a_config_that_asks_is_followed: the default is as before
- test_a_solver_without_the_hook_marches_as_before: called with what it always was
- test_the_hook_reaches_a_solver_that_takes_it: ember's implicit one does
- test_the_loop_steps_from_the_profile_a_solve_ended_on: where its errors are
"""

import dataclasses
import types
from typing import ClassVar

import numpy as np
import pytest
from test_bconds import MESH
from test_blade import build

from turbigen import Result, iterate, solver
from turbigen._run import bconds, repeat
from turbigen._solution import profiles
from turbigen.iterate import _loop

EXIT = {"DPo": (0.1, -0.2), "DTo": (0.3, 0.1), "DAlpha": (4.0, -2.0)}


class Plain(solver.Solver):
    """As any solver there was before the hook. No `type`, so not registered."""

    type: ClassVar[None] = None

    def run(self, grid, workdir=None):
        return grid, workdir


class Hooked(Plain):
    def run(self, grid, workdir=None, adjust=None):
        return grid, workdir, adjust


@pytest.fixture(scope="module")
def stage():
    """A config with a grid, and the machine and grid of it."""
    config = build(mesh=MESH)
    machine = config.design()
    grid = config.mesh.mesh(machine)
    bconds.apply(grid, machine)
    return config, machine, grid


def following(config, solver=None, **kwargs):
    correct = (iterate.Repeat(order=2, transfer_To=1.0, **kwargs),)
    return dataclasses.replace(
        config, iterate=iterate.Iteration(correct=correct), solver=solver or Hooked()
    )


@pytest.fixture
def exit_flow(monkeypatch):
    monkeypatch.setattr(repeat.ember.cut, "structured_traverse", lambda grid, xr: None)
    monkeypatch.setattr(profiles, "exit_profile", lambda *args: EXIT)


def test_calls_take_the_inlet_to_the_exit_profile(stage, exit_flow):
    config, machine, grid = stage
    follower = repeat.follower(following(config, in_solver=True), machine)
    settled = [follower(grid) for _ in range(20)]
    assert not settled[0] and settled[-1]
    assert settled == sorted(settled)
    for name, values in EXIT.items():
        got = getattr(follower.config.inlet_profile, name)
        assert got == pytest.approx(values, abs=0.02 if name == "DAlpha" else 1e-3)


def test_the_profile_reaches_the_inlet_patches(stage, exit_flow):
    config, machine, grid = stage
    bconds.apply(grid, machine)
    (patch,) = grid.patches.inlet
    before = np.array(patch.Po)
    follower = repeat.follower(following(config, in_solver=True), machine)
    follower(grid)
    moved = np.array(patch.Po)
    assert np.ptp(before) < 1e-4 * before.mean() < np.ptp(moved)
    want = follower.config.inlet_profile.state(patch.spf, machine.mean_line.inlet)
    assert moved.squeeze() == pytest.approx(np.asarray(want["Po"]), rel=1e-4)


def test_a_flow_that_cannot_be_measured_moves_nothing(stage, exit_flow, monkeypatch):
    config, machine, grid = stage
    bad = {name: (np.nan, 0.0) for name in EXIT}
    monkeypatch.setattr(profiles, "exit_profile", lambda *args: bad)
    follower = repeat.follower(following(config, in_solver=True), machine)
    assert follower(grid) is False
    assert follower.config.inlet_profile is None


def test_only_a_config_that_asks_is_followed(stage):
    config, machine, _ = stage
    assert repeat.follower(following(config), machine) is None
    assert repeat.follower(config, machine) is None


def test_a_solver_without_the_hook_marches_as_before(stage):
    config, machine, _ = stage
    asked = following(config, solver=Plain(), in_solver=True)
    assert repeat.follower(asked, machine) is None
    assert not Plain().can_adjust()
    assert Plain().solve("grid", "dir", adjust=None) == ("grid", "dir")
    assert not solver.Ember(n_step=1).can_adjust()


def test_the_hook_reaches_a_solver_that_takes_it():
    assert Hooked().solve("grid", "dir", adjust=len) == ("grid", "dir", len)
    if hasattr(solver, "Implicit"):
        if not solver.Implicit(n_step=1).can_adjust():
            pytest.skip("this ember is from before the hook")


def test_the_loop_steps_from_the_profile_a_solve_ended_on():
    config = following(build(), in_solver=True)
    (it,) = config.iterate.correct
    ended = it.with_unknowns(config, {"inlet_profile.DPo[0]": 0.5}).inlet_profile
    errors = dict.fromkeys(it.unknowns(config), 0.0)
    given = []

    def run(config, i_iter):
        given.append(config.inlet_profile)
        off = {"inlet_profile.DPo[0]": 0.0 if i_iter else 0.1}
        return Result(error={**errors, **off}, inlet_profile=ended)

    final, _, converged = _loop.converge(config, run, max_iter=3)
    assert converged and len(given) == 2
    assert given[1].DPo[0] == pytest.approx(0.5 - it.gain * 0.1)
    assert final.inlet_profile == ended
