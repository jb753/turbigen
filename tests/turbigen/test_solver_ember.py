"""Tests for the ember solver members: their settings are ember's own."""

import dataclasses

import ember.solver
import pytest

from turbigen import solver
from turbigen.solver import Ember


def test_the_defaults_are_embers():
    """None is restated, so a config that sets nothing marches as ember would."""
    ours = Ember(n_step=1)
    theirs = ember.solver.Solver(n_step=1)
    for field in dataclasses.fields(theirs):
        assert getattr(ours, field.name) == getattr(theirs, field.name), field.name


def test_a_config_has_the_last_word():
    assert Ember(n_step=1, rf_mix=0.01).rf_mix == 0.01


def test_only_a_short_continuing_march_takes_the_restart_steps():
    ours = Ember(n_step=100, n_step_restart=20)
    assert ours.continuing().n_step == 100
    assert ours.continuing(short=True).n_step == 20
    assert Ember(n_step=100).continuing(short=True).n_step == 100


def test_restart_steps_fewer_than_are_averaged_are_refused():
    with pytest.raises(ValueError, match="n_step_restart=20 is shorter than"):
        Ember(n_step=100, n_step_avg=50, n_step_restart=20)
    with pytest.raises(ValueError, match="n_step_restart must be >= 0"):
        Ember(n_step=100, n_step_restart=-1)


def test_the_implicit_solver_has_embers_defaults():
    implicit_solver = pytest.importorskip("ember.implicit_solver")
    ours = solver.Implicit(n_step=1)
    theirs = implicit_solver.ImplicitSolver(n_step=1)
    for field in dataclasses.fields(theirs):
        assert getattr(ours, field.name) == getattr(theirs, field.name), field.name
    assert ours.type == "implicit"
    assert ours.soft(n_step=5).n_step == 5
    assert ours.restart().n_step_ramp == 0

    short = solver.Implicit(n_step=100, n_step_restart=20).continuing(short=True)
    assert (short.n_step, short.n_step_ramp, short.n_levels) == (20, 0, 0)
    assert short.tol_settle == ours.tol_settle
