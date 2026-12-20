"""Tests for the ember solver member: its settings are ember's own."""

import dataclasses

import ember.solver

from turbigen.solver import Ember


def test_the_defaults_are_embers():
    """None is restated, so a config that sets nothing marches as ember would."""
    ours = Ember(n_step=1)
    theirs = ember.solver.Solver(n_step=1)
    for field in dataclasses.fields(theirs):
        assert getattr(ours, field.name) == getattr(theirs, field.name), field.name


def test_a_config_has_the_last_word():
    assert Ember(n_step=1, rf_mix=0.01).rf_mix == 0.01
