"""Tests for the ember solver member: the defaults turbigen sets itself."""

import ember.solver

from turbigen.solver import Ember


def test_mixing_planes_relax_at_the_rates_they_were_proved_at():
    """Those a sweep of stages was run at; at 0.01 of each, which ember had, an axial
    stage's rotor diverged at its mixing plane."""
    default = Ember(n_step=1)
    assert (default.rf_mix, default.rf_exchange) == (0.05, 0.02)

    # A config still has the last word
    assert Ember(n_step=1, rf_mix=0.01).rf_mix == 0.01


def test_the_change_limiter_is_for_a_config_to_ask_for():
    assert Ember(n_step=1).dampin == 0.0


def test_smoothing_follows_the_pressure_sensor():
    """The sensor and its factors go together: at a second-order factor meant as
    a constant, the sensor would smooth next to nothing."""
    default = Ember(n_step=1)
    assert default.adaptive_smoothing
    assert (default.sf2, default.sf4) == (0.5, 0.005)
