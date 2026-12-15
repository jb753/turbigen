"""Tests for the ember solver member: the defaults turbigen sets itself."""

import ember.solver

from turbigen.solver import Ember


def test_mixing_planes_relax_faster_than_embers_own():
    """Left at ember's, an axial stage's rotor diverged at its mixing plane."""
    default = Ember(n_step=1)
    assert (default.rf_mix, default.rf_exchange) == (0.05, 0.02)

    own = {f.name: f.default for f in ember.solver.Solver.__dataclass_fields__.values()}
    assert default.rf_mix > own["rf_mix"]
    assert default.rf_exchange > own["rf_exchange"]

    # A config still has the last word
    assert Ember(n_step=1, rf_mix=0.01).rf_mix == 0.01


def test_smoothing_follows_the_pressure_sensor():
    """The sensor and its factors go together: at ember's own second-order
    factor, meant as a constant, the sensor would smooth next to nothing."""
    default = Ember(n_step=1)
    assert default.adaptive_smoothing
    assert default.damp_shared
    assert (default.sf2, default.sf2_max, default.sf4) == (0.5, 0.3, 0.005)
