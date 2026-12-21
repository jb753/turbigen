"""Spanwise curves through knot values, and their averages over a station.

What a spline spanwise design evaluates, and what the iterators that move its
knots fit a measured profile with, so that both use exactly one
representation: a natural cubic through the knots, straight beyond them.
"""

import ember.util
import numpy as np

N_QUAD = 1001
"""Points in the spanwise quadrature that normalises a shape."""


def spline(knots, values):
    """Return the spanwise curve through knot `values` at span fractions `knots`.

    A natural cubic inside the knots and straight beyond them; a constant for
    one knot, a line for two. Linear in the knot values, which is what lets
    :func:`fit_knots` fit a measured profile onto exactly the representation
    the design evaluates.
    """
    return ember.util.interp1d(knots, values, "linear")


def fit_knots(knots, spf_meas, y_meas, weights=None):
    """Return the knot values whose curve best fits a measured profile.

    Weighted linear least squares, with the curve through each unit knot
    vector as a basis function. A profile sampled from a curve on the same
    knots is recovered exactly.

    Parameters
    ----------
    knots : array_like, shape (n_knot,)
        Knot span fractions.
    spf_meas, y_meas : array_like, shape (n_meas,)
        Where the profile was measured, and its values there.
    weights : array_like, shape (n_meas,), optional
        Relative weight of each measurement, uniform by default.

    """
    knots = np.asarray(knots, dtype=float)
    spf_meas = np.asarray(spf_meas, dtype=float)
    y_meas = np.asarray(y_meas, dtype=float)
    w = np.ones_like(spf_meas) if weights is None else np.asarray(weights, float)

    basis = np.stack(
        [spline(knots, unit)(spf_meas) for unit in np.eye(knots.size)], axis=1
    )
    sqrt_w = np.sqrt(np.abs(w))
    fitted, *_ = np.linalg.lstsq(sqrt_w[:, None] * basis, sqrt_w * y_meas, rcond=None)
    return fitted


def station_radius(station, spf):
    """Return radius at span fractions on one mean-line station [m]."""
    spf = np.asarray(spf, dtype=float)
    return station.r_hub * (1.0 - spf) + station.r_cas * spf


def _quadrature(station, weight=None):
    """Return span fractions and normalised weights over a station's span.

    Area weights, radius on an annulus, times `weight` at each point if given.
    """
    s = np.linspace(0.0, 1.0, N_QUAD)
    w = station_radius(station, s)
    if weight is not None:
        w = w * weight(s)
    return s, w / np.trapezoid(w, s)


def area_average(knots, values, station):
    """Return the area average of the curve through knot `values` over the
    span of `station`."""
    s, w = _quadrature(station)
    return float(np.trapezoid(spline(knots, values)(s) * w, s))


def mass_average(knots, values, Vm_shape, station):
    """Return the mass average of the curve through knot `values` over the
    span of `station`.

    Weighted by the meridional velocity shape times radius, the mass flux of
    an annulus whose density is uniform, which is what a design assumes.
    """
    s, w = _quadrature(station, spline(knots, Vm_shape))
    return float(np.trapezoid(spline(knots, values)(s) * w, s))
