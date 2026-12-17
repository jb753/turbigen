"""Distribute points with symmetric clustering."""

import warnings

import numpy as np

import turbigen.clusterfunc.check
import turbigen.clusterfunc.plateau
import turbigen.clusterfunc.single
import turbigen.clusterfunc.util
from turbigen.clusterfunc.exceptions import ClusteringException

N_NEWTON_MANY = 200
"""Most Newton steps :func:`smooth_many` takes; it needs a handful."""

STEP_MANY = 8.0
"""Most one Newton step of :func:`smooth_many` changes the curvature by."""


def fixed(dx0, dx1, N, x0=0.0, x1=1.0):
    """Double-sided clustering with fixed number of points.

    Generate a grid vector x of length N, by default over the unit interval.
    Use Vinokur stretching from specified spacings at x0 and x1. Expansion
    ratio and maximum spacing are not controlled.

    Parameters
    ----------
    dx0 float
        Boundary spacing at x0.
    dx1 float
        Boundary spacing at x1.
    N: int
        Number of points in the grid vector.
    x0: float
        Start value.
    x1: float
        End value.

    Returns
    -------
    x: array
        Grid vector of clustered points.

    """

    assert isinstance(N, int)

    if np.isclose(x0, x1):
        raise ClusteringException(
            "Cannot distribute points without distinct start and end points, "
            f"got x0={x0} and x1={x1}"
        )

    # Scale the unit distribution between the given values
    Dx = x1 - x0
    Dxa = np.abs(Dx)
    x = x0 + Dx * _unit_fixed(dx0 / Dxa, dx1 / Dxa, N)

    return x


def free(dx0, dx1, dmax, ERmax, x0=0.0, x1=1.0, mult=8):
    """Double-sided clustering between two values with with fixed number of points.

    Generate a grid vector x from x0 to x1. Use Vinokur stretching from
    specified spacings at x0 and x1. Increase the number of points until
    maximum spacing and expansion ratio criteria are satisfied.

    Parameters
    ----------
    dx0 float
        Boundary spacing at x0.
    dx1 float
        Boundary spacing at x1.
    dmax: float
        Maximum spacing.
    ERmax: float
        Expansion ratio > 1.
    x0: float
        Start value.
    x1: float
        End value.
    mult: int
        Choose a number of cells divisible by this factor.

    Returns
    -------
    x: array
        Grid vector of clustered points.

    """

    assert isinstance(mult, int)

    if np.isclose(x0, x1):
        raise ClusteringException(
            "Cannot distribute points without distinct start and end points, "
            f"got x0={x0} and x1={x1}"
        )

    # Scale the unit distribution between the given values
    Dx = x1 - x0
    Dxa = np.abs(Dx)
    x = x0 + Dx * _unit_free(dx0 / Dxa, dx1 / Dxa, dmax / Dxa, ERmax, mult)

    # Check mult
    assert not (len(x) - 1) % mult

    return x


def fixed_many(dx0, dx1, N):
    """Double-sided clustering of many unit intervals with a fixed number of points.

    What :func:`fixed` does for one pair of end spacings, for arrays of them at
    once, by the same Vinokur stretching and the same correction of its end
    spacings, each interval to the same tolerance.

    Parameters
    ----------
    dx0, dx1: array
        Boundary spacings at the start and end of each unit interval, shape (m,).
    N: int
        Number of points in each grid vector.

    Returns
    -------
    x: array
        Grid vectors on the unit interval, shape (m, N).

    """
    dx = np.stack(np.broadcast_arrays(dx0, dx1), axis=1).astype(float)
    dx_in = dx.copy()
    out = np.empty((len(dx), N))
    todo = np.ones(len(dx), dtype=bool)
    for _ in range(100):
        x = _vinokur_many(dx_in[todo], N)
        fac = np.stack((x[:, 1] - x[:, 0], x[:, -1] - x[:, -2]), axis=1) / dx[todo]
        done = (np.abs(fac - 1.0) < 1e-2).all(axis=1)
        idx = np.flatnonzero(todo)
        out[idx] = x
        todo[idx[done]] = False
        if not todo.any():
            break
        dx_in[idx[~done]] /= fac[~done]
    return out


def smooth_many(dx0, dx1, N):
    """Double-sided clustering of many unit intervals, the expansion ratio
    varying linearly along each.

    The log of the spacing a quadratic in index, through the boundary
    spacings at either end, its curvature set so the spacings sum to the
    interval. The ends are as asked exactly, and the ratio between adjacent
    spacings changes by the same factor at every point, where Vinokur
    stretching holds it nearly steady and then changes it all at one end.

    Parameters
    ----------
    dx0, dx1: array
        Boundary spacings at the start and end of each unit interval, shape
        (m,), summing to less than one.
    N: int
        Number of points in each grid vector.

    Returns
    -------
    x: array
        Grid vectors on the unit interval, shape (m, N).

    """
    dx = np.stack(np.broadcast_arrays(dx0, dx1), axis=1).astype(float)
    t = np.linspace(0.0, 1.0, N - 1)[None, :]
    line = np.log(dx[:, :1]) + np.log(dx[:, 1:] / dx[:, :1]) * t
    bump = t * (1.0 - t)

    # The log of the total is convex and rising in the curvature, a log of a
    # sum of exponentials of lines in it, so Newton's method from zero needs
    # no bracket: from above the root it falls on it without passing it, and
    # from below passes it once. Each step limited, so that one from where
    # the total is flat cannot overflow.
    c = np.zeros(len(dx))
    for _ in range(N_NEWTON_MANY):
        e = np.exp(line + c[:, None] * bump)
        T = e.sum(axis=1)
        g = np.log(T)
        if np.all(np.abs(g) < 1e-14):
            break
        step = -g * T / np.maximum((e * bump).sum(axis=1), 1e-300)
        c += np.clip(step, -STEP_MANY, STEP_MANY)
    else:
        raise ClusteringException("Double-sided clustering did not converge.")
    ds = np.exp(line + c[:, None] * bump)
    x = np.concatenate((np.zeros((len(dx), 1)), np.cumsum(ds, axis=1)), axis=1)
    return x / x[:, -1:]


def _vinokur_many(ds, N):
    """Two sided analytic clustering after Vinokur, for many intervals (m, 2)."""
    s0 = 1.0 / N / ds[:, 0]
    s1 = N * ds[:, 1]
    A = np.sqrt(s0 * s1)[:, None]
    B = np.sqrt(s0 / s1)
    xi = np.linspace(0.0, 1.0, N)[None, :]

    near = np.abs(B - 1.0) < 0.001
    below = (B < 1.0) & ~near
    above = (B >= 1.0) & ~near
    u = np.empty((len(B), N))
    b = B[near][:, None]
    u[near] = xi * (1.0 + 2.0 * (b - 1.0) * (xi - 0.5) * (1.0 - xi))
    D = _invert_sinx_x(B[below])[:, None]
    u[below] = 0.5 * (1.0 + np.tan(D * (xi - 0.5)) / np.tan(D / 2.0))
    D = _invert_sinhx_x(B[above])[:, None]
    u[above] = 0.5 * (1.0 + np.tanh(D * (xi - 0.5)) / np.tanh(D / 2.0))

    t = u / (A + (1.0 - A) * u)
    t -= t[:, :1]
    t /= t[:, -1:]
    return t


def _vinokur(ds, N):
    """Two sided analytic clustering function after Vinokur."""

    s0 = 1.0 / N / ds[0]
    s1 = N * ds[1]

    A = np.sqrt(s0 * s1)
    B = np.sqrt(s0 / s1)

    xi = np.linspace(0.0, 1.0, N)

    if np.abs(B - 1.0) < 0.001:
        # Eqn. (52)
        u = xi * (1.0 + 2.0 * (B - 1.0) * (xi - 0.5) * (1.0 - xi))
    elif B < 1.0:
        # Solve Eqn. (49)
        Dx = _invert_sinx_x(B)
        assert np.isclose(np.sin(Dx) / Dx, B, rtol=1e-1)
        # Eqn. (50)
        u = 0.5 * (1.0 + np.tan(Dx * (xi - 0.5)) / np.tan(Dx / 2.0))
    elif B >= 1.0:
        # Solve Eqn. (46)
        Dy = _invert_sinhx_x(B)
        assert np.isclose(np.sinh(Dy) / Dy, B, rtol=1e-1)
        # Eqn. (47)
        u = 0.5 * (1.0 + np.tanh(Dy * (xi - 0.5)) / np.tanh(Dy / 2.0))
    else:
        raise ClusteringException(f"Unexpected B={B}, s0={s0}, s1={s1}")

    t = u / (A + (1.0 - A) * u)

    # Force to unit interval
    t -= t[0]
    t /= t[-1]

    return t


def _invert_sinhx_x(y):
    """Return solution x for y = sinh(x)/x in Eqns. (62-67), for a scalar or
    an array of `y`, each branch on only the values it covers."""
    scalar = np.ndim(y) == 0
    y = np.atleast_1d(np.asarray(y, dtype=float))
    x = np.empty_like(y)
    near = y < 2.7829681
    y1 = y[near] - 1.0
    x[near] = np.sqrt(6.0 * y1) * (
        1.0
        - 0.15 * y1
        + 0.057321429 * y1**2.0
        - 0.024907295 * y1**3.0
        + 0.0077424461 * y1**4.0
        - 0.0010794123 * y1**5.0
    )
    v = np.log(y[~near])
    w = 1.0 / y[~near] - 0.028527431
    x[~near] = (
        v
        + (1.0 + 1.0 / v) * np.log(2.0 * v)
        - 0.02041793
        + 0.24902722 * w
        + 1.9496443 * w**2.0
        - 2.6294547 * w**3.0
        + 8.56795911 * w**4.0
    )
    return float(x[0]) if scalar else x


def _invert_sinx_x(y):
    """Return solution x for y = sin(x)/x from Eqns. (68-71), for a scalar or
    an array of `y`, each branch on only the values it covers."""
    scalar = np.ndim(y) == 0
    y = np.atleast_1d(np.asarray(y, dtype=float))
    x = np.empty_like(y)
    low = y < 0.26938972
    yl = y[low]
    x[low] = np.pi * (
        1.0
        - yl
        + yl**2.0
        - (1.0 + np.pi**2.0 / 6.0) * yl**3.0
        + 6.794732 * yl**4.0
        - 13.205501 * yl**5.0
        + 11.726095 * yl**6.0
    )
    y1 = 1.0 - y[~low]
    x[~low] = np.sqrt(6.0 * y1) * (
        1.0
        + 0.15 * y1
        + 0.057321429 * y1**2.0
        + 0.048774238 * y1**3.0
        - 0.053337753 * y1**4.0
        + 0.075845134 * y1**5.0
    )
    return float(x[0]) if scalar else x


def _unit_fixed(dx0, dx1, N, rtol=1e-2):
    """General double-side clustering with fixed number of points"""
    maxiter = 100
    dx = np.array([dx0, dx1])
    dx_in = np.copy(dx)
    for _ in range(maxiter):
        x = _vinokur(dx_in, N)
        dx_out = np.diff(x)[(0, -1),]
        fac_dx = dx_out / dx
        if (np.abs(fac_dx - 1.0) < rtol).all():
            break
        else:
            dx_in /= fac_dx
    return x


def _least_length(dx0, dx1, ER, n):
    """The shortest length `n` cells can fill, from `dx0` at one end and `dx1` at
    the other, none more than `ER` times shorter than the next. Adding cells only
    makes it longer."""
    i = np.arange(n)
    return np.maximum(dx0 * ER**-i, dx1 * ER ** (i - n + 1.0)).sum()


def _unit_free(dx0, dx1, dmax, ERmax, mult=8, rtol=1e-2):
    """General double-side clustering with free number of points"""
    n = 1
    maxiter = 1000
    flag = False
    with warnings.catch_warnings():
        warnings.filterwarnings("error")
        for _ in range(maxiter):
            N = mult * n + 1
            if N < 4:
                n += 1
                continue
            # Too many cells for the interval, as any more would be. The end
            # spacings are only met to within `rtol`
            if (1.0 - rtol) * _least_length(dx0, dx1, ERmax, N - 1) > 1.0:
                break
            try:
                x = _unit_fixed(dx0, dx1, N, rtol)
            except RuntimeWarning:
                n += 1
                continue
            dx = np.diff(x)
            ER = turbigen.clusterfunc.util.ER(x)
            if (ER < ERmax).all() and (dx <= dmax).all():
                flag = True
                break
            else:
                n += 1

    if not flag:
        raise ClusteringException(
            f"Could not double cluster with dx0={dx0}, dx1={dx1}, dmax={dmax},"
            f" ERmax={ERmax}"
        )

    return x


def plateau_fixed(dx0, dx1, dmax, ERmax, N, x0=0.0, x1=1.0, width=None):
    """Double-sided plateau clustering with fixed number of points.

    Generate a grid vector x of length N, by default over the unit interval.
    From the specified spacings at x0 and x1, grow geometrically and turn over
    onto a uniform plateau at the maximum spacing. The expansion ratio is
    lowered from its limit to fit the interval exactly. See
    :mod:`turbigen.clusterfunc.plateau`.

    Parameters
    ----------
    dx0 float
        Boundary spacing at x0.
    dx1 float
        Boundary spacing at x1.
    dmax: float
        Plateau spacing, which no cell exceeds.
    ERmax: float
        Expansion ratio limit > 1.
    N: int
        Number of points in the grid vector.
    x0: float
        Start value.
    x1: float
        End value.
    width: float
        Turnover half-width as a fraction of each ramp's length, in (0, 1].

    Returns
    -------
    x: array
        Grid vector of clustered points.

    """
    Dx = _interval(x0, x1)
    Dxa = np.abs(Dx)
    kwargs = {} if width is None else {"width": width}
    return x0 + Dx * turbigen.clusterfunc.plateau.unit_fixed(
        dx0 / Dxa, dx1 / Dxa, dmax / Dxa, ERmax, N, **kwargs
    )


def plateau_free(dx0, dx1, dmax, ERmax, x0=0.0, x1=1.0, mult=8, width=None):
    """Double-sided plateau clustering with free number of points.

    Generate a grid vector x from x0 to x1, with the fewest points, in a
    multiple of `mult` cells, that meet the end spacings, the maximum spacing
    and the expansion ratio limit. From each end the spacing grows
    geometrically and turns over onto a uniform plateau at the maximum
    spacing. See :mod:`turbigen.clusterfunc.plateau`.

    Parameters
    ----------
    dx0 float
        Boundary spacing at x0.
    dx1 float
        Boundary spacing at x1.
    dmax: float
        Plateau spacing, which no cell exceeds.
    ERmax: float
        Expansion ratio limit > 1.
    x0: float
        Start value.
    x1: float
        End value.
    mult: int
        Choose a number of cells divisible by this factor.
    width: float
        Turnover half-width as a fraction of each ramp's length, in (0, 1].

    Returns
    -------
    x: array
        Grid vector of clustered points.

    """
    Dx = _interval(x0, x1)
    Dxa = np.abs(Dx)
    kwargs = {} if width is None else {"width": width}
    return x0 + Dx * turbigen.clusterfunc.plateau.unit_free(
        dx0 / Dxa, dx1 / Dxa, dmax / Dxa, ERmax, mult, **kwargs
    )


def _interval(x0, x1):
    """Return the signed length of the interval, refusing an empty one."""
    if np.isclose(x0, x1):
        raise ClusteringException(
            "Cannot distribute points without distinct start and end points, "
            f"got x0={x0} and x1={x1}"
        )
    return x1 - x0
