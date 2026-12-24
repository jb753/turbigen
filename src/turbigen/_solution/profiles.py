"""Spanwise profiles read off a solved grid's traverse planes.

Pitch-averaged over each spanwise face of a station's cut: the profile at any
station, the deficit leaving the machine, and that deficit fitted onto modes,
which a repeating-stage iterator feeds back to the inlet. What the spanwise
and repeating iterators measure, and what a POD basis is built from.
"""

import ember.average
import numpy as np

EXIT_COLUMNS = ("DPo", "DTo", "DAlpha")
"""The exit profile columns fitted for a repeating stage.

``DBeta`` is not among them: pitch angle at a repeating station is
essentially zero.
"""


def span_fractions(cut):
    """Return the span fraction of each *face* of a structured span cut.

    By arc length along the cut, not by index: the cut's spanwise nodes are
    the mesh's, clustered towards the endwalls, so an index fraction differs
    from the span fraction most at the walls, which is exactly where a profile
    is doing something.

    Faces rather than nodes because :func:`ember.average.mass_average` reduces
    over faces, so a nodal span fraction would be one longer than what it
    returns.
    """
    x = np.asarray(cut.x)[:, 0]
    r = np.asarray(cut.r)[:, 0]
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(r)))])
    spf = arc / arc[-1]
    return 0.5 * (spf[:-1] + spf[1:])


WALL_TRIM = 1
"""Stations dropped at each endwall before an exit profile is fitted.

The outermost face of the cut sits a fraction of a per cent of span from the
wall, where the pitch average reads the wall value itself. One face is enough
to keep that out of the fit; dropping half a per cent of span instead was
measured to change the fit error of the sweep10 profiles by nothing worth
having.
"""


def exit_profile(result, modes, order):
    """Return the modal coefficients of the profile leaving `result`.

    Cut the last station, mass-average each quantity over the pitch, subtract
    the mixed-out mean, normalise by that station's own dynamic head and
    dynamic temperature, drop the outermost station at each wall, and fit.

    Normalising by the *exit* station's own scales rather than the inlet's is
    what makes "repeating" mean the shape repeats: a stage raises or drops the
    level, and it is the redistribution about that level which comes round
    again.

    Parameters
    ----------
    result : Result
        A solved run.
    modes : turbigen.bconds.Modes
        The shapes to fit, whose :meth:`~turbigen.bconds.Modes.fit` is weighted
        by span rather than by how the cut clusters its stations.
    order : int
        Number of modes to fit. The constant is fitted and dropped, a profile
        being a redistribution rather than a level.

    Returns
    -------
    dict
        One tuple of `order` coefficients per column of :data:`EXIT_COLUMNS`.

    """
    spf, deficit, _ = exit_deficit(result)

    inner = slice(WALL_TRIM, spf.size - WALL_TRIM)
    return {
        name: modes.fit(name, spf[inner], deficit[name][inner], order)
        for name in EXIT_COLUMNS
    }


def _station_cut(result, k):
    """Return the structured traverse cut at station `k` of `result`.

    Parameters
    ----------
    result : Result
        A solved run.
    k : int
        Index into :attr:`turbigen._solution.cuts.Cuts.plane`: twice the row index for
        its inlet, one more for its outlet, -1 for the exit.

    Returns
    -------
    cut : ember.block.Block
        The cut, with span along axis 0 and pitch along axis 1, so that the
        pitch is an axis to average over.
    spf : (nspan,) array
        Span fraction of each spanwise face of `cut`.

    """
    cut = result.cuts.plane[k]
    return cut, span_fractions(cut)


def exit_deficit(result):
    """Return the pitch-averaged spanwise profile leaving `result`, unfitted.

    The measurement :func:`exit_profile` fits, kept apart so that the sampled
    profile itself can be studied: what order it needs, and where a fit to it
    goes wrong.

    Parameters
    ----------
    result : Result
        A solved run.

    Returns
    -------
    spf : (nspan,) array
        Span fraction of each face.
    deficit : dict
        ``DPo``, ``DTo``, ``DAlpha`` and ``DBeta`` at each `spf`, about the
        mixed-out mean, the first two in fractions of the scales below.
    scales : dict
        The mixed-out ``Po``, ``To``, ``Alpha``, ``Beta``, and the dynamic head
        ``q`` and dynamic temperature ``dT`` the deficits are normalised by.

    """
    cut = result.cuts.plane[-1]
    mean = ember.average.mix_out(cut)
    spf = span_fractions(cut)

    def pitchwise(values):
        """Mass-average `values` on the cut over the pitch, leaving the span.

        Mass-weighted rather than area-weighted, so a low-momentum wake cannot
        pull the profile around --- the same choice `_incidence` makes.
        """
        return ember.average.mass_average(values, cut, axes=(1,))

    # The scales are the exit station's own, and both vanish with the flow.
    q = float(mean.Po) - float(mean.P)
    dT = float(mean.To) - float(mean.T)

    deficit = {
        "DPo": (pitchwise(cut.Po) - float(mean.Po)) / q,
        "DTo": (pitchwise(cut.To) - float(mean.To)) / dT,
        "DAlpha": pitchwise(cut.Alpha) - float(mean.Alpha),
        "DBeta": pitchwise(cut.Beta) - float(mean.Beta),
    }

    scales = {
        "Po": float(mean.Po),
        "To": float(mean.To),
        "Alpha": float(mean.Alpha),
        "Beta": float(mean.Beta),
        "q": q,
        "dT": dT,
    }

    return spf, deficit, scales


def station_profile(result, k):
    """Return the pitch-averaged spanwise profile at station `k` of `result`.

    Every face of the cut, endwalls included; the iterator fitting it
    chooses which of them a fit uses.

    Parameters
    ----------
    result : Result
        A solved run.
    k : int
        Twice the row index for its inlet, one more for its outlet.

    Returns
    -------
    dict
        Each a ``(nspan,)`` array over the spanwise faces: span fraction
        ``spf``; mass flow ``mdot`` and annulus area ``area`` through each
        face's strip, as relative weights; cumulative mass fraction ``F`` at
        each face centre, hub to casing; and the mass-averaged meridional
        velocity ``Vm``, angular momentum ``rVt`` and stagnation enthalpy
        ``ho``.

    """
    structured, spf = _station_cut(result, k)

    def pitchwise(values):
        return ember.average.mass_average(values, structured, axes=(1,))

    mdot = np.abs(ember.average.flow_mass(structured, axes=(1,)))
    x = np.asarray(structured.x)[:, 0]
    r = np.asarray(structured.r)[:, 0]
    area = 0.5 * (r[1:] + r[:-1]) * np.hypot(np.diff(x), np.diff(r))

    return {
        "spf": spf,
        "mdot": mdot,
        "area": area,
        "F": (np.cumsum(mdot) - 0.5 * mdot) / np.sum(mdot),
        "Vm": pitchwise(np.asarray(structured.Vm)),
        "rVt": pitchwise(np.asarray(structured.r) * np.asarray(structured.Vt)),
        "ho": pitchwise(np.asarray(structured.ho)),
    }
