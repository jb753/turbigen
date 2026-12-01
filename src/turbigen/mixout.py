"""Reducing a solved grid back to a mean line.

Cuts the flow at each design station, mixes each cut out to a uniform state,
and assembles them into a :class:`~turbigen.meanline.MeanLine` --- the *actual*
mean line, against which the nominal one can be compared.

A free function of a grid and the machine it was meshed from, like
:mod:`turbigen.guess` and :mod:`turbigen.bconds`, so it can be run on a
solution without re-running anything.
"""

import logging

import ember.average
import ember.cut
import numpy as np
from ember import set_iterative

logger = logging.getLogger("turbigen")


def mean_line(grid, machine, offset=None):
    """Return the mean line `grid` actually achieved, and its mixing loss.

    Parameters
    ----------
    grid : ember.grid.Grid
        A solved grid. Not modified.
    machine : Machine
        The design it was meshed from.
    offset : float, optional
        Cut plane offset, as a fraction of blade chord;
        :data:`~turbigen.machine.CUT_OFFSET` if not given.

    Returns
    -------
    MeanLine
        Mixed-out state at each design station, in the same shape as the
        nominal mean line.
    ndarray
        Specific entropy rise from mixing each cut to uniformity [J/kg/K], one
        per station in the same shape as the mean line. This is the loss the
        reduction itself introduces --- the mixed-out entropy less the
        mass-averaged entropy of the cut --- and it is independent of the area
        contraction, which is reversible.

    """
    # A copy of the nominal, so the actual starts with the annulus areas it was
    # designed for. Those are what the contraction below reports against, and a
    # cut cannot measure them.
    actual = machine.mean_line.copy()
    flat = actual.flat
    nominal = machine.mean_line.flat

    # Shaft speed comes from the grid, which is what the solver actually ran,
    # not from the design. Every `_rel` quantity depends on it, so an
    # off-design speed copied from the design would give plausible but wrong
    # relative Mach numbers.
    actual.set_Omega([float(blocks[0].Omega) for blocks in grid.rows])

    # One mixing loss per cut, filled in streamwise order and reshaped to the
    # mean line's (2, n_row) layout at the end -- `flat` runs inlet-to-outlet,
    # so station i is row i // 2, end i % 2.
    Ds_mix_flat = np.empty(2 * machine.annulus.n_row)

    for i_station, xr in enumerate(machine.cut_planes(offset)):
        try:
            cut = ember.cut.structured_traverse(grid, xr)
        except ValueError as err:
            raise ValueError(
                f"Could not cut the plane for station {i_station} at "
                f"{xr.tolist()}: {err}"
            ) from err

        # Contract the mixed-out state from the area the cut actually spans to
        # the design annulus area, so every station is reported at the area the
        # mean line was designed for. The cut covers one blade passage, hence
        # the blade count; only the meridional components of the area vector
        # count, the tangential one being the periodic faces.
        A_cut = float(np.linalg.norm(ember.average.total_area(cut)[:2]) * cut.Nb)
        Am_nominal = float(nominal[i_station].Am)
        AR = Am_nominal / A_cut

        logger.debug(
            f"Station {i_station}: A_cut={A_cut:.6g} m2 (Nb={cut.Nb}), "
            f"Am={Am_nominal:.6g} m2, AR={AR:.6g}"
        )

        try:
            mixed = ember.average.mix_out(cut, AR=AR)
        except Exception as err:
            raise ValueError(f"Could not mix out station {i_station}: {err}") from err

        # Mixing loss: entropy of the uniform state less the mass-averaged
        # entropy of the cut (the AR contraction is isentropic), both on the
        # same cut the metrics take their bands from.
        s_cut = float(ember.average.mass_average(cut.s, cut))
        Ds_mix_flat[i_station] = float(mixed.s) - s_cut

        # Dimensional state, not `mixed.conserved`. The cut carries the grid's
        # fluid and this mean line carries the design's, and those have
        # different datums -- conserved energy is measured from one, so copying
        # it across would silently reinterpret it.
        station = flat[i_station]
        station.set_r(float(mixed.r))
        station.set_P_T(float(mixed.P), float(mixed.T))
        station.set_Vx(float(mixed.Vx))
        station.set_Vr(float(mixed.Vr))
        station.set_Vt(float(mixed.Vt))

        # The mean line's continuity is rho Vm Am, with its pitch the station
        # line's normal, so Vm is the component through the station. The
        # mixed-out flow keeps its own pitch, which over-reads the flux normal
        # to the cut by 1 / cos of its angle to that normal. Re-expressed
        # isentropically along the nominal station's pitch at the mass flow
        # through the cut, holding stagnation enthalpy, entropy and swirl, so
        # the losses are unchanged.
        mdot_cut = float(ember.average.flow_mass(cut)) * cut.Nb
        try:
            set_iterative.set_ho_s_rhoVm_Vt_Beta(
                station,
                float(station.ho),
                float(station.s),
                mdot_cut / Am_nominal,
                float(station.Vt),
                Beta=float(nominal[i_station].Beta),
                supersonic=bool(mixed.Vm > mixed.a),
            )
        except RuntimeError as err:
            raise ValueError(
                f"Could not pass the mass flow of station {i_station} through "
                f"its design area: {err}"
            ) from err

    Ds_mix = Ds_mix_flat.reshape((machine.annulus.n_row, 2)).T

    return actual, Ds_mix
