"""Boundary conditions for a meshed grid.

The mesher creates the patches; this puts the design's flow onto them. Like
:mod:`turbigen._run.guess` it is a free function of a grid and the machine it was
meshed from, so it can be run and inspected without solving anything.

Kept out of the mesher deliberately. Reference scales belong there because they
have to precede any flow being written at all, but boundary conditions are the
operating point --- the thing you vary while holding a mesh fixed. Baked into
the mesher, a speedline would cost a re-mesh per point.

Shaft speed is the clearest case of that, and it divides the same way: the
mesher decides *where* a wall is not attached to its row, and this decides *how
fast* everything turns. So a rotating patch is placed by geometry and valued
here, and changing the speed is a boundary condition rather than a redesign.

What a config says of these lives in :mod:`turbigen.bconds`: the
:class:`~turbigen.bconds.OperatingPoint` and the
:class:`~turbigen.bconds.InletProfile`. This applies them to a grid, and reads
back what a solution achieved.
"""

import dataclasses
import logging

import numpy as np

from turbigen._run import nozzle

logger = logging.getLogger("turbigen")

OMEGA_STATIONARY = 0.0
"""Angular velocity of a wall a `RotatingPatch` marks off [rad/s].

Zero, because every such wall a mesher places stands still: a casing over a
tip gap, and a `stationary` stretch of a duct's endwall
(:class:`turbigen.mesh.StationaryStretch`). It is named rather than written in
place because it is the value a contra-rotating wall would change, and because
zero here means "stationary in the absolute frame" rather than "no rotation
configured".
"""

RF_RADIAL_EQUILIBRIUM = 0.1
"""Relaxation factor on the exit radial-equilibrium profile [--].

The profile is re-derived from the solution every step, so it is a boundary
condition that follows the flow it is imposed on, and a loose relaxation is
what stops the two chasing each other. A tenth is ember's own default.
"""


def _spanwise(patch, values):
    """Return `values` laid out on `patch`'s own axes, spanwise.

    A bare ``(nspan,)`` array is documented as acceptable, and for three of the
    four setters it is. :meth:`ember.inlet.InletPatch.set_Beta` is the
    exception: it subtracts the face angle ``chi_node`` *before* the shape is
    checked, and that is already on the patch's axes, so a spanwise array
    broadcasts against it into a pitchwise-varying one and is then refused for
    varying pitchwise. Giving every setter the patch's own axes sidesteps that
    and keeps one shape for all four.
    """
    shape = [1] * len(patch.block_view.shape)
    shape[patch.span_dim] = -1
    return np.asarray(values, dtype=float).reshape(shape)


def apply(grid, machine, operating_point=None, inlet_profile=None):
    """Impose an operating point on `grid`, in place.

    Stagnation pressure and temperature and both flow angles go onto every
    inlet patch, static pressure onto every outlet patch, and each row's shaft
    speed onto its blocks and their walls. An operating point that states a
    mass flow additionally throttles the exit to it, the prescribed pressure
    becoming the controller's starting point rather than its answer.

    The exit pressure is a level and not a profile: the spanwise shape is
    radial equilibrium, re-derived from the solution each step, because
    swirling flow leaving a machine carries a radial pressure gradient that a
    single prescribed number would fight.

    Parameters
    ----------
    grid : ember.grid.Grid
        A meshed grid, which is modified.
    machine : Machine
        The design the grid was meshed from.
    operating_point : OperatingPoint or None
        Where to run it, as a departure from the design point. ``None`` is the
        design point itself, which is what a config that says nothing means.
    inlet_profile : InletProfile or None
        What feeds it, if not a uniform flow. A separate argument from the
        operating point, and not a field of it, because the same profile
        applies at every point of a characteristic: what feeds a machine does
        not change because you moved along its map.

    """
    inlet = machine.mean_line.inlet
    outlet = design_exit(machine)

    patches_in = grid.patches.inlet
    patches_out = grid.patches.outlet
    if not patches_in or not patches_out:
        raise ValueError(
            f"The grid has {len(patches_in)} inlet and {len(patches_out)} outlet "
            f"patches; boundary conditions need at least one of each."
        )

    apply_inlet(grid, machine, inlet_profile)

    P_out = exit_pressure(machine, operating_point)
    for patch in patches_out:
        patch.set_P(P_out)

        # Swirling exit flow has a radial pressure gradient, dp/dr = rho Vt^2/r,
        # and a flat imposed pressure fights it until flow is pushed back in at
        # the casing. So a radial-equilibrium profile, anchored at the hub and
        # updated from the solution each step, is added to the level `set_P`
        # enforces, which leaves the throttle free to set that level.
        patch.set_adjustment(radial_equilibrium=True, rf=RF_RADIAL_EQUILIBRIUM)
        patch.set_backflow_Po_To(outlet.Po, outlet.To)
        patch.set_backflow_Vt(outlet.Vt)

    apply_throttle(patches_out, machine, operating_point)

    # Every row on the same fraction of its design speed; both stations of a
    # row share a shaft, so the inlet value stands for the row.
    speed = 1.0 if operating_point is None else operating_point.speed
    apply_rotation(grid, machine.mean_line.Omega[0] * speed)

    logger.debug(
        f"Inlet Po={float(inlet.Po):.4g} Pa, To={float(inlet.To):.4g} K, "
        f"Alpha={float(design_inlet(machine).Alpha):.4g} deg; "
        f"outlet P={P_out:.4g} Pa"
    )


def apply_inlet(grid, machine, inlet_profile=None):
    """Impose the design's inlet flow on every inlet patch of `grid`, in place,
    redistributed over the span by `inlet_profile` if there is one."""
    inlet = machine.mean_line.inlet
    # The stagnation state is the same all along the inlet duct, but the swirl
    # angle is not
    Alpha_in = float(design_inlet(machine).Alpha)

    for patch in grid.patches.inlet:
        if inlet_profile is None:
            patch.set_Po_To(float(inlet.Po), float(inlet.To))
            patch.set_Alpha(Alpha_in)
            patch.set_Beta(float(inlet.Beta))
        else:
            # Evaluated per patch, on its own span fractions, so a profile is a
            # statement about the annulus rather than about a mesh.
            state = inlet_profile.state(patch.spf, inlet)
            patch.set_Po_To(
                _spanwise(patch, state["Po"]), _spanwise(patch, state["To"])
            )
            DAlpha = Alpha_in - float(inlet.Alpha)
            patch.set_Alpha(_spanwise(patch, state["Alpha"] + DAlpha))
            patch.set_Beta(_spanwise(patch, state["Beta"]))


def design_inlet(machine):
    """Return the design's flow at the domain inlet, a scalar mean line.

    Not the first station of the mean line, which is the first row's leading
    edge: the annulus starts ahead of it, through a duct whose area and radius
    can both change. Holding the leading edge's flow angle at the inlet would
    then deliver another swirl. Ahead of a radial turbine's rotor the flow
    speeds up and thins as it runs inwards, so its meridional velocity rises
    faster than its swirl does and the angle falls: the inlet's has to be the
    steeper, by a degree in seventy-seven for a swirl that would otherwise be
    a tenth short. So the flow is carried back along the duct as
    :func:`design_exit` carries it on to the outlet. A constant-area,
    constant-radius duct gives back the leading edge's state, as does a
    machine with no annulus. Computed once per machine and kept,
    :attr:`Machine.design_inlet`.
    """
    return machine.design_inlet


def design_exit(machine):
    """Return the design's flow at the domain exit, a scalar mean line.

    Not the last station of the mean line, which is the last row's trailing
    edge: the annulus carries on past it to the outlet, through a duct whose
    area and radius can both change. A radial compressor's vaneless diffuser
    raises the static pressure by a tenth on its way there, so holding the
    trailing edge's pressure at the outlet would ask for a different machine.
    So the flow is carried along the duct conserving mass, stagnation
    enthalpy, angular momentum and entropy, by
    :meth:`~turbigen.meanline.MeanLine.interpolate_to`. A constant-area,
    constant-radius duct gives back the trailing edge's state.

    Computed once per machine and kept, :attr:`Machine.design_exit`, since
    :func:`design_DP`, :func:`exit_pressure` and :func:`apply` each ask.
    """
    return machine.design_exit


def exit_flow(mean_line, annulus):
    """Return `mean_line` carried along the exit duct of `annulus` to the
    domain exit, a scalar mean line; see :func:`design_exit`, which is this
    applied to the design's own. Its last station where there is no annulus.
    """
    if annulus is None:
        return mean_line.outlet
    return mean_line.interpolate_to(annulus, [annulus.m_max])[0]


def design_DP(machine):
    """Return the inlet stagnation pressure and the design's pressure change to
    the domain exit, ``(Po_in, DP_design)`` [Pa], the scale every
    :attr:`OperatingPoint.DP_adjust` is measured on."""
    Po_in = float(machine.mean_line.inlet.Po)
    return Po_in, Po_in - float(design_exit(machine).P)


def DP_adjust_at(machine, P_exit):
    """Return the :attr:`OperatingPoint.DP_adjust` that holds `P_exit` at the
    domain exit of `machine` [--]; the inverse of :func:`exit_pressure`."""
    Po_in, DP_design = design_DP(machine)
    return (Po_in - P_exit) / DP_design - 1.0


def exit_pressure(machine, operating_point=None):
    """Return the static pressure to hold at exit [Pa].

    The design's own at the domain exit, :func:`design_exit`, moved by
    :attr:`OperatingPoint.DP_adjust`. Split out so that where a machine is
    being run can be read, and tested, without a grid.

    Parameters
    ----------
    machine : Machine
        The design, which supplies the pressure change to scale.
    operating_point : OperatingPoint or None
        ``None`` is the design point.

    Returns
    -------
    float

    """
    Po_in, DP_design = design_DP(machine)
    exit = design_exit(machine)
    P_out = float(exit.P)

    # Behind a choked throat the exit pressure only has to be low enough to
    # leave it choked: the isentropic one at the nozzle's exit Mach number,
    # from the inlet stagnation pressure, below the exit's at any speed a
    # compressor still raises pressure at
    if operating_point is not None and operating_point.nozzle_area is not None:
        P_nozzle = Po_in * nozzle.p_ratio(operating_point.nozzle_Ma, float(exit.gamma))
        logger.info(
            f"Operating point: choked nozzle, exit P={P_nozzle:.5g} Pa for "
            f"Ma={operating_point.nozzle_Ma:.3g} at exit."
        )
        return P_nozzle

    if operating_point is None or not operating_point.DP_adjust:
        return P_out

    # Signed, so that one line covers a machine that raises pressure and one
    # that drops it: DP_design is negative for a compressor, and a positive
    # adjustment makes it more negative -- more rise -- exactly as it makes a
    # turbine's more positive.
    DP = DP_design * (1.0 + operating_point.DP_adjust)

    P_out_now = Po_in - DP
    if P_out_now <= 0.0:
        raise ValueError(
            f"DP_adjust={operating_point.DP_adjust} asks for an exit pressure "
            f"of {P_out_now:.4g} Pa, which is not a pressure. The design's "
            f"pressure change is {DP_design:.4g} Pa."
        )

    logger.info(
        f"Operating point: DP={DP:.5g} Pa against a design {DP_design:.5g} Pa, "
        f"so exit P={P_out_now:.5g} Pa against a design {P_out:.5g} Pa."
    )
    return P_out_now


def exit_mdot(machine, operating_point=None):
    """Return the annulus mass flow to throttle the exit to [kg/s], or None.

    ``None`` whenever nothing asked for a throttle, which is what an absent
    ``operating_point`` and an absent :attr:`OperatingPoint.mdot_adjust` both
    mean. Split out from :func:`apply` for the same reason
    :func:`exit_pressure` is: where a machine is being run should be readable,
    and testable, without a grid.

    Parameters
    ----------
    machine : Machine
        The design, which supplies the mass flow to scale.
    operating_point : OperatingPoint or None
        ``None`` is the design point, prescribing pressure.

    Returns
    -------
    float or None

    """
    if operating_point is None or operating_point.mdot_adjust is None:
        return None

    # The machine outlet, because that is the station the throttled patch sits
    # at. On a machine that neither bleeds nor is fed part-way this is the
    # inlet value as well, but reading it where the patch is means a machine
    # that does one of those still throttles to the flow passing the exit.
    mdot_design = float(machine.mean_line.outlet.mdot)
    mdot = mdot_design * (1.0 + operating_point.mdot_adjust)

    logger.info(
        f"Operating point: throttling to mdot={mdot:.5g} kg/s against a "
        f"design {mdot_design:.5g} kg/s."
    )
    return mdot


def apply_throttle(patches_out, machine, operating_point=None):
    """Throttle the exit to a mass flow, or leave its pressure prescribed.

    Always one or the other, never neither: a patch that is not being
    throttled has its throttle *cleared*, so that applying an operating point
    twice to one grid says the same thing as applying it once. `bconds` exists
    to be re-run on a meshed grid --- that is what makes a speedline cost no
    re-mesh --- and a controller left wound up from the previous point would
    be the one piece of state that did not come back.

    Parameters
    ----------
    patches_out : list of ember.outlet.OutletPatch
        Every outlet patch on the grid.
    machine : Machine
        The design the grid was meshed from.
    operating_point : OperatingPoint or None

    """
    mdot = exit_mdot(machine, operating_point)

    if mdot is None:
        for patch in patches_out:
            patch.set_throttle(None)
        return

    # Refused here rather than at the march, where `ember.solver
    # ._validate_throttle` would catch it several stages later: this is the
    # place that knows the exit is one patch or many, and the answer does not
    # depend on anything a solve produces. Splitting the target between them
    # is not an alternative -- the split is only known once the answer is.
    if len(patches_out) > 1:
        raise ValueError(
            f"The grid has {len(patches_out)} outlet patches, and a mass flow "
            f"can only be throttled through one. Either mesh the exit as a "
            f"single patch or state DP_adjust instead of mdot_adjust."
        )

    (patch,) = patches_out

    # Per passage, which is what the patch measures: ember integrates the mass
    # flux over the faces it actually has, and the mesh carries one passage per
    # row. `Nb` is the same number `mixout` multiplies by to get back to the
    # annulus, so the two agree by construction.
    Nb = int(patch.block.Nb)
    patch.set_throttle(
        mdot / Nb, Kp=operating_point.throttle_Kp, Ki=operating_point.throttle_Ki
    )

    logger.debug(
        f"Throttling {patch.label!r} to {mdot / Nb:.5g} kg/s per passage, Nb={Nb}."
    )


def achieved(grid, machine, operating_point=None):
    """Return `operating_point` with the pressure a throttle reached, or None.

    The inverse of :func:`exit_pressure` composed with :func:`apply_throttle`:
    the throttle moved the exit pressure, and this says where to, in the units
    the config states a pressure in. ``None`` whenever there is nothing to say
    --- no throttle --- which leaves the caller's operating point as the caller
    wrote it.

    Recorded whether or not the throttle arrived: where it got to is nearer the
    pressure that passes the target than the guess it started from, which is
    the only other value there is to record. Whether it arrived is judged
    apart, by :func:`mdot_error` against :attr:`OperatingPoint.throttle_tol`.

    **The boundary level, not the mixed-out mean line.** They are different
    numbers: the mean line is cut at the design stations, 2% of a chord behind
    the trailing edge, and is mixed out at constant area, while this is the
    pitchwise-mean pressure imposed at the exit plane a duct further
    downstream. Only the boundary one reproduces the run when it is prescribed
    back, which is the whole purpose of recording it --- and
    :attr:`DP_adjust` is defined against the boundary, so only the boundary one
    is even the right quantity.

    Measured against the *nominal* pressure change, like every other
    :attr:`DP_adjust`, so a sweep that follows reads on one scale set by the
    design rather than one that moves with the solution.

    Parameters
    ----------
    grid : ember.grid.Grid
        The solved grid, read but not modified.
    machine : Machine
        The design it was meshed from.
    operating_point : OperatingPoint or None
        What was asked for.

    Returns
    -------
    OperatingPoint or None

    """
    if operating_point is None or operating_point.mdot_adjust is None:
        return None

    patches_out = grid.patches.outlet
    if len(patches_out) != 1:
        return None

    (patch,) = patches_out

    stats = patch.get_throttle_stats()
    if not stats["mdot_target"]:
        return None

    DP_adjust = DP_adjust_at(machine, float(patch.P_throttle))

    logger.info(
        f"Throttle finished at exit P={float(patch.P_throttle):.5g} Pa, which "
        f"is DP_adjust={DP_adjust:.5g}."
    )

    return dataclasses.replace(operating_point, DP_adjust=DP_adjust)


def mdot_error(config, result):
    """Return how far a throttled run's mass flow finished from its target, or
    None.

    A fraction of the target [--], positive for too much flow. ``None`` with
    no throttle, or without a mixed-out mean line.

    **Rebuilt from the result, not read off the controller.** The mixed-out
    flow at the machine outlet against :func:`exit_mdot`'s target, so that a
    stored result is judged the same way as the run that wrote it, and with
    nothing recorded beside it. The controller's own measure, at the exit
    patch a duct further on, agrees once the march has converged; before then
    the two differ, and this one is the flow the design is judged on.

    Parameters
    ----------
    config : Config
        What was run.
    result : Result
        What it achieved. A result read back without its machine has the
        machine designed again from `config`.

    Returns
    -------
    float or None

    """
    point = config.operating_point
    if point is None or point.mdot_adjust is None:
        return None
    if result is None or result.mixed_out is None:
        return None

    machine = result.machine if result.machine is not None else config.design()
    target = float(machine.mean_line.outlet.mdot) * (1.0 + point.mdot_adjust)
    return float(result.mixed_out.outlet.mdot) / target - 1.0


def apply_rotation(grid, Omega):
    """Set every row turning at its own angular velocity.

    A block's angular velocity is the frame its row is solved in, and every
    wall of that block turns with it unless a `RotatingPatch` says otherwise.
    So a shrouded row needs only the block speed, and the patches the mesher
    placed over tip gaps and on stationary stretches of a duct's endwalls are
    set to :data:`OMEGA_STATIONARY` --- the two halves of the same statement,
    made together so they cannot disagree.

    Parameters
    ----------
    grid : ember.grid.Grid
        A meshed grid, which is modified.
    Omega : array-like
        Angular velocity of each row [rad/s], shape ``(n_row,)``.

    """
    Omega_row = np.atleast_1d(np.asarray(Omega, dtype=float))

    rows = grid.rows
    if len(rows) != len(Omega_row):
        raise ValueError(
            f"The grid has {len(rows)} row(s) but the mean line has "
            f"{len(Omega_row)}; boundary conditions need one speed per row."
        )

    for i_row, (blocks, Omega_now) in enumerate(zip(rows, Omega_row)):
        for block in blocks:
            block.set_Omega(float(Omega_now))
            for patch in block.patches.rotating:
                patch.set_Omega(OMEGA_STATIONARY)

        logger.debug(f"Row {i_row}: Omega={float(Omega_now):.5g} rad/s")

    # No check that every rotating patch was reached: `grid.rows` puts every
    # block in some row, so the loop above visits them all, and a row count
    # mismatch is caught above. A missed patch would be loud anyway, because
    # `RotatingPatch` defaults to Omega=nan rather than zero.
