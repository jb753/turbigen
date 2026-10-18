"""Quantities measured from a solved field and kept in the result.

A :class:`Metric` maps a config and a result to a dict of named numbers ---
scalars, or nested lists of them. Unlike a :class:`~turbigen.post.Post` it
returns data rather than figures, and unlike an
:class:`~turbigen.iterate.Iterator` nothing acts on what it measures: a metric
is a passive observation of the flow, written to ``result: metrics:`` so that a
run archived today can be mined later.

Keys are the metric's own business, derived from its type and parameters the
way an iterator derives ``dchi_TE[0]`` --- there is no user-supplied label.
"""

import logging
from typing import ClassVar

import ember.average
import ember.cut
import numpy as np
import scipy.spatial

import turbigen.entropy
import turbigen.loading
import turbigen.util
from turbigen.node import Node

logger = logging.getLogger("turbigen")

I_TIP = 2
"""Where the blade tips sit on the surface-type axis of `SurfaceDissipation`.

The endwalls and the blades are at 0 and 1, and are read by position like
every other pair of them in this package. The tips are named because they are
the one type whose absence means zero rather than unmeasured, and the line
saying so has to point at them.
"""


class Metric(Node):
    """Base for quantities measured from a solved field."""

    def evaluate(self, config, result):
        """Return ``{name: value}`` measured from `result`.

        Each `value` is a number or a nested list of numbers. Return an empty
        dict when the run gives nothing to measure --- no grid, or a diverged
        march --- exactly as a from-solution iterator's ``error`` does.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement evaluate(self, config, result)"
        )


def measure(config, result):
    """Return every configured metric's values, merged and made YAML-clean.

    Each metric is wrapped: it is an observation added after the CFD has already
    been paid for, so one that raises is logged and skipped rather than allowed
    to sink the run's output --- the same guard `solve` puts around mix-out and
    the design-comparison table.
    """
    merged = {}
    for m in config.metrics:
        try:
            values = m.evaluate(config, result)
        except Exception as err:
            logger.warning(f"Metric {m.type!r} could not be measured: {err}")
            continue

        for name, value in values.items():
            if name in merged:
                logger.warning(f"Two metrics both write {name!r}; keeping the last.")
            merged[name] = np.asarray(value, dtype=float).tolist()

    return merged


class SurfaceDissipation(Metric):
    r"""Denton's velocity-cubed estimate of boundary layer loss.

    Entropy generated in the boundary layers on the wetted walls of each row,
    after Denton (1993),

    .. math::
        \dot{S}_\mathrm{surf}
            = \int_\mathrm{surf} C_\mathrm{d}\,\frac{\rho V_s^3}{T}\,\mathrm{d}A

    where :math:`V_s` is the local velocity at the edge of the boundary layer.
    That is a real velocity of real fluid, not an idealised one: it is
    recovered from the surface static pressure by expanding isentropically from
    the entropy of the free stream entering *that row*, because reading it off
    the cell against the wall would return a velocity inside the layer rather
    than at its edge.

    Evaluated in the frame of each wall, which the cut carries --- so the
    casing over a tip gap is measured in the absolute frame while the blade
    below it is measured in the relative one, as the boundary layers on them
    are.

    The integral runs between the first and last mean-line cut planes, so the
    inlet and exit ducts are excluded and the surfaces bound the same control
    volume whose end states :attr:`~turbigen.result.Result.actual` reports.
    Loss in the gaps between rows is kept, attributed to the row whose blocks
    it sits in.
    """

    type: ClassVar[str] = "surface_dissipation"

    Cd: float = 0.002
    """Dissipation coefficient [--].

    Denton's classic value. The entropy rate is exactly linear in it, so a
    second instance at another value measures nothing a rescale would not
    give.
    """

    def evaluate(self, config, result):
        """Return the surface dissipation of each row.

        Returns
        -------
        dict
            ``Sdot_surf`` [W/K], ``A_surf`` [m^2] and ``Vcu_surf`` [m^5/s^3],
            each shaped ``(3, n_row)`` --- like the mean line in its second
            axis, but with the leading axis running over *surface type* where
            a mean line's runs over station: 0 for the endwalls, 1 for the
            blades and 2 for the blade tips. `A_surf` and `Vcu_surf` are
            integrated over the same faces, so `Vcu/A` says whether a change
            in loss came from area or from the velocity over it.

            The tips are their own row rather than added to the blades,
            because they are there only when a clearance is gridded: summed
            into the blades they would make a mesh change look like a design
            one. A row whose tip is pinched, or which has no clearance, reads
            zero there rather than `nan` --- there is no such surface, so
            there is no area for a loss to be generated on, which is a
            measurement and not a gap in one.

        """
        grid, machine = result.grid, result.machine
        if grid is None or machine is None or result.actual is None:
            return {}
        if result.history is not None and getattr(result.history, "diverged", False):
            return {}

        planes = machine.annulus.cut_planes()
        endwalls = turbigen.util.cut_endwalls(grid)
        blades = turbigen.util.cut_blade_surfs(grid)
        tips = turbigen.util.cut_blade_tips(grid)

        n_row = len(grid.rows)
        Sdot = np.full((3, n_row), np.nan)
        A = np.full((3, n_row), np.nan)
        Vcu = np.full((3, n_row), np.nan)

        for i_row in range(n_row):
            # The free stream entering this row, not the machine: a downstream
            # row's boundary layers grow in fluid that already carries the loss
            # of everything upstream, and an edge velocity referred to the
            # machine inlet would be a velocity nothing in the domain has.
            s_ref = float(result.actual[:, i_row].s[0])

            # Each surface type is a list of cuts of no fixed length: one
            # endwall is two faces on a plain row and three where a gridded
            # clearance splits the casing, and a blade is one surface or none.
            surfaces = (endwalls[i_row], blades[i_row] or [], tips[i_row])
            for i_surf, cuts in enumerate(surfaces):
                if not cuts and i_surf != I_TIP:
                    # A row whose blade surface could not be cut is not a row
                    # whose blades did not dissipate, so it is unmeasured
                    # rather than zero.
                    continue

                # A tip with no cut is the other thing: the surface is absent
                # rather than unreadable, because the clearance is pinched or
                # there is none, and an absent surface dissipates nothing.
                totals = np.zeros(3)
                for cut in cuts:
                    totals += _dissipation(cut, s_ref, self.Cd, planes)

                Sdot[i_surf, i_row], A[i_surf, i_row], Vcu[i_surf, i_row] = totals

        return {"Sdot_surf": Sdot, "A_surf": A, "Vcu_surf": Vcu}


def isentropic_velocity(cut, s_ref):
    r"""Return boundary-layer edge velocity over `cut`, referred to `s_ref`.

    Expanded isentropically from `s_ref` to the local static pressure, in the
    frame of the wall the cut was taken from. Given the cut's own entropy this
    returns the wall-relative speed exactly, which is what says the frame and
    the expansion are both right.

    Parameters
    ----------
    cut : ember.block.Block
        A 2D wall cut carrying the angular velocity of its own wall.
    s_ref : float
        Specific entropy of the free stream entering the row [J/kg/K].

    Returns
    -------
    ndarray
        Nodal edge velocity [m/s].

    """
    # Set in place on a copy, not chained off one: ember's setters return
    # nothing, as `post._isentropic_mach` also has to work around.
    isen = cut.copy(keep_patches=False)
    isen.set_P_s(cut.P, s_ref)

    # `ho_rel` is in the frame the cut carries, which is the wall's own; the
    # isentropic static enthalpy has no velocity in it and so no frame.
    return np.sqrt(2.0 * np.maximum(cut.ho_rel - isen.h, 0.0))


def _dissipation(cut, s_ref, Cd, planes):
    """Return ``(Sdot, A, Vcubed)`` over one wall cut, for the whole annulus.

    All three are integrated over the same faces, so they can be read against
    one another: an area that grew and a velocity that grew are told apart
    only if the surface they were measured on is the same.
    """
    Vs = isentropic_velocity(cut, s_ref)

    face = ember.average._node_to_face_2d
    dA = np.linalg.norm(cut.dA_quad, axis=-1, ord=2)
    rho, T, Vs = face(cut.rho), face(cut.T), face(Vs)

    keep = _within_the_machine(cut, planes)

    # One passage is meshed; the annulus has Nb of them.
    Nb = float(cut.Nb)
    return np.array(
        [
            Cd * np.sum(keep * rho * Vs**3 / T * dA) * Nb,
            np.sum(keep * dA) * Nb,
            np.sum(keep * Vs**3 * dA) * Nb,
        ]
    )


def _within_the_machine(cut, planes):
    """Return a face mask, true between the first and last cut planes.

    The domain runs into an inlet duct upstream and an exit duct downstream,
    and neither is machine. Bounding the integral by the same planes the mean
    line is reduced between makes what this measures comparable with what
    `result.actual` reports across them.
    """
    face = ember.average._node_to_face_2d
    xr = np.stack([face(cut.x), face(cut.r)], axis=-1)

    # Signed distance runs negative downstream of a plane. Checked rather than
    # trusted, because the sign follows from ember's normal convention and from
    # the order `cut_planes` lists its two points in, and it would invert
    # silently if either changed. The exit station is downstream of the inlet
    # one on any machine, which is what makes this a statement about the
    # convention rather than about an axial layout.
    exit_midpoint = planes[-1].mean(axis=0)[None]
    assert ember.cut.signed_distance(planes[0], exit_midpoint) < 0.0, (
        "signed distance is not negative downstream; the clip would keep the "
        "ducts and drop the machine"
    )

    after_inlet = ember.cut.signed_distance(planes[0], xr) <= 0.0
    before_exit = ember.cut.signed_distance(planes[-1], xr) >= 0.0

    return after_inlet & before_exit


class DiffusionFactor(Metric):
    r"""Peak-to-exit diffusion and circulation of each row.

    The isentropic surface Mach number is a distribution, and the amount it
    falls from its peak back to the trailing edge is what the boundary layer on
    the late suction surface has to survive,

    .. math::
        \mathit{DF} = \frac{\mathit{Ma}_{s,\mathrm{max}}}{\mathit{Ma}_{s,\mathrm{TE}}} - 1

    where the peak is the largest value on the suction surface and the
    trailing-edge value is the mean of the two sides of the cut. Where the peak
    sits is reported with it, and the circulation coefficient the blade drew
    beside both.

    **Read directly, nothing fitted.** The peak is the maximum of the data and
    `zeta_peak` the surface fraction of that node, so they exist for every
    blade that has a surface --- including one that accelerates all the way to
    its trailing edge, where `DF` can sit slightly below zero because the
    suction side reads under the mean of the two --- and `Co` is the integral
    round the whole cut.

    **The numbers** :class:`~turbigen.iterate.ClarkProfile` **steers.** Every
    one comes from :func:`turbigen.loading.surfaces`, so `zeta_peak` is Clark's
    ``z = l / L_surf`` from the geometric leading edge, `DF + 1` is its
    `Ma_peak`, and `Co` is the circulation it drives the blade count with. A
    metric and an iterator that disagreed would let a design be driven onto a
    target the report then contradicts.

    The isentropic Mach number is referred to the entropy entering *that row*,
    the same reference :class:`~turbigen.post.SurfacePlot` draws it against.
    """

    type: ClassVar[str] = "diffusion_factor"

    spf: tuple[float, ...] = (0.5,)
    """Span fractions to measure the surface distribution at [--]."""

    def evaluate(self, config, result):
        """Return the diffusion of each row, at each span fraction.

        Returns
        -------
        dict
            ``DF``, ``zeta_peak`` and ``Co`` [--], each shaped
            ``(n_spf, n_row)``. NaN for a row and span with nothing to measure:
            above a clearance gap, or a row with no blade.
        """
        del config

        if result.grid is None or result.machine is None:
            return {}
        if result.history is not None and getattr(result.history, "diverged", False):
            return {}

        shape = (len(self.spf), len(result.grid.rows))
        out = {name: np.full(shape, np.nan) for name in ("DF", "zeta_peak", "Co")}

        for i_row in range(shape[1]):
            for i_spf, spf in enumerate(self.spf):
                measured = turbigen.loading.surfaces(result, i_row, spf)
                if measured is None:
                    logger.debug(
                        f"Row {i_row} has no loading to measure at "
                        f"spf={spf:.2f}, so its diffusion there is unmeasured."
                    )
                    continue

                i_peak = int(np.argmax(measured.ma[0]))
                # In double precision: the cut is single, and a float32 scalar
                # over a Python float stays float32
                out["DF"][i_spf, i_row] = (
                    float(measured.ma[0][i_peak]) / measured.ma_TE - 1.0
                )
                out["zeta_peak"][i_spf, i_row] = measured.z[0][i_peak]
                out["Co"][i_spf, i_row] = measured.Co

        return out


class LossBreakdown(Metric):
    r"""Profile and secondary entropy loss of each row.

    The profile loss is what the stream surface through the middle of the span
    generates, clear of the endwalls: the band carrying the central `band` of
    the mass flow, found by mass fraction at the row's inlet and exit planes and
    mixed out at each,

    .. math::
        \Delta s_\mathrm{mid} = s_\mathrm{mix}(\text{exit band})
            - s_\mathrm{mix}(\text{inlet band}) \,.

    The secondary loss is the rest of the row's loss, everything the endwalls,
    their secondary flows and any tip clearance add to it,

    .. math::
        \Delta s_\mathrm{sec} = \Delta s_\mathrm{total} - \Delta s_\mathrm{mid} \,,

    where :math:`\Delta s_\mathrm{total}` is the entropy rise across the row in
    :attr:`~turbigen.result.Result.actual`. That is mixed out at both ends on
    the same planes, which is why the bands are mixed out too: an average of
    one against a mix-out of the other would count mixing in one term only.

    **The band is matched by mass fraction, not traced.** The central tenth of
    the flow at the exit is taken to be the central tenth at the inlet. Where
    the flow migrates radially through a row it is not quite the same fluid,
    and the split shifts accordingly.

    **Two normalisations.** A loss coefficient is referred to the row itself,

    .. math::
        Y = \frac{T_\mathrm{out}\,\Delta s}{\tfrac{1}{2}V_\mathrm{rel}^2} \,,

    with the static temperature at the row's exit and the relative dynamic head
    at its characteristic station, as the spanwise plot draws :math:`Y_s`. A
    lost efficiency is referred to the machine, after Denton (1993),

    .. math::
        \Delta\eta = \frac{T_\mathrm{exit}\,\Delta s}{|\Delta h_0|} \,,

    with the static temperature at the machine exit and the machine's work.
    The denominator is the same for every row, so lost efficiencies compare
    across rows and add. Summed over the rows they fall a little short of the
    machine's own :math:`T_\mathrm{exit}\,\Delta s/|\Delta h_0|`, because the
    gaps between the rows belong to none of them.
    """

    type: ClassVar[str] = "loss_breakdown"

    band: float = 0.1
    """Fraction of the mass flow in the central stream surface [--]."""

    def evaluate(self, config, result):
        """Return the profile and secondary loss of each row.

        Returns
        -------
        dict
            ``Ys_mid``, ``Ys_sec``, ``Deta_mid`` and ``Deta_sec`` [--], each
            shaped ``(n_row,)``. NaN for a row whose planes cannot be cut or
            whose band cannot be mixed out, and the lost efficiencies are NaN
            throughout on a machine with no rotating row, which does no work.
        """
        del config

        grid, machine, actual = result.grid, result.machine, result.actual
        if grid is None or machine is None or actual is None:
            return {}
        if result.history is not None and getattr(result.history, "diverged", False):
            return {}

        planes = machine.annulus.cut_planes()
        lo, hi = 0.5 - 0.5 * self.band, 0.5 + 0.5 * self.band

        n_row = len(grid.rows)
        Ds_mid = np.full(n_row, np.nan)
        for i_row in range(n_row):
            try:
                s_in, s_out = (
                    _band_entropy(grid, planes[2 * i_row + i], lo, hi) for i in (0, 1)
                )
            except (ValueError, RuntimeError, AssertionError) as err:
                logger.debug(f"Row {i_row} has no band loss to measure: {err}")
                continue
            Ds_mid[i_row] = s_out - s_in

        Ds_total = np.asarray(actual.s[1] - actual.s[0], dtype=float)
        Ds_sec = Ds_total - Ds_mid

        # One dynamic head per row, for the row's own loss coefficient.
        Y_per_Ds = np.array(
            [
                float(actual[:, i_row].T[-1])
                / float(actual.get_characteristic_station(i_row).halfVsq_rel)
                for i_row in range(n_row)
            ]
        )

        # One work for the whole machine, so every row's lost efficiency is in
        # the same currency. A machine that does not rotate does no work, and
        # its enthalpy change is round-off that must not be divided by.
        if all(float(blocks[0].Omega) == 0.0 for blocks in grid.rows):
            eta_per_Ds = np.nan
        else:
            eta_per_Ds = float(actual.outlet.T) / abs(float(actual.Dho))

        return {
            "Ys_mid": Y_per_Ds * Ds_mid,
            "Ys_sec": Y_per_Ds * Ds_sec,
            "Deta_mid": eta_per_Ds * Ds_mid,
            "Deta_sec": eta_per_Ds * Ds_sec,
        }


def _band_entropy(grid, xr, lo, hi):
    """Return the mixed-out entropy of the band `lo..hi` of mass on a plane."""
    cut = turbigen.util.cut_structured(grid, xr)
    if cut is None:
        raise ValueError(f"The plane at {np.asarray(xr).tolist()} misses the grid.")
    band = ember.average.mass_band(cut, lo, hi, axis=0)
    return float(ember.average.mix_out(band).s)


class LossBudget(Metric):
    r"""Where the machine's lost efficiency comes from, adding up to
    :math:`1 - \eta_\mathrm{tt}`.

    The mixed-out mean line behind :math:`\eta_\mathrm{tt}` is reached by mass
    averaging the flow along the machine and mixing it out only at the two
    ends. Its entropy rise is therefore exactly

    .. math::
        \Delta s = \sum_\mathrm{rows} \sum_b \frac{\dot{m}_b}{\dot{m}}
            \Delta\bar{s}_b
            + \sum_\mathrm{gaps} \Delta\bar{s}
            + \Delta s_\mathrm{mix}(\text{exit})
            - \Delta s_\mathrm{mix}(\text{inlet}) \,,

    with these terms:

    - **Bands of each row.** Each row's inlet and exit planes are split by mass
      fraction into the `fraction` of the flow next to the hub, the same next
      to the casing, and the main flow between. :math:`\Delta\bar{s}_b` is the
      rise in the band's mass-averaged entropy across the row.
    - **Gaps.** The rise in mass-averaged entropy from one row's exit plane to
      the next row's inlet plane, which on a mixing-plane solution includes
      what the interface generates.
    - **Mixing at the ends**, from :attr:`~turbigen.result.Result.Ds_mix`: the
      mixed-out entropy less the mass average at the machine's exit, which the
      machine is charged, and at its inlet, which it is credited, its inlet
      state being the mixed-out one too.

    Mixing at the planes between rows does not appear: a mass-averaged chain
    never mixes out there. Mixing out a row's ends, as :class:`LossBreakdown`
    does, books the same non-uniformity once as a loss at one row's exit and
    once as a credit at the next row's inlet.

    **One currency.** Every term is multiplied by the one factor
    :math:`(1 - \eta_\mathrm{tt}) / \Delta s` of the run, so the terms are
    lost efficiencies that add up to :math:`1 - \eta_\mathrm{tt}`, the
    efficiency itself and not an approximation to it. To the accuracy of the
    band split, that is: entropy is extensive, so mass averages over the bands
    add up to that of the plane, but `mass_band` interpolates linearly across
    the partial strips at its ends, which agrees with the whole plane only to
    a few parts in ten thousand.

    The middle band is ``main``, not ``mid``, which :class:`LossBreakdown`
    already writes for its midspan stream surface.

    **The bands are matched by mass fraction, not traced.** The tip band at a
    row's exit is the outer `fraction` of the flow there, which is not the
    fluid that entered the row in the outer `fraction`: secondary flows and tip
    leakage move fluid across the span. A band's loss is the entropy that
    leaves in it, not the entropy generated in it.
    """

    type: ClassVar[str] = "loss_budget"

    fraction: float = 0.2
    """Fraction of the mass flow in each of the hub and tip bands [--]."""

    def __post_init__(self):
        if not 0.0 < self.fraction < 0.5:
            raise ValueError(
                f"{self.type}.fraction is the mass in each endwall band, leaving "
                f"the rest between them, so it must satisfy 0 < fraction < 0.5, "
                f"got {self.fraction}."
            )

    def evaluate(self, config, result):
        """Return the lost efficiency of each term of the budget.

        Returns
        -------
        dict
            ``Deta_hub``, ``Deta_main`` and ``Deta_tip``, each ``(n_row,)``;
            ``Deta_gap``, ``(n_row - 1,)``; ``Deta_mix_out`` and
            ``Deta_mix_in``, scalars, the second a credit. All [--], with

            ``1 - eta_tt = sum(hub + main + tip) + sum(gap) + mix_out - mix_in``.

            NaN for a term whose planes cannot be cut, and NaN throughout on a
            machine with no rotating row, which has no efficiency.
        """
        del config

        grid, machine, actual = result.grid, result.machine, result.actual
        if grid is None or machine is None or actual is None or result.Ds_mix is None:
            return {}
        if result.history is not None and getattr(result.history, "diverged", False):
            return {}

        f = self.fraction
        bands = {"hub": (0.0, f), "main": (f, 1.0 - f), "tip": (1.0 - f, 1.0)}

        n_row = len(grid.rows)
        Deta = {name: np.full(n_row, np.nan) for name in bands}
        Deta["gap"] = np.full(n_row - 1, np.nan)
        Deta["mix_out"] = np.nan
        Deta["mix_in"] = np.nan
        keys = {name: f"Deta_{name}" for name in Deta}

        # Without a rotating row there is no work, so no efficiency to lose.
        if all(float(blocks[0].Omega) == 0.0 for blocks in grid.rows):
            return {keys[name]: value for name, value in Deta.items()}

        Ds = float(actual.outlet.s) - float(actual.inlet.s)
        per_Ds = (1.0 - float(actual.eta_tt)) / Ds
        Ds_mix = np.asarray(result.Ds_mix, dtype=float)
        Deta["mix_out"] = per_Ds * float(Ds_mix[1, -1])
        Deta["mix_in"] = per_Ds * float(Ds_mix[0, 0])

        # Mass-averaged entropy of each band, and of the whole plane, at every
        # plane in streamwise order: row i's inlet is 2 i, its exit 2 i + 1.
        planes = machine.annulus.cut_planes()
        s_bar = []
        for i_plane, xr in enumerate(planes):
            try:
                s_bar.append(
                    _band_entropies(grid, xr, [*bands.values(), (0.0, 1.0)])
                )
            except (ValueError, RuntimeError, AssertionError) as err:
                logger.debug(f"Plane {i_plane} has no entropy to average: {err}")
                s_bar.append(None)

        for i_row in range(n_row):
            s_in, s_out = s_bar[2 * i_row], s_bar[2 * i_row + 1]
            if s_in is None or s_out is None:
                continue
            for (name, (lo, hi)), a, b in zip(bands.items(), s_in, s_out):
                Deta[name][i_row] = (hi - lo) * per_Ds * (b - a)

        for i_gap in range(n_row - 1):
            s_in, s_out = s_bar[2 * i_gap + 1], s_bar[2 * i_gap + 2]
            if s_in is None or s_out is None:
                continue
            Deta["gap"][i_gap] = per_Ds * (s_out[-1] - s_in[-1])

        return {keys[name]: value for name, value in Deta.items()}


class LossSpan(LossBudget):
    """The name :class:`LossBudget` was first written to case files under.

    Kept so that those files still read, their runs being in the database; a
    new config should say ``loss_budget``.
    """

    type: ClassVar[str] = "loss_span"


def _band_entropies(grid, xr, bands):
    """Return the mass-averaged entropy of each band ``(lo, hi)`` of a plane."""
    cut = turbigen.util.cut_structured(grid, xr)
    if cut is None:
        raise ValueError(f"The plane at {np.asarray(xr).tolist()} misses the grid.")
    s = []
    for lo, hi in bands:
        band = ember.average.mass_band(cut, lo, hi, axis=0)
        s.append(float(ember.average.mass_average(band.s, band)))
    return s


class EntropyGeneration(Metric):
    r"""Each row's lost efficiency split between its endwalls, its blade
    boundary layers and its freestream alongside the blade, and the strips of
    the row upstream of its leading edge and downstream of its trailing edge,
    by where the entropy is generated.

    The entropy each primary cell generates comes from the second law,
    :func:`turbigen.entropy.cell_generation`: what the flow convects out of the
    cell and what heat conducts out of it. Summed over the cells of a row
    between its inlet and exit cut planes, it is the row's entropy generation,
    split first at the blade's edges:

    - **Upstream**, the cells between the inlet plane and the leading edge,
      and **downstream**, the cells between the trailing edge and the exit
      plane: whole strips, endwalls and all. Downstream of the trailing edge
      the generation is the base region and the wake mixing, the mechanism of
      the gap and exit mixing terms of :class:`LossBudget`, to which these
      strips belong; booking them there makes the row's own terms independent
      of how far past the blade the cut planes are put. The edges are where
      the blade's walls begin and end in the grid, at whichever span reaches
      furthest, so a cusp closing the trailing edge is downstream, with the
      wake it starts. Its seam carries an odd-even oscillation of the cell
      generation, which can make a strip ending inside it sum to less than
      nothing.

    and the cells alongside the blade, from edge to edge, into three regions,
    each `delta` thick where it has a thickness, `delta` being a fraction of
    the row's meridional chord at midspan:

    - **Endwall**, the cells within `delta` of the hub or the casing, measured
      in the meridional plane to the annulus lines.
    - **Blade**, the cells of the remainder in the first few pitchwise layers
      of the grid off a blade surface: as many layers, at each chordwise
      station, as lie within `delta` of the surface at midspan. Counted in
      grid layers rather than by distance at every cell because the layers
      follow the surface and a distance to it is costly to find; the count is
      fixed at midspan, so the region is `delta` thick there and follows the
      grid's spanwise spacing elsewhere. A cell is in it only where the face
      it is counted from is a wall, so a tip gap and the wake are not.
    - **Freestream**, every other cell alongside the blade: the passage, the
      outer parts of the boundary layers and the vortices, and any tip leakage
      clear of the casing.

    Unlike the bands of :class:`LossBudget`, these are regions of the passage
    and not of the flow through it, so what one generates is what it is
    charged: entropy convected or conducted across the boundary between them
    is not counted twice or moved. Heat conduction is reported on its own as
    ``Deta_q_endwall`` and ``Deta_q_blade``, the share of each wall region's
    generation it carries out, which a split of convected entropy alone would
    book to its neighbour.

    **Rescaled to the row's own rise.** The cells do not sum to quite the
    entropy that crosses the planes: ember's artificial dissipation is a
    filter on the nodes and not a flux through faces, so some of the entropy
    it makes is carried by no face. All five parts are therefore scaled by
    one factor per row, to add up to the row's rise in mass-averaged entropy
    between its planes, the sum of the row's three bands in
    :class:`LossBudget`. That puts the numerical entropy pro rata on the
    generation the cells do resolve. How much they resolve is reported as
    ``rec_cells``, which should sit a little below one and stay put across
    a sweep; a factor that tracks a design variable would be a numerical loss
    with a trend of its own.

    **One currency.** As :class:`LossBudget`, every term is multiplied by the
    run's :math:`(1 - \eta_\mathrm{tt}) / \Delta s`.

    **H-meshes only.** The regions are found by grid index: one block per row,
    hub and casing its spanwise boundaries, the blade on its pitchwise ones.
    Any other topology raises rather than return regions that mean something
    else.
    """

    type: ClassVar[str] = "entropy_generation"

    delta: float = 0.03
    """Thickness of the endwall and blade regions, as a fraction of the row's
    meridional chord at midspan [--]."""

    def __post_init__(self):
        if not self.delta > 0.0:
            raise ValueError(
                f"{self.type}.delta is the thickness of the wall regions, so "
                f"it must be positive, got {self.delta}."
            )

    def evaluate(self, config, result):
        """Return the endwall, blade and freestream lost efficiency of each row.

        Returns
        -------
        dict
            ``Deta_upstream``, ``Deta_endwall``, ``Deta_blade``, ``Deta_free``
            and ``Deta_downstream`` [--], each ``(n_row,)``, adding up to the
            row's bands in :class:`LossBudget`;
            ``Deta_q_endwall`` and ``Deta_q_blade`` [--], the conducted part of
            each wall region's generation, before rescaling; and ``rec_cells``
            [--], the fraction of the row's entropy rise the cells resolve. NaN
            for a row whose planes cannot be cut, and the lost efficiencies,
            but not `rec_cells`, NaN throughout on a machine with no rotating
            row.
        """
        del config

        grid, machine, actual = result.grid, result.machine, result.actual
        if grid is None or machine is None or actual is None:
            return {}
        if result.history is not None and getattr(result.history, "diverged", False):
            return {}

        _check_h_mesh(grid)

        n_row = len(grid.rows)
        names = (
            "Deta_upstream",
            "Deta_downstream",
            "Deta_endwall",
            "Deta_blade",
            "Deta_free",
            "Deta_q_endwall",
            "Deta_q_blade",
            "rec_cells",
        )
        out = {name: np.full(n_row, np.nan) for name in names}

        # Without a rotating row there is no work, so no efficiency to lose;
        # how much of the rise the cells resolve is still worth knowing.
        if all(float(blocks[0].Omega) == 0.0 for blocks in grid.rows):
            per_Ds = np.nan
        else:
            per_Ds = (1.0 - float(actual.eta_tt)) / (
                float(actual.outlet.s) - float(actual.inlet.s)
            )

        annulus = machine.annulus
        planes = annulus.cut_planes()
        chords = annulus.evaluate_chords(0.5)[1::2]
        m = np.linspace(0.0, annulus.m_max, 4001)
        walls = [
            scipy.spatial.cKDTree(annulus.evaluate_xr(m, spf).T) for spf in (0.0, 1.0)
        ]

        for i_row, blocks in enumerate(grid.rows):
            xr_in, xr_out = planes[2 * i_row], planes[2 * i_row + 1]
            try:
                (s_in, mdot), (s_out, _) = (
                    _plane_entropy_flow(grid, xr) for xr in (xr_in, xr_out)
                )
            except (ValueError, RuntimeError, AssertionError) as err:
                logger.debug(f"Row {i_row} has no entropy rise to measure: {err}")
                continue

            delta = self.delta * float(chords[i_row])
            S = dict.fromkeys(
                ("row", "up", "down", "end", "blade", "q_end", "q_blade"), 0.0
            )
            for block in blocks:
                Sdot, Sdot_q = turbigen.entropy.cell_generation(block)
                xr = np.stack(
                    [
                        turbigen.entropy.cell_mean(np.asarray(block.x, float)),
                        turbigen.entropy.cell_mean(np.asarray(block.r, float)),
                    ],
                    axis=-1,
                )
                # Signed distance runs negative downstream of a plane, as
                # `_within_the_machine` checks.
                inside = (ember.cut.signed_distance(xr_in, xr) <= 0.0) & (
                    ember.cut.signed_distance(xr_out, xr) >= 0.0
                )
                up, down = _beyond_the_blade(block)
                up, down = inside & up, inside & down
                along = inside & ~up & ~down

                flat = xr.reshape(-1, 2)
                d_wall = np.minimum(*(tree.query(flat)[0] for tree in walls))
                end = along & (d_wall.reshape(Sdot.shape) < delta)
                blade = along & ~end & _blade_layers(block, delta)

                Nb = float(block.Nb)
                S["row"] += Nb * float(Sdot[inside].sum())
                S["up"] += Nb * float(Sdot[up].sum())
                S["down"] += Nb * float(Sdot[down].sum())
                S["end"] += Nb * float(Sdot[end].sum())
                S["blade"] += Nb * float(Sdot[blade].sum())
                S["q_end"] += Nb * float(Sdot_q[end].sum())
                S["q_blade"] += Nb * float(Sdot_q[blade].sum())

            Ds_row = s_out - s_in
            per_S = per_Ds * Ds_row / S["row"]
            out["Deta_endwall"][i_row] = per_S * S["end"]
            out["Deta_blade"][i_row] = per_S * S["blade"]
            out["Deta_upstream"][i_row] = per_S * S["up"]
            out["Deta_downstream"][i_row] = per_S * S["down"]
            out["Deta_free"][i_row] = per_S * (
                S["row"] - S["up"] - S["down"] - S["end"] - S["blade"]
            )
            out["Deta_q_endwall"][i_row] = per_Ds * S["q_end"] / mdot
            out["Deta_q_blade"][i_row] = per_Ds * S["q_blade"] / mdot
            out["rec_cells"][i_row] = S["row"] / mdot / Ds_row

        return out


def _blade_faces(block):
    """Return a mask of the pitchwise boundary faces that are blade wall,
    shape ``(ni-1, nj-1, 2)`` for the low and high k sides."""
    open_k = np.asarray(block._face_wall_arrays[2]) != 0
    return np.stack([~open_k[:, :, 0], ~open_k[:, :, -1]], axis=-1)


def _check_h_mesh(grid):
    """Raise unless every row is one 3D block with hub and casing walls on its
    spanwise boundaries and blade on both its pitchwise ones."""
    for i_row, blocks in enumerate(grid.rows):
        if len(blocks) != 1:
            raise ValueError(
                f"Row {i_row} has {len(blocks)} blocks; entropy_generation finds "
                f"its regions by grid index and needs an H-mesh of one block per "
                f"row."
            )
        block = blocks[0]
        if block.ndim != 3:
            raise ValueError(f"Row {i_row} is not a 3D block, got ndim={block.ndim}.")
        open_j = np.asarray(block._face_wall_arrays[1]) != 0
        if open_j[:, 0].any() or open_j[:, -1].any():
            raise ValueError(
                f"Row {i_row} does not have walls throughout both its spanwise "
                f"boundaries, so they are not hub and casing as an H-mesh's are."
            )
        blade = _blade_faces(block)
        if not (blade[..., 0].any() and blade[..., 1].any()):
            raise ValueError(
                f"Row {i_row} does not have blade on both its pitchwise "
                f"boundaries, as an H-mesh's are."
            )


def _beyond_the_blade(block):
    """Return cell masks, true upstream of the blade's leading edge and
    downstream of its trailing edge in `block`.

    The edges are the first and last streamwise cells with blade wall on the
    pitchwise boundary at any span.
    """
    blade_i = np.nonzero(_blade_faces(block).any(axis=(1, 2)))[0]
    shape = tuple(n - 1 for n in block.shape)
    i = np.arange(shape[0])[:, None, None]
    up = np.broadcast_to(i < blade_i.min(), shape)
    down = np.broadcast_to(i > blade_i.max(), shape)
    return up, down


def _blade_layers(block, delta):
    """Return a cell mask, true in the pitchwise layers within `delta` of a
    blade surface, counted at midspan.

    For each side of the block's pitchwise boundary, at each chordwise cell,
    as many cells off the surface as have their centre within `delta` of it on
    the midspan grid line, the distance taken to the surface line there in
    three dimensions, so that a layer of a staggered passage is measured along
    the normal rather than the pitchwise grid line. Only where the face the
    layers are counted from is a wall, at that chordwise and spanwise cell.
    """
    ni, nj, nk = (n - 1 for n in block.shape)
    j_mid = nj // 2
    x, r, t = (np.asarray(v, float) for v in (block.x, block.r, block.t))
    xyz = np.stack([x, r * np.cos(t), r * np.sin(t)], axis=-1)
    centre = np.stack(
        [turbigen.entropy.cell_mean(xyz[..., c]) for c in range(3)], axis=-1
    )[:, j_mid]  # (ni, nk, 3)

    blade_faces = _blade_faces(block)
    mask = np.zeros((ni, nj, nk), dtype=bool)
    k = np.arange(nk)
    for side, k_face, layer in ((0, 0, k), (1, -1, nk - 1 - k)):
        wall = blade_faces[:, :, side]  # (ni, nj)
        if not wall.any():
            continue

        # The surface line at midspan: the wall face edges at this side, with
        # points between nodes so that the nearest is close to the foot of the
        # normal.
        i_wall = np.nonzero(wall[:, j_mid])[0]
        if i_wall.size == 0:
            continue
        line = 0.5 * (xyz[:, j_mid, k_face] + xyz[:, j_mid + 1, k_face])
        line = line[i_wall.min() : i_wall.max() + 2]
        u = np.linspace(0.0, 1.0, 20, endpoint=False)
        dense = (line[:-1, None] * (1.0 - u[:, None]) + line[1:, None] * u[:, None])
        dense = np.concatenate([dense.reshape(-1, 3), line[-1:]])
        d = scipy.spatial.cKDTree(dense).query(centre.reshape(-1, 3))[0].reshape(ni, nk)

        # Layers counted out from the surface until one falls outside delta;
        # a column of False closing each row stops the count at the far side.
        near = np.take(d, np.argsort(layer), axis=1) < delta
        near = np.concatenate([near, np.zeros((ni, 1), dtype=bool)], axis=1)
        n_layer = np.argmin(near, axis=1)
        within = layer[None, :] < n_layer[:, None]  # (ni, nk)
        mask |= within[:, None, :] & wall[:, :, None]

    return mask


def _plane_entropy_flow(grid, xr):
    """Return the mass-averaged entropy of a plane and the mass flow through
    the whole annulus there."""
    cut = turbigen.util.cut_structured(grid, xr)
    if cut is None:
        raise ValueError(f"The plane at {np.asarray(xr).tolist()} misses the grid.")
    s = float(ember.average.mass_average(cut.s, cut))
    mdot = abs(float(ember.average.flow_mass(cut))) * float(cut.Nb)
    return s, mdot
