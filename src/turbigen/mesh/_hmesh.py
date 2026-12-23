"""H-topology meshing.

One block per blade row, each an H mesh: the streamwise index runs from the
upstream boundary to the downstream one, the pitchwise index between the two
sides of the passage, and the spanwise index from hub to casing.

It reads geometry from a :class:`~turbigen.machine.Machine` and wall spacings
from a :class:`~turbigen.mesh.WallSpacing` handed to it by
:meth:`~turbigen.mesh.Mesher.mesh`.
"""

import dataclasses
import logging
from typing import ClassVar

import ember.block
import ember.grid
import ember.patch
import ember.util
import numpy as np

from turbigen.mesh import _clusterfunc as clusterfunc
from turbigen.mesh import Mesher
from turbigen._util import lock_fields

logger = logging.getLogger("turbigen")

TE_MIN = 1e-4
"""Thinnest trailing edge a cusp can be built on, as a fraction of chord [--].

Two orders of magnitude under the one per cent of chord a blunt trailing edge
is drawn at, so that this catches a section that closes to a point rather than
one a designer deliberately drew thin.
"""


def _by_theta(blade, spf):
    """Return a blade section's two surfaces, the higher-angle one first.

    `evaluate_section` orders its pair by which surface the flow will call
    suction, which is what everything measuring a blade wants and what a
    thickness distribution is written in. A mesh wants neither: the pitchwise
    direction is an angle, the upper and lower halves of an H-block are the two
    sides of a pitch, and which of them the flow accelerates over has nothing
    to do with where the nodes go. So this is the one place the angular
    ordering is asked for, and it is read off `theta` rather than promised by
    the blade.
    """
    upper, lower = (surf[:, :3] for surf in blade.evaluate_section(spf))
    if upper[:, 2].mean() < lower[:, 2].mean():
        upper, lower = lower, upper
    return upper, lower


@dataclasses.dataclass(frozen=True, slots=True)
class _RowGeometry:
    pitch_theta: float
    chord_mid: np.ndarray
    pitch_chord_ref: np.ndarray
    pitch_chord_max: float
    pitch_rtheta_max: float
    drt_norm: float
    AR_row: float
    ist: int
    dm_LE: float
    """Streamwise grid spacing at LE, normalised by meridional chord."""

    def __post_init__(self):
        # Frozen stops a field being reassigned; this stops one being written
        lock_fields(self)


@dataclasses.dataclass(frozen=True, slots=True)
class _RowGrids:
    pitch_frac_nom: np.ndarray
    nk_not_resampled: int
    span_frac: np.ndarray
    stream_frac: np.ndarray
    ile: int
    ite: int
    ni: int
    nj: int
    nk: int
    jtip: int
    """Spanwise index of the node at the top of the blade, `nj - 1` without a
    gridded tip gap."""
    L: tuple
    tte: float
    ni_cusp: int
    """Streamwise points along the cusp, trailing edge and tip included, or 0."""
    tte_span: np.ndarray
    """Where the trailing edge closure starts at each span, as a fraction of
    the way along the section."""
    m_edge: np.ndarray
    """Row `m` of the leading and trailing edge at each span, (nj, 2)."""
    m_corner: np.ndarray
    """Row `m` the trailing edge closure starts at, at each span."""
    cusps: list
    """The :class:`_CuspSection` at each span, or None without a cusp."""

    def __post_init__(self):
        # Frozen stops a field being reassigned; this stops one being written
        lock_fields(self)


@dataclasses.dataclass(frozen=True, slots=True)
class _RowCoords:
    xr: np.ndarray
    """Meridional grid, shared by both surfaces, (ni, nj, 2)."""

    theta_lim: np.ndarray
    pitch_frac_relax: np.ndarray
    njtip: int
    ite: int

    def __post_init__(self):
        # Locked where they are rather than copied: the grids are the largest
        # arrays a mesh builds, and the mesher hands them over done with
        lock_fields(self, copy=False)


class H(Mesher):
    """Generate a mesh using H topology for each row."""

    type: ClassVar[str] = "h"

    meshes_sweep: ClassVar[bool] = True

    ER_stream: float = 1.2
    """Expansion ratio of streamwise grid from first LE to inlet boundary."""

    AR_stream: float = 2.0
    """Aspect ratio in blade-to-blade plane of cells at outlet boundary."""

    AR_mix: float = 2.0
    """Aspect ratio in blade-to-blade plane of cells at a mixing plane.

    The row-to-row interface, as against the true machine inlet and outlet
    that :attr:`AR_stream` governs. Same default, so a mesh is unchanged until
    this is lowered --- which tightens the streamwise cells feeding a mixing
    plane without refining the real boundaries. A coarse mixing-plane cell is
    where a restart from a neighbouring design tends to come apart: a small
    design change can drop a multigrid block out of the wake there, and the
    field resampled onto the coarser grid then blows up.
    """

    AR_passage: float = 1.0
    """Nominal aspect ratio in blade-to-blade plane of mid-passage cells."""

    AR_merid: float = 1.0
    """Aspect ratio of mid-chord cells in meridional plane."""

    ER_span: float = 1.2
    """Expansion ratio of spanwise grid away from hub and casing."""

    half_span: bool = False
    """Cluster the spanwise grid at the hub only, not at both ends.

    For a row that is a wall at one end of the span and a symmetry plane at the
    other --- half of a linear cascade, say --- there is nothing at the casing
    to resolve, and the default two-sided distribution spends points reaching a
    spacing it was never asked for. Setting this uses a single-sided
    distribution instead: geometric growth from :attr:`WallSpacing.hub` at
    spacing :attr:`ER_span`, capped at :attr:`dspf_mid`, and flat from there to
    the casing, where the casing spacing is ignored.

    Passing the mid-span spacing as the casing spacing gets close to the same
    grid, since a two-sided distribution whose two targets coincide has nothing
    left to cluster towards. It is not the same grid: the expansion ratio still
    comes out well under :attr:`ER_span` because the two-sided solve is
    matching a spacing at each end rather than growing freely from one. On a
    half-span cascade that was 97 spanwise points at an expansion ratio of 1.03
    where this gives 49 at the 1.2 that was asked for.

    Incompatible with a tip gap, which needs the casing clustering it asks for.
    """

    dm_LE: float = 0.0
    """Streamwise grid spacing at LE, normalised by meridional chord, 0. to set
    it from the wall spacing using :attr:`AR_LE`."""

    AR_LE: float = 1.5
    """Aspect ratio of the cell at the LE, streamwise over pitchwise, when
    :attr:`dm_LE` is 0.

    The pitchwise spacing is the surface wall spacing that `yplus` asks for,
    so the LE resolution follows each row's Reynolds number rather than being
    one fraction of chord for every row. The axial turbine example at
    `yplus` 30 comes out at 1.35 and 1.67 with a fixed `dm_LE` of 0.001.
    """

    frac_TE: float = 0.1
    """Streamwise cell at a trailing edge without a cusp, as a fraction of the
    mid-chord cap; with one, :attr:`ni_cusp` sets it instead.

    The cap is the largest streamwise cell allowed on the blade,
    ``dspf_mid * AR_row / AR_merid``: the midspan spanwise cell in chord
    units, stretched by :attr:`AR_merid`. As a fraction of it, the count of
    cells the blade grid takes to grow from the trailing edge to its cap is
    the same whatever the spanwise resolution or row aspect ratio. The
    trailing edge closure is filled with cells of this size, at least one,
    and the downstream gap grows from it at :attr:`ER_stream`.
    """

    ni_cusp: int = 8
    """Streamwise cells along a trailing edge cusp, a multiple of eight.

    The least: a cusp longer than this many of the downstream gap's largest
    cells gets as many more, by eights, as it takes to reach its tip. The
    trailing edge cell is the first of the count growing at
    :attr:`ER_stream`, capped at that largest cell, that reach the cusp's
    tip, so a thick trailing edge,
    whose cusp is long, gets cells as coarse as a thin one's are fine, the
    same count across each; it is no bigger than the mid-chord cap. The
    closure's cells grow back from it, and the downstream gap grows on
    from the tip. A multiple of eight, as the gaps either side are, so that
    every stretch between the row's patches is one and a resampled mesh keeps
    its multigrid levels. Ignored without a cusp, where :attr:`frac_TE` sets
    the trailing edge cell.
    """

    AR_cusp_max: float = 3.0
    """Longest a trailing edge cusp may be, in trailing edge thicknesses.

    A cusp runs on from the trailing edge to where the tangents of the two
    surfaces meet, unless that is further than this: then its tip is put this
    far along, midway between the tangent lines, and each side's cubic bends
    to close on it. The length is along the cusp and the thickness across it,
    both on the blade-to-blade surface.

    A narrow trailing edge wedge puts the tangents' meeting a long way
    downstream, and the cusp takes the same streamwise nodes at every span, so
    a cusp much longer at one span than another shears every grid line behind
    it. Ignored without a cusp.
    """

    dspf_mid: float = 0.03
    """Spanwise grid spacing at midspan, as a fraction of span."""

    ER_pitch: float = 1.2
    """Expansion ratio away from aerofoil surfaces."""

    nk_min: int = 37
    """Minimum number of pitchwise grid points per row."""

    njtip_min: int = 9
    """Minimum number of spanwise grid points across the open tip gap.

    Nine is not always affordable: the count sets a spacing, and a wide
    passage stretches the pitchwise direction around it while the radial
    spacing stays at a tenth of a millimetre. On a stage of pitch-to-chord
    1.14 that gave cells up to 37:1 across the clearance, and a march that
    failed in the tip flow at step 30 -- where the same design at five ran
    four design iterations without trouble. Five is the setting to try there.

    A minimum, not a target: where the wall spacing is already finer than the
    clearance divided by this, the clustering puts in more. The total spanwise
    count stays a multigrid one either way; see
    :meth:`spanwise_grid`, where the main passage makes up whatever the gap
    leaves.
    """

    nchord_relax: float = 1.0
    """Number of meridional chords over which pitchwise clustering is relaxed."""

    resolution_factor: float = 1.0
    """Multiply the number of points in each direction, keeping relative spacings."""

    skew_max: float = 45.0
    """Largest angle the mesh is skewed to, upstream and downstream [deg]."""

    deswirl: bool = False
    """If True, blend skew to axial over the outer 50% of the downstream gap
    of the last row (fully skewed at TE, fully axial at the domain exit).
    Only affects the downstream side of the final row."""

    cusp: bool = True
    """Extend a blunt trailing edge into a cusp, False to mesh it square.

    The tip is where the two surfaces, run straight on along their own
    trailing edge slopes, would meet, so its length is the section's. It has
    :attr:`ni_cusp` cells, growing from the trailing edge cell at about
    :attr:`ER_stream`, scaled together to put one on the tip at every
    span. Each side is a cubic matching the blade's slope and curvature where it
    leaves it, and the tip is fixed as above. It needs a blunt trailing edge
    whose surfaces converge: a blade closing to a point is refused, and so are
    surfaces that never meet, or whose cubics would cross before the tip.
    """

    ni_down_extra: int = 0
    """Streamwise points added to each row's downstream gap, past any cusp.

    Must be a multiple of eight, so the multigrid alignment still holds. The
    points are spread by re-interpolating that part of the gap, so it keeps
    its clustering.
    """

    nk_tip: int = 0
    """Number of points across the blade thickness in a gridded tip block.

    Zero pinches the blade to nothing over the clearance: the two sides of the section are brought together
    and the collapsed faces made periodic, so the flow crosses where the blade
    used to be. Non-zero gives the clearance a block of its own, filling the
    blade-shaped prism between the tip and the casing, and the blade keeps the
    thickness it was designed with all the way up.

    The prism closes to a line at the leading edge and at the trailing edge or
    cusp tip, so the block is degenerate at both ends of `i`. Those faces carry
    no flux, having no area, and are marked as such rather than left to look
    like walls.

    A count, not a flag, because the thickness has to be resolved: nine is the
    least a multigrid level can halve twice, and `gap_contraction` and
    `pinch_ramp` mean nothing once this is set.
    """

    gap_contraction: float = 0.6
    """Fraction of the tip gap over which the blade is pinched to zero
    thickness.

    Ignored when :attr:`nk_tip` grids the clearance instead of pinching it.
    """

    pinch_ramp: float = 2.0
    """Span over which the blade thins into the tip gap, as a multiple of the
    gap.

    Ignored when :attr:`nk_tip` grids the clearance instead of pinching it.

    The blade is at full thickness `pinch_ramp` gap-heights below the casing
    and reaches zero at the top of the pinch, so this sets how abruptly it
    ends. Too steep and the blade stops in what is nearly a step: the flow over
    the last solid layer cannot follow it, and the tip can drive the solver
    non-physical there. What matters is the spanwise distance the collapse
    takes, not the thickness of the last solid layer, so a wider ramp is the
    remedy rather than a blunter tip.
    """

    def __post_init__(self):
        if not 0.0 < self.frac_TE <= 1.0:
            raise ValueError(
                f"frac_TE={self.frac_TE} is a fraction of the mid-chord cell, "
                f"so must be over zero and at most one."
            )
        if self.ni_cusp < 8 or self.ni_cusp % 8:
            raise ValueError(
                f"ni_cusp={self.ni_cusp} must be a positive multiple of eight "
                f"to keep the multigrid alignment."
            )
        if not self.AR_cusp_max > 0.0:
            raise ValueError(
                f"AR_cusp_max={self.AR_cusp_max} must be positive: it is the "
                f"longest a cusp may be, in trailing edge thicknesses."
            )
        if self.ni_down_extra % 8:
            raise ValueError(
                f"ni_down_extra={self.ni_down_extra} must be a "
                f"multiple of eight to keep the multigrid alignment."
            )
        if self.nk_tip and (self.nk_tip < 9 or (self.nk_tip - 1) % 8):
            raise ValueError(
                f"nk_tip={self.nk_tip} is not a count a multigrid level can "
                f"halve; give it nine or more, one above a multiple of eight."
            )
        if self.inviscid_endwalls and self.half_span:
            raise ValueError(
                "half_span clusters at a viscous hub, but inviscid_endwalls "
                "makes it a slip wall; set one or the other."
            )

    def forward(self, machine, spacing):
        """Generate a Grid for a designed machine."""
        n_row = len(machine.rows)
        for i_row, row in enumerate(machine.rows):
            if row.blade.round_TE:
                raise ValueError(
                    f"Row {i_row} has a round trailing edge, which the H mesher "
                    f"does not grid. Mesh it with type: ohp, or leave it blunt."
                )
        if self.cusp:
            self._check_trailing_edges(machine)
        self._check_endwalls()
        dspf_hub, dspf_casing, tip_ref = self._normalise_spacings(machine, spacing)

        blocks = []
        passages = []
        for i_row in range(n_row):
            geom = self._row_geometry(machine, i_row, spacing)
            grids = self._row_1d_grids(
                machine, i_row, geom, dspf_hub, dspf_casing, tip_ref, n_row
            )
            coords = self._row_coords(machine, i_row, geom, grids, tip_ref, n_row)
            passage = self._row_block(machine, i_row, geom, grids, coords, n_row)
            blocks.append(passage)
            passages.append(passage)
            if self.nk_tip and machine.rows[i_row].tip_gap:
                blocks.append(self._tip_block(machine, i_row, geom, grids, coords))
            del coords

        # The last row's spanwise grid, which reaches the outlet
        self._relax_outlet(blocks, machine.annulus, grids.span_frac)
        grid = ember.grid.Grid(blocks)
        # The passage blocks alone, in row order: a mixing plane is between two
        # rows, and a tip block is inside one. With a gridded clearance the
        # block index is no longer the row index, and it is the row that this
        # stitches.
        self._stitch_mixing_planes(passages)
        grid.connectivity.periodic.pair()
        return grid

    def _check_trailing_edges(self, machine):
        """Refuse to cusp a blade whose trailing edge has no thickness.

        :func:`add_cusp` builds the cusp by extrapolating each surface's own
        slope to the tip where the two meet downstream. On a knife edge there
        is no gap between the two surfaces to extrapolate into: the sides
        cross, and what fails is an assertion on the pitchwise
        ordering of the block coordinates several steps later, naming nothing a
        designer wrote. Said here instead, before any of the mesh is built,
        against the trailing edge the sections actually draw rather than
        against a thickness parameter --- not every distribution has one, and
        :class:`~turbigen.thickness.ClarkThickness` defaults its to zero.
        """
        for i_row, row in enumerate(machine.rows):
            upper, lower = (surf[-1] for surf in row.blade.evaluate_section(0.5))
            # The angular coordinate turned into a length at the mean radius of
            # the two points, which is how `evaluate_section` offsets a surface
            # from the camber line in the first place.
            gap = np.array(
                [
                    upper[0] - lower[0],
                    upper[1] - lower[1],
                    0.5 * (upper[1] + lower[1]) * (upper[2] - lower[2]),
                ]
            )
            t_TE = float(ember.util.vecnorm(gap)) / row.blade.evaluate_chord(0.5)
            if t_TE < TE_MIN:
                raise ValueError(
                    f"A trailing edge cusp is built on the width of the "
                    f"trailing edge, so cusp: true needs one to be there, "
                    f"but row {i_row} closes to t_TE/chord={t_TE:.2e} at "
                    f"midspan, under the {TE_MIN:g} a cusp can be built on. "
                    f"Give the blade a blunt trailing edge, or mesh it "
                    f"square with cusp: false."
                )

    def _normalise_spacings(self, machine, spacing):
        """Compute normalised hub/casing spacings and tip_ref."""
        annulus = machine.annulus
        # One fraction for every row's grid, each row warped to its own gap
        # in metres by `_warp_casing`
        tip_ref = self._uniform_tip_fraction(machine)

        span_ref = annulus.evaluate_span(1)
        return spacing.hub / span_ref, spacing.casing / span_ref, tip_ref

    def _row_geometry(self, machine, i_row, spacing):
        """Derive scalar geometry quantities for a single row."""
        annulus = machine.annulus
        pitch_theta = 2.0 * np.pi / float(machine.rows[i_row].n_blade)

        mrow = np.linspace(2.0 * i_row + 1.0, 2.0 * i_row + 2)
        xr_hub = annulus.evaluate_xr(mrow, 0.0)
        xr_cas = annulus.evaluate_xr(mrow, 1.0)
        xr_mid = annulus.evaluate_xr(mrow, 0.5)

        ist = 2 * i_row
        chord_hub = annulus.evaluate_chords(0.0)[ist : ist + 3]
        chord_mid = annulus.evaluate_chords(0.5)[ist : ist + 3]
        chord_cas = annulus.evaluate_chords(1.0)[ist : ist + 3]

        pitch_rtheta_hub = pitch_theta * xr_hub[:, 1]
        pitch_rtheta_cas = pitch_theta * xr_cas[:, 1]

        pitch_chord_hub = pitch_rtheta_hub / chord_hub[1]
        pitch_chord_cas = pitch_rtheta_cas / chord_cas[1]

        pitch_chord_ref = pitch_theta * xr_mid[:, 1].mean() / chord_mid
        pitch_chord_max = np.maximum(pitch_chord_hub.max(), pitch_chord_cas.max())
        pitch_rtheta_max = np.maximum(pitch_rtheta_hub.max(), pitch_rtheta_cas.max())

        # The wall cell is a fraction of pitch, the same at every station, so
        # its first cell off each surface is a circumferential distance
        # proportional to the local pitch, and `cos(chi)` of that normal to a
        # surface at angle `chi` to the meridional direction. It is sized so
        # the normal cell meets the wall spacing where pitch times `cos(chi)`
        # is largest over the hub, midspan and casing sections; every other
        # station is finer than the target.
        pitch_rtheta_wall = _pitch_normal_max(machine.rows[i_row].blade, pitch_theta)
        drt_norm = spacing.surface[i_row] / pitch_rtheta_wall
        logger.debug(
            f"Row {i_row} wall cell {spacing.surface[i_row]:.4g} m on a pitch "
            f"of {pitch_rtheta_wall:.4g} m, the widest {pitch_rtheta_max:.4g} m"
        )

        span_row = np.mean(annulus.evaluate_span(np.arange(i_row * 2, i_row * 2 + 2)))
        AR_row = span_row / chord_mid[1]

        if self.dm_LE:
            dm_LE = self.dm_LE
        else:
            dm_LE = self.AR_LE * spacing.surface[i_row] / chord_mid[1]
        logger.debug(f"Row {i_row} dm_LE={dm_LE:.4g}")

        return _RowGeometry(
            pitch_theta=pitch_theta,
            chord_mid=chord_mid,
            pitch_chord_ref=pitch_chord_ref,
            pitch_chord_max=pitch_chord_max,
            pitch_rtheta_max=pitch_rtheta_max,
            drt_norm=drt_norm,
            AR_row=AR_row,
            ist=ist,
            dm_LE=dm_LE,
        )

    def _row_1d_grids(
        self, machine, i_row, geom, dspf_hub, dspf_casing, tip_ref, n_row
    ):
        """Generate the three 1-D grid vectors for a row."""
        # Pitchwise
        safety_fac = 1.01
        pitch_frac_nom = self.pitchwise_grid(
            geom.drt_norm, geom.pitch_chord_max * safety_fac, geom.AR_row
        )
        logger.debug(
            f"Nominal pitchwise grid: {geom.drt_norm}, "
            f"{geom.pitch_chord_max}, {geom.AR_row}"
        )
        pitch_frac_not_resampled = self.pitchwise_grid(
            geom.drt_norm,
            geom.pitch_chord_max * safety_fac,
            geom.AR_row,
            resample=False,
        )
        self.pitchwise_grid_fixed_npts(
            geom.drt_norm,
            geom.pitch_chord_max,
            geom.AR_row,
            len(pitch_frac_not_resampled),
        )
        nk_not_resampled = len(pitch_frac_not_resampled)
        nk = len(pitch_frac_nom)
        assert not (nk - 1) % 8, f"nk-1={nk - 1} not divisible by 8"
        logger.debug(f"nk={nk}, nk_not_resampled={nk_not_resampled}")

        # Spanwise. A pinch is a shape imposed on the top of the span and can
        # end wherever `gap_contraction` puts it; a gridded tip is a block
        # boundary and has to sit at the top of the blade exactly.
        span_frac = self.spanwise_grid(
            dspf_hub,
            dspf_casing,
            tip_ref if self.nk_tip else tip_ref * self.gap_contraction,
        )
        nj = len(span_frac)
        assert not (nj - 1) % 8, f"nj-1={nj - 1} not divisible by 8"

        # Index of the node at the top of the blade, which is the one the two
        # blocks of a gridded row meet on. Found by value rather than counted
        # out of `spanwise_grid`, the two pieces being concatenated about it so
        # that it is exact rather than nearly so.
        if self.nk_tip and tip_ref:
            jtip = int(np.argmin(np.abs(span_frac - (1.0 - tip_ref))))
            assert np.isclose(span_frac[jtip], 1.0 - tip_ref), (
                f"no spanwise node at the top of the blade: "
                f"spf={span_frac[jtip]} against 1-tip={1.0 - tip_ref}"
            )
            assert not (nj - 1 - jtip) % 8, (
                f"tip gap spans {nj - jtip} nodes, which a multigrid level cannot halve"
            )
        else:
            jtip = nj - 1

        # Streamwise: choose inlet/exit lengths
        if n_row == 1:
            L = (1.0, 1.0)
        elif i_row == 0:
            L = (1.0, 0.5)
        elif i_row == (n_row - 1):
            L = (0.5, 1.0)
        else:
            L = (0.5, 0.5)

        # The trailing edge closure starts at the section's corner. The grid is
        # laid on the midspan one, and `_row_coords` moves it to each span's.
        blade = machine.rows[i_row].blade
        tq = np.linspace(0.8, 1.0, 500)
        xrt_u, xrt_l = _by_theta(blade, 0.5)
        _, _, tte = _theta_limits(tq, xrt_u, xrt_l, np.array((0, 1)))
        tte_span = np.empty(nj)
        for j in range(nj):
            xrt_u_j, xrt_l_j = _by_theta(blade, span_frac[j])
            _, _, tte_span[j] = _theta_limits(tq, xrt_u_j, xrt_l_j, np.array((0, 1)))

        # Where the blade's edges are at each span, in row `m`: on the
        # stations, unless the blade is swept. The corner was found as a
        # fraction of the section, which is moved as the edges are.
        m_edge = np.tile([0.0, 1.0], (nj, 1))
        m_corner = tte_span
        ends = (-L[0], 1.0 + L[1])
        if blade.swept:
            m_edge = np.array(
                [blade.evaluate_swept_m([0.0, 1.0], s) for s in span_frac]
            )
            if np.any(m_edge[:, 0] <= ends[0]) or np.any(m_edge[:, 1] >= ends[1]):
                raise ValueError(
                    f"Row {i_row} has edges swept to m={m_edge[:, 0].min():.4g} "
                    f"and {m_edge[:, 1].max():.4g} of the row, past the ends of "
                    f"its mesh at {ends[0]:.4g} and {ends[1]:.4g}."
                )
            m_corner = np.array(
                [blade.evaluate_swept_m(f, s) for f, s in zip(tte_span, span_frac)]
            )

        # The cusp of every section, each with the corner on its own side: it
        # changes over where the exit angle of a twisted blade passes through
        # zero, where the closure has no length and either side does.
        # One node is the tip at every span, so the grid's cusp reaches the
        # geometric mean of the shortest and longest, which scales the grid
        # least at the worst span to put it on each one's tip.
        cusps, L_cusp = None, 0.0
        if self.cusp:
            args = (blade, machine.annulus, geom.ist, L[1])
            cusps = [
                _cusp_section(
                    *args, span_frac[j], m_edge[j], m_corner[j], self.AR_cusp_max
                )
                for j in range(nj)
            ]
            L_span = [c.L_cusp for c in cusps]
            L_cusp = float(np.sqrt(min(L_span) * max(L_span)))
            logger.debug(f"Row {i_row} cusp length {L_cusp:.4g} of the gap chord")

        stream_frac, ile, ite, ni_cusp = self.streamwise_grid(
            geom.pitch_chord_ref,
            nk_not_resampled,
            L,
            geom.AR_row,
            tte,
            L_cusp=L_cusp,
            dm_LE=geom.dm_LE,
        )

        ni = len(stream_frac)
        assert not ((ni - 1) % 8), f"ni-1={ni - 1} not divisible by 8"
        assert len(np.unique(stream_frac)) == ni
        assert (np.diff(stream_frac) > 0.0).all()

        return _RowGrids(
            pitch_frac_nom=pitch_frac_nom,
            nk_not_resampled=nk_not_resampled,
            span_frac=span_frac,
            stream_frac=stream_frac,
            ile=ile,
            ite=ite,
            ni=ni,
            nj=nj,
            nk=nk,
            jtip=jtip,
            L=L,
            tte=tte,
            ni_cusp=ni_cusp,
            tte_span=tte_span,
            m_edge=m_edge,
            m_corner=m_corner,
            cusps=cusps,
        )

    def _row_coords(self, machine, i_row, geom, grids, tip_ref, n_row):
        """Build 2-D xr, theta_lim and 3-D pitch_frac_relax for a row."""
        annulus = machine.annulus
        row = machine.rows[i_row]
        blade = row.blade
        ni, nj, nk = grids.ni, grids.nj, grids.nk
        span_frac = grids.span_frac
        stream_frac = grids.stream_frac
        ite = grids.ite

        spfr = span_frac.reshape(1, -1)
        tte = grids.tte  # midspan TE-corner fraction the streamwise grid was built on

        # Per-span TE corner alignment. The grid's TE breakpoint t = tte is fixed
        # at the midspan corner, but the true squared-TE corner fraction drifts
        # with span, so off-midspan the corner falls between streamwise nodes.
        # The chord mapping is warped so the grid knot t = tte lands on each
        # span's own corner, keeping one node on the corner at every span: that
        # is where the cusp leaves the blade on that side.
        tte_span = grids.tte_span
        m_edge = grids.m_edge
        ends = (-grids.L[0], 1.0 + grids.L[1])

        # 1. Meridional xr on a (ni, nj) grid
        stream_frac_span = np.broadcast_to(stream_frac.reshape(-1, 1), (ni, nj)).copy()
        for j in range(nj):
            # Warp so grid breakpoints [-1, 0, tte, 1, 2] map to section
            # [-1, 0, tte_span[j], 1, 2]; with mlim = (0, 1) the only moving
            # interior knot is the corner at grid t = tte -> tte_span[j]. A
            # swept blade's edges move too, and the ends of the mesh, where
            # the mixing planes are, stay put.
            if blade.swept:
                stream_frac_span[:, j] = np.interp(
                    stream_frac_span[:, j],
                    [ends[0], 0, tte, 1, ends[1]],
                    [
                        ends[0],
                        *m_edge[j, :1],
                        grids.m_corner[j],
                        *m_edge[j, 1:],
                        ends[1],
                    ],
                )
                continue
            stream_frac_span[:, j] = np.interp(
                stream_frac_span[:, j],
                [-1, 0, tte, 1, 2],
                [-1, 0, tte_span[j], 1, 2],
            )
        xr = annulus.evaluate_xr(stream_frac_span + geom.ist + 1.0, spfr)

        # 2. Pitchwise clustering
        relax = self.pitchwise_relaxation(stream_frac, geom.pitch_chord_ref).reshape(
            -1, 1, 1
        )
        uniform = np.linspace(0.0, 1.0, nk).reshape(1, 1, -1)
        assert np.all(relax >= 0.0) and np.all(relax <= 1.0)

        Theta = blade.evaluate_chi(0.5)
        pitch_frac_clust = np.tile(grids.pitch_frac_nom.reshape(1, 1, -1), (ni, nj, 1))

        # 3. Theta limits from blade sections
        theta_lim = np.zeros((2, ni, nj))
        for j in range(nj):
            xrt_u, xrt_l = _by_theta(blade, span_frac[j])
            assert np.all(xrt_u[:, 2] >= xrt_l[:, 2])

            stream_frac_now = stream_frac_span[:, j]
            xr[:, j] = annulus.evaluate_xr(
                stream_frac_now + geom.ist + 1.0, span_frac[j]
            )
            theta_lim[..., j] = _theta_limits(
                stream_frac_now,
                xrt_u,
                xrt_l,
                m_edge[j],
                Theta,
                geom.chord_mid[(0, -1),],
                Theta_max=self.skew_max,
                deswirl_dn=self.deswirl and (i_row == n_row - 1),
                frac=blade.evaluate_unswept_m(stream_frac_now, span_frac[j]),
            )[:2]

        # 4. Cusp insertion
        if grids.ni_cusp:
            i_corner = int(np.argmin(np.abs(stream_frac - tte)))
            xr, theta_lim = add_cusp(
                xr,
                theta_lim,
                stream_frac_span + geom.ist + 1.0,
                lambda u: annulus.evaluate_xr(u, spfr),
                i_corner,
                ite,
                grids.ni_cusp,
                grids.cusps,
            )

        # 5. A tip gap the same height in metres all along the chord
        if row.tip_gap and tip_ref:
            xr, theta_lim = self._warp_casing(
                grids, row.tip_gap, tip_ref, xr, theta_lim
            )

        assert np.isfinite(xr).all()
        assert np.isfinite(pitch_frac_clust).all()
        assert np.isfinite(theta_lim).all()
        assert np.isfinite(relax).all()
        assert np.isfinite(uniform).all()

        np.multiply(pitch_frac_clust, 1.0 - relax, out=pitch_frac_clust)
        np.add(pitch_frac_clust, relax * uniform, out=pitch_frac_clust)
        pitch_frac_relax = pitch_frac_clust
        assert np.isfinite(pitch_frac_relax).all()
        assert (pitch_frac_relax >= 0.0).all() and (pitch_frac_relax <= 1.0).all()

        if row.tip_gap and self.nk_tip:
            # The blade keeps its thickness; the clearance gets a block of its
            # own. Nothing to do to the section here, the top of the span
            # already carrying it -- only the count of nodes the two blocks
            # share, which is what the patches are written against.
            njtip = grids.nj - grids.jtip
        elif row.tip_gap:
            theta_mid = np.mean(theta_lim, axis=0, keepdims=True)
            spf_pinch = [
                1.0 - tip_ref * self.pinch_ramp,
                1.0 - tip_ref * self.gap_contraction,
                1.0,
            ]
            pinch_pinch = [0.0, 1.0, 1.0]
            pinch_frac = np.interp(span_frac, spf_pinch, pinch_pinch).reshape(1, 1, -1)
            theta_lim = pinch_frac * theta_mid + (1.0 - pinch_frac) * theta_lim
            njtip = int(np.sum(pinch_frac == 1.0))
        else:
            njtip = 0

        return _RowCoords(
            xr=xr,
            theta_lim=theta_lim,
            pitch_frac_relax=pitch_frac_relax,
            njtip=njtip,
            ite=ite,
        )

    def _warp_casing(self, grids, tip_gap, tip_ref, xr, theta_lim):
        """Move the spanwise nodes so the tip gap is uniform in metres.

        Each streamwise station's line from hub to casing, its coordinates
        and both blade angles, is moved along itself by
        :meth:`~turbigen.mesh.Mesher._warp_tip`, so the node at the top of the
        blade lands :attr:`~BladeDesign.tip` metres from the casing; over the
        blade and any cusp, easing back to the grid's own span fractions at
        the ends of the row, so a mixing plane or the outlet still sees them.

        The pinch, applied after this to node indices, then sits at fixed
        multiples of the gap in metres too.
        """
        stream_frac = grids.stream_frac
        ends = (-grids.L[0], 1.0 + grids.L[1])
        m_LE = grids.m_edge[:, 0].min()
        m_TE = grids.m_edge[:, 1].max()
        if grids.ni_cusp:
            m_TE = max(m_TE, stream_frac[grids.ite + grids.ni_cusp - 1])

        lines = np.concatenate([xr, np.moveaxis(theta_lim, 0, -1)], axis=-1)
        moved, r = self._warp_tip(
            lines,
            grids.span_frac,
            tip_ref,
            tip_gap,
            stream_frac,
            (m_LE, m_TE),
            ends,
            tip_ref * max(self.pinch_ramp, 1.0),
        )
        logger.debug(
            f"Tip gap {tip_gap:.4g} m: casing band stretched by "
            f"{r.min():.3g} to {r.max():.3g}"
        )
        xr_new = moved[..., :2].astype(xr.dtype)
        theta_new = np.moveaxis(moved[..., 2:], -1, 0).astype(theta_lim.dtype)
        return xr_new, theta_new

    def _row_block(self, machine, i_row, geom, grids, coords, n_row):
        """Assemble xrt, build patches, and return a Block."""
        ni, nj, nk = grids.ni, grids.nj, grids.nk
        ile = grids.ile
        ite = coords.ite
        njtip = coords.njtip

        # 3-D coordinate array, a single allocation filled in-place
        xrt_now = np.empty((ni, nj, nk, 3))

        # x and r: broadcast (ni, nj, 2) -> (ni, nj, nk, 2)
        xrt_now[..., :2] = coords.xr[:, :, np.newaxis]

        # theta: interpolate between upper/lower angular limits then flip
        # pitchwise. Compute unflipped into the angle, then copy reversed.
        pfr3 = np.expand_dims(coords.pitch_frac_relax, 0)
        theta_lim3 = np.expand_dims(coords.theta_lim, 3)
        assert (np.diff(theta_lim3, axis=0) <= 0.0).all()
        np.add(
            pfr3 * theta_lim3[(0,),],
            (1.0 - pfr3) * (theta_lim3[(1,),] + geom.pitch_theta),
            out=xrt_now[np.newaxis, ..., 2],
        )
        xrt_now[..., 2] = xrt_now[:, :, ::-1, 2]
        assert np.isfinite(geom.pitch_theta)
        assert np.isfinite(xrt_now[..., 2]).all()

        # Periodic patches and cusp indices
        icusp = ite + grids.ni_cusp - 1 if grids.ni_cusp else ite
        assert ile % 8 == 0, f"upstream periodic span ile={ile} not a multiple of 8"
        patches = [
            ember.patch.PeriodicPatch(i=(0, ile), k=0),
            ember.patch.PeriodicPatch(i=(0, ile), k=-1),
            ember.patch.PeriodicPatch(i=(icusp, -1), k=0),
            ember.patch.PeriodicPatch(i=(icusp, -1), k=-1),
        ]
        if grids.ni_cusp:
            logger.debug(f"Adding cusps {ite, icusp}")
            # A cusp is the wake of a blade that has ended, so it stops where
            # the blade does. Over a gridded clearance the same two faces are
            # the sides of the tip block and the flow crosses them, which the
            # tip patch below says; a cusp there would say the opposite.
            jlim_cusp = (0, grids.jtip) if njtip and self.nk_tip else (0, -1)
            patches.extend(
                [
                    ember.patch.CuspPatch(
                        i=(ite, icusp), j=jlim_cusp, k=0, label="cusp_k0"
                    ),
                    ember.patch.CuspPatch(
                        i=(ite, icusp), j=jlim_cusp, k=-1, label="cusp_nk"
                    ),
                ]
            )

        # Inlet / mixing / outlet
        if i_row == 0:
            patches.append(ember.patch.InletPatch(i=0))
        else:
            patches.append(ember.patch.MixingPatch(i=0))
        if i_row == (n_row - 1):
            patches.append(ember.patch.OutletPatch(i=-1))
        else:
            patches.append(ember.patch.MixingPatch(i=-1))

        # Tip gap
        if njtip:
            ilim_tip = (ile, icusp)
            jlim_tip = (-njtip, -1)
            logger.debug(f"Adding tip patches i={ilim_tip}, j={jlim_tip}")
            patches.extend(
                [
                    ember.patch.PeriodicPatch(i=ilim_tip, j=jlim_tip, k=0),
                    ember.patch.PeriodicPatch(i=ilim_tip, j=jlim_tip, k=-1),
                ]
            )

        # Slip walls along the whole row, hub and casing
        patches.extend(self._endwall_patches())

        block = ember.block.Block(shape=(ni, nj, nk))
        block.set_label(f"row{i_row}")
        block.set_Nb(machine.rows[i_row].n_blade)
        block.set_x(xrt_now[..., 0])
        block.set_r(xrt_now[..., 1])
        block.set_t(xrt_now[..., 2])
        block.patches.extend(patches)

        # Slip or still stretches of the endwalls in the ducts ahead of the
        # leading edge and behind the trailing edge, from `endwalls`
        casing = self._duct_endwalls(machine, i_row, block, block, ile, ite)
        if njtip:
            # Walls turn with their block unless a `RotatingPatch` overrides
            # them, so a casing over a tip gap needs one. The mesher only places
            # it, at `j=-1` by this mesher's convention; `bconds` sets its speed,
            # so changing speed needs no re-mesh. On a stator it has no effect.
            # Not over a stretch of the casing in a duct, which it would overlap.
            i_rot = casing.get(id(block), (0, -1))
            block.patches.append(
                ember.patch.RotatingPatch(i=i_rot, j=-1, label="casing")
            )

        nic, njc, nkc = block.shape
        assert not (nic - 1) % 8, f"nic-1={nic - 1} not divisible by 8"
        assert not (njc - 1) % 8, f"njc-1={njc - 1} not divisible by 8"
        assert not (nkc - 1) % 8, f"nkc-1={nkc - 1} not divisible by 8"

        return block

    def _tip_block(self, machine, i_row, geom, grids, coords):
        """Assemble the block filling a row's tip clearance.

        The prism between the top of the blade and the casing, which the main
        block leaves empty: its two sides are the two surfaces of the section,
        its floor is the tip of the blade and its roof the casing. Built from
        the coordinates the main block was built from, sliced rather than
        recomputed, so that the faces the two share agree exactly rather than
        to the tolerance of a second evaluation of the same geometry.
        """
        ile, jtip = grids.ile, grids.jtip
        icusp = coords.ite + grids.ni_cusp - 1 if grids.ni_cusp else coords.ite
        ni = icusp - ile + 1
        nj = grids.nj - jtip
        nk = self.nk_tip

        assert not (ni - 1) % 8, f"tip block ni-1={ni - 1} not divisible by 8"
        assert not (nj - 1) % 8, f"tip block nj-1={nj - 1} not divisible by 8"

        # The section's two angular limits over the window, upper first. These
        # meet at both ends of the window: at the leading edge because both
        # surfaces start there, and at the trailing edge or cusp tip because
        # that is where they are joined. So the block is degenerate at i=0 and
        # i=-1 by construction rather than by a tolerance.
        theta_lim = coords.theta_lim[:, ile : icusp + 1, jtip:]
        xr = coords.xr[ile : icusp + 1, jtip:]

        # Across the thickness: one distribution per streamwise station, sized
        # so the cell against the surface has the wall spacing all along the
        # chord and matches the passage block across the shared face. Where the
        # section is too thin to hold that spacing, near the ends, the cells are
        # even instead; Vinokur stretching makes the changeover smooth.
        thick = (theta_lim[0] - theta_lim[1]) * xr[..., 1]
        d_surf = geom.drt_norm * geom.pitch_rtheta_max
        uniform = np.linspace(0.0, 1.0, nk)

        frac = np.empty((ni, nk))
        n_even = 0
        for i in range(ni):
            # One thickness per station, averaged over the height of the gap:
            # the section changes little over a clearance, and a distribution
            # per station keeps the k lines of a station together.
            t_i = float(np.mean(thick[i]))
            dmin = d_surf / t_i if t_i > 0.0 else np.inf
            if dmin >= 1.0 / (nk - 1):
                frac[i] = uniform
                n_even += 1
                continue
            try:
                frac[i] = clusterfunc.symmetric.fixed(dmin, nk)
            except clusterfunc.exceptions.ClusteringException:
                frac[i] = uniform
                n_even += 1
        logger.debug(
            f"Tip block: {ni - n_even} of {ni} stations clustered to "
            f"dsurf={d_surf:.3g}, the rest too thin and spaced evenly."
        )
        frac = frac.reshape(ni, 1, nk)

        xrt_now = np.empty((ni, nj, nk, 3))
        xrt_now[..., :2] = xr[:, :, np.newaxis]

        # k=-1 is the upper surface, k=0 the lower, which is the sense the main
        # block ends up in after its own pitchwise flip: its k=0 face is the
        # upper limit and its k=-1 face the lower one a pitch away. Meeting
        # face to face, the two blocks run their k in opposite directions.
        np.add(
            frac * theta_lim[0][..., np.newaxis],
            (1.0 - frac) * theta_lim[1][..., np.newaxis],
            out=xrt_now[..., 2],
        )
        assert np.isfinite(xrt_now).all()

        patches = [
            # The two sides of the section, which the main block has as the two
            # sides of its passage. The upper is coincident with the main
            # block's k=0 face; the lower is its k=-1 face, one pitch away.
            ember.patch.PeriodicPatch(k=0, label="tip_lower"),
            ember.patch.PeriodicPatch(k=-1, label="tip_upper"),
            # Collapsed to a line at each end of the chord. No area, so no
            # flux and no boundary condition -- but they have to be told apart
            # from walls, which every unpatched face otherwise is.
            ember.patch.NotWallPatch(i=0, label="tip_LE"),
            ember.patch.NotWallPatch(i=-1, label="tip_TE"),
            # The casing stands still over a turning row, as it does over the
            # main block; `bconds` values it.
            ember.patch.RotatingPatch(j=-1, label="casing"),
        ]
        # j=0 is left bare: it is the tip of the blade, a wall turning with the
        # row, which is what an unpatched face already means.

        block = ember.block.Block(shape=(ni, nj, nk))
        block.set_label(f"row{i_row}_tip")
        block.set_Nb(machine.rows[i_row].n_blade)
        block.set_x(xrt_now[..., 0])
        block.set_r(xrt_now[..., 1])
        block.set_t(xrt_now[..., 2])
        block.patches.extend(patches)

        return block

    def _stitch_mixing_planes(self, passages):
        """Force xr coordinates to match exactly at mixing planes.

        Takes the passage blocks in row order rather than the grid: a tip
        block is inside a row and has no mixing plane of its own, so once one
        exists the block index and the row index are different numbers.
        """

        # `x` and `r` sliced apart rather than `xrt[..., :2]`, which is a
        # derived array: reading it materialises and copies the whole block --
        # tens of megabytes of three-component nodes -- to be thrown away
        # bar one face. Slicing first costs a hundredth of that and reads the
        # same numbers.
        def face(block, i):
            return np.stack((block.x[i, :, 0], block.r[i, :, 0]), axis=-1)

        for i_row in range(len(passages) - 1):
            xr0 = face(passages[i_row], -1)
            xr1 = face(passages[i_row + 1], 0)
            xrav = 0.5 * (xr0 + xr1)
            xav = xrav[..., 0, None]
            rav = xrav[..., 1, None]
            passages[i_row][-1].set_x(xav)
            passages[i_row + 1][0].set_x(xav)
            passages[i_row][-1].set_r(rav)
            passages[i_row + 1][0].set_r(rav)

    #
    # ONE-DIMENSIONAL GRID VECTORS
    #

    def spanwise_grid(self, dspf_hub, dspf_casing, tip):
        """Evaluate a spanwise grid vector given hub and casing spacings.

        ``dspf_casing`` is ignored when :attr:`half_span` is set, and both
        with :attr:`inviscid_endwalls`, which spaces the span evenly.
        """
        if self.inviscid_endwalls:
            return self._uniform_span(self.dspf_mid / self.resolution_factor, tip)
        if tip and self.half_span:
            raise ValueError(
                "half_span clusters at the hub only, but a tip gap needs "
                "the casing clustering; set one or the other."
            )

        if tip:
            Lmain = 1.0 - tip

            # We want at least njtip_min nodes across the tip gap
            # So the minimum grid spacing should be the smallest of:
            #   - njtip_min pts uniform, which is njtip_min - 1 cells
            #   - target shroud spacing
            # Dividing by the node count instead leaves the fallback five
            # spacings to fill with four cells, pinned at both ends, so the
            # middle two come out half as large again as their neighbours.
            njtip_min = self.njtip_min
            if self.nk_tip:
                # Gridded, the gap is a block and its spanwise count is the
                # block's, so it has to be one a multigrid level can halve.
                # Pinched it is a slice of one, free to be the five a tip flow
                # has been found to run at, and the fallback below is where
                # that five is spent exactly.
                njtip_min = int(8 * np.ceil((njtip_min - 1) / 8)) + 1
            dspf_tip = np.minimum(dspf_casing, tip / (njtip_min - 1))

            spf_main = clusterfunc.double.plateau_free(
                dspf_hub, dspf_tip, self.dspf_mid, self.ER_span, 0.0, Lmain
            )

            try:
                spf_tip = clusterfunc.double.free(
                    dspf_tip, dspf_tip, 4.0 * dspf_tip, self.ER_span, Lmain, 1.0
                )
            except clusterfunc.exceptions.ClusteringException:
                spf_tip = clusterfunc.double.fixed(
                    dspf_tip, dspf_tip, njtip_min, Lmain, 1.0
                )

            # Only the main passage takes the resolution factor. Resampling the
            # tip gap with mult=8 rounded its four cells up to eight at any
            # factor but one, halving the casing cell with it; left alone, the
            # gap and the casing wall spacing hold across a resolution study.
            spf_main = ember.util.resample_factor(
                spf_main, self.resolution_factor, mult=8
            )

            # The two pieces share a node, and the total must be one more than a
            # multiple of eight for multigrid. The fallback above can give the
            # tip any count, so pad the main passage, where an extra node barely
            # changes the spacing, rather than the tip gap.
            deficit = -(len(spf_main) + len(spf_tip) - 2) % 8
            if deficit:
                logger.debug(
                    f"Adding {deficit} spanwise points to the main passage so "
                    f"the span is a multigrid count."
                )
                spf_main = ember.util.resample_count(spf_main, len(spf_main) + deficit)

            spf = np.concatenate((spf_main[:-1], spf_tip))

            assert spf[0] == 0.0
            assert np.isclose(spf[-1], 1.0)
            assert (np.diff(spf) > 0.0).all()
            assert (spf >= tip).sum() >= njtip_min

            return spf

        elif self.half_span:
            return ember.util.resample_factor(
                clusterfunc.single.plateau_free(dspf_hub, self.dspf_mid, self.ER_span),
                self.resolution_factor,
                mult=8,
            )

        else:
            return ember.util.resample_factor(
                clusterfunc.double.plateau_free(
                    dspf_hub, dspf_casing, self.dspf_mid, self.ER_span
                ),
                self.resolution_factor,
                mult=8,
            )

    def pitchwise_grid(self, drt_row, pitch_chord, AR_row, resample=True):
        """Evaluate a pitchwise grid vector given surface spacing."""
        dm_mid = self.dspf_mid * AR_row / self.AR_merid
        drt_mid = dm_mid / pitch_chord * self.AR_passage
        logger.debug(
            f"Free npts: drt_row={drt_row}, drt_mid={drt_mid}, ER={self.ER_pitch}"
        )

        x = clusterfunc.symmetric.plateau_free(drt_row, drt_mid, self.ER_pitch)

        dx = np.diff(x)
        assert np.isclose(x[0], 0.0)
        assert np.isclose(x[-1], 1.0)
        assert np.all(dx > 0.0)
        ERout = dx[1:] / dx[:-1]
        ERout[ERout < 1.0] = 1.0 / ERout[ERout < 1.0]
        assert np.all(ERout <= self.ER_pitch)
        assert np.isfinite(x).all()

        if resample:
            x_free = x
            x = ember.util.resample_factor(x_free, self.resolution_factor, mult=8)
            if len(x) < self.nk_min:
                npts = int(8 * np.ceil((self.nk_min - 1) / 8)) + 1
                # More points than the plateau needs at full resolution can
                # always be fitted, by ramping more gently. Fewer cannot, so a
                # coarsened grid is resampled to the minimum count instead,
                # coarsening the wall cell with it as the resolution factor
                # does everywhere else.
                try:
                    x = clusterfunc.symmetric.plateau_fixed(
                        drt_row, drt_mid, self.ER_pitch, npts
                    )
                except clusterfunc.exceptions.ClusteringException:
                    x = ember.util.resample_count(x_free, npts)

        return x

    def pitchwise_grid_fixed_npts(self, drt_row, pitch_chord, AR_row, npts):
        """Evaluate a pitchwise grid vector with a prescribed point count."""
        dm_mid = self.dspf_mid * AR_row / self.AR_merid
        drt_mid = dm_mid / pitch_chord * self.AR_passage
        x = clusterfunc.symmetric.plateau_fixed(drt_row, drt_mid, self.ER_pitch, npts)

        dx = np.diff(x)
        assert np.isclose(x[0], 0.0)
        assert np.isclose(x[-1], 1.0)
        assert np.all(dx > 0.0)
        assert len(x) == npts
        assert np.isfinite(x).all()

        return ember.util.resample_factor(x, self.resolution_factor)

    def streamwise_grid(
        self,
        pitch_chord,
        nrt,
        L,
        AR_row,
        tte,
        chord_factor=1.0,
        L_cusp=0.0,
        dm_LE=None,
    ):
        """Evaluate streamwise grid vector for a blade row.

        `tte` is where the trailing edge closure starts, as a fraction of
        chord. `L_cusp` is the length of a cusp past the trailing edge,
        normalised by the downstream gap chord, or zero for none. The trailing
        edge cell is the first of :attr:`ni_cusp` cells growing at
        :attr:`ER_stream` to the cusp's tip, and the closure's grow back from
        it at no more than that; or :attr:`frac_TE` times the mid-chord cap
        without a cusp, and the closure is filled with cells of it. The blade and downstream grids meet it at that size, the cusp has
        :attr:`ni_cusp` cells, and the rest of the gap a multiple of eight, so
        that every stretch between the row's patches lines up with a multigrid
        level.

        `dm_LE` is the LE spacing normalised by meridional chord, defaulting
        to :attr:`dm_LE`.

        Returns the grid, the indices of the leading and trailing edges, and
        the number of points along the cusp, trailing edge and tip included,
        or zero without one.
        """
        if dm_LE is None:
            dm_LE = self.dm_LE
        if not dm_LE > 0.0:
            raise ValueError(f"LE grid spacing must be positive, got dm_LE={dm_LE}")

        assert len(pitch_chord) == 3
        assert (pitch_chord > 0.0).all()
        assert nrt > 1
        assert 0.0 < tte < 1.0

        # Normalised grid spacings at endpoints (normalised by their gap chord).
        # An end is a true machine boundary when its inlet/exit length is the
        # full 1.0 gap-chord, and a mixing plane when it is the 0.5 half-gap ---
        # so `L` tells the two ends apart without threading the row index down.
        ar_up = self.AR_stream if L[0] == 1.0 else self.AR_mix
        ar_dn = self.AR_stream if L[-1] == 1.0 else self.AR_mix
        dm_boundary = np.array([ar_up, self.AR_stream, ar_dn]) * pitch_chord / nrt

        dm_mid = self.dspf_mid * AR_row / self.AR_merid

        # The trailing edge cell: with a cusp, the first of ni_cusp cells
        # growing at ER_stream, no bigger than the downstream gap's largest,
        # that reach its tip, converted from the gap's units to the chord's
        # and no bigger than the mid-chord cell; without one, frac_TE of the
        # mid-chord cell.
        d_max_dn = dm_boundary[-1] * L[1]
        if L_cusp:
            if L_cusp >= L[1]:
                raise ValueError(
                    f"The trailing edge cusp reaches {L_cusp:.3g} of the "
                    f"downstream gap, which is only {L[1]:g} long."
                )
            # A cusp longer than ni_cusp of the downstream gap's largest cells
            # gets as many more, by eights, as it takes to reach its tip.
            n_cusp = max(self.ni_cusp, 8 * int(np.ceil(L_cusp / d_max_dn / 8)))
            if n_cusp > self.ni_cusp:
                logger.debug(
                    f"Cusp {L_cusp / d_max_dn:.3g} of the downstream gap's largest "
                    f"cells long: {n_cusp} cells, not ni_cusp={self.ni_cusp}"
                )
            d_cusp = _capped_start(n_cusp, L_cusp, self.ER_stream, d_max_dn)
            dm_TE_target = min(d_cusp * pitch_chord[1] / pitch_chord[-1], dm_mid)
        else:
            dm_TE_target = self.frac_TE * dm_mid

        # The closure gets whole cells of about the target size, and that is
        # the size the blade grid ends on and the downstream one starts. Without
        # a cusp, none bigger than the target; with one, none smaller, so that
        # the cusp need grow no faster than ER_stream to reach its tip.
        n_fit = (1.0 - tte) / dm_TE_target
        n_te = max(1, int(np.floor(n_fit) if L_cusp else np.ceil(n_fit)))
        if L_cusp and (1.0 - tte) / n_te > dm_mid:
            n_te = int(np.ceil(n_fit))
        dm_TE = (1.0 - tte) / n_te

        # Convert the LE/TE grid spacings from chord-normalised to gap-normalised
        dm_upstream_LE = dm_LE * pitch_chord[0] / pitch_chord[1]
        dm_downstream_TE = dm_TE * pitch_chord[-1] / pitch_chord[1]

        logger.debug(
            "streamwise_grid drivers: pitch_chord=%s L=%s AR_row=%.4f tte=%.4f "
            "chord_factor=%.4f | dm_boundary=%s dm_mid=%.4g dm_upstream_LE=%.4g "
            "dm_TE=%.4g dm_downstream_TE=%.4g L_cusp=%.4g",
            np.array2string(np.asarray(pitch_chord), precision=4),
            np.array2string(np.asarray(L), precision=4),
            AR_row,
            tte,
            chord_factor,
            np.array2string(np.asarray(dm_boundary), precision=4),
            dm_mid,
            dm_upstream_LE,
            dm_TE,
            dm_downstream_TE,
            L_cusp,
        )

        t_upstream = 1.0 - np.flip(
            clusterfunc.single.free(
                dm_upstream_LE, dm_boundary[0] * L[0], self.ER_stream, 0.0, L[0]
            )
        )

        # Apply chord length adjustment factor
        dm_LE_adj = dm_LE / chord_factor
        dm_mid_adj = dm_mid / chord_factor
        dm_TE_adj = dm_TE / chord_factor

        # With a cusp the closure's cells grow from the trailing edge back to
        # its upstream corner, no faster than ER_stream, as few as that takes:
        # a blade leaving at a steep angle has a long one, and all of them as
        # fine as the cusp's first would be most of the cells on the blade.
        if L_cusp:
            ER = self.ER_stream
            L_te = 1.0 - tte
            n_te = 1
            while _capped(dm_TE, ER, n_te, dm_mid).sum() < L_te * (1.0 - 1e-9):
                n_te += 1
            back = _capped_cells(dm_TE, n_te, L_te, ER, dm_mid)
            t_te = np.concatenate((1.0 - np.cumsum(back)[::-1], [1.0]))
            t_te[0] = tte
            dm_corner_adj = min(back[-1], dm_mid) / chord_factor
        else:
            t_te = np.linspace(tte, 1.0, n_te + 1)
            dm_corner_adj = dm_TE_adj

        t_chord = clusterfunc.double.free(
            dm_LE_adj, dm_corner_adj, dm_mid_adj, self.ER_stream, 0.0, tte
        )

        # The cusp is the start of the downstream gap: ni_cusp cells from the
        # trailing edge cell, growing at the ratio that puts the last node on
        # its tip -- ER_stream, or a little over where the closure rounded the
        # cell down -- and the rest of the gap grows on from there.
        d_start, x_start = dm_downstream_TE, 0.0
        if L_cusp:
            cells = _capped_cells(
                dm_downstream_TE, n_cusp, L_cusp, self.ER_stream, d_max_dn
            )
            t_cusp = np.concatenate(([0.0], np.cumsum(cells)))
            t_cusp[-1] = L_cusp
            t_cusp = ember.util.resample_factor(t_cusp, self.resolution_factor, mult=8)
            ratio = cells[-1] / cells[-2]
            d_start = min(cells[-1] * max(ratio, 1.0), 0.999 * d_max_dn)
            x_start = L_cusp
        else:
            t_cusp = np.zeros(1)

        t_rest = None
        for mult in (8, 1):
            try:
                t_rest = clusterfunc.single.free(
                    d_start, d_max_dn, self.ER_stream, x_start, L[1], mult=mult
                )
                break
            except clusterfunc.exceptions.ClusteringException:
                pass
        if t_rest is None:
            # Starting at about the largest cell already, as a long cusp ends:
            # evenly spaced, no cell bigger than it.
            n = max(1, int(np.ceil((L[1] - x_start) / d_max_dn)))
            t_rest = np.linspace(x_start, L[1], n + 1)
        t_rest = ember.util.resample_factor(t_rest, self.resolution_factor, mult=8)
        n_rest = 8 * int(np.ceil((len(t_rest) - 1) / 8)) + self.ni_down_extra
        t_rest = ember.util.resample_count(t_rest, n_rest + 1)
        t_downstream = np.concatenate((t_cusp, t_rest[1:]))
        ni_cusp = len(t_cusp) if L_cusp else 0

        t_upstream = ember.util.resample_factor(
            t_upstream, self.resolution_factor, mult=8
        )
        t_te = ember.util.resample_factor(t_te, self.resolution_factor)
        t_chord = ember.util.resample_factor(t_chord, self.resolution_factor, mult=8)

        # The upstream gap and the rest of the downstream one are already in
        # multiples of eight cells, so the blade takes up whatever the closure
        # and the cusp leave for the total to be one too.
        ni_total = len(t_upstream) + len(t_chord) + len(t_te) + len(t_downstream) - 3
        chord_deficit = (8 - (ni_total - 1) % 8) % 8
        if chord_deficit:
            t_chord = np.interp(
                np.linspace(0.0, 1.0, len(t_chord) + chord_deficit),
                np.linspace(0.0, 1.0, len(t_chord)),
                t_chord,
            )

        logger.debug(
            "streamwise segments (upstream, chord, te, cusp, downstream) = %s, "
            "chord_deficit=%d -> ni=%d",
            (len(t_upstream), len(t_chord), len(t_te), ni_cusp, len(t_downstream)),
            chord_deficit,
            len(t_upstream) + len(t_chord) + len(t_te) + len(t_downstream) - 3,
        )

        t = np.concatenate(
            [t_upstream - 1.0, t_chord[1:], t_te[1:], t_downstream[1:] + 1.0]
        )

        dt = np.diff(t)
        assert (dt > 0.0).all()

        ile = len(t_upstream) - 1
        ite = ile + len(t_chord) + len(t_te) - 2

        return t, ile, ite, ni_cusp

    def pitchwise_relaxation(self, stream_frac, pitch_chord):
        """Relax clustering towards a uniform distribution at inlet and exit."""
        dt_relax = (
            np.ones((2,)) * self.nchord_relax * pitch_chord[(0, -1),] / pitch_chord[1]
        )
        relax_ref = np.array([1.0, 0.0, 0.0, 1.0])
        t_ref = np.array([-dt_relax[0], 0.0, 1.0, 1.0 + dt_relax[1]])
        return np.interp(stream_frac, t_ref, relax_ref)


def _te_corner_curvature(tq, theta, m_lo, m_hi):
    """Locate the TE corner as the peak curvature of theta(m), sub-sample.

    The corner is the sharpest turning point of the surface theta distribution
    near the TE. On the uniform tq grid the discrete second difference is
    proportional to curvature; the peak is refined to sub-sample resolution by
    a parabolic fit through the three points about the discrete maximum. This
    is a single continuous criterion (no zero-crossing set membership, no grid
    quantisation), so the returned location varies smoothly with span unless the
    underlying geometry genuinely has a spanwise step.

    The window is closed at `m_hi`, the trailing edge, at both ends. The blade
    stops there and theta is held constant beyond it, so the first stencil
    centred downstream of the trailing edge straddles the whole of that kink
    while the one before it straddles only part: left open, the search would
    take the corner to sit a node past the blade whenever the tq grid has no
    node on the trailing edge itself. Only a tq that stops at the trailing edge
    is safe without this, which is what the callers below happen to pass.

    Returns (tte, strength) or (None, 0.0) if no interior peak is found in the
    window m_lo < tq <= m_hi. strength is the peak |curvature|, for picking a
    surface.
    """
    # Second difference ~ curvature (uniform tq spacing)
    d2 = theta[:-2] - 2.0 * theta[1:-1] + theta[2:]
    m_c = tq[1:-1]  # centres of the second-difference stencil
    win = (m_c > m_lo) & (m_c <= m_hi)
    if not win.any():
        return None, 0.0
    idx_win = np.flatnonzero(win)
    a2 = np.abs(d2)
    ipk = idx_win[np.argmax(a2[idx_win])]
    # Need interior neighbours for the parabolic refinement
    if ipk == 0 or ipk == len(d2) - 1:
        return tq[ipk + 1], a2[ipk]
    # Parabolic vertex offset in [-0.5, 0.5] from the three |curvature| samples
    yl, y0, yr = a2[ipk - 1], a2[ipk], a2[ipk + 1]
    denom = yl - 2.0 * y0 + yr
    delta = 0.5 * (yl - yr) / denom if denom != 0.0 else 0.0
    delta = float(np.clip(delta, -0.5, 0.5))
    dtq = tq[1] - tq[0]
    # The refinement shifts by up to half a cell, so cap it at the trailing
    # edge as well: the corner is on the blade or it is nowhere.
    tte = min(tq[ipk + 1] + delta * dtq, m_hi)
    return tte, a2[ipk]


def _split_at_nose(xrt_u, xrt_l, ind_split, sign):
    """Return the two surfaces re-split at the geometric leading edge.

    The surfaces, each (n, 3) from the leading edge of the camber line, are
    joined round the nose into one curve, and the extreme of `sign` times its
    coordinate `ind_split` found to within a sample by a parabola through the
    three samples round it. Both surfaces then start from that point, each
    taking the samples on its own side of it.
    """
    # Lower trailing edge round the nose to upper trailing edge; the shared
    # first point once
    same = np.allclose(xrt_u[0], xrt_l[0], rtol=0.0, atol=0.0)
    curve = np.concatenate((np.flip(xrt_l[1:] if same else xrt_l, axis=0), xrt_u))
    f = sign * curve[:, ind_split]
    i = int(np.argmin(f))

    if 0 < i < len(curve) - 1:
        fm, f0, fp = f[i - 1], f[i], f[i + 1]
        denom = fm - 2.0 * f0 + fp
        delta = float(np.clip(0.5 * (fm - fp) / denom, -0.5, 0.5)) if denom > 0 else 0.0
        # The same parabola in every coordinate
        lm, l0, lp = (
            0.5 * delta * (delta - 1.0),
            1.0 - delta**2,
            0.5 * delta * (delta + 1.0),
        )
        nose = lm * curve[i - 1] + l0 * curve[i] + lp * curve[i + 1]
    else:
        delta = 0.0
        nose = curve[i]

    k = np.arange(len(curve)) - (i + delta)
    upper = np.concatenate((nose[None], curve[k > 0]))
    lower = np.concatenate((nose[None], np.flip(curve[k < 0], axis=0)))
    return upper, lower


@dataclasses.dataclass(frozen=True, slots=True)
class _Surfaces:
    """A section's two surfaces, split at the nose and joined at the trailing
    edge, each with its arc length as a fraction of its own: the part of
    :func:`_theta_limits` that depends on the section alone, built once for a
    section whose limits are looked up many times."""

    xrt: tuple
    """Upper and lower surfaces, each (n, 3) points ``(x, r, theta)``."""
    m: tuple
    """Arc length along each, from 0 at the nose to 1 at the trailing edge."""

    def __post_init__(self):
        # Frozen stops a field being reassigned; this stops one being written
        lock_fields(self)

    @classmethod
    def of(cls, xrt_u, xrt_l):
        # Put geometric leading edge where it should be
        # Must handle axial and radial inlets differently

        # If x varies more than r near LE, is axial, split on min x; otherwise
        # is radial, split on the extreme r the blade starts from
        if np.ptp(xrt_u[:10, 0]) > np.ptp(xrt_u[:10, 1]):
            ind_split, sign = 0, 1.0
        elif xrt_u[0, 1] < xrt_u[-1, 1]:
            ind_split, sign = 1, 1.0
        else:
            ind_split, sign = 1, -1.0

        # Split the two surfaces afresh at the geometric leading edge, found
        # between the samples rather than at the nearest of them, so the
        # upstream grid, which holds the pitchwise angle there, does not move
        # with how finely the section is sampled
        xrt_u, xrt_l = _split_at_nose(xrt_u, xrt_l, ind_split, sign)

        # Join the curves together at trailing edge
        if xrt_u[:, ind_split].max() > xrt_l[:, ind_split].max():
            xrt_l = np.concatenate((xrt_l, xrt_u[-1:]))
        else:
            xrt_u = np.concatenate((xrt_u, xrt_l[-1:]))

        # Evaluate normalised meridional distances for each surface
        m_u = ember.util.cum_arc_length(xrt_u[:, :2])
        m_l = ember.util.cum_arc_length(xrt_l[:, :2])
        m_u /= m_u[-1]
        m_l /= m_l[-1]
        return cls((xrt_u, xrt_l), (m_u, m_l))

    def theta_at(self, frac):
        """Angle of each surface at `frac` of the way along the section, held
        at its end value outside the blade.

        On a swept blade that is not a fraction of the row's `m` between its
        edges, as the scale of `m` jumps at each station: see
        :meth:`~turbigen.blade.Blade.evaluate_unswept_m`.
        """
        theta_u, theta_l = (
            np.interp(frac, m, xrt[:, 2]) for m, xrt in zip(self.m, self.xrt)
        )
        if np.any(theta_u < theta_l):
            raise ValueError("Blade is thicker than the calculated pitch.")
        return theta_u, theta_l


def _theta_limits(
    tq,
    xrt_u,
    xrt_l,
    mlim,
    Theta=(0.0, 0.0),
    c=(1.0, 1.0),
    Theta_max=30.0,
    deswirl_dn=False,
    frac=None,
):
    """Evaluate pitchwise limits given upper/lower surface section coordinates,
    each (n, 3) points ``(x, r, theta)``.

    The blade's edges are at `mlim` in the row `m` of the points `tq`, and
    `frac` is how far along the section each point is, 0 to 1 over the blade;
    `tq` itself if None, for a blade that is not swept. The corner returned is
    such a fraction."""
    if frac is None:
        frac = tq
    surfaces = _Surfaces.of(xrt_u, xrt_l)
    xrt_u, xrt_l = surfaces.xrt
    m_u, m_l = surfaces.m
    theta_u, theta_l = surfaces.theta_at(frac)

    # TE corner = sharpest turning point (peak curvature) of theta(m) in the
    # last ~20% chord, found on each surface and refined to sub-sample. Pick the
    # surface with the stronger corner. Single continuous criterion, so tte
    # varies smoothly with span unless the geometry has a real spanwise step.
    tte_l, str_l = _te_corner_curvature(frac, theta_l, 0.8, 1.0)
    tte_u, str_u = _te_corner_curvature(frac, theta_u, 0.8, 1.0)
    if tte_l is None and tte_u is None:
        # Fallback: cluster grid over last 1.0% chord
        tte = 0.99
    elif tte_u is None or (tte_l is not None and str_l >= str_u):
        tte = tte_l
    else:
        tte = tte_u

    r_u = np.interp(frac, m_u, xrt_u[:, 1])
    r_l = np.interp(frac, m_l, xrt_l[:, 1])
    rref = 0.5 * (r_u + r_l)

    # Skew the mesh upstream of LE and downstream of TE
    dtheta_skew = np.zeros_like(theta_u)
    ind_up = tq < mlim[0]
    ind_dn = tq >= mlim[1]
    if Theta_max >= 0.0:
        Theta_now = np.clip(Theta, -Theta_max, Theta_max)
    else:
        thresh = -Theta_max
        Theta_now = np.where(
            np.abs(Theta) <= thresh,
            Theta,
            np.asarray(Theta) - np.sign(Theta) * 90.0,
        )
    tanTheta = np.tan(np.radians(Theta_now))
    if ind_up.any():
        tq_up = tq[ind_up]
        blend = np.ones_like(tq_up)
        dtheta_skew[ind_up] = (
            tanTheta[0] * c[0] * ember.util.cumtrapz0(blend / rref[ind_up], tq_up)
        )
        dtheta_skew[ind_up] -= dtheta_skew[ind_up][-1]
    if ind_dn.any():
        tq_dn = tq[ind_dn]
        if deswirl_dn:
            # Blend skew->axial over the outer 50% of the downstream gap.
            # Fully skewed (blend=1) from TE up to halfway across the gap,
            # then linearly ramp to 0 (axial) at the domain exit.
            m_exit = tq_dn[-1]
            gap = m_exit - mlim[1]
            dist_norm = (tq_dn - mlim[1]) / (0.5 * gap)
            blend = np.clip(1.0 - (dist_norm - 1.0), 0.0, 1.0)
        else:
            blend = np.ones_like(tq_dn)
        dtheta_skew[ind_dn] = (
            tanTheta[1] * c[1] * ember.util.cumtrapz0(blend / rref[ind_dn], tq_dn)
        )
    theta_u += dtheta_skew
    theta_l += dtheta_skew

    return theta_u, theta_l, tte


# Meridional-chord fraction the TE slope is taken over, from two of these to
# one of these upstream of the section's TE corner. Short enough to be the
# tangent at any grid resolution, and stopping short of the corner, which is
# located only to sub-sample accuracy on its own 500-point search.
_DM_TE_SLOPE = 2e-3

CUSP_SAMPLES = 64
"""Tip positions, evenly along the cusp as it would be uncapped, that a cusp
capped by :attr:`H.AR_cusp_max` searches for its shortest."""

CUSP_SPLIT = 16
"""Parts the bracket on a capped cusp's tip is cut into at each refinement."""

CUSP_REFINE = 10
"""Refinements a cusp capped by :attr:`H.AR_cusp_max` finds its tip in, each
narrowing the bracket to one of :data:`CUSP_SPLIT` parts: to a 16^10 = 2^40th of
the length it would have uncapped."""


def _pitch_normal_max(blade, pitch_theta, spf=(0.0, 0.5, 1.0)):
    """Return the largest pitch times the cosine of the surface angle [m].

    Over both surfaces of the sections at `spf`, `chi` being the surface's
    angle to the meridional direction in the blade-to-blade plane: the most a
    circumferential step of one pitch fraction can be normal to the wall.
    """
    out = 0.0
    for s in spf:
        for xrt in _by_theta(blade, s):
            x, r, t = xrt[:, 0], xrt[:, 1], xrt[:, 2]
            dm = np.hypot(np.diff(x), np.diff(r))
            drt = 0.5 * (r[1:] + r[:-1]) * np.diff(t)
            cos_chi = dm / np.hypot(dm, drt)
            r_mid = 0.5 * (r[1:] + r[:-1])
            out = max(out, float(np.max(pitch_theta * r_mid * cos_chi)))
    return out


def _no_cusp_tip(where):
    """Return the error for blade surfaces that never meet past the TE."""
    return ValueError(
        f"A trailing edge cusp runs each blade surface on along its own "
        f"slope to where the two meet, but at {where} the surfaces are "
        f"parallel or spreading apart at the trailing edge, so never meet. "
        f"Thin the blade towards its trailing edge, or mesh it square with "
        f"cusp: false."
    )


@dataclasses.dataclass(frozen=True, slots=True)
class _CuspSection:
    """The cusp of one blade section, in the conformal plane.

    Positions `x` are in `m'` from the trailing edge, negative upstream. Side
    `k` has the corner and leaves the blade there; the other side leaves at
    the trailing edge. Each side is the cubic
    ``theta0 + s*X + kappa/2*X**2 + c*X**3`` in the distance `X` from where it
    leaves, matching the blade's slope and curvature there and reaching the
    tip, which is where the two sides' tangent lines meet.
    """

    k: int
    x0: np.ndarray
    theta0: np.ndarray
    s: np.ndarray
    kappa: np.ndarray
    c: np.ndarray
    x_tip: float
    theta_tip: float
    L_cusp: float
    """How far the tip is past the TE, as a fraction of the downstream gap
    chord in the grid's streamwise coordinate."""

    def __post_init__(self):
        # Frozen stops a field being reassigned; this stops one being written
        lock_fields(self)

    def theta(self, side, x):
        """Return the angle of `side` at `x`, on the cubic."""
        X = np.asarray(x) - self.x0[side]
        return (
            self.theta0[side]
            + self.s[side] * X
            + 0.5 * self.kappa[side] * X**2
            + self.c[side] * X**3
        )


def _cusp_section(blade, annulus, ist, L_dn, spf, m_edge, m_corner, AR_max=np.inf):
    """Return the :class:`_CuspSection` of `blade` at span fraction `spf`.

    `m_edge` and `m_corner` are row `m` of the edges and of the TE corner, and
    `L_dn` the length of the downstream gap. The corner side `k` is the one
    that ends furthest from where its slope up to the corner would carry it.

    The tip is where the two sides' tangent lines meet, or `AR_max` trailing
    edge thicknesses along the cusp if that is nearer: see
    :attr:`H.AR_cusp_max`.

    Each side's value, slope and second derivative are those of a quadratic
    through three points of the section upstream of where it leaves the
    blade, `_DM_TE_SLOPE` apart, so that none lands past a corner located only
    to sub-sample accuracy.
    """
    h = _DM_TE_SLOPE * np.arange(3.0, 0.0, -1.0)
    u = np.linspace(m_corner - 4.0 * _DM_TE_SLOPE, 1.0 + L_dn, 4001)
    xr = annulus.evaluate_xr(u + ist + 1.0, spf)
    x, r = xr[:, 0], xr[:, 1]
    dmp = np.hypot(np.diff(x), np.diff(r)) / (0.5 * (r[1:] + r[:-1]))
    mp = np.concatenate(((0.0,), np.cumsum(dmp)))
    mp -= np.interp(m_edge[1], u, mp)
    surfaces = _Surfaces.of(*_by_theta(blade, spf))

    def fit(u_end):
        """Value, slope and second derivative of each side at `u_end`."""
        u_fit = u_end - h
        th = np.stack(surfaces.theta_at(blade.evaluate_unswept_m(u_fit, spf)))
        x0 = np.interp(u_end, u, mp)
        X = np.interp(u_fit, u, mp) - x0
        # The quadratic through the three points, by divided differences, and
        # its value and slope at X = 0
        d01 = (th[:, 1] - th[:, 0]) / (X[1] - X[0])
        d12 = (th[:, 2] - th[:, 1]) / (X[2] - X[1])
        c2 = (d12 - d01) / (X[2] - X[0])
        c1 = d01 - c2 * (X[0] + X[1])
        c0 = th[:, 0] - d01 * X[0] + c2 * X[0] * X[1]
        return x0, c0, c1, 2.0 * c2

    x_c, th_c, s_c, kap_c = fit(m_corner)
    x_t, th_t, s_t, kap_t = fit(m_edge[1])
    # Straight lines, one up to the corner and one from it to the TE: the slope
    # fitted at the TE cannot see a closure shorter than its points' spacing,
    # and the curvature fitted at the corner is too rough to carry over a long
    # one.
    u_turn = np.array((m_corner - h[0], m_corner - h[-1], m_corner, m_edge[1]))
    th = np.stack(surfaces.theta_at(blade.evaluate_unswept_m(u_turn, spf)))
    x = np.interp(u_turn, u, mp)
    ahead = (th[:, 1] - th[:, 0]) / (x[1] - x[0])
    k = int(np.argmax(np.abs(th[:, 3] - th[:, 2] - ahead * (x[3] - x[2]))))

    x0 = np.array((x_t, x_t))
    th0, s, kap = th_t.copy(), s_t.copy(), kap_t.copy()
    x0[k], th0[k], s[k], kap[k] = x_c, th_c[k], s_c[k], kap_c[k]

    # The tip is where the two tangent lines meet.
    with np.errstate(divide="ignore", invalid="ignore"):
        x_tip = (th0[1] - th0[0] + s[0] * x0[0] - s[1] * x0[1]) / (s[0] - s[1])
    if not np.isfinite(x_tip) or x_tip <= 0.0:
        raise _no_cusp_tip(f"spf={spf:g}")
    th_tip = th0[0] + s[0] * (x_tip - x0[0])

    def closed_on(x):
        """Tip angle, cubic coefficients and trailing edges long of the cusp
        with its tip at `x`, midway between the tangent lines there; for an
        array of tips, an array of each, the coefficients (n, 2).

        Its length is the chord from the middle of the TE to the tip, and the
        width the TE's pitchwise width turned across that chord: in the
        conformal plane a length `dx` in m' at slope `q` is dx sqrt(1 + q^2)
        long, and a pitchwise width w is w / sqrt(1 + q^2) across it. The
        width is the cubic's own, the corner side being carried over the
        closure on it, so it narrows as a nearer tip bends the cubic harder.
        """
        # Written for the two sides along the last axis, so that one call
        # takes every sample; a mean of two is their sum halved
        x = np.asarray(x, dtype=float)
        X = x[..., None] - x0
        th_sides = th0 + s * X
        th = 0.5 * (th_sides[..., 0] + th_sides[..., 1])
        cx = (th[..., None] - th0 - s * X - 0.5 * kap * X**2) / X**3
        Xt = x_t - x0
        th_te = th0 + s * Xt + 0.5 * kap * Xt**2 + cx * Xt**3
        dx = x - x_t
        q = (th - 0.5 * (th_te[..., 0] + th_te[..., 1])) / dx
        width = np.abs(th_te[..., 1] - th_te[..., 0])
        with np.errstate(divide="ignore"):
            AR = dx * (1.0 + q**2) / width
        # Scalars back for a scalar tip, as numpy floats
        return th[()], cx, AR[()]

    # Unless that is more than `AR_max` trailing edges along the cusp: then
    # the tip is put where it is exactly that long. Brought in from where the
    # tangents meet, the cusp first shortens, but only so far: the cubic
    # narrows the TE as it bends harder, and the tip, midway between the
    # tangent lines, ends up off to one side of the TE's middle. So the
    # shortest is found on samples, and the tip bracketed between it and where
    # the tangents meet, the bracket cut into parts and narrowed to the one the
    # cap falls in, every part tried in one call.
    th_tip, c, AR = closed_on(x_tip)
    if AR > AR_max:
        xs = x_t + (x_tip - x_t) * np.arange(1, CUSP_SAMPLES + 1) / CUSP_SAMPLES
        AR_xs = closed_on(xs)[2]
        i_min = int(np.argmin(AR_xs))
        if AR_xs[i_min] > AR_max:
            raise ValueError(
                f"The trailing edge cusp at spf={spf:g} is at least "
                f"{AR_xs[i_min]:.3g} trailing edges long however near its tip, "
                f"so cannot be closed within AR_cusp_max={AR_max:g}; raise it, "
                f"or mesh it square with cusp: false."
            )
        lo, hi = xs[i_min], x_tip
        cuts = np.arange(1, CUSP_SPLIT) / CUSP_SPLIT
        for _ in range(CUSP_REFINE):
            x_cut = lo + (hi - lo) * cuts
            # The first cut past the cap, if any, closes the bracket
            over = closed_on(x_cut)[2] > AR_max
            i_over = int(np.argmax(over)) if over.any() else len(x_cut)
            if i_over > 0:
                lo = x_cut[i_over - 1]
            if i_over < len(x_cut):
                hi = x_cut[i_over]
        x_tip = lo
        th_tip, c, _ = closed_on(x_tip)

    u_tip = np.interp(x_tip, mp, u)
    frac = (u_tip - m_edge[1]) / (1.0 + L_dn - m_edge[1])
    cusp = _CuspSection(k, x0, th0, s, kap, c, x_tip, th_tip, frac * L_dn)

    # The sides must stay apart until the tip: from the corner to the TE the
    # other side is the blade's own surface, past it its cubic.
    xq = np.linspace(x0[k], x_tip, 401)[:-1]
    other = 1 - k
    th_other = cusp.theta(other, xq)
    upstream = xq < 0.0
    u_other = np.interp(xq[upstream], mp, u)
    th_other[upstream] = surfaces.theta_at(blade.evaluate_unswept_m(u_other, spf))[
        other
    ]
    th_k = cusp.theta(k, xq)
    gap = th_k - th_other if k == 0 else th_other - th_k
    if np.any(gap <= 0.0):
        x_bad = float(xq[np.argmax(gap <= 0.0)])
        where = (
            "over the trailing edge closure"
            if x_bad < 0.0
            else f"{x_bad / x_tip:.2f} of the way from the trailing edge to the tip"
        )
        raise ValueError(
            f"The trailing edge cusp at spf={spf:g} carries each blade surface "
            f"on with its own slope and curvature to the tip where their "
            f"tangents meet, but the two sides cross {where}. The surfaces "
            f"curve too sharply towards each other at the trailing edge; mesh "
            f"it square with cusp: false."
        )
    return cusp


def _meridional(xr):
    """Return arc length `m` and conformal coordinate `m'` along grid lines.

    `xr` is shaped (ni, nj, 2). Both results are (ni, nj), zero at i = 0, and
    summed over the chords of the grid, with `dm' = dm / r` at each chord's
    mid-radius.
    """
    x, r = xr[..., 0], xr[..., 1]
    dm = np.hypot(np.diff(x, axis=0), np.diff(r, axis=0))
    dmp = dm / (0.5 * (r[1:] + r[:-1]))
    zero = np.zeros((1, xr.shape[1]))
    return tuple(np.concatenate((zero, np.cumsum(d, axis=0))) for d in (dm, dmp))


def _capped(d0, q, n, d_max):
    """Return `n` cells from `d0` growing by `q`, none bigger than `d_max`."""
    return np.minimum(d0 * q ** np.arange(n), d_max)


def _capped_start(n, L, q, d_max):
    """Return the first of `n` cells growing by `q`, capped at `d_max`, that
    span `L`; `n * d_max` must be at least `L`."""
    lo, hi = 0.0, L / n
    for _ in range(100):
        d0 = 0.5 * (lo + hi)
        if _capped(d0, q, n, d_max).sum() < L:
            lo = d0
        else:
            hi = d0
    return 0.5 * (lo + hi)


def _capped_cells(d0, n, L, q_max, d_max):
    """Return `n` cells from `d0`, capped at `d_max`, spanning `L`, growing by
    the ratio that makes them, no more than `q_max`; or less than one, if
    `d0` is already too big for them to grow at all."""
    lo, hi = 1e-3, q_max
    for _ in range(100):
        q = 0.5 * (lo + hi)
        if _capped(d0, q, n, d_max).sum() < L:
            lo = q
        else:
            hi = q
    cells = _capped(d0, 0.5 * (lo + hi), n, d_max)
    return cells * (L / cells.sum())


def add_cusp(xr, theta, u, xr_of_u, i_corner, iTE, ni_cusp, cusps):
    """Extend a square trailing edge into a cusp, at any exit pitch angle.

    `xr` (ni, nj, 2) is the meridional grid, shared by both surfaces, and
    `theta` (2, ni, nj) the angle of each surface, or of the periodic line off
    the blade. The TE corner must be exactly at `i_corner` and the trailing
    edge at `iTE`. The new `xr` and `theta` are returned with the same number
    of streamwise points: the cusp is the first `ni_cusp - 1` cells of the
    downstream gap, up to the node chosen as the tip, scaled to end on it.
    Its cells are the grid's own, scaled together to fit, so they grow as
    fast as the grid did, and the step from the blade's last cell to the first
    of them is the scaling. The grid beyond starts from its last cell.

    `cusps` is the :class:`_CuspSection` at each station `j`. The side with
    the corner follows its cubic from `i_corner`, over the closure, and the
    other from `iTE`; both to the tip.

    Each station `j` is a line on the annulus, worked on in three coordinates.
    Slopes are taken in the conformal coordinate `m'`, from
    :func:`_meridional`, in which a straight line keeps its blade angle at any
    pitch angle of the annulus. Spacings are taken in arc length `m`. Every
    point is put back on the annulus through its annulus coordinate `u`
    (ni, nj), interpolated in `m` and evaluated by `xr_of_u`.
    """
    assert ni_cusp >= 2
    ni, nj = u.shape
    m, mp = _meridional(xr)

    ic = iTE + ni_cusp - 1  # Index of the tip
    m_new = m.copy()
    th_new = theta.copy()
    for j in range(nj):
        mj, mpj = m[:, j], mp[:, j]
        cusp = cusps[j]
        k = cusp.k

        # Over the closure, the side with the corner is carried on from it.
        x = mpj[i_corner : iTE + 1] - mpj[iTE]
        th_new[k, i_corner : iTE + 1, j] = cusp.theta(k, x)

        # The cusp, on the grid's own nodes to the one chosen as the tip,
        # scaled in `m` to land on it.
        m_tip = np.interp(mpj[iTE] + cusp.x_tip, mpj, mj)
        f = (mj[iTE : ic + 1] - mj[iTE]) / (mj[ic] - mj[iTE])
        m_new[iTE : ic + 1, j] = mj[iTE] + f * (m_tip - mj[iTE])
        x = np.interp(m_new[iTE : ic + 1, j], mj, mpj) - mpj[iTE]
        for side in range(2):
            th_new[side, iTE : ic + 1, j] = cusp.theta(side, x)
        th_new[:, ic, j] = cusp.theta_tip

        # Downstream, the periodic line is moved to start at the tip and eased
        # back by the outlet, and respaced in `m` from the cusp's last cell to
        # the grid's.
        md = mj[iTE:]
        line = theta[0, iTE:, j] + cusp.theta_tip - theta[0, iTE, j]
        dt_tip = cusp.theta_tip - np.interp(m_tip, md, line)
        line += np.interp(md, [m_tip, md[-1]], [dt_tip, 0.0])
        m_new[ic:, j] = clusterfunc.double.fixed(
            m_new[ic, j] - m_new[ic - 1, j], md[-1] - md[-2], ni - ic, m_tip, md[-1]
        )
        th_new[:, ic:, j] = np.interp(m_new[ic:, j], md, line)

    # Back on to the annulus, through its own coordinate.
    u_new = np.stack([np.interp(m_new[:, j], m[:, j], u[:, j]) for j in range(nj)], 1)
    return xr_of_u(u_new), th_new
