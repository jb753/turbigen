"""OH-topology meshing with a passage block from blade to blade.

Eight blocks per blade row: an O block wrapping the blade; a passage block
filling the space between the O block of one blade and that of the next; a
block ahead of the leading edge and one behind the trailing edge; one each
ahead of and behind the passage block; and an H block from each end of those
to the inlet, outlet or mixing plane::

     inlet/MP   Z_in                                      Z_out   outlet/MP
       |        |  LE  C1----------- O -----------C2  TE  |        |
       |   up   +------C4--------------------------C3-----+   dn   |
       |        |  Pin |     P (to the blade below)   | Pout |        |
       |        +------+------------------------------+------+        |

The only periodic boundaries are ahead of the corners C1 and C4 and behind C2
and C3, between the block at each end of the blade and the one at each end of
the passage, and the edges of the inlet and outlet H blocks. The corners are
the points of the O block's outline nearest the corners of its bounding box,
the box turned to the stagger of the blade, up to a limit.

Every block runs from hub to casing in `j`, and every constant-`j` plane is a
surface of constant span fraction of the annulus --- the surface the blade
section at that span fraction lies on. Each is meshed in its conformal
coordinates `(m', theta)`, `dm' = dm / r`, in which the surface of revolution
is a plane and angles are angles on the surface: a mesh orthogonal there is
orthogonal on the stream surface, and the blade and its metal angles appear
undistorted, `dtheta/dm' = tan(chi)`, at any radius. Node counts are fixed
once per row and reused at every span.

A row is smoothed on a few sections up the span, all together, each with half as
many cells each way as it ends with: :mod:`turbigen.mesh._ohp.smooth`. Every plane then has
its nodes on curves up the span through the sections, and is refined by splitting
each cell in two each way and spacing the lines across the O block to the wall. The
blocks from there to the inlet, outlet or mixing plane are extruded from the row:
:mod:`turbigen.mesh._ohp.ends`.

A row with a tip gap has two more blocks, from a spanwise node at the top of
the blade to the casing, inside the outline the blade would have had: an O
block, whose outer face is the O block's inner one over the gap, node for
node, and an H block filling it from the leading edge to the trailing edge,
meeting the O block node for node all round, or by a non-matching interface along
the upper side, as :attr:`_Tune.tip_match` chooses: :mod:`turbigen.mesh._ohp.gap`.
"""

import dataclasses
import itertools
import logging
from typing import ClassVar

import ember.block
import ember.grid
import ember.patch
import ember.util
import numpy as np

from turbigen.mesh import _clusterfunc as clusterfunc
from turbigen.mesh import _elliptic as elliptic
from turbigen.mesh._ohp import ends as ohpends
from turbigen.mesh._ohp import gap as ohpgap
from turbigen.mesh._ohp import smooth as ohpsmooth
from turbigen.mesh._hmesh import _by_theta
from turbigen.mesh import Mesher
from turbigen._util import lock_fields
from turbigen.node import Node
from turbigen.mesh._ohp.plane import (
    CORNER_COS,
    CORNER_SIN,
    ConformalMap,
    DTYPE,
    LABELS,
    _J,
    _at_arc,
    _bend,
    _by_density,
    _cell_angles,
    _chord,
    _closed_wall,
    _distance,
    _double,
    _grow_limited,
    _integral,
    _interp_rows,
    _line,
    _m_at_distance,
    _mult,
    _norm_arc,
    _outline,
    _outward_normals,
    _pairs,
    _periodic_line,
    _radius_metric,
    _single,
    _stitch_mixing_planes,
    _tfi,
    _true_chord,
    _up8,
    _up_even,
)

# scipy is imported in the functions that use it, so that importing turbigen,
# as every command does, does not pay for it.

logger = logging.getLogger("turbigen")


@dataclasses.dataclass(frozen=True)
class _Layout:
    """Counts of one row on the coarse mesh, and how it is refined, fixed at
    mid-span."""

    pitch: float
    m_in: float
    m_Zin: float
    """Where the block ahead of the blade ends, at mid-span; each plane's is as
    far from its own leading edge, see :meth:`OHPassage.plane_Z`."""
    m_Zout: float
    """Where the block behind the blade ends, likewise."""
    m_out: float
    m_edges: tuple
    """The blade's leading and trailing edges at mid-span, annulus `m`."""
    d_wall: float
    """Wall spacing [m]."""
    t_O: float
    """Thickness of the O block, in conformal units."""
    n_wall: tuple
    """Coarse cells along each piece of the blade, from the middle of the
    trailing edge round the lower side, the leading edge and the upper side."""
    corners: tuple
    """Where the corners C3, C4, C1, C2 lie, as fractions of the way round the
    blade from the middle of the trailing edge."""
    i_wall: tuple
    """Which ends of those pieces are the corners C3, C4, C1, C2."""
    n_O: int
    """Coarse cells across the O block: twice as many as the free stream
    size would give, so that it holds more of its thickness against the
    passage block's through the sweeps."""
    n_P: int
    """Coarse cells across the passage block."""
    n_in: int
    n_out: int
    n_up: int
    n_dn: int
    """Coarse cells along the blocks ahead of and behind the blade, and the
    inlet and outlet blocks."""
    wall_density: tuple
    """Refined cells per unit length round the blade, as fractions of its
    length from the middle of the trailing edge, and the density there,
    for the O block's nodes on the blade."""
    sigma_LE: float
    """Where the leading edge lies in `wall_density`, as a fraction of the
    way round the blade, at mid-span. On another plane the density is moved
    round the blade to put this on its own leading edge."""
    chord_frac: float
    """Meridional chord as a fraction of the way round the blade, both in
    conformal units, at mid-span. On another plane the cells along the blade
    are scaled by its own over this, so they are the same fractions of its
    own chord."""

    H: float = 0.0
    """Free stream cell size, in conformal units."""

    H_coarse: float = 0.0
    """Cell size of the coarse mesh in the free stream, in conformal units, on
    one plane: set for each as it is meshed."""

    r_free: float = 1.0
    """Radius at which :attr:`H` and :attr:`H_coarse` hold [m]: the least on
    the row's mid-span surface. Along the blocks ahead of and behind the blade,
    and the ducts beyond, a free stream cell is that many metres long, so
    shorter in conformal units, by the ratio of radii, wherever the radius is
    larger."""

    extrude_in: bool = False
    extrude_out: bool = False
    """Whether the inlet block ahead of the first row, and the outlet block
    behind the last, are extruded from a cut rather than swept; if so, they
    are one coarse cell long beyond the cut through the sweeps."""

    cut: int = 0
    """How many nodes the cut through the O block has been moved on, once refined."""

    def __post_init__(self):
        # Frozen stops a field being reassigned; this stops one being written
        lock_fields(self)

    def i_corners_coarse(self):
        """O block `i` of the corners C3, C4, C1, C2 on the coarse mesh."""
        ends = np.cumsum((0, *self.n_wall))
        return tuple(int(ends[i]) for i in self.i_wall)

    def i_corners(self):
        """O block `i` of the corners C3, C4, C1, C2 once refined."""
        return tuple(2 * i - self.cut for i in self.i_corners_coarse())


DUCT_CELL = 1.25
"""Cell size of the coarse mesh from the blocks ahead of and behind the blades
to a mixing plane, as a multiple of `ds` meridional chords."""

SPANS = (0.02, 0.26, 0.5, 0.74, 0.98)
"""Span fractions the corners and cell counts of a row are found from."""


class _Tune(Node):
    """Every number the passage mesher is tuned by, which a user has no need
    to set: first the settings it was tuned with, then its internals.

    Each can be set under `tune` in the mesh config, to experiment, and only
    those changed are written back out. See :class:`OHPassage`."""

    ER_span: float = 1.2
    """Expansion ratio of spanwise grid away from hub and casing."""

    n_span_smooth: int = 17
    """Number of spanwise planes to smooth, evenly spaced, hub and casing included. The
    rest have their nodes on curves through them."""

    ER_surf: float = 1.15
    """Expansion ratio along the blade away from its edges."""

    ER_stream: float = 1.2
    """Expansion ratio away from the O block along the blocks ahead of and
    behind the blade, and along the ducts beyond."""

    ER_pitch: float = 1.15
    """Expansion ratio away from the O block across the passage, which sets
    how many cells the blocks ahead of, across and behind the passage have
    across the pitch."""

    relax: float = 0.8
    """Fraction of the way each node moves each smoothing sweep, the blade
    nodes aside. One is plain point-Jacobi; below one damps the node-to-node
    oscillation it leaves where the coarse mesh is skewed, and converges to
    the same mesh more slowly."""

    t_O: float = 0.1
    """Thickness of the O block, as a fraction of pitch, before smoothing."""

    t_O_chord: float = 0.09
    """Most the O block's thickness may be, as a fraction of true chord: of
    widely spaced blades, a fraction of pitch alone is as thick as the blade
    and bulges into the passage. Reached at a pitch over 0.9 of chord, for the
    default :attr:`t_O`."""

    o_coarse_factor: float = 2.0
    """Coarse cells across the O block, as a multiple of what the free stream
    size gives across its thickness: more hold more of it through the sweeps."""

    cut_mixing: float = 0.3
    """Distance from a blade's edge on the side of a mixing plane at which
    the block ahead of or behind it ends, in meridional chords of that row;
    the block beyond runs on to the mixing plane. Held to at most
    `cut_mixing_frac` of the way there where the gap is too short for it."""

    cut_mixing_frac: float = 0.5
    """The furthest the block ahead of or behind a blade ends towards a
    mixing plane, as a fraction of the way from the blade's edge to it."""

    cut_min: float = 0.05
    """The nearest the block ahead of the first blade or behind the last ends
    to its edge, in meridional chords. `cut` is brought in from where it is
    asked for until the duct beyond holds eight free stream cells, so the
    extruded block there does not crowd its eight into a short stub; this
    is how far it may come."""

    straighten: float = 1.0
    """Distance over which the lines of the extruded inlet and outlet blocks
    turn from the angle of the grid at the cut to meridional, in meridional
    chords."""

    even_theta: float = 2.0
    """Distance over which the nodes of the extruded inlet and outlet blocks
    relax from the spacing across the pitch at the cut to even in theta, in
    meridional chords."""

    stagger_max: float = 45.0
    """Most the bounding box that places the corners is turned, degrees."""

    corner_gap: float = 0.02
    """Least distance round the blade, as a fraction of its perimeter, of each
    corner of the O block from the ends of the trailing edge and from the
    leading edge, and of the corners from each other: the corners from the
    box are moved clear by this."""

    cor_fac: float = 0.7
    """How hard the nodes near each corner are drawn in towards it each
    sweep: lower draws them in harder."""

    n_corner: int = 16
    """Nodes along each side of the patch drawn in towards a corner."""

    polish_below: float = 45.0
    """Once smoothed, the nodes near any cell whose worst corner angle on any section,
    folded onto 0 to 90 degrees, is under this are polished, the same ones on every
    section: within a few cells of it, short of the O block's first layers. None if
    zero."""

    tip_match: int = 0
    """How a tip gap's H block meets its O block: 1 node for node all round;
    2 node for node but along the upper side, where by a non-matching interface;
    0 to choose for each row, 1 unless that leaves a section with a corner under
    `tip_match_least`, else 2.

    Matched all round, blade nodes that face each other across the blade are drawn
    level along the camber line as the sections are smoothed, more from the hub to
    the casing."""

    tip_match_least: float = 30.0
    """Lowest corner of a section, in degrees, smoothed and refined, for `tip_match` 0 to
    match a tip gap all round. If neither way reaches it, the better is kept."""

    n_nose_match: int = 4
    """Coarse cells more round the nose for a row whose tip gap is to match all round,
    so that the lines across the passage can lean with no need for the blade's nodes
    to move."""

    # Internals: sample counts, smoothing widths and limits, best left alone

    n_smooth_normal: int = 10
    """Passes of a three-point average over the blade normals the O block is
    extruded along, so they fan round corners rather than cross."""

    slope_max: float = 1.0
    """Largest `dtheta/dm'` the initial periodic line is extended at behind the
    blade, being the tangent of 45 degrees. Only a starting guess: the line floats."""

    slope_max_le: float = 0.5
    """Largest `dtheta/dm'` the initial periodic line is extended at ahead of the
    blade, about 27 degrees: at a steeper inlet metal angle, it skews the blocks
    there more than the sweeps undo."""

    end_fit: float = 0.05
    """Fraction of chord at each end of the camber line its end slope is fitted
    over, to average out an uneven parameterisation of the annulus."""

    n_end_fit: int = 101
    """Samples, evenly spaced in chord, over which each end slope is fitted."""

    polish_power: float = 4.0
    """Power the polish raises each cell corner's shape measure to, so that the
    worst cells dominate rather than being traded for small gains elsewhere."""

    n_match_span: int = 3
    """Corrections of the main span's end spacing to meet a tip gap's."""

    n_wall: int = 5001
    """Samples along the blade, which nodes on it are placed on."""

    polish_coarse_rings: int = 2
    """How many cells out from each cell poor on any swept plane are polished."""

    hold_coarse: int = 1
    """Layers of cells off the blade the polish of a swept plane leaves be."""

    polish_taper: float = 30.0
    """Weight of the polish's penalty on how far each node moves, growing to
    this at the edge of the polished region, so the spacing along the grid
    lines does not step where it stops."""

    polish_max_iter: int = 250
    """Most iterations of each polish's optimiser."""

    polish_smooth: int = 2
    """Passes of smoothing of the cell lengths each polish aims for, along
    each grid line, so it squares cells without keeping the steps in
    spacing round them. None if zero."""

    polish_gtol: float = 1e-4
    """Each polish stops once no component of the gradient of its cost, over
    its nodes scaled by the cells' size, is above this."""

    extrude_gap: float = 0.3
    """Most a line of an extruded inlet or outlet block departs from the turn of
    the pitch-mean line, as a fraction of the gap to its nearer neighbour."""

    n_side_min: int = 4
    """Least coarse cells along each side of the passage block."""

    orth: float = 1.0
    """How far, as a fraction of the way, each sweep draws the coarse nodes one
    cell off the blade towards the blade's normal at their blade node, at the
    distance they lie. Sliding the blade nodes squares the grid there only where
    the nodes off the blade lie over distinct points of it; round an edge much
    smaller than a coarse cell, this squares it."""

    turn_fine: float = 10.0
    """Most the blade turns across one refined cell along it, degrees: an edge
    whose radius is small against `ds_LE` or `ds_TE` is clustered further, to
    resolve it."""

    n_smooth_turn: int = 5
    """Samples of the blade, of `n_wall`, its turning is averaged over to set
    the coarse spacing round its edges: few, so the curvature of an edge much
    smaller than a cell is not averaged away."""

    edge_gap: float = 0.02
    """Least fraction of the blade's perimeter between C4 and C1 of the O block
    and the leading edge either side of them: on a twisted rotor the corner
    rules can put C4 on the nose, which folds the block ahead of the blade.
    Zero for none."""

    def __post_init__(self):
        def positive(v):
            return v > 0.0

        checks = (
            ("relax", self.relax, lambda v: 0.0 < v <= 1.0, "in (0, 1]"),
            ("n_span_smooth", self.n_span_smooth, lambda v: v >= 3, "three or more"),
            (
                "polish_below",
                self.polish_below,
                lambda v: 0.0 <= v < 90.0,
                "from zero to 90 degrees",
            ),
            ("tip_match", self.tip_match, lambda v: v in (0, 1, 2), "0, 1 or 2"),
            (
                "tip_match_least",
                self.tip_match_least,
                lambda v: 0.0 <= v < 60.0,
                "from zero to 60 degrees",
            ),
            (
                "n_nose_match",
                self.n_nose_match,
                lambda v: v >= 0 and not v % 4,
                "a multiple of four, zero or more",
            ),
            ("polish_max_iter", self.polish_max_iter, lambda v: v >= 1, "at least one"),
            ("polish_gtol", self.polish_gtol, positive, "positive"),
            ("polish_smooth", self.polish_smooth, lambda v: v >= 0, "zero or more"),
            ("t_O", self.t_O, positive, "positive"),
            ("t_O_chord", self.t_O_chord, positive, "positive"),
            ("cut_mixing", self.cut_mixing, positive, "positive"),
            ("cut_min", self.cut_min, positive, "positive"),
        )
        for name, v, ok, text in checks:
            if not ok(v):
                raise ValueError(f"{name}={v!r} must be {text}.")


def _check_count(name, n):
    """Refuse count `n` of setting `name` unless a multigrid level can halve
    it: nine or more, one above a multiple of eight."""
    if n < 9 or (n - 1) % 8:
        raise ValueError(
            f"{name}={n} is not a count a multigrid level can halve; "
            f"give it nine or more, one above a multiple of eight."
        )


class OHPassage(Mesher):
    """Generate a mesh with an O block round each blade and a passage block
    between neighbouring O blocks, smoothed coarse and refined where needed."""

    type: ClassVar[str] = "ohp"

    labels: ClassVar[tuple] = LABELS
    """Names of the blocks of a row, in the order :meth:`plane` returns them."""

    meshes_sweep: ClassVar[bool] = True

    warps: ClassVar[bool] = True

    tune: _Tune = dataclasses.field(default_factory=_Tune)
    """The mesher's internal numbers, which a user has no need to set: each is
    described in ``turbigen/mesh/_ohp/passage.py``."""

    dspf_mid: float = 0.03
    """Spanwise grid spacing at midspan, as a fraction of span."""

    resolution_factor: float = 1.0
    """Multiply the number of cells in each direction. The mesh is made at
    one and resampled, so meshes at different factors are one family: the
    same mapping sampled finer or coarser. Spacings scale with it, the first
    cell at a wall included, and stretching goes as an expansion ratio to
    the power of one over it; see :meth:`ember.grid.Grid.resample`. Each
    segment between block junctions is made a multiple of four cells, and
    stays one at a factor of one or more; below one it is halved with the
    factor, so has a multigrid level fewer for each halving, and the tip gap
    fewer than :attr:`njtip_min` nodes. Every other setting describes the
    mesh at one."""

    ds: float = 0.02
    """Cell size along the blade between its edges, next to the O block and
    across the passage there, as a fraction of true chord."""

    ds_LE: float = 0.01
    """Cell size along the blade at the leading edge, as a fraction of true
    chord."""

    ds_TE: float = 0.001
    """Cell size along the blade at the middle of the trailing edge, as a
    fraction of true chord: a round trailing edge is much smaller than
    the leading edge, and too few nodes round it fan the O block's lines
    sharply off it."""

    n_width: float = 15.0
    """Least cells along the stream in a length equal to the pitch or the span,
    whichever is less, at each point along the blade. A disturbance dies out
    over a length like the narrowest way across the passage, which a long,
    low passage, as through an impeller, has far less of than chord: `ds`
    alone, a fraction of chord, is coarse there. Seldom binds on an axial
    row. Zero for no limit."""

    ds_free: float = 2.5
    """Cell size in the free stream ahead of and behind the blade, as a
    multiple of the blade's: of `ds` meridional chords or, if less, of
    the limit :attr:`n_width` sets at the edge where the passage is narrower,
    the same at both. The blade's
    cells are `ds` true chords along its surface, which is about `ds`
    meridional chords in the meridional plane whatever its wrap. The coarse
    mesh that is smoothed is sized apart, from `ds`."""

    cut: float = 0.3
    """Distance from the leading edge of the first row and the trailing edge
    of the last at which the blocks ahead of and behind the blade end, and
    beyond which the inlet and outlet blocks are extruded rather than swept,
    in meridional chords. Brought nearer, as far as `tune.cut_min`, where the
    duct beyond would otherwise hold fewer than eight free stream cells."""

    njtip_min: int = 9
    """Least number of spanwise nodes across a tip gap, one more than a
    multiple of eight, in the mesh at a :attr:`resolution_factor` of one; a
    mesh resampled below one has fewer, in proportion."""

    wall_TE: bool = True
    """Count the round trailing edge as a wall in the distance to the nearest
    one, which sets the mixing length of the turbulence model. Counted, the
    mixing length falls to nothing round the trailing edge; left out, it
    grows with distance from the end of the blade's sides, as it does behind
    the cusp of the ``h`` mesher. A solid wall with friction either way."""

    def __post_init__(self):
        spacings = dict(
            ds=self.ds,
            ds_LE=self.ds_LE,
            ds_TE=self.ds_TE,
            ds_free=self.ds_free,
            cut=self.cut,
        )
        for name, value in spacings.items():
            if not value > 0.0:
                raise ValueError(f"{name}={value!r} must be positive.")
        if not max(self.ds_LE, self.ds_TE) <= self.ds:
            raise ValueError(
                f"Need ds_LE and ds_TE <= ds, got {self.ds_LE}, {self.ds_TE}, "
                f"{self.ds}."
            )
        if not self.n_width >= 0.0:
            raise ValueError(f"n_width={self.n_width!r} must be zero or more.")
        if not self.ds_free >= 1.0:
            raise ValueError(
                f"ds_free={self.ds_free!r} must be at least one: it is the free "
                "stream cell as a multiple of ds."
            )
        _check_count("njtip_min", self.njtip_min)

    def to_dict(self):
        """Return the settings as :meth:`Node.to_dict` does, with only the
        numbers in `tune` that differ from their defaults, and none of it if
        none do."""
        data = super().to_dict()
        default = _Tune().to_dict()
        tune = {k: v for k, v in data.pop("tune").items() if v != default[k]}
        if tune:
            data["tune"] = tune
        return data

    #
    # THE STAGE
    #

    def forward(self, machine, spacing):
        """Generate a Grid for a designed machine.

        At a :attr:`resolution_factor` other than one, the mesh at one,
        resampled by :meth:`_resample`.
        """
        if self.resolution_factor != 1.0:
            base = dataclasses.replace(self, resolution_factor=1.0)
            return base._resample(
                base._mesh(machine, spacing, resampled=True), self.resolution_factor
            )
        return self._mesh(machine, spacing)

    def _mesh(self, machine, spacing, resampled=False):
        """Return the grid at a :attr:`resolution_factor` of one, `resampled` if it is to
        be, which the tip gaps are laid out for."""
        for i_row, row in enumerate(machine.rows):
            if not row.blade.round_TE:
                raise ValueError(
                    f"Row {i_row} has a blunt trailing edge, which the "
                    f"{type(self).__name__} mesher does not grid: its blade nodes "
                    f"slide along the blade, and would gather at the corners. "
                    f"Round it off with round_TE: true."
                )
            if row.tip_gap < 0.0:
                raise ValueError(
                    f"Row {i_row} has a negative tip gap of {row.tip_gap:.3g} m; "
                    f"the {type(self).__name__} mesher grids casing clearances only."
                )

        self._check_endwalls()
        spf, jtip = self._span_grid(machine, spacing)

        blocks = []
        for i_row, row in enumerate(machine.rows):
            j = jtip if row.tip_gap else None
            blocks.append(self.mesh_row(machine, i_row, spacing, spf, j, resampled))

        _stitch_mixing_planes(
            [row[: len(self.labels)] for row in blocks],
            self.labels,
        )
        self._relax_outlet([b for row in blocks for b in row], machine.annulus, spf)
        grid = ember.grid.Grid([b for row in blocks for b in row])
        grid.connectivity.periodic.pair()
        return grid

    def reference(self, grid, machine):
        """Return `grid` of `machine` ready to be warped onto others."""
        from turbigen.mesh._ohp.warp import Reference

        return Reference(grid, machine)

    def wall_distance(self, grid, machine):
        """Set the wall distance of every node of `grid`, to walls other than the
        round trailing edges unless :attr:`wall_TE`.

        A trailing edge is marked as no wall for the length of the search
        only: the solver must still find a wall there.
        """
        if self.wall_TE:
            super().wall_distance(grid, machine)
            return

        marked = []
        for i_row, row in enumerate(machine.rows):
            (block,) = (b for b in grid if b.label == f"row{i_row}_O")
            marked.append((block, self._TE_patches(block, row.blade, machine.annulus)))
        for block, patches in marked:
            block.patches.extend(patches)
        try:
            super().wall_distance(grid, machine)
        finally:
            for block, patches in marked:
                for patch in patches:
                    block.patches.remove(patch)

    @staticmethod
    def _TE_patches(block, blade, annulus):
        """Return patches over the round trailing edge on the inner face of an O
        `block`: two if the cut of the block falls within it, else one.

        They run between the grid lines nearest where each side of the blade ends,
        over those within the trailing edge at every span: a patch covers the same
        lines at every span, and none of it is to be on the sides of the blade.
        """
        tip = [p for p in block.patches if p.label == "tip_gap"]
        j_tip = int(tip[0].ijk_lim_abs[1][0]) if tip else block.shape[1] - 1
        wall = np.stack(
            [np.asarray(a[:, :, 0], dtype=float) for a in (block.x, block.r, block.t)],
            axis=-1,
        )
        _, spf = annulus.evaluate_mspf(wall[0, : j_tip + 1, :2])

        # Lines are counted from the cut, negative the other way round the blade,
        # as the trailing edge can lie either side of it or across it
        n = block.shape[0] - 1
        first, last = [], []
        for j, s in enumerate(np.clip(spf, 0.0, 1.0)):
            surfs, caps = blade.evaluate_section(s), blade.evaluate_TE_cap(s)
            # The end of each side, and the end of the blade between them
            i_side = []
            for surf, m in [*zip(surfs, caps), (surfs[0], 1.0)]:
                x, r, t = (np.interp(m, blade.M_EVAL, surf[:, c]) for c in range(3))
                dx, dr, dt = (wall[:, j] - (x, r, t)).T
                i_side.append(int(np.argmin(dx**2 + dr**2 + (r * dt) ** 2)))
            *i_side, i_end = i_side
            i_end = (i_end + n // 2) % n - n // 2
            i_side = [i_end + (i - i_end + n // 2) % n - n // 2 for i in i_side]
            first.append(min(i_side))
            last.append(max(i_side))
        i_st, i_en = max(first), min(last)
        logger.debug(
            f"{block.label} trailing edge left out of wall distance, grid lines "
            f"{i_st} to {i_en} from the cut of {n}"
        )
        pieces = [(max(i_st, 0), i_en), (i_st + n, min(i_en, 0) + n)]
        return [
            ember.patch.NotWallPatch(i=i, j=(0, j_tip), k=0, label=f"wall_TE_{end}")
            for i, end in zip(pieces, ("after_cut", "before_cut"))
            if i[1] > i[0] >= 0 and i[1] <= n
        ]

    def _resample(self, grid, factor):
        """Return `grid` resampled by `factor`.

        Every segment between block junctions is made a multiple of four
        cells, and is resampled to a multiple of four at a factor of one or
        more, and of half as many for each halving below one: coarsening by
        two costs a multigrid level whatever is done, and a segment held at
        four while its neighbours halve would step in spacing where they
        meet. Coarsening by a power of two then halves every segment exactly.
        """
        mult = 4 if factor >= 1.0 else max(1, 2 ** int(np.floor(np.log2(4 * factor))))
        fine = grid.resample(factor, mult=mult)
        fine.connectivity.periodic.pair()
        return fine

    def _span_grid(self, machine, spacing):
        """Return the spanwise grid every row is meshed on, and the index of
        the node at the top of the blade, None without a tip gap."""
        tip = self._uniform_tip_fraction(machine)
        span_ref = machine.annulus.evaluate_span(1)
        spf = self.spanwise_grid(spacing.hub / span_ref, spacing.casing / span_ref, tip)
        logger.debug(f"{type(self).__name__} spanwise points: {len(spf)}")

        # The node at the top of the blade, which the blocks in a clearance
        # start from. Found by value rather than counted out of
        # `spanwise_grid`, which puts it there exactly.
        jtip = None
        if tip:
            jtip = int(np.argmin(np.abs(spf - (1.0 - tip))))
            assert spf[jtip] == 1.0 - tip, f"spf={spf[jtip]} against {1.0 - tip}"
        return spf, jtip

    def _warp_row_tip(self, machine, i_row, layout, blocks, spf, jtip):
        """Move, in place, the nodes of a row's `blocks` along their grid lines
        in `j` so the top of the blade is the row's gap from the casing
        (:meth:`~turbigen.mesh.Mesher._warp_tip`).

        The blocks of the gap have lines only from the top of the blade up,
        their nodes on the planes from `jtip`; the rest run from hub to
        casing. Each line's position along the row is where its node at the
        top of the blade is, so the lines two blocks share are placed alike.
        """
        gap = machine.rows[i_row].tip_gap
        tip = 1.0 - float(spf[jtip])
        m_blade = self._blade_m(machine, i_row)
        r_all = []
        for block in blocks:
            in_gap = block.shape[1] != len(spf)
            spf_b = np.asarray(spf[jtip:] if in_gap else spf, dtype=float)
            # Lines along the second last axis: (ni, nk, nj, 3)
            lines = np.stack(
                [np.asarray(a, dtype=float) for a in (block.x, block.r, block.t)], -1
            ).transpose(0, 2, 1, 3)
            m, _ = machine.annulus.evaluate_mspf(lines[:, :, 0 if in_gap else jtip, :2])
            moved, r = self._warp_tip(
                lines, spf_b, tip, gap, m, m_blade, (layout.m_in, layout.m_out), tip
            )
            r_all.append(r.ravel())
            moved = moved.transpose(0, 2, 1, 3)
            block.set_x(moved[..., 0].astype(block.x.dtype))
            block.set_r(moved[..., 1].astype(block.r.dtype))
            block.set_t(moved[..., 2].astype(block.t.dtype))
        r_all = np.concatenate(r_all)
        logger.info(
            f"Row {i_row} tip gap {gap * 1e3:.3g} mm: the span within it of the "
            f"casing scaled by {r_all.min():.3g} to {r_all.max():.3g}"
        )

    def spanwise_grid(self, dspf_hub, dspf_casing, tip=0.0):
        """Return the spanwise grid vector given hub and casing spacings.

        With a tip gap, a fraction `tip` of span, two pieces joined at a node
        at the top of the blade: the main span, and at least
        :attr:`njtip_min` nodes across the gap, spaced at the casing spacing
        or finer, the main span ending as finely as the gap begins. Evenly
        spaced, the spacings ignored, with :attr:`inviscid_endwalls`.
        """
        if self.inviscid_endwalls:
            return self._uniform_span(self.dspf_mid, tip)
        if not tip:
            return clusterfunc.double.free(
                dspf_hub, dspf_casing, self.dspf_mid, self.tune.ER_span
            )

        L_main = 1.0 - tip
        # Growing from the walls at ER_span, no cell coarser than the gap
        # spread evenly over its least count
        dspf_even = tip / (self.njtip_min - 1)
        dspf_tip = min(dspf_casing, dspf_even)
        # With the casing spacing no finer than even, the ends are already as
        # coarse as any cell may be: the search for a count could only fail,
        # and take its thousand tries to, as its ends land within a tolerance
        # either side of what is asked
        spf_tip = None
        if dspf_casing < dspf_even:
            try:
                spf_tip = clusterfunc.double.free(
                    dspf_tip, dspf_tip, dspf_even, self.tune.ER_span, L_main, 1.0
                )
            except clusterfunc.exceptions.ClusteringException:
                pass
        if spf_tip is None:
            spf_tip = clusterfunc.double.fixed(
                dspf_tip, dspf_tip, self.njtip_min, L_main, 1.0
            )
        # Each piece is a block's span in the clearance, so each a count a
        # multigrid level can halve, and the gap no fewer than asked.
        spf_tip = ember.util.resample_count(
            spf_tip, max(_up8(len(spf_tip) - 1) + 1, self.njtip_min)
        )

        # The main span ends as finely as the gap begins once its count is
        # rounded up to one a multigrid level can halve, which moves its end
        # spacing: matched by adjusting the spacing asked for.
        d_end = spf_tip[1] - spf_tip[0]
        d_main = d_end
        for _ in range(self.tune.n_match_span):
            spf_main = clusterfunc.double.free(
                dspf_hub, d_main, self.dspf_mid, self.tune.ER_span, 0.0, L_main
            )
            spf_main = ember.util.resample_count(spf_main, _up8(len(spf_main) - 1) + 1)
            d_main *= d_end / (spf_main[-1] - spf_main[-2])
        spf_main[-1] = spf_tip[0] = L_main
        return np.concatenate((spf_main[:-1], spf_tip))

    #
    # GEOMETRY
    #

    def _wall(self, blade, cmap, t_O, corners=None, pitch=None):
        """Return the blade and where the corners of the O block sit on it.

        The blade as one closed line (n_wall, 2), evenly spaced in arc length,
        in the O block's order, from the middle of the trailing edge round the
        lower side; the arc lengths along it of the ends of its pieces, from
        the middle of the trailing edge through each corner of the O block;
        and which of those ends are C3, C4, C1, C2. The corners at `corners`,
        fractions of the way round, if given; else C3 and C1 from the bounding
        box, C2 at the throat, the point of the upper side's outline nearest
        C3 on the next blade `pitch` above, and C4 where the normal out of C1
        on the blade below lands on the lower side's; or, where theta rises
        along the chord, mirrored: C2 and C4 from the box, C3 at the point of
        the lower side's outline nearest C2 on the blade below, and C1 where
        the normal out of C4 on the blade above lands on the upper side's.
        """
        wall, half, s_LE = _closed_wall(blade, cmap)
        S = ember.util.arc_length(wall)
        s_lo, s_hi = half, S - half
        s = np.linspace(0.0, S, self.tune.n_wall)
        wall = _at_arc(wall, s)
        if corners is not None:
            marks = np.array([0.0, *(np.asarray(corners) * S), S])
            return wall, marks, (1, 2, 3, 4), s_LE

        # The outline of the O block, turned by the stagger about the leading
        # edge; its corners are where it comes nearest those of its box.
        outline = wall + t_O * _outward_normals(wall, tune=self.tune)
        # The box turned about the furthest point upstream, which sets the
        # corners as they were tuned; the leading edge proper, `s_LE`, sets
        # the spacing along the blade and the tip gap's sides.
        i_LE = int(np.argmin(wall[:, 0]))
        s_up = s[i_LE]
        chord = wall[0] - wall[i_LE]
        stag = np.clip(
            np.arctan2(chord[1], chord[0]),
            -np.radians(self.tune.stagger_max),
            np.radians(self.tune.stagger_max),
        )
        c, sn = np.cos(stag), np.sin(stag)
        rel = outline - wall[i_LE]
        rot = np.stack(
            (c * rel[:, 0] + sn * rel[:, 1], -sn * rel[:, 0] + c * rel[:, 1]),
            axis=-1,
        )
        lo, hi = rot.min(axis=0), rot.max(axis=0)
        box = {
            "C3": (hi[0], lo[1]),
            "C4": (lo[0], lo[1]),
            "C1": (lo[0], hi[1]),
            "C2": (hi[0], hi[1]),
        }
        s_C = {
            k: s[int(np.argmin(np.hypot(rot[:, 0] - b[0], rot[:, 1] - b[1])))]
            for k, b in box.items()
        }
        gap = self.tune.corner_gap * S
        normals = _outward_normals(wall, tune=self.tune)

        def nearest(name, side, other, shift):
            """Corner `name` at the point of the outline in `side` nearest
            corner `other` on the blade `shift` pitches above."""
            i = int(np.argmin(np.abs(s - s_C[other])))
            to = (outline - (outline[i] + shift * pitch * _J))[side]
            s_C[name] = s[side][np.argmin(np.hypot(to[:, 0], to[:, 1]))]

        def normal_lands(name, side, other, shift):
            """Corner `name` where the normal out of corner `other` on the
            blade `shift` pitches above lands on the outline in `side`, if it
            does."""
            i = int(np.argmin(np.abs(s - s_C[other])))
            A = outline[i] + shift * pitch * _J
            n = normals[i]
            rel = outline[side] - A
            ahead = rel[:, 0] * n[0] + rel[:, 1] * n[1] > 0.0
            off = np.abs(rel[:, 0] * n[1] - rel[:, 1] * n[0])
            if ahead.any():
                s_C[name] = s[side][ahead][np.argmin(off[ahead])]

        # The passage block's edges, corner to corner across the passage,
        # leave the O block square, where a box corner far along a staggered
        # blade would start the blocks round it as slivers: at the rear, one
        # side's corner nearest the other's on the next blade; at the front,
        # one side's where the normal out of the other's on the next blade
        # lands. With theta falling along the chord, or unstaggered, these
        # place the upper rear and lower front corners; rising, mirrored.
        if np.arctan2(chord[1], chord[0]) <= 0.0:
            # Clear of the trailing edge, and in order round the blade.
            s_C["C3"] = np.clip(s_C["C3"], s_lo + gap, s_up - 3 * gap)
            s_C["C4"] = np.clip(s_C["C4"], s_C["C3"] + gap, s_up - gap)
            nearest("C2", (s > s_up + 3 * gap) & (s < s_hi - gap), "C3", 1)
            s_C["C1"] = np.clip(s_C["C1"], s_up + gap, s_C["C2"] - gap)
            normal_lands("C4", (s > s_C["C3"] + gap) & (s < s_up - gap), "C1", -1)
        else:
            s_C["C2"] = np.clip(s_C["C2"], s_up + 3 * gap, s_hi - gap)
            s_C["C1"] = np.clip(s_C["C1"], s_up + gap, s_C["C2"] - gap)
            nearest("C3", (s > s_lo + gap) & (s < s_up - 3 * gap), "C2", -1)
            s_C["C4"] = np.clip(s_C["C4"], s_C["C3"] + gap, s_up - gap)
            normal_lands("C1", (s > s_up + gap) & (s < s_C["C2"] - gap), "C4", 1)

        if self.tune.edge_gap > 0.0:
            # Clear of the leading edge proper, s_LE
            s_C["C4"] = min(s_C["C4"], s_LE - self.tune.edge_gap * S)
            s_C["C1"] = max(s_C["C1"], s_LE + self.tune.edge_gap * S)
        corners = [s_C[k] for k in ("C3", "C4", "C1", "C2")]
        return wall, np.array([0.0, *corners, S]), (1, 2, 3, 4), s_LE

    def _geometry(self, blade_wall, t_O, f_wall):
        """Return the blade, its coarse nodes, and the O block outline.

        The blade and its corners as :meth:`_wall` returns them, and the
        nodes at fractions `f_wall` of each piece of it between them, the
        same at every span.
        """
        wall, marks, i_C, s_LE = blade_wall
        s = np.linspace(0.0, marks[-1], self.tune.n_wall)
        n_wall = [len(f) - 1 for f in f_wall]
        s_loop = np.concatenate(
            [
                (a + f * (b - a))[(0 if j == 0 else 1) :]
                for j, (a, b, f) in enumerate(zip(marks[:-1], marks[1:], f_wall))
            ]
        )
        loop = _interp_rows(s_loop, s, wall)
        loop[-1] = loop[0]
        outer = loop + t_O * _outward_normals(loop, tune=self.tune)
        ends = np.cumsum((0, *n_wall))
        i3, i4, i1, i2 = (int(ends[i]) for i in i_C)
        return {
            "wall": wall,
            "marks": marks,
            "i_C": i_C,
            "s_loop": s_loop / marks[-1],
            "sigma_LE": s_LE / marks[-1],
            "loop": loop,
            "outer": outer,
            "C1": outer[i1],
            "C2": outer[i2],
            "C3": outer[i3],
            "C4": outer[i4],
        }

    #
    # LAYOUT
    #

    def layout(self, machine, i_row, spacing, spf):
        """Fix the coarse counts of one row, and how it is refined, at mid-span.

        The blocks ahead of and behind the blade end as far from its edges at
        every span fraction `spf` meshed as at mid-span, so where the edges
        are swept they end swept alike, and the counts and clustering fixed
        here mean the same at every span.
        """
        row = machine.rows[i_row]
        blade = row.blade
        n_row = len(machine.rows)
        pitch = 2.0 * np.pi / row.n_blade

        L_up = 1.0 if i_row == 0 else 0.5
        L_dn = 1.0 if i_row == n_row - 1 else 0.5
        m_row = 2.0 * i_row + 1.0
        m_in, m_out = m_row - L_up, m_row + 1.0 + L_dn
        # The edges, swept or not, at mid-span
        m_LE, m_TE = (float(m) for m in m_row + blade.evaluate_swept_m([0.0, 1.0], 0.5))
        extrude_in, extrude_out = i_row == 0, i_row == n_row - 1
        chord = blade.evaluate_chord(0.5)

        # Both a distance in chords from the edge: `cut` to the inlet or
        # outlet, beyond which the blocks are extruded; `cut_mixing` to a
        # mixing plane, the block beyond running on to it, held short of a
        # mixing plane close to the blade
        def to_mixing(m0, m1):
            return min(
                self.tune.cut_mixing * chord,
                self.tune.cut_mixing_frac * _distance(machine.annulus, m0, m1),
            )

        # The free stream cell, in conformal units at mid-span and in metres
        # at `r_free`, where it is held along the blocks beyond the blade
        cmap = ConformalMap(machine.annulus, 0.5, m_in, m_out)
        r_free = float(cmap.xr[:, 1].min())
        to_c = _true_chord(blade, 0.5)

        def widest(m):
            """Longest cell :attr:`n_width` allows along the stream at `m`, in
            conformal units, in which the pitch is the same at any radius."""
            if not self.n_width:
                return np.full(np.shape(m), np.inf)
            r = cmap.annulus.evaluate_xr(m, 0.5)[..., 1]
            span = np.reshape(machine.annulus.evaluate_span(m), np.shape(m))
            return np.minimum(pitch, span / r) / self.n_width

        # At each edge the limit is in conformal units there, so shorter by
        # the ratio of radii at `r_free`
        m_edges = np.array([m_LE, m_TE])
        r_edges = machine.annulus.evaluate_xr(m_edges, 0.5)[:, 1]
        h_edges = np.minimum(
            self.ds * _chord(blade, 0.5), widest(m_edges) * r_edges / r_free
        )
        H = float(self.ds_free * h_edges.min())

        def to_end(m0, m1):
            """`cut` chords from the edge, or nearer, as far as `cut_min`,
            where the duct beyond would hold fewer than eight free stream
            cells: an extruded block has a multiple of eight, so in a short
            stub they are much finer than the cells that meet them."""
            room = _distance(machine.annulus, m0, m1) - 8.0 * H * r_free
            return max(self.tune.cut_min * chord, min(self.cut * chord, room))

        d_in = to_end(m_LE, m_in) if extrude_in else to_mixing(m_LE, m_in)
        d_out = to_end(m_TE, m_out) if extrude_out else to_mixing(m_TE, m_out)
        m_Zin = _m_at_distance(machine.annulus, m_LE, m_in, d_in)
        m_Zout = _m_at_distance(machine.annulus, m_TE, m_out, d_out)

        # Every plane's blocks must end short of its inlet and outlet
        Z = np.array(
            [self.plane_Z(blade, s, m_row, (m_LE, m_TE), (m_Zin, m_Zout)) for s in spf]
        )
        if Z[:, 0].min() <= m_in or Z[:, 1].max() >= m_out:
            raise ValueError(
                f"Row {i_row} has edges swept so far that the blocks ahead of and "
                f"behind its blade, as long as at mid-span, reach m="
                f"{Z[:, 0].min():.4g} and {Z[:, 1].max():.4g}, which leaves no "
                f"room for the blocks between them and the ends of its domain "
                f"at m={m_in:.4g} and {m_out:.4g}."
            )

        r_ref = float(np.mean(_by_theta(blade, 0.5)[0][:, 1]))
        # Along the blade in true chords, as its surfaces and edges are
        # long, whatever its stagger; the free stream from it, above
        h, h_LE = self.ds * to_c, self.ds_LE * to_c
        h_TE = self.ds_TE * to_c
        t_O = min(self.tune.t_O * pitch, self.tune.t_O_chord * to_c)

        # Coarse along the blade: the free stream size, or less where it
        # turns sharply; the two sides of the passage block alike.
        # The corners kept as fractions of the way round at every span: found at
        # each, the nearest point to a corner of the box can jump from one part of
        # the blade to another between spans, and the planes either side no longer
        # fit together.
        def found_at(x):
            """The corners the rules find at span fraction `x`."""
            cmap_C = ConformalMap(machine.annulus, x, m_in, m_out)
            _, marks_C, _, _ = self._wall(blade, cmap_C, t_O, pitch=pitch)
            return tuple(float(c) for c in marks_C[1:5] / marks_C[-1])

        H_duct = DUCT_CELL * self.ds * _chord(blade, 0.5)
        mp_in, mp_Zin, mp_Zout, mp_out = cmap.mp_from_m([m_in, m_Zin, m_Zout, m_out])
        periodic = _periodic_line(blade, cmap, pitch, tune=self.tune)
        eps = 1e-6 * (mp_out - mp_in)
        stretch_in = np.hypot(1.0, (periodic(mp_Zin) - periodic(mp_Zin - eps)) / eps)
        stretch_out = np.hypot(1.0, (periodic(mp_Zout + eps) - periodic(mp_Zout)) / eps)

        def halved(f):
            """Coarse cells for the refined places `f`, even, so that the refined
            blocks are multiples of four."""
            return _up_even(0.5 * (len(f) - 1))

        def counts(corners):
            """Coarse cells across the passage, and along the blocks ahead of and
            behind the blade, with the corners there.

            Refined, they are h at the O block, growing to the free stream, at
            ER_pitch across the passage and ER_stream along the blocks. Streamwise,
            in conformal lengths at `r_free`, so free stream cells are as long in
            metres at any radius; across the passage, where the count per pitch is
            fixed, in conformal units as they are."""
            wall, marks, i_C, _ = self._wall(blade, cmap, t_O, corners)
            outer = wall + t_O * _outward_normals(wall, tune=self.tune)
            s = np.linspace(0.0, marks[-1], self.tune.n_wall)
            C3, C4, C1, C2 = _interp_rows(marks[list(i_C)], s, outer)
            L_P = max(
                np.linalg.norm(C4 - C1 + pitch * _J),
                np.linalg.norm(C3 - C2 + pitch * _J),
            )
            front, rear = min(C1[0], C4[0]), max(C2[0], C3[0])
            k_in, to_mp_in, w_in = _radius_metric(cmap, front, mp_Zin, r_free)
            k_out, to_mp_out, w_out = _radius_metric(cmap, rear, mp_Zout, r_free)
            L_in = (front - mp_Zin) * stretch_in * k_in
            L_out = (mp_Zout - rear) * stretch_out * k_out
            ER = self.tune.ER_stream
            return (
                halved(
                    _mult(_double(h / L_P, h / L_P, H / L_P, self.tune.ER_pitch), 8)
                ),
                halved(_mult(to_mp_in(_single(h * w_in / L_in, H / L_in, ER)), 8)),
                halved(_mult(to_mp_out(_single(h * w_out / L_out, H / L_out, ER)), 8)),
            )

        # Where the corners are, the mean of where the rules have them over the span,
        # as fractions of the way round, and the most cells any span asks for
        found = [found_at(x) for x in SPANS]
        corners = tuple(float(x) for x in np.mean(found, axis=0))
        n_P, n_in, n_out = (max(n) for n in zip(*(counts(c) for c in found)))

        # Refined along the blade: down to h_LE at the leading edge and h_TE
        # at the middle of the trailing edge, growing at ER_surf to h between,
        # or to the longest the passage there allows
        wall, marks, i_C, s_LE = self._wall(blade, cmap, t_O, corners)
        S = marks[-1]
        s = np.linspace(0.0, S, self.tune.n_wall)
        grow = self.tune.ER_surf - 1.0
        fine = np.minimum.reduce(
            [
                np.minimum(h, widest(cmap.m_from_mp(_at_arc(wall, s)[:, 0]))),
                h_LE + grow * np.abs(s - s_LE),
                h_TE + grow * np.minimum(s, S - s),
            ]
        )

        dw = float(spacing.surface[i_row]) / r_ref
        if 8.0 * dw > t_O:
            raise ValueError(
                f"Row {i_row}'s blades are too close together for its O blocks: "
                f"each is {t_O / pitch:.2g} of a pitch, {t_O * r_ref * 1e3:.3g} mm, "
                f"thick, and takes at least 8 cells, which at the wall cell of "
                f"{dw * r_ref * 1e6:.3g} um do not fit. Use fewer than "
                f"{row.n_blade} blades, or bring yplus down from {self.yplus:g} to "
                f"{self.yplus * t_O / (8.0 * dw):.2g} or less."
            )

        def to_mixing_plane(mp0, mp1, stretch):
            k = _radius_metric(cmap, mp0, mp1, r_free)[0]
            return _up8(round(abs(mp1 - mp0) * stretch * k / H_duct))

        layout = _Layout(
            pitch=pitch,
            m_in=m_in,
            m_Zin=m_Zin,
            m_Zout=m_Zout,
            m_edges=(m_LE, m_TE),
            m_out=m_out,
            d_wall=float(spacing.surface[i_row]),
            t_O=t_O,
            n_wall=(),
            corners=corners,
            i_wall=i_C,
            n_O=max(3, round(self.tune.o_coarse_factor * t_O / (2.0 * self.ds * to_c))),
            n_P=n_P,
            n_in=n_in,
            n_out=n_out,
            n_up=1 if extrude_in else to_mixing_plane(mp_Zin, mp_in, stretch_in),
            n_dn=1 if extrude_out else to_mixing_plane(mp_Zout, mp_out, stretch_out),
            H=H,
            r_free=r_free,
            extrude_in=extrude_in,
            extrude_out=extrude_out,
            wall_density=(s / S, S / fine),
            sigma_LE=s_LE / S,
            chord_frac=_chord(blade, 0.5) / S,
        )

        # Along each piece of the blade, the most any span asks for
        n_wall, n_O = [], []
        for x in SPANS:
            cmap_x = ConformalMap(machine.annulus, x, m_in, m_out)
            _, *outline = _outline(blade, cmap_x)
            lay, wall, s, density = self._section_density(
                layout, blade, cmap_x, outline
            )
            marks = np.asarray(wall[1]) / wall[1][-1] * s[-1]
            n = [max(1, round(_integral(s, density, a, b))) for a, b in _pairs(marks)]
            i3, _, i1, _ = i_C
            n[i3] = n[i1] = max(n[i3], n[i1], self.tune.n_side_min)
            n_wall.append([_up_even(k) for k in n])
            n_O.append(round(self.tune.o_coarse_factor * lay.t_O / lay.H_coarse))
        n_wall = _whole_blocks([max(k) for k in zip(*n_wall)])
        layout = dataclasses.replace(
            layout,
            n_wall=tuple(n_wall),
            n_O=max(3, *n_O),
        )
        logger.debug(
            f"Row {i_row} OH passage layout, coarse cells: blade {layout.n_wall}, "
            f"O {layout.n_O}, passage {n_P}, in {n_in}, out {n_out}, up "
            f"{layout.n_up}, dn {layout.n_dn}"
        )
        return layout

    #
    # ONE PLANE
    #

    def _wall_density(self, points, s_LE, lay, blade, spf):
        """Return the density of coarse cells along the blade wanted on one plane, at
        its outline's `points`, with the leading edge at arc length `s_LE`: half the
        refined one, as each is then split in two.

        Mid-span's, its fractions of the way round from the middle of the
        trailing edge stretched piecewise linearly either side of the leading
        edge, so the clustering there lands on this plane's, wherever twist
        has moved it, and the trailing edge's stays put. Then at least enough
        that the blade turns by no more than `turn_fine` across a cell, the
        cells growing from there at no more than `ER_surf`.
        """
        from scipy.ndimage import uniform_filter1d

        S = ember.util.arc_length(points)
        sigma, dens = lay.wall_density
        a, b = lay.sigma_LE, s_LE / S
        moved = np.where(
            sigma < a, sigma * b / a, b + (sigma - a) * (1.0 - b) / (1.0 - a)
        )
        sw = _norm_arc(points)
        # As fractions of this plane's own chord, which the blade's length
        # round it is not in proportion to along the span
        chord_frac = _chord(blade, spf) / S
        h = chord_frac / lay.chord_frac / np.interp(sw, moved, dens)
        # Cell lengths, as fractions of the way round, to turn by turn_fine
        d = np.gradient(points, axis=0)
        phi = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        turn = np.abs(np.gradient(phi, sw))
        turn = uniform_filter1d(turn, self.tune.n_smooth_turn, mode="wrap")
        h = np.minimum(h, np.radians(self.tune.turn_fine) / np.maximum(turn, 1e-300))
        # Growing away from each fine cell at ER_surf at most
        h = _grow_limited(h, sw, self.tune.ER_surf - 1.0)
        return 0.5 / h / S

    def _coarse_wall(self, blade_wall, density, counts):
        """Return where `counts` coarse cells lie along each piece of the blade on
        one plane, as :meth:`_wall` returns it, spaced as `density` asks, as
        fractions of its length."""
        _, marks, _, _ = blade_wall
        s = np.linspace(0.0, marks[-1], self.tune.n_wall)
        return tuple(
            (_by_density(s, density, a, b, k) - a) / (b - a)
            for (a, b), k in zip(_pairs(marks), counts)
        )

    @staticmethod
    def plane_Z(blade, spf, m_row, m_edges, m_Z):
        """Return where the blocks ahead of and behind the blade end at `spf`,
        annulus `m`: as far from its edges there as `m_Z` is from `m_edges`
        at mid-span. Exactly `m_Z` where the blade is not swept."""
        if not blade.swept:
            return m_Z
        here = m_row + blade.evaluate_swept_m([0.0, 1.0], spf)
        return tuple(float(z + e - e_mid) for z, e, e_mid in zip(m_Z, here, m_edges))

    def plane(self, machine, i_row, layout, cmap, blade_wall, density):
        """Return the coarse algebraic mesh of the constant-span plane of
        `cmap`, its blade as :meth:`_wall` returns it and the density of
        coarse cells along it."""
        blade = machine.rows[i_row].blade
        spf = cmap.spf
        pitch = layout.pitch
        pJ = pitch * _J
        m_Zin, m_Zout = self.plane_Z(
            blade, spf, 2.0 * i_row + 1.0, layout.m_edges, (layout.m_Zin, layout.m_Zout)
        )
        mp_in, mp_Zin, mp_Zout, mp_out = cmap.mp_from_m(
            [layout.m_in, m_Zin, m_Zout, layout.m_out]
        )
        f_wall = self._coarse_wall(blade_wall, density, layout.n_wall)
        g = self._geometry(blade_wall, layout.t_O, f_wall)
        loop, outer = g["loop"], g["outer"]
        C1, C2, C3, C4 = (g[k] for k in ("C1", "C2", "C3", "C4"))
        i3, i4, i1, i2 = layout.i_corners_coarse()
        periodic = _periodic_line(blade, cmap, pitch, tune=self.tune)

        def uniform(n):
            return np.linspace(0.0, 1.0, n + 1)

        # Ahead of and behind the blade, the lines from the corners run at the
        # slope of the periodic line there.
        d = 1e-6 * (mp_out - mp_in)
        slope_in = (periodic(mp_Zin) - periodic(mp_Zin - d)) / d
        slope_out = (periodic(mp_Zout + d) - periodic(mp_Zout)) / d

        def extend(P, mp, slope):
            return np.array([mp, P[1] + slope * (mp - P[0])])

        Q_top, Q_mid = extend(C1, mp_Zin, slope_in), extend(C4, mp_Zin, slope_in)
        R_top, R_mid = extend(C2, mp_Zout, slope_out), extend(C3, mp_Zout, slope_out)

        # The two edges out of each front corner leave it at a third and two
        # thirds of the half turn outside the O block, so the three blocks
        # there start with a third each rather than a sliver between an edge
        # and the O block. Each bends round to where it is going: to its split
        # line along the periodic line, or across the passage to the corner of
        # the next O block, arriving there as it leaves that one. Behind the
        # blade the edges stay straight: the smoothing pulls bent ones back
        # against the O block there, and leaves worse cells than straight.
        along = {}
        for name, i in zip(("C4", "C1", "C2"), (i4, i1, i2)):
            t = outer[i + 1] - outer[i - 1]
            t /= np.linalg.norm(t)
            n = np.array([-t[1], t[0]])
            along[name] = (t, n)

        def leave(name, sense):
            """Direction out of a corner, a third of the way round from its
            O block face going forwards (`sense` 1) or backwards (-1)."""
            t, n = along[name]
            return sense * CORNER_COS * t + CORNER_SIN * n

        to_in = np.array([-1.0, -slope_in]) / np.hypot(1.0, slope_in)
        top_in = _bend(Q_top, -to_in, C1, -leave("C1", -1), layout.n_in)
        mid_in = _bend(Q_mid, -to_in, C4, -leave("C4", 1), layout.n_in)
        # Out of C2, the passage block's edge across to C3 leaves square, so
        # the edge to the outlet takes half of what is left downstream.
        t, n = along["C2"]
        to_out = np.array([1.0, slope_out]) / np.hypot(1.0, slope_out)
        top_out = _bend(C2, (t + n) / np.sqrt(2.0), R_top, to_out, layout.n_out)
        mid_out = _line(C3, R_mid, np.linspace(0.0, 1.0, layout.n_out + 1))
        across_in = _bend(C1 - pJ, leave("C1", 1), C4, -leave("C4", -1), layout.n_P)
        across_out = _line(C2 - pJ, C3, np.linspace(0.0, 1.0, layout.n_P + 1))

        f_O = uniform(layout.n_O)[None, :, None]
        O = loop[:, None] + f_O * (outer - loop)[:, None]
        f_P = uniform(layout.n_P)
        P = _tfi(
            outer[i1 : i2 + 1] - pJ,
            np.flip(outer[i3 : i4 + 1], axis=0),
            across_in,
            across_out,
        )
        front = outer[i4 : i1 + 1]
        LE = _tfi(
            mid_in,
            top_in,
            _line(Q_mid, Q_top, _norm_arc(front)),
            front,
        )
        Pin = _tfi(
            top_in - pJ,
            mid_in,
            _line(Q_top - pJ, Q_mid, f_P),
            P[0],
        )
        rear = np.concatenate((outer[i3::-1], outer[-2 : i2 - 1 : -1]))
        TE = _tfi(
            mid_out,
            top_out,
            rear,
            _line(R_mid, R_top, _norm_arc(rear)),
        )
        Pout = _tfi(
            top_out - pJ,
            mid_out,
            P[-1],
            _line(R_top - pJ, R_mid, f_P),
        )
        # An inlet or outlet block extruded after the sweeps is one free
        # stream cell of the coarse mesh long through them, its outer face
        # sliding as theirs do.
        if layout.extrude_in:
            r_cut = float(cmap.xr_from_mp(mp_Zin)[1])
            mp_in = mp_Zin - layout.H_coarse * layout.r_free / r_cut
        if layout.extrude_out:
            r_cut = float(cmap.xr_from_mp(mp_Zout)[1])
            mp_out = mp_Zout + layout.H_coarse * layout.r_free / r_cut
        Z_in = np.concatenate((Pin[0], LE[0, 1:]))
        T_in = np.array([mp_in, Q_top[1]])
        f_up = uniform(layout.n_up)
        up = _tfi(
            _line(T_in - pJ, Q_top - pJ, f_up),
            _line(T_in, Q_top, f_up),
            _line(T_in - pJ, T_in, _norm_arc(Z_in)),
            Z_in,
        )
        Z_out = np.concatenate((Pout[-1], TE[-1, 1:]))
        T_out = np.array([mp_out, R_top[1]])
        f_dn = uniform(layout.n_dn)
        dn = _tfi(
            _line(R_top - pJ, T_out - pJ, f_dn),
            _line(R_top, T_out, f_dn),
            Z_out,
            _line(T_out - pJ, T_out, _norm_arc(Z_out)),
        )

        xy = [O, P, LE, Pin, TE, Pout, up, dn]
        for name, blk in zip(LABELS, xy):
            assert np.isfinite(blk).all(), f"non-finite coordinates in {name}"

        return {
            "xy": [blk.astype(DTYPE) for blk in xy],
            "cmap": cmap,
            "wall": g["wall"],
            "sigma_LE": g["sigma_LE"],
        }

    #
    # SMOOTHING
    #

    def _sweep_operators(self, topo):
        """Return `topo` with the operators the sweeps need attached."""
        import scipy.sparse

        n = topo.n_node
        pitch = topo.pitch or 0.0

        def matrix(rows_nbs, weight):
            rows, cols, vals = [], [], []
            shift = np.zeros(len(rows_nbs))
            for r, nbs in enumerate(rows_nbs):
                for nb in nbs:
                    w = weight(nb, len(nbs))
                    rows.append(r)
                    cols.append(nb[0])
                    vals.append(w)
                    shift[r] += nb[1] * w * pitch
            A = scipy.sparse.csr_matrix((vals, (rows, cols)), shape=(len(shift), n))
            return A, shift

        # Singular points: the mean of where each cell round them would put
        # them, were it a parallelogram. Inlet and outlet nodes: level with
        # the mean of those inside.
        topo.sweep_irr = matrix(topo.irregular_nb, lambda nb, m: nb[2])
        topo.sweep_slide = matrix(topo.slide_nb, lambda nb, m: 1.0 / m)
        topo.sweep_corner = self._corner_patches(topo)
        return topo

    def _corner_patches(self, topo):
        """Return the nodes drawn in towards each corner, and how far.

        For each cell round each singular point, the patch of nodes in its
        block within `n_corner` of the point along each side, or half way
        across the O block; each node with
        the fraction it keeps of its distance from the point. The fraction
        rises as a hyperbolic tangent along the two sides of the patch, and
        inside it is smoothed once from them.
        """
        free = np.ones(topo.n_node, dtype=bool)
        free[topo.fixed] = False
        free[topo.slide] = False
        free[topo.irregular] = False
        out = {"node": [], "corner": [], "shift": [], "f": []}
        for c in topo.irregular:
            for b, (g, s) in enumerate(zip(topo.gid, topo.shift)):
                ni, nk = g.shape
                # In the O block, no nearer the blade than half way across it,
                # so the nodes there stay free to square up to it. In any
                # block, no more than half way along or across it, so the
                # patches of corners at either end of a short block do not
                # overlap: claimed node by node by one corner or the other,
                # they draw its lines into a zigzag through the sweeps.
                most = self.tune.n_corner if b else (nk - 1) // 2
                most = min(most, (ni + 1) // 2, (nk + 1) // 2)
                for i0, k0 in np.argwhere(g == c):
                    di_s = [d for d in (1, -1) if 0 <= i0 + d < ni]
                    dk_s = [d for d in (1, -1) if 0 <= k0 + d < nk]
                    for di, dk in itertools.product(di_s, dk_s):
                        m = min(
                            most,
                            ni - i0 if di > 0 else i0 + 1,
                            nk - k0 if dk > 0 else k0 + 1,
                        )
                        if m < 2:
                            continue
                        f = np.tanh(np.arange(1, m + 1) * self.tune.cor_fac)
                        fc = np.ones((m, m))
                        fc[:, 0] = f
                        fc[0, :] = f
                        for a in range(1, m - 1):
                            for b in range(1, m - 1):
                                fc[a, b] = 0.25 * (
                                    fc[a + 1, b]
                                    + fc[a - 1, b]
                                    + fc[a, b + 1]
                                    + fc[a, b - 1]
                                )
                        for a, b in itertools.product(range(m), range(m)):
                            ia, kb = i0 + di * a, k0 + dk * b
                            node = g[ia, kb]
                            if not free[node]:
                                continue
                            free[node] = False
                            out["node"].append(node)
                            out["corner"].append(c)
                            out["shift"].append(s[i0, k0] - s[ia, kb])
                            out["f"].append(fc[a, b])
        return {k: np.array(v) for k, v in out.items()}

    def mesh_row(self, machine, i_row, spacing, spf, jtip=None, resampled=False):
        """Return the ember blocks of one row, with a tip gap from `jtip`, for a mesh to
        be `resampled` or not."""
        spans = np.linspace(0.0, 1.0, self.tune.n_span_smooth)
        free = self.layout(machine, i_row, spacing, spf)
        # With a gap to match all round if the grid allows it
        tries = {0: (True, False), 1: (True,), 2: (False,)}[self.tune.tip_match]
        tries = (False,) if jtip is None else tries
        best = None
        for match in tries:
            lay = free
            if match:
                lower, side, nose, *upper = lay.n_wall
                nose += self.tune.n_nose_match
                lay = dataclasses.replace(lay, n_wall=(lower, side, nose, *upper))
            first = self.section(machine, i_row, lay, 0.5)
            made = [self.section(machine, i_row, lay, x, first) for x in spans]
            across, how = ohpsmooth.smooth(
                made,
                machine.rows[i_row].blade,
                spans,
                match,
            )
            low = min(s.worst(across) for s in made)
            logger.info(
                f"Row {i_row} {how} after {made[0].n_done} sweeps, {across} cells "
                f"across the O block, sections {low:.1f} deg at worst"
                + (", tip gap to match all round" if match else "")
            )
            if best is None or low > best[0]:
                best = low, match, lay, first, made, across
            if low >= self.tune.tip_match_least:
                break
        _, match, lay, first, made, across = best

        # Every plane with its nodes on curves up the span through the sections
        at = ohpsmooth.between(spans, [ohpsmooth.places(s) for s in made])
        planes, per_plane = [], []
        for x in spf:
            s = self.section(machine, i_row, lay, x, first, bare=True)
            ohpsmooth.put(s, *at(x))
            per_plane.append(ohpsmooth.refine(s, across)[0])
            planes.append(s.plane)
        gap = None
        if jtip is not None:
            per_plane, cut = ohpsmooth.recut(
                per_plane, planes[jtip], jtip, lay.i_corners()
            )
            lay = dataclasses.replace(lay, cut=cut)
            gap = ohpgap.tip_gap(
                machine.rows[i_row].blade,
                lay.d_wall,
                [p["cmap"] for p in planes[jtip:]],
                [xy[0][:, 0] for xy in per_plane[jtip:]],
                match,
                # No more cells in from the edge of the blade than out from it
                per_plane[0][0].shape[1] - 1,
                resampled,
            )
            gap = (*gap, match)
        ends = [
            ohpends.extrude(per_plane, planes, lay, self.tune, inlet)
            for inlet in (True, False)
        ]
        for j, xy in enumerate(per_plane):
            xy += [B[:, j] for B in ends]

        # The worst cell corner of each block over every plane, and where: the
        # planes of a block stacked on a third axis, which the angles broadcast
        # over, so each block is one call rather than one a plane
        worst = {}
        for b, name in enumerate(LABELS):
            stack = np.stack([xy[b] for xy in per_plane], axis=2)
            a = _cell_angles(stack).min(axis=(0, 1))
            worst[name] = (float(a.min()), float(spf[int(np.argmin(a))]))
        name, (a, s_at) = min(worst.items(), key=lambda kv: kv[1][0])
        logger.info(
            f"Row {i_row} worst cell corner {a:.1f} deg, in {name} at "
            f"spf={s_at:.3f}; by block: "
            + ", ".join(f"{n} {v[0]:.1f}" for n, v in worst.items())
        )
        blocks = self.assemble(machine, i_row, lay, planes, per_plane, jtip, gap)
        if jtip is not None:
            self._warp_row_tip(machine, i_row, lay, blocks, spf, jtip)
        return blocks

    def section(self, machine, i_row, lay, spf, same=None, bare=False):
        """Return the coarse grid of row `i_row` at `spf` before it is smoothed, a
        :class:`~turbigen.mesh._ohp.smooth.Section`, sharing with `same`, another of the row,
        what does not change up the span. With `bare`, for nodes to be put somewhere
        and not swept, its grid is that of `same`."""
        blade = machine.rows[i_row].blade
        cmap = ConformalMap(machine.annulus, spf, lay.m_in, lay.m_out)
        # An outline that follows the edges; the spacing wanted is from all of the
        # blade's points, as it is smoothed from one to the next
        line, points, s_LE = _outline(blade, cmap)
        S = ember.util.arc_length(points)
        if bare:
            plane = {"xy": same.plane["xy"], "wanted": same.plane["wanted"]}
            plane.update(cmap=cmap, wall=line, sigma_LE=s_LE / S)
            return ohpsmooth.Section(self, lay, plane, same)
        lay, wall, s, density = self._section_density(lay, blade, cmap, (points, s_LE))
        even_s = np.linspace(0.0, wall[1][-1], self.tune.n_wall)
        even = np.interp(even_s / even_s[-1], s / s[-1], density)
        plane = self.plane(machine, i_row, lay, cmap, wall, even)
        plane["wall"], plane["sigma_LE"] = line, s_LE / s[-1]
        # The cells wanted along the blade, counted from the middle of its trailing
        # edge: the places the nodes would take, spaced as asked, are a step apart
        n = np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(s))
        S = ember.util.arc_length(line)
        plane["wanted"] = (s * S / s[-1], np.concatenate(([0.0], n)))
        return ohpsmooth.Section(self, lay, plane, same)

    def _section_density(self, lay, blade, cmap, outline):
        """Return `lay` with the thickness of the O block and the coarse cell on one
        plane; the blade and the corners on it, as :meth:`_wall` returns them; and
        arc lengths round `outline`, its points and that to the leading edge, with
        the density of coarse cells wanted there."""
        points, s_LE = outline
        chord = _true_chord(blade, cmap.spf)
        t_O = min(self.tune.t_O * lay.pitch, self.tune.t_O_chord * chord)
        lay = dataclasses.replace(lay, t_O=t_O, H_coarse=2.0 * self.ds * chord)
        wall = self._wall(blade, cmap, t_O, lay.corners)
        s = ember.util.cum_arc_length(points)
        density = self._wall_density(points, s_LE, lay, blade, cmap.spf)
        return lay, wall, s, density

    def _poor_nodes(self, topo, xy):
        """Return the nodes of every cell of blocks `xy` whose worst corner is
        under :attr:`polish_below`."""
        poor = []
        for B, g in zip(xy, topo.gid):
            bad = _cell_angles(B) < self.tune.polish_below
            for corner in (g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]):
                poor.append(corner[bad])
        return np.unique(np.concatenate(poor))

    def _polish_shift(self, topo, poor, hold, xy, rings):
        """Return how far polishing moves each node of blocks `xy`.

        The nodes within `rings` cells of nodes `poor`, against cells the size
        they are; the nodes `hold`, the O block's first layers of cells off the
        blade, held so its spacing and squareness there stay as clustered.
        """
        X = topo.gather(xy)
        if not len(poor):
            return np.zeros_like(X)
        polished = elliptic.polish(
            topo,
            X,
            poor,
            rings=rings,
            power=self.tune.polish_power,
            hold=hold,
            taper=self.tune.polish_taper,
            max_iter=self.tune.polish_max_iter,
            gtol=self.tune.polish_gtol,
            smooth=self.tune.polish_smooth,
        )
        return polished - X

    #
    # TIP GAP
    #

    def blocks(self, machine, i_row, planes, per_plane, labels):
        """Return bare ember blocks, without patches, from finished planes.

        `per_plane` holds the blocks (ni, nk, 2) of each of `planes` in its
        conformal coordinates, in the order `labels` names them.
        """
        nj = len(planes)
        blocks = []
        for b, name in enumerate(labels):
            ni, nk = per_plane[0][b].shape[:2]
            xrt = np.empty((ni, nj, nk, 3), dtype=per_plane[0][b].dtype)
            for j, (plane, xy) in enumerate(zip(planes, per_plane)):
                xrt[:, j, :, :2] = plane["cmap"].xr_from_mp(xy[b][..., 0])
                xrt[:, j, :, 2] = xy[b][..., 1]
            block = ember.block.Block(shape=(ni, nj, nk))
            block.set_label(f"row{i_row}_{name}")
            block.set_Nb(machine.rows[i_row].n_blade)
            block.set_x(xrt[..., 0])
            block.set_r(xrt[..., 1])
            block.set_t(xrt[..., 2])
            for dim, n in zip("ijk", block.shape):
                assert not (n - 1) % 4, f"{name}: n{dim}-1={n - 1} not divisible by 4"
            blocks.append(block)
        return blocks

    def assemble(self, machine, i_row, layout, planes, per_plane, jtip=None, gap=None):
        """Return ember blocks from the finished planes of a row, with the two
        blocks of a tip gap from `jtip` after the rest, given `gap`, what
        :func:`~turbigen.mesh._ohp.gap.tip_gap` returns and whether it matches all round."""
        n_row = len(machine.rows)
        blocks = self.blocks(machine, i_row, planes, per_plane, self.labels)
        O, P, LE, Pin, TE, Pout, up, dn = blocks
        i3, i4, i1, i2 = layout.i_corners()
        nkP = P.shape[2] - 1
        Per = ember.patch.PeriodicPatch

        O.patches.extend(
            [
                Per(i=0, label="cut0"),
                Per(i=-1, label="cut1"),
                Per(i=(0, i3), k=-1, label="rear_lower"),
                Per(i=(i3, i4), k=-1, label="lower"),
                Per(i=(i4, i1), k=-1, label="front"),
                Per(i=(i1, i2), k=-1, label="upper"),
                Per(i=(i2, -1), k=-1, label="rear_upper"),
            ]
        )
        for blk in (P, LE, Pin, Pout):
            blk.patches.extend([Per(i=0), Per(i=-1), Per(k=0), Per(k=-1)])
        TE.patches.extend(
            [Per(i=0, k=(0, i3)), Per(i=0, k=(i3, -1)), Per(i=-1), Per(k=0), Per(k=-1)]
        )
        up.patches.extend(
            [
                ember.patch.InletPatch(i=0)
                if i_row == 0
                else ember.patch.MixingPatch(i=0),
                Per(i=-1, k=(0, nkP)),
                Per(i=-1, k=(nkP, -1)),
                Per(k=0),
                Per(k=-1),
            ]
        )
        dn.patches.extend(
            [
                ember.patch.OutletPatch(i=-1)
                if i_row == n_row - 1
                else ember.patch.MixingPatch(i=-1),
                Per(i=0, k=(0, nkP)),
                Per(i=0, k=(nkP, -1)),
                Per(k=0),
                Per(k=-1),
            ]
        )
        for blk in blocks:
            blk.patches.extend(self._endwall_patches())
        casing = self._duct_endwalls(machine, i_row, up, dn)
        if jtip is None:
            return blocks

        # Over the gap the blade's outline is the face the O block of the gap
        # shares with the O block round the blade, node for node. Inside it,
        # the gap's O block meets its H block node for node along the lower
        # side, the front and the rear, either side of the cut, and along the
        # upper side too if matched all round, else by a non-matching interface.
        NonMatch = ember.patch.NonMatchPatch
        O.patches.append(Per(k=0, j=(jtip, -1), label="tip_gap"))
        both, (iA, iB, iC, iD), match = gap
        both = [list(b) for b in zip(*(np.moveaxis(B, 1, 0) for B in both))]
        tO, tH = self.blocks(machine, i_row, planes[jtip:], both, ("tipO", "tipH"))
        Upper = Per if match else NonMatch
        tO.patches.extend(
            [
                Per(i=0, label="tip_cut0"),
                Per(i=-1, label="tip_cut1"),
                Per(k=-1, label="tip_outline"),
                Per(i=(iA, iB), k=0, label="tip_lower"),
                Per(i=(iB, iC), k=0, label="tip_front"),
                Upper(i=(iC, iD), k=0, label="tip_upper"),
                Per(i=(iD, -1), k=0, label="tip_rear_upper"),
                Per(i=(0, iA), k=0, label="tip_rear_lower"),
            ]
        )
        tH.patches.extend(
            [
                Per(k=0, label="tip_lower"),
                Per(i=0, label="tip_front"),
                Upper(k=-1, label="tip_upper"),
                Per(i=-1, k=(iA, -1), label="tip_rear_upper"),
                Per(i=-1, k=(0, iA), label="tip_rear_lower"),
            ]
        )

        # Walls turn with their block unless a `RotatingPatch` overrides
        # them, so the casing over a tip gap needs one on every block; `bconds`
        # sets its speed. The j = 0 faces of the gap's blocks are the tip of
        # the blade, a wall turning with the row, which is what an unpatched
        # face already means.
        # Not over a stretch of the casing in a duct, which a rotating patch
        # would overlap.
        blocks += [tO, tH]
        for blk in blocks:
            i_rot = casing.get(id(blk), (0, -1))
            blk.patches.append(ember.patch.RotatingPatch(i=i_rot, j=-1, label="casing"))
        return blocks


#
# GEOMETRY HELPERS
#


def _whole_blocks(n_wall):
    """Return the coarse cells along each piece of the blade, even numbers, with
    those along each block that meets it raised to a multiple of four.

    The passage block runs along each side, the block ahead of the blade round
    the nose, and the one behind it along both pieces of the rear, which are on
    either side of the cut. Once refined each is a multiple of eight, so that
    multigrid can halve those blocks, and the ducts beyond as wide as them, three
    times. So is the whole way round the blade, so however a tip gap that matches
    all round is laid out, its H block is a multiple of four long: half of what is
    left of them past its nose and tail.
    """
    lower, side, nose, other, upper = n_wall
    side, nose, other = (n + n % 4 for n in (side, nose, other))
    # To the piece with more, where two cells change the spacing least
    if (lower + upper) % 4:
        if lower > upper:
            lower += 2
        else:
            upper += 2
    return [lower, side, nose, other, upper]
