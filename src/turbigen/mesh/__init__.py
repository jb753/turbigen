"""Meshing.

A :class:`Mesher` is a config node that turns a designed
:class:`~turbigen.machine.Machine` into an ember :class:`~ember.grid.Grid`.
The result is ember's, not ours, so there is no ``Mesh`` class to pair with a
``MeshDesign`` and the family keeps the name it already had.

The stage interface is the same as everywhere else, with the framework method
doing rather more than it does for a pure design::

    mesher.mesh(machine) -> Grid      # framework: wall spacings, then finishing
    mesher.forward(machine, spacing)  # the author writes this

Everything shared sits here: the wall spacings implied by ``yplus``, and the
four steps that turn a freshly generated grid into a usable one: setting the
reference length, checking the cell volumes and computing wall distance. So a
mesher writes none of it, and no caller can forget it.
"""

import dataclasses
import logging
from typing import ClassVar

import ember.patch
import numpy as np
from pykdtree.kdtree import KDTree

from turbigen._util import lock_fields
from turbigen.node import Node

logger = logging.getLogger("turbigen")

N_TIP_ITER = 8
"""Fixed-point steps :meth:`Mesher._warp_tip` takes on each line's stretch."""

WDIST_LIMIT_PITCH = 0.03
"""Pitchwise fraction beyond which wall distance is not searched."""

NOT_FLAT_PLATE = 2.0
"""Factor on the viscous length scale, for a blade not being a flat plate."""


@dataclasses.dataclass(frozen=True)
class WallSpacing:
    """Wall-normal cell sizes for a mesh [m]."""

    surface: np.ndarray
    """Spacing on each blade surface, shape (n_row,)."""

    hub: float
    """Spacing at the hub."""

    casing: float
    """Spacing at the casing."""

    def __post_init__(self):
        # Frozen stops a field being reassigned; this stops one being written
        lock_fields(self)


class EndwallStretch(Node):
    """A stretch of hub or casing in the duct ahead of the first row or behind
    the last, treated other than as a wall turning with its row.

    The member names what it is treated as; :attr:`m` where it ends, in the
    annulus's normalised meridional coordinate: from the inlet to `m` in the
    inlet duct, from `m` to the outlet in the outlet duct. Each mesher puts it
    at the grid line nearest `m`, which must lie in the duct or at the edge of
    the row it meets, which means the duct's grid line nearest the row.
    """

    m: float
    """Where the stretch ends, in normalised meridional coordinate [--]."""

    def __post_init__(self):
        if not self.m > 0.0:
            raise ValueError(f"An endwall stretch needs m > 0, got {self.m}.")

    def patch(self, i, j, label):
        """Return the ember patch for the stretch over `i` on endwall `j`."""
        raise NotImplementedError(f"{type(self).__name__} must implement patch()")


class InviscidStretch(EndwallStretch):
    """A slip wall, so the duct grows no boundary layer there."""

    type: ClassVar[str] = "inviscid"

    def patch(self, i, j, label):
        return ember.patch.InviscidPatch(i=i, j=j, label=label)


class StationaryStretch(EndwallStretch):
    """A wall standing still in the absolute frame, as a vaneless diffuser's
    hub does behind an impeller whose hub turns, or the hub of the vaneless
    space ahead of a radial turbine's rotor."""

    type: ClassVar[str] = "stationary"

    def patch(self, i, j, label):
        # Its speed is the operating point's, set by `bconds`, as for the
        # casing over a tip gap
        return ember.patch.RotatingPatch(i=i, j=j, label=label)


class DuctEndwalls(Node):
    """The stretches of the hub and the casing of one duct; either may be
    omitted for a wall turning with its row."""

    hub: EndwallStretch | None = None
    """The hub's stretch, or none."""

    casing: EndwallStretch | None = None
    """The casing's stretch, or none."""


class Endwalls(Node):
    """Stretches of the endwalls of the ducts ahead of the first row and
    behind the last, by duct and then by wall::

        endwalls:
          outlet:
            hub: {type: stationary, m: 2.0}

    A wall with no stretch turns with its row, except a casing over a tip gap,
    which stands still anyway. One type per stretch, so a stretch never
    overlaps another.
    """

    inlet: DuctEndwalls | None = None
    """The duct ahead of the first row, or none."""

    outlet: DuctEndwalls | None = None
    """The duct behind the last row, or none."""

    def stretches(self):
        """Return `(inlet, j, wall, stretch)` for every stretch set: whether
        it is in the inlet duct, its endwall `j`, 0 the hub or -1 the casing,
        and that wall's name."""
        out = []
        for inlet, duct in ((True, self.inlet), (False, self.outlet)):
            if duct is None:
                continue
            for j, wall, stretch in ((0, "hub", duct.hub), (-1, "casing", duct.casing)):
                if stretch is not None:
                    out.append((inlet, j, wall, stretch))
        return out


class Mesher(Node):
    """Base for meshers."""

    meshes_sweep: ClassVar[bool] = False
    """Whether this mesher puts blade edges where a swept section has them,
    off its row's stations; a swept blade is refused otherwise."""

    warps: ClassVar[bool] = False
    """Whether this mesher can warp a grid it generated for one machine onto
    another, through :meth:`reference`; :attr:`warp_from` is refused otherwise."""

    warp_from: str | None = None
    """A config whose grid to warp onto this design, null to generate one.

    The grid *generated* for the design in that file, by the same settings as
    these, whatever its own `warp_from`: relative to this file, and usually the
    ``input.yaml`` of a design close by. The warped grid has the same counts of
    nodes, and takes a tenth of the time. A grid warped too far, with cell corners
    under 30 deg, is generated instead. ``ohp`` only.
    """

    yplus: float = 30.0
    """Target wall distance in viscous units, which sets the near-wall cell
    size [--]."""

    inviscid_endwalls: bool = False
    """Make the hub and casing inviscid slip walls in every block.

    For a quasi-2D cascade, where the endwalls are there only to bound a thin
    slab of span and their boundary layers are not wanted. A slip wall has no
    boundary layer to resolve, so the spanwise grid is uniform at the mesher's
    spacing at midspan rather than clustered to the spacing `yplus` asks for
    at the hub and casing; the blade surfaces still get theirs. Incompatible
    with a tip gap, whose casing is a real wall.
    """

    endwalls: Endwalls = dataclasses.field(default_factory=Endwalls)
    """Stretches of the inlet and outlet ducts' hub and casing that are slip
    walls or stand still; see :class:`Endwalls`."""

    m_relax_out: float = 0.0
    """Where the spanwise grid starts to relax towards even spacing on its way
    to the outlet, in normalised meridional coordinate `m`. Must lie between
    the last row's trailing edge, at `m` of twice the number of rows, and the
    outlet, one further on. See :attr:`frac_relax_out`."""

    frac_relax_out: float = 0.0
    """How far span fractions are relaxed towards even spacing at the outlet:
    0 leaves the spanwise clustering as it is, 1 makes it even there. The
    blend eases in from :attr:`m_relax_out` as a smoothstep."""

    #
    # TO BE IMPLEMENTED BY A MESHER
    #

    def forward(self, machine, spacing):
        """Return a grid for `machine`, with the given wall spacings.

        Parameters
        ----------
        machine : Machine
            The designed geometry to mesh.
        spacing : WallSpacing
            Wall-normal cell sizes [m].

        Returns
        -------
        ember.grid.Grid

        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement forward(self, machine, spacing)"
        )

    def reference(self, grid, machine):
        """Return `grid`, generated for `machine`, made ready to be warped: an
        object whose ``onto(machine)`` is the grid of another machine, not yet
        finished, or None if it is too far from this one."""
        raise NotImplementedError(
            f"The {self.type} mesher cannot warp a grid, so leave mesh.warp_from "
            f"and iterate.warp_mesh unset."
        )

    #
    # THE FRAMEWORK
    #

    def mesh(self, machine):
        """Return a finished grid generated for `machine`.

        What :attr:`warp_from` asks for is not done here, as it needs the design
        in another file: see :func:`turbigen._run.pipeline.prepare`.
        """
        if not machine.rows:
            raise ValueError("A machine needs blades before it can be meshed.")

        for i_row, row in enumerate(machine.rows):
            if row.blade.swept and not self.meshes_sweep:
                raise NotImplementedError(
                    f"Row {i_row} has swept edges (non-zero dm_LE or dm_TE), "
                    f"which the {type(self).__name__} mesher cannot place."
                )

        spacing = self.wall_spacing(machine)
        return self.finish(self.forward(machine, spacing), machine)

    def finish(self, grid, machine):
        """Return `grid`, the coordinates and patches of one for `machine`, ready to
        use, however it was made."""
        # A grid straight out of a mesher is not yet usable: it is bare
        # geometry, with no scales, no equation of state, no check and no wall
        # distance. Doing it here means a mesher cannot forget, and a caller
        # need not know.
        #
        # The scales are set before any flow state exists, so the initial guess
        # and everything the solver writes afterwards are stored against them.
        # Set them later and the whole field would have to be rescaled.
        grid.set_L_ref(self.L_ref(machine))
        # The mean line already carries the fluid the solve wants: `design`
        # referenced it before freezing, so it is the design's own scales and
        # datum. Adopted rather than derived again, so that the grid and the
        # mean line hold one equation of state and not two that agree to
        # rounding -- a difference too small to matter physically and quite
        # large enough for something downstream to compare and disbelieve.
        grid.set_fluid(machine.mean_line.fluid)

        # Periodic pairs match within a tolerance, but a structured traverse
        # cut matches nodes by position and wants them to coincide. Snapped
        # before the volume check and wall distance, which then see the
        # coordinates the solver will.
        moved = grid.snap_periodic()
        logger.debug(f"Snapped periodic nodes, moving them by at most {moved:.3g} m.")

        self.check_volumes(grid)
        self.wall_distance(grid, machine)

        return grid

    def wall_distance(self, grid, machine):
        """Set the wall distance of every node of `grid`, which the mixing
        length is a fraction of, up to a limit in pitches."""
        grid.calculate_wdist(limit_pitch=WDIST_LIMIT_PITCH)

    def L_ref(self, machine):
        """Return the reference length for the grid [m].

        The longest row chord at mid-span, so that the largest blade in the
        machine is order one. Taken from the annulus rather than from the mean
        line, which carries no meaningful length: a chord is a property of the
        geometry, and the mean line is a flow field.
        """
        return float(machine.annulus.evaluate_chords(0.5)[1::2].max())

    #
    # ENDWALLS
    #

    def _uniform_span(self, dspf, tip):
        """Return span fractions evenly spaced no coarser than `dspf`, for
        :attr:`inviscid_endwalls`, in a count of cells a multigrid level can
        halve; raising if there is a `tip` gap."""
        if tip:
            raise ValueError(
                "inviscid_endwalls makes the casing a slip wall, but a tip "
                "gap needs it to be a real one; set one or the other."
            )
        # No boundary layer on a slip wall, so nothing to cluster to
        n = 8 * int(np.ceil(np.ceil(1.0 / dspf - 1e-9) / 8))
        return np.linspace(0.0, 1.0, n + 1)

    def _endwall_patches(self):
        """Return the patches every block takes on its hub and casing faces,
        `j` of 0 and -1: slip walls with :attr:`inviscid_endwalls`, else
        none, an unpatched face being a wall."""
        if not self.inviscid_endwalls:
            return []
        return [
            ember.patch.InviscidPatch(j=0, label="inviscid_hub"),
            ember.patch.InviscidPatch(j=-1, label="inviscid_casing"),
        ]

    def _check_endwalls(self):
        """Refuse :attr:`endwalls` stretches together with
        :attr:`inviscid_endwalls`, which already makes every endwall a slip
        wall."""
        if self.inviscid_endwalls and self.endwalls.stretches():
            raise ValueError(
                "inviscid_endwalls already makes every endwall a slip wall, "
                "so mesh.endwalls would overlap it; leave that unset."
            )

    def _duct_endwalls(self, machine, i_row, up, dn, i_le=None, i_te=None):
        """Add the :attr:`endwalls` stretches' patches to the hub and casing
        of block `up`, ahead of the first row, and `dn`, behind the last: from
        the inlet to the grid line nearest each inlet stretch's `m`, and from
        that nearest each outlet stretch's to the outlet. The lines must lie
        inside the blocks, and no further in than `i_le` and `i_te`. A
        stretch whose `m` is at the row's edge, or between it and the
        nearest line the block allows, goes to that line: an inlet stretch to
        the leading edge, or an outlet stretch from the trailing edge, covers
        all of its duct the block allows. One whose `m` is inside the row is
        refused.

        Returns the range of `i` the casing of each block, by `id`, has no
        stretch over, for the patch a tip gap's casing takes.
        """
        annulus = machine.annulus
        last = len(machine.rows) - 1
        rest = {}
        for inlet, j, wall, stretch in self.endwalls.stretches():
            if not (i_row == 0 if inlet else i_row == last):
                continue
            blk = up if inlet else dn
            ni = blk.shape[0]
            lo = 1 if inlet or i_te is None else i_te
            hi = ni - 2 if not inlet or i_le is None else i_le
            duct = "inlet" if inlet else "outlet"
            # The row's edge the duct meets, in normalised `m`
            m_edge = 2.0 * i_row + (1.0 if inlet else 2.0)
            if (stretch.m > m_edge) if inlet else (stretch.m < m_edge):
                raise ValueError(
                    f"mesh.endwalls.{duct}.{wall}.m={stretch.m:g} is inside "
                    f"the row, whose {'leading' if inlet else 'trailing'} "
                    f"edge is at m={m_edge:g}."
                )
            i = _i_at_m(blk, annulus, j, stretch.m)
            i = min(i, hi) if inlet else max(i, lo)
            if not lo <= i <= hi:
                raise ValueError(
                    f"mesh.endwalls.{duct}.{wall}.m={stretch.m:g} is not inside "
                    f"the duct {'ahead of the first row' if inlet else 'behind the last row'}."
                )
            end = "in" if inlet else "out"
            blk.patches.append(
                stretch.patch(
                    (0, i) if inlet else (i, -1), j, f"{stretch.type}_{wall}_{end}"
                )
            )
            if j == -1:
                # One block can hold both ends, in a machine of one H row
                ist, ien = rest.get(id(blk), (0, ni - 1))
                rest[id(blk)] = (i, ien) if inlet else (ist, i)
            logger.debug(
                f"{stretch.type.capitalize()} {wall} in the {duct} duct, "
                f"{'to' if inlet else 'from'} grid line {i} of {ni}"
            )
        return rest

    #
    # OUTLET
    #

    @staticmethod
    def _blade_m(machine, i_row):
        """Return the least and greatest annulus `m` the blade of row `i_row`
        reaches, its edges at the hub, mid-span and casing."""
        blade = machine.rows[i_row].blade
        m = np.array([blade.evaluate_swept_m([0.0, 1.0], s) for s in (0.0, 0.5, 1.0)])
        m_row = 2.0 * i_row + 1.0
        return m_row + float(m[:, 0].min()), m_row + float(m[:, 1].max())

    def _uniform_tip_fraction(self, machine):
        """Return the span fraction a spanwise grid puts the top of the blade
        at, for :meth:`_warp_tip` to move to every row's own gap.

        A mesher's spanwise grid is one vector of span fractions, so its node
        at the top of the blade is one fraction of the local span everywhere;
        on an annulus whose span changes along the row, a gap left there would
        change with it, more than twofold over a radial impeller. Every mesher
        instead warps each row to its own gap in metres.

        The largest fraction any row's gap is of the least span over its
        blade, so the warp only ever moves the top of a blade towards the
        casing: the blocks of a gridded clearance have grid lines only above
        the top of the blade, and are never asked for a position below it.
        Zero without a gap.
        """
        frac = [0.0]
        for i_row, row in enumerate(machine.rows):
            if row.tip_gap > 0.0:
                m_LE, m_TE = self._blade_m(machine, i_row)
                span = machine.annulus.evaluate_span(np.linspace(m_LE, m_TE, 101))
                frac.append(row.tip_gap / float(np.min(span)))
        return max(frac)

    @staticmethod
    def _warp_tip(lines, spf, tip, gap, m, m_blade, m_ends, band):
        """Return grid lines from hub to casing moved along themselves so the
        top of the blade is `gap` from the casing, and each line's stretch.

        The spanwise grid puts the top of the blade at ``1 - tip`` of the
        span. Each line has its distances from the casing, as fractions of
        span, multiplied by ``r = gap / l`` within `band` of it, `l` the line's
        own meridional length from ``1 - tip`` to the casing, so its node at
        the top of the blade lands `gap` from the casing; below, the factor
        eases off to the constant that holds the hub (:func:`_casing_warp`).
        ``r`` is held at one or less, which :meth:`_uniform_tip_fraction`
        makes the line's own over the blade.

        The nodes move along their own lines, every coordinate interpolated
        linearly in span fraction between the nodes they fall between, so a
        node on a blade surface stays on it. Two lines through the same nodes
        move alike, so blocks that share them still match. Over the blade, from
        `m_blade[0]` to `m_blade[1]`, ``r`` is the line's own; ahead of and
        behind it, it eases on a smoothstep back to one at `m_ends`, so a
        mixing plane, the inlet and the outlet keep the grid's own span
        fractions.

        Parameters
        ----------
        lines : array, shape (..., nj, C)
            Nodes along each line, from its lowest to the casing; the first two
            of the `C` coordinates axial and radial, the rest moved alike.
        spf : array, shape (nj,)
            Span fraction of each node along the lines, increasing to one;
            starting at zero for lines from the hub, or at ``1 - tip`` for
            lines over a gridded clearance.
        tip : float
            The grid's top of the blade, as a fraction of span.
        gap : float
            The gap to move it to [m].
        m : array, shape (...)
            Each line's position along the row, in the units of `m_blade` and
            `m_ends`.
        m_blade, m_ends : tuple of float
            The ends of the blade, and of the row.
        band : float
            Fraction of span next to the casing in which distances are scaled
            by ``r`` alone.

        Returns
        -------
        lines : array, shape (..., nj, C)
        r : array, shape (...)

        """
        lines = np.asarray(lines, dtype=float)
        spf = np.asarray(spf, dtype=float)
        nj = len(spf)

        def at(s):
            """Interpolate each line's nodes at span fractions `s` (..., n)."""
            j1 = np.clip(np.searchsorted(spf, s), 1, nj - 1)
            j0 = j1 - 1
            f = ((s - spf[j0]) / (spf[j1] - spf[j0]))[..., None]
            x0 = np.take_along_axis(lines, j0[..., None], axis=-2)
            x1 = np.take_along_axis(lines, j1[..., None], axis=-2)
            return x0 + f * (x1 - x0)

        # Meridional length of each line above span fractions `s` (...)
        seg = np.hypot(*np.moveaxis(np.diff(lines[..., :2], axis=-2), -1, 0))
        cum = np.concatenate([np.zeros(seg.shape[:-1] + (1,)), np.cumsum(seg, -1)], -1)

        def above(s):
            j1 = np.clip(np.searchsorted(spf, s), 1, nj - 1)
            f = (s - spf[j1 - 1]) / (spf[j1] - spf[j1 - 1])
            c0 = np.take_along_axis(cum, (j1 - 1)[..., None], -1)[..., 0]
            c1 = np.take_along_axis(cum, j1[..., None], -1)[..., 0]
            return cum[..., -1] - (c0 + f * (c1 - c0))

        m = np.asarray(m, dtype=float)
        (m_LE, m_TE), (m_in, m_out) = m_blade, m_ends
        with np.errstate(invalid="ignore", divide="ignore"):
            u = np.where(
                m < m_LE,
                (m - m_in) / (m_LE - m_in),
                np.where(m > m_TE, (m_out - m) / (m_out - m_TE), 1.0),
            )
        # NaN for a line a rounding error beyond the inlet or outlet, which
        # is at the end of the row, so unwarped
        u = np.where(np.isnan(m), 0.0, np.clip(u, 0.0, 1.0))
        w = u * u * (3.0 - 2.0 * u)
        # The stretch that puts each line's top of the blade the gap below
        # the casing along it. Within `band` the warp only scales distances
        # from the casing in span fraction, but the length along a line need
        # not be proportional to them, so the stretch is found by a few
        # fixed-point steps on that length rather than read off it once
        r_line = np.ones(m.shape)
        for _ in range(N_TIP_ITER):
            s_tip = np.clip(1.0 - r_line * tip, spf[0], 1.0)
            r_line = np.minimum(r_line * gap / above(s_tip), 1.0)
        r = np.minimum(1.0 + w * (r_line - 1.0), 1.0)

        s_new = 1.0 - _casing_warp(1.0 - spf, r[..., None], band)
        moved = at(s_new)
        # The casing, and the hub of a line that reaches it, stay put
        moved[..., -1, :] = lines[..., -1, :]
        if spf[0] == 0.0:
            moved[..., 0, :] = lines[..., 0, :]
        return moved, r

    def _relax_outlet(self, blocks, annulus, spf):
        """Relax, in place, the span fractions of the nodes of `blocks`
        downstream of :attr:`m_relax_out` towards even spacing, by
        :attr:`frac_relax_out` at the outlet.

        `spf` is the mesher's spanwise grid, whose nodes are relaxed towards
        as many evenly spaced. Each node is placed by its own position alone,
        through :meth:`~turbigen.annulus.Annulus.evaluate_mspf`, keeping its
        `m` and theta and moving only across the span, so nodes that coincide
        move alike and every interface between blocks still matches. Nodes
        upstream are left exactly as they are. Called by a mesher on its blocks
        before they are assembled into a grid.
        """
        if not self.frac_relax_out:
            return
        if not 0.0 < self.frac_relax_out <= 1.0:
            raise ValueError(
                f"frac_relax_out={self.frac_relax_out} must be from zero to one."
            )
        m_TE = annulus.m_max - 1.0
        if not m_TE <= self.m_relax_out < annulus.m_max:
            raise ValueError(
                f"m_relax_out={self.m_relax_out} must lie between the last "
                f"trailing edge at m={m_TE:g} and the outlet at "
                f"m={annulus.m_max:g}, or the blade would be moved."
            )

        spf = np.asarray(spf, dtype=float)
        even = np.linspace(spf[0], spf[-1], len(spf))
        for block in blocks:
            m, s = annulus.evaluate_mspf(block.xrt[..., :2])
            u = (m - self.m_relax_out) / (annulus.m_max - self.m_relax_out)
            # NaN only beyond the ends, which no node is; left alone if so
            move = u > 0.0
            if not move.any():
                continue
            u = np.clip(u[move], 0.0, 1.0)
            w = self.frac_relax_out * u * u * (3.0 - 2.0 * u)
            s_new = s[move] + w * (np.interp(s[move], spf, even) - s[move])
            x, r = np.array(block.x), np.array(block.r)
            xr_new = annulus.evaluate_xr(m[move], s_new)
            x[move], r[move] = xr_new[..., 0], xr_new[..., 1]
            block.set_x(x)
            block.set_r(r)

    def check_volumes(self, grid):
        """Raise if any cell in `grid` has a non-positive volume."""
        for i_block, block in enumerate(grid):
            if (block.vol_nd <= 0.0).any():
                raise ValueError(
                    f"Block {i_block} has {int((block.vol_nd <= 0.0).sum())} "
                    f"cells of zero or negative volume."
                )

    #
    # WALL SPACING
    #

    def wall_spacing(self, machine):
        """Return the wall-normal cell sizes implied by `yplus` [m].

        The boundary layer is idealised as a flat plate at the surface
        Reynolds number of each row, which gives a skin friction and hence a
        friction velocity and a viscous length scale.
        """
        Re_surf = machine.Re_surf()
        logger.debug(f"Surface Reynolds numbers: {Re_surf}")

        # Flat plate skin friction correlation
        Cf = (2.0 * np.log10(Re_surf) - 0.65) ** -2.3
        logger.debug(f"Skin friction coefficients: {Cf}")

        # The viscous length mu / (rho V_tau), where V_tau = V sqrt(Cf / 2)
        unit_Re = np.array(
            [machine.mean_line.get_unit_Reynolds(i) for i in range(len(machine.rows))]
        )
        L_visc = NOT_FLAT_PLATE / (unit_Re * np.sqrt(0.5 * Cf))
        logger.debug(f"Viscous length scales: {L_visc}")

        d_surf = self.yplus * L_visc
        logger.debug(f"yplus={self.yplus}, wall cell spacings: {d_surf}")

        # The annulus lines are not attached to any one row, so they take the
        # mean of the rows they pass through.
        d_annulus = float(np.mean(d_surf))

        return WallSpacing(surface=d_surf, hub=d_annulus, casing=d_annulus)


def _i_at_m(block, annulus, j, m):
    """Return the `i` of `block` whose grid line along endwall `j`, 0 the hub
    or -1 the casing, lies nearest normalised meridional position `m`, its
    nodes' `m` averaged across the pitch."""
    spf = 0.0 if j == 0 else 1.0
    m_wall = np.linspace(0.0, annulus.m_max, 20001)
    xr_wall = annulus.evaluate_xr(m_wall, spf)
    x = np.asarray(block.x[:, j, :], dtype=float)
    r = np.asarray(block.r[:, j, :], dtype=float)
    tree = KDTree(np.asarray(xr_wall, dtype=np.float32))
    _, idx = tree.query(np.stack((x.ravel(), r.ravel()), axis=1).astype(np.float32))
    m_line = m_wall[idx].reshape(x.shape).mean(axis=1)
    return int(np.argmin(np.abs(m_line - m)))


def _casing_warp(d, r, band):
    """Return distances from the casing `d`, as fractions of span, stretched.

    Within `band` of the casing every distance is multiplied by `r`. Over the
    next four `band` of span the factor eases, on a smoothstep, to a constant
    `c` that carries on to the hub and is chosen so that the hub stays at one.
    The mapping is the integral of that factor, so its slope -- the ratio of
    new to old spanwise spacing -- is continuous, and it is monotonic for
    any positive `c`. Easing over a single `band` raised the worst spanwise
    expansion ratio of a radial impeller from 1.19 to 1.35, the gap there
    being stretched threefold at the trailing edge; over four it stays at
    1.19.

    `r` may be an array broadcasting against `d`, one factor per grid line.
    """
    D1, D2 = band, 5.0 * band
    W = D2 - D1
    r = np.asarray(r, dtype=float)
    c = (1.0 - r * D1 - 0.5 * r * W) / (0.5 * W + 1.0 - D2)
    if np.any(c <= 0.0):
        raise ValueError(
            f"A tip gap stretched by {np.max(r):.3g} near the casing leaves no "
            f"span for the rest of the blade; the gap is too large for its "
            f"annulus."
        )
    d = np.asarray(d, dtype=float)
    x = np.clip((d - D1) / W, 0.0, 1.0)
    S_int = W * (x**3 - 0.5 * x**4)  # Integral of the smoothstep from D1
    inner = r * np.minimum(d, D1)
    blend = r * (np.minimum(d, D2) - D1).clip(0.0) + (c - r) * S_int
    outer = c * (d - D2).clip(0.0)
    return inner + blend + outer


# Imported last, for their side effect: each mesher registers its ``type:`` as
# its class is defined, and each subclasses Mesher, defined above.
from turbigen.mesh import _hmesh  # noqa: E402, F401
from turbigen.mesh._ohp import passage  # noqa: E402, F401
