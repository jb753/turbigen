"""Warping an OHP grid onto a machine that has moved a little.

A grid generated for one machine, the reference, has its nodes at span fractions,
meridional positions and fractions of a pitch, which a change of annulus or of blade
count moves with it exactly. What is left is how far the blade itself has moved among
them: known at the nodes on the blade, which keep their places along it, and shared out
to the rest by inverse distance (E. Luke, E. Collins and E. Blades, 2012, "A fast mesh
deformation method using explicit interpolation", J. Comput. Phys. 231, 586-601), the
inlet, the outlet and the mixing planes held.

The shares depend on the reference alone, so they are found once, on a few planes, and
a warp is a matrix product on each and a spline up the span between them. Every warp is
from the reference and not from the last one, so errors do not build up, and the counts
of nodes never change.
"""

import logging

import numpy as np
from pykdtree.kdtree import KDTree

from turbigen.mesh import _casing_warp

logger = logging.getLogger("turbigen")

N_SPREAD = 9
"""Planes from hub to casing on which the blade's movement is shared out."""

N_BLADE = 17
"""Planes on which the blade is evaluated."""

REACH = 2.0
DECAY = 0.1
"""The share of a source at a distance `d`, in pitches, goes as
``(REACH / d)**3 + (DECAY * REACH / d)**5``: the first carries movement across the
passage, the second holds the nodes next to the blade to it."""

CORNER_MIN = 30.0
"""Worst cell corner a warped grid may have [deg], on the planes the movement is shared
out on; one with a sharper is meshed afresh."""


class Reference:
    """A generated grid of a machine, made ready to be warped onto others.

    Takes the time of a few warps to prepare, and holds some hundred megabytes for a
    million nodes. The grid is kept and copied, never changed.
    """

    def __init__(self, grid, machine):
        self.grid = grid
        self.rows = []
        for i_row in range(len(machine.rows)):
            blocks = {
                b.label.partition("_")[2]: np.asarray(b.xrt, dtype=float)
                for b in grid
                if b.label.startswith(f"row{i_row}_")
            }
            self.rows.append(_Row(blocks, machine, i_row))

    def onto(self, machine):
        """Return the grid warped onto `machine`, its coordinates and blade counts set
        and nothing else, or None if that leaves a cell corner sharper than
        :data:`CORNER_MIN`."""
        if len(machine.rows) != len(self.rows):
            raise ValueError(
                f"A grid of {len(self.rows)} row(s) cannot be warped onto a machine "
                f"of {len(machine.rows)}."
            )
        moved = {}
        for i_row, row in enumerate(self.rows):
            xrt, corner = row.onto(machine)
            logger.info(
                f"Row {i_row} warped, worst cell corner {corner:.1f} deg "
                f"from {row.corner:.1f}"
                if corner >= 0.0
                else f"Row {i_row} warped, with cells folded over"
            )
            if corner < CORNER_MIN:
                return None
            for name, X in xrt.items():
                moved[f"row{i_row}_{name}"] = i_row, X

        grid = self.grid.copy()
        for block in grid:
            i_row, X = moved[block.label]
            block.set_xrt(X.astype(block.x.dtype))
            block.set_Nb(machine.rows[i_row].n_blade)
        return grid


class _Row:
    """One row of a :class:`Reference`.

    Works in ``y = (scale * m, theta / pitch)``, lengths in the blade-to-blade plane as
    fractions of the reference's pitch, in which the grid repeats every one.
    """

    def __init__(self, blocks, machine, i_row):
        """From the coordinates `blocks` of the row's blocks, by name."""
        annulus, row = machine.annulus, machine.rows[i_row]
        self.i_row = i_row
        self.gap = row.tip_gap
        pitch = _pitch(row)
        self.scale = float(
            annulus.evaluate_chords(0.5)[2 * i_row + 1] / annulus.r_mid.mean() / pitch
        )

        # Every block runs from hub to casing but the two in a tip gap, last
        nj = blocks["O"].shape[1]
        self.shapes = {k: X.shape[:3] for k, X in blocks.items()}
        self.main = [k for k in blocks if self.shapes[k][1] == nj]
        self.tip = [k for k in blocks if self.shapes[k][1] != nj]
        self.jtip = nj - self.shapes["tipO"][1] if self.tip else None

        self.m, self.spf = {}, {}
        for name, X in blocks.items():
            self.m[name], self.spf[name] = _mspf(annulus, X)
        self.y = {
            k: np.stack([self.m[k] * self.scale, X[..., 2] / pitch], axis=-1)
            for k, X in blocks.items()
        }

        # The span fraction of each plane at the blade, the planes used, and the
        # splines from those to all
        self.at = np.clip(np.median(self.spf["O"][:, :, 0], axis=0), 0.0, 1.0)
        self.j_spread = self._planes(N_SPREAD)
        self.j_blade = sorted({*self._planes(N_BLADE), *self.j_spread})
        self.up = _spline(self.at[self.j_spread], self.at)
        self.up_blade = _spline(self.at[self.j_blade], self.at)

        # Where the blade's nodes are along it, and that point of it. A node moves as
        # its point does, so by nothing if the blade does not
        self.places = []
        for j in self.j_blade:
            curve = self._curve(row, self.at[j])
            nodes = self.y["O"][:, j, 0]
            turns = np.round(nodes[:, 1].mean() - curve[:, 1].mean())
            i, f = _nearest(nodes - (0.0, turns), curve)
            self.places.append((i, f, _along(curve, i, f)))

        self.shares = [self._share(self.main, j, 0) for j in self.j_spread]
        self.shares_tip = []
        if self.tip:
            self.shares_tip = [
                self._share(self.tip, j, self.jtip) for j in (self.jtip, nj - 1)
            ]

        # Up the span between the planes the blade's nodes are a little off it, which
        # is made up there and fades across the O block either side
        self.fade = {"O": (0, _fade(self.y["O"]))}
        if self.tip:
            self.fade["tipO"] = -1, _fade(self.y["tipO"][:, :, ::-1])[:, :, ::-1]
            self._ease_gap(annulus)

        # Which way round the cells of each block are, to tell one turned over
        self.side = {}
        for name, y in self.y.items():
            a, b = y[1:, :, 1:] - y[:-1, :, :-1], y[:-1, :, 1:] - y[1:, :, :-1]
            self.side[name] = np.sign(np.median(_cross(a, b)))
        self.corner = self._worst_corner(blocks, self.y)

    def _planes(self, n):
        """Return the planes nearest `n` span fractions clustered to hub and casing,
        with the ends of a tip gap in place of any others near it."""
        nj = len(self.at)
        wanted = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))
        js = {int(np.argmin(np.abs(self.at - s))) for s in wanted}
        if self.tip:
            js = {j for j in js if j < self.jtip - 2} | {self.jtip, nj - 1}
        return sorted(js)

    def _curve(self, row, spf):
        """Return the two sides of the blade at `spf`, one after the other."""
        pitch = _pitch(row)
        return np.concatenate(
            [
                np.stack([side[:, 3] * self.scale, side[:, 2] / pitch], axis=-1)
                for side in row.blade.evaluate_section(spf)
            ]
        )

    def _share(self, names, j, j0):
        """Return the share each node of blocks `names`, whose first plane is `j0`,
        takes of the movement of each node of the blade on plane `j`."""
        # The blade, then the ends of the row, which do not move, each without the
        # last node, the first again
        lines = [
            self.y["O"][:-1, j, 0],
            self.y["up"][0, j, :-1],
            self.y["dn"][-1, j, :-1],
        ]
        # A node stands for the length of line up to the next; the step from the last
        # back to the first is a whole pitch along the ends of the row
        length = [np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1) for p in lines]
        length = [np.minimum(d, 5.0 * np.median(d)) for d in length]
        nodes = np.concatenate([self.y[k][:, j - j0].reshape(-1, 2) for k in names])
        return _shares(nodes, np.concatenate(lines), np.concatenate(length))[
            :, : len(lines[0])
        ].copy()

    def _ease_gap(self, annulus):
        """Set up the scaling of distances from the casing that keeps the tip gap its
        own height: whole over the blade, easing to none at the ends of the row."""
        m_blade = self.m["O"][:, :, 0]
        m_LE, m_TE = m_blade.min(), m_blade.max()
        m_in, m_out = self.m["up"][0].min(), self.m["dn"][-1].max()
        self.ease = {}
        for name, m in self.m.items():
            u = np.interp(m, (m_in, m_LE, m_TE, m_out), (0.0, 1.0, 1.0, 0.0))
            self.ease[name] = u * u * (3.0 - 2.0 * u)
        self.m_mid = 0.5 * (m_LE + m_TE)
        self.m_span = np.linspace(m_in, m_out, 201)
        self.span = annulus.evaluate_span(self.m_span)
        # To just below the top of the blade, wherever along it is lowest
        self.band = 1.001 * float((1.0 - self.spf["O"][:, self.jtip, 0]).max())

    def _spans(self, machine):
        """Return the span fractions of every node on `machine`, and of each plane at
        its blade."""
        if not self.tip:
            return self.spf, self.at
        ratio = machine.rows[self.i_row].tip_gap / self.gap
        ratio = ratio * self.span / machine.annulus.evaluate_span(self.m_span)
        spf = {}
        for name, s in self.spf.items():
            r = np.interp(self.m[name], self.m_span, ratio)
            r = 1.0 + self.ease[name] * (r - 1.0)
            spf[name] = 1.0 - _casing_warp(1.0 - s, r, self.band)
        r = np.interp(self.m_mid, self.m_span, ratio)
        at = 1.0 - _casing_warp(1.0 - self.at, r, self.band)
        return spf, np.clip(at, 0.0, 1.0)

    def onto(self, machine):
        """Return the coordinates of every block on `machine`, by name, and the worst
        cell corner of them [deg], negative if any cell has turned over."""
        row = machine.rows[self.i_row]
        if bool(row.tip_gap) != bool(self.gap):
            raise ValueError(
                f"Row {self.i_row} has a tip gap on only one of the machine meshed "
                f"and the one to warp its grid onto."
            )
        if not row.blade.round_TE:
            raise ValueError(
                f"Row {self.i_row} has a blunt trailing edge, and the grid to warp "
                f"onto it a round one."
            )
        spf, at = self._spans(machine)

        # How far each node on the blade moves
        move = np.stack(
            [
                _along(self._curve(row, at[j]), i, f) - was
                for j, (i, f, was) in zip(self.j_blade, self.places)
            ]
        )
        on_blade = np.tensordot(self.up_blade, move, 1).transpose(1, 0, 2)
        by_plane = {j: d[:-1].astype("f4") for j, d in zip(self.j_blade, move)}

        spread = np.stack([W @ by_plane[j] for W, j in zip(self.shares, self.j_spread)])
        spread = np.tensordot(self.up, spread, 1).transpose(1, 0, 2)
        moves = self._by_block(spread, self.main)
        if self.tip:
            top, casing = (
                W @ by_plane[j]
                for W, j in zip(self.shares_tip, (self.jtip, len(self.at) - 1))
            )
            s = self.at[self.jtip :]
            s = ((s - s[0]) / (s[-1] - s[0]))[:, None]
            spread = top[:, None] * (1.0 - s) + casing[:, None] * s
            moves |= self._by_block(spread, self.tip)
        for name, (k, fade) in self.fade.items():
            d = moves[name]
            off = on_blade[:, -d.shape[1] :] - d[:, :, k]
            moves[name] = d + fade[..., None] * off[:, :, None]

        xrt, y = {}, {}
        for name, d in moves.items():
            y[name] = self.y[name] + d
            X = np.empty((*d.shape[:-1], 3))
            X[..., :2] = machine.annulus.evaluate_xr(
                self.m[name] + d[..., 0] / self.scale, spf[name]
            )
            X[..., 2] = y[name][..., 1] * _pitch(row)
            xrt[name] = X
        return xrt, self._worst_corner(xrt, y)

    def _by_block(self, spread, names):
        """Return `spread`, for the nodes of a plane of `names` in turn and then up the
        span, as an array for each block."""
        out, start = {}, 0
        for name in names:
            ni, nj, nk = self.shapes[name]
            out[name] = (
                spread[start : start + ni * nk]
                .reshape(ni, nk, nj, 2)
                .transpose(0, 2, 1, 3)
            )
            start += ni * nk
        return out

    def _worst_corner(self, xrt, y):
        """Return the worst cell corner of the row on the planes shared out on [deg]."""
        nj = len(self.at)
        worst = []
        for name, X in xrt.items():
            j0 = nj - X.shape[1]
            js = [j - j0 for j in self.j_spread if j >= j0]
            worst.append(worst_corner(X[:, js], y[name][:, js], self.side[name]))
        return min(worst)


def worst_corner(xrt, y, side):
    """Return the worst corner of the cells of planes of constant `j` of a block [deg],
    folded onto 0 to 90, 90 square, or -1 if any corner has turned over.

    `xrt` are their coordinates, `y` the same nodes in a blade-to-blade plane, and `side`
    the sign of the cells' area there. As sharp as :func:`turbigen.mesh._ohp.plane.
    _cell_angles` finds them, and many times as fast: each edge is made a unit vector
    once, for the corners at both its ends.
    """
    r = xrt[..., 1]

    def edges(axis):
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[axis], hi[axis] = slice(-1), slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        d = xrt[hi] - xrt[lo]
        d[..., 2] *= 0.5 * (r[hi] + r[lo])
        d = d.astype("f4")
        d /= np.sqrt(np.einsum("...c,...c", d, d))[..., None]
        return d, y[hi] - y[lo]

    (along_i, flat_i), (along_k, flat_k) = edges(0), edges(2)
    cos = 0.0
    ends = slice(-1), slice(1, None)
    for a in ends:
        for b in ends:
            if (side * _cross(flat_i[:, :, b], flat_k[a]) <= 0.0).any():
                return -1.0
            c = np.einsum("...c,...c", along_i[:, :, b], along_k[a])
            cos = max(cos, float(np.abs(c).max()))
    return float(np.degrees(np.arccos(min(cos, 1.0))))


def _cross(a, b):
    """Return the cross product of vectors in a plane."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _pitch(row):
    """Return the pitch of a row [rad]."""
    return 2.0 * np.pi / row.n_blade


def _mspf(annulus, X):
    """Return the annulus coordinates of the nodes `X` of a block, those a rounding
    error beyond the inlet or outlet put at it."""
    m, spf = (np.array(a) for a in annulus.evaluate_mspf(X[..., :2]))
    for end, inside, m_end in ((0, 1, 0.0), (-1, -2, annulus.m_max)):
        lost = np.isnan(m[end])
        m[end][lost] = m_end
        spf[end][lost] = spf[inside][lost]
    assert np.isfinite(m).all()
    return m, spf


def _spline(at, to):
    """Return the matrix that takes values at `at` to `to` by a cubic spline."""
    from scipy.interpolate import CubicSpline

    return CubicSpline(at, np.eye(len(at)))(to)


def _along(curve, i, f):
    """Return the points a fraction `f` along segments `i` of `curve`."""
    return curve[i] * (1.0 - f) + curve[i + 1] * f


def _nearest(points, curve):
    """Return the segment of `curve`, two sides of as many points one after the other,
    nearest each of `points`, and how far along it."""
    n = len(curve) // 2
    _, near = KDTree(np.ascontiguousarray(curve)).query(np.ascontiguousarray(points))
    near = near.astype(int)
    best = np.full(len(points), np.inf)
    segment, along = np.zeros(len(points), dtype=int), np.zeros(len(points))
    for i in (near - 1, near):
        # Not the one from the end of the first side to the start of the second
        real = (i >= 0) & (i < 2 * n - 1) & (i != n - 1)
        i = np.clip(i, 0, 2 * n - 2)
        edge = curve[i + 1] - curve[i]
        f = ((points - curve[i]) * edge).sum(1) / np.maximum((edge**2).sum(1), 1e-300)
        f = np.clip(f, 0.0, 1.0)
        d = ((curve[i] + f[:, None] * edge - points) ** 2).sum(1)
        closer = real & (d < best)
        best[closer], segment[closer], along[closer] = d[closer], i[closer], f[closer]
    return segment, along[:, None]


def _shares(nodes, sources, length):
    """Return the share each of `nodes` takes of what each of `sources` has, standing
    for `length` of a line, on a plane that repeats every one in the second coordinate."""
    dm2 = ((nodes[:, None, 0] - sources[:, 0]) ** 2).astype("f4")
    dt = nodes[:, None, 1] - sources[:, 1]
    dt = (dt - np.round(dt)).astype("f4")
    W = np.zeros_like(dt)
    # The nearest of each source's repeats, and the one either side of it
    for turn in (-1.0, 0.0, 1.0):
        d2 = dm2 + (dt + np.float32(turn)) ** 2
        near2 = np.float32(REACH**2) / np.maximum(d2, np.float32(1e-14))
        W += near2 * np.sqrt(near2) * (1.0 + np.float32(DECAY**5) * near2)
    W *= length.astype("f4")
    W /= W.sum(axis=1)[:, None]
    return W


def _fade(y):
    """Return one less the fraction of the way across a block each node is, along its
    line in `k` from the first."""
    s = np.cumsum(np.linalg.norm(np.diff(y, axis=2), axis=-1), axis=2)
    return 1.0 - np.concatenate([np.zeros_like(s[:, :, :1]), s], 2) / s[:, :, -1:]
