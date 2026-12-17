"""Smooth the passage mesher's coarse blade-to-blade grid on one section alone.

Everything the mesher does so that planes stack up the span, meet a tip gap,
run fast or are repaired afterwards is left out: each section has its own
corners, by the mesher's rule on that section, and its own cell counts, and is
smoothed in one stage from its algebraic grid, the blade nodes free to slide.
What skew is left is what this layout of blocks and plain elliptic smoothing
give on the section, with nothing hiding it.

Usage::

    uv run python bench/ohp_coarse.py comp_015_rotor turb_008_rotor
    uv run python bench/ohp_coarse.py comp_015_rotor --spf 0.5 --history
"""

import argparse
import dataclasses
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import ember.elliptic
import ember.util
import numpy as np
import yaml
import scipy.ndimage
from pykdtree.kdtree import KDTree
from scipy.interpolate import PchipInterpolator

from ohp_mesh import set_option

from turbigen.config import Config
from turbigen.ohpmesh import (
    DTYPE,
    LABELS,
    ConformalMap,
    _at_arc,
    _beyond_O,
    _cell_angles,
    _chord,
    _closed_wall,
    _integral,
    _pairs,
    _plane_topology,
    _true_chord,
    _wall_arc,
)

HERE = Path(__file__).resolve().parent

EXTRAS = ("ease", "orth", "taper", "floor", "corner")
"""What the mesher adds to plain sweeps, each off unless asked for: `ease`,
the blade nodes slid less the nearer the leading and trailing edges; `orth`,
the first line off the blade drawn square to it; `taper`, the lines beyond it
too, less the further out; `floor`, the O block's cells held to a share of
their first length, with `taper`; `corner`, the nodes near the O block's
corners drawn in to them."""

EDGE = 0.08
"""How far from the leading and trailing edges the blade's nodes are drawn to
the spacing wanted by the full pull, as a fraction of its perimeter."""

POOR = 30.0
"""Worst corner under which a cell is counted as poor [deg]."""


SPANS = (0.02, 0.26, 0.5, 0.74, 0.98)
"""Span fractions that shared counts are taken over."""


def shared_corners(machine, mesher, i_row, how):
    """Return where the O block's corners start at every section of row `i_row`,
    as fractions of the way round the blade: by the mesher's rule at mid-span
    for `how` "mid", or the mean of those at hub and casing for "ends", or at
    all of :data:`SPANS` for "mean"."""
    spans = {"mid": (0.5,), "ends": (SPANS[0], SPANS[-1]), "mean": SPANS}[how]
    found = [section(machine, mesher, i_row, x)[1].corners for x in spans]
    return tuple(float(x) for x in np.mean(found, axis=0))


def shared_counts(machine, mesher, i_row, how, corners=None):
    """Return the coarse counts along each piece of the blade and of the other
    blocks for every section of row `i_row` to have: the `how` of "max", the
    most any of :data:`SPANS` asks for along each, or "mid", mid-span's."""
    spans = SPANS if how == "max" else (0.5,)
    lays = [section(machine, mesher, i_row, x, corners=corners)[1] for x in spans]
    counts = {
        k: max(getattr(lay, k) for lay in lays) for k in ("n_O", "n_P", "n_in", "n_out")
    }
    counts["n_wall"] = tuple(max(n) for n in zip(*(lay.n_wall for lay in lays)))
    return counts


HALF = False
"""Whether the coarse grid has half the cells of the refined one each way, as
:func:`refine` then splits it, not counts of its own."""


OUTLINE_TURN = 3.0
"""Most the blade may turn from one sample of its outline to the next [deg]."""


def outline(blade, cmap):
    """The blade's outline on `cmap`, as few of the section's own points as keep
    it turning by no more than :data:`OUTLINE_TURN` from one to the next, none
    further apart than a thousandth of the way round: every stretch that breaks
    either is halved until none does. Also all the points, and the arc length to
    the leading edge."""
    wall, _, s_LE = _closed_wall(blade, cmap)
    ds = np.linalg.norm(np.diff(wall, axis=0), axis=1)
    keep = np.concatenate(([True], ds > 0.0))
    wall = wall[keep]
    d = np.diff(wall, axis=0)
    s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(d, axis=1))))
    # How far the outline has turned, whichever way, up to each point: that at
    # a point is shared between the stretches it ends and starts
    at = np.abs(np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0]))))
    turned = np.zeros(len(wall))
    turned[1:-1] = np.cumsum(at)
    turned[-1] = turned[-2]
    most, far = np.radians(OUTLINE_TURN), s[-1] / 1000
    ends = np.array([0, len(wall) - 1])
    while True:
        a, b = ends[:-1], ends[1:]
        cut = (turned[b] - turned[a] > most) | (s[b] - s[a] > far)
        cut &= b - a > 1
        if not cut.any():
            return wall[ends], wall, s_LE
        ends = np.sort(np.append(ends, (a[cut] + b[cut]) // 2))


def section(machine, mesher, i_row, spf, counts=None, corners=None, lay=None):
    """Return the algebraic grid of row `i_row` at `spf`, and its layout, its
    corners and its coarse counts its own unless given. Those both given, what is
    left of a layout does not change with span, and `lay` can be that of another."""
    tune = dataclasses.replace(
        mesher.tune, corner_ref="spf", spf_corners=float(spf), tip_match=2
    )
    mesher = dataclasses.replace(mesher, tune=tune)
    blade = machine.rows[i_row].blade
    if lay is None:
        spacing = mesher.wall_spacing(machine)
        lay = mesher.layout(machine, i_row, spacing, np.array([spf]))
    cmap = ConformalMap(machine.annulus, spf, lay.m_in, lay.m_out)
    t_O = min(tune.t_O * lay.pitch, tune.t_O_chord * _true_chord(blade, spf))
    Hc = tune.coarse_factor * mesher.ds * _chord(blade, spf)
    lay = dataclasses.replace(lay, t_O=t_O, H_coarse=Hc)
    if corners is not None:
        lay = dataclasses.replace(lay, corners=corners)
    wall = mesher._wall(blade, cmap, t_O, lay.corners)
    if HALF:
        lay = dataclasses.replace(
            lay, H_coarse=2.0 * mesher.ds * _true_chord(blade, spf)
        )
        # On an outline that follows the edges, where the even one the mesher
        # starts the nodes on may not
        # The spacing wanted is from all the section's points, as it is smoothed
        # from one to the next, which only evenly changing gaps allow
        line, points, s_LE = outline(blade, cmap)
        s = ember.util.cum_arc_length(points)
        marks = np.asarray(wall[1]) / wall[1][-1] * s[-1]
        density = mesher._wall_half_density(
            (points, marks, None, s_LE), lay, blade, spf
        )
    else:
        density = mesher._wall_coarse_density(wall, lay)
        line, marks = None, wall[1]
        s = np.linspace(0.0, marks[-1], tune.n_wall)
    n = [max(1, round(_integral(s, density, a, b))) for a, b in _pairs(marks)]
    i3, _, i1, _ = lay.i_wall
    n[i3] = n[i1] = max(n[i3], n[i1], tune.n_side_min)
    if HALF:
        # Even, for the refined blocks to be multiples of four
        def even(x):
            return max(2, 2 * int(np.ceil(0.5 * x - 1e-6)))

        n = [even(x) for x in n]
        lay = dataclasses.replace(
            lay,
            n_P=even(0.5 * (len(lay.u["P"]) - 1)),
            n_in=even(0.5 * (len(lay.u["in"]) - 1)),
            n_out=even(0.5 * (len(lay.u["out"]) - 1)),
            n_O=max(3, round(tune.o_coarse_factor * t_O / lay.H_coarse)),
        )
    lay = dataclasses.replace(lay, **(counts or {"n_wall": tuple(n)}))
    if line is None:
        plane = mesher.plane(machine, i_row, lay, cmap, wall, density)
    else:
        even_s = np.linspace(0.0, wall[1][-1], tune.n_wall)
        even = np.interp(even_s / even_s[-1], s / s[-1], density)
        plane = mesher.plane(machine, i_row, lay, cmap, wall, even)
        plane["wall"], plane["sigma_LE"] = line, s_LE / s[-1]
    # The cells wanted along the blade, counted from the middle of its trailing
    # edge: the places the nodes would take, spaced as asked, are a step apart
    n = np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(s))
    S = s[-1] if line is None else ember.util.arc_length(line)
    plane["wanted"] = (s * S / s[-1], np.concatenate(([0.0], n)))
    plane["chord"] = _true_chord(blade, spf)
    return mesher, lay, plane


class Smoother:
    """Elliptic sweeps of one plane, and how far it is from settled."""

    def __init__(
        self,
        mesher,
        lay,
        plane,
        extras=(),
        slide=1.0,
        relax=0.8,
        spacing=None,
        spacing_mid=None,
        like=None,
        same=None,
        even=(0.0, 0.0, 8),
        thick=None,
    ):
        tune = mesher.tune
        # How the blocks join, found from nodes that coincide, which a badly
        # folded grid can have more of than it should: from plane `like`
        # instead, of the same counts, if given
        # All of it the same as that of smoother `same`, if given, of as many
        # cells: a tenth of a second not to find again
        if same:
            self.topo = same.topo
        else:
            self.topo = _plane_topology((like or plane)["xy"], lay.pitch)
            mesher._sweep_operators(self.topo, lay.corners)
        topo = self.topo
        self.X = topo.gather(plane["xy"])
        self.slide, self.relax = slide, relax
        self.plane, self.spacing = plane, spacing
        self.even = even
        self.spacing_mid = spacing if spacing_mid is None else spacing_mid
        if spacing is not None:
            self.slide = 0.0
        P = np.asarray(plane["xy"][1], dtype=float)
        # A length to measure moves by: the passage block's usual cell
        self.h = float(np.median(np.linalg.norm(np.diff(P, axis=0), axis=-1)))
        self.n_done = 0
        self.pairs = None
        none = np.zeros(0, dtype=int)
        self.corner = (none, none, np.zeros(0), np.zeros(0))
        pitch = topo.pitch
        if "corner" in extras:
            cp = topo.sweep_corner
            self.corner = (cp["node"], cp["corner"], cp["shift"] * pitch, cp["f"])
        self.orth = tune.orth if "orth" in extras else 0.0
        self.lines = {}
        self.gid, self.shift = topo.gid[0], topo.shift[0] * pitch
        if same:
            self.stars = same.stars
        else:
            self.stars = self._stars(int(even[2])) if any(even[:2]) else []
        self.thick, self.n_fine, self.d_wall = thick, None, lay.d_wall
        self.outside = same.outside if same else self._outside()
        self.line = plane["wall"]
        self.d_line = lay.d_wall / plane["cmap"].xr_from_mp(self.line[:-1, 0])[:, 1]
        self.s_line = ember.util.cum_arc_length(self.line)
        s_ref = plane["s_loop"]
        self.floor = np.concatenate(
            ([0.0], np.cumsum(mesher.tune.min_gap * np.diff(s_ref) * self.s_line[-1]))
        )
        if spacing is not None:
            # The least gaps are for where the nodes started, not where the
            # blade has turned to under them
            self.floor = np.zeros_like(self.floor)
        tree = KDTree(np.asarray(self.line[:-1], dtype=DTYPE))
        self.tree = tree
        self.reseed()

        if "ease" in extras:
            w0 = topo._values(self.X, self.gid[:, 0], topo.shift[0][:, 0])
            self.slide = slide * mesher._slide_factors(
                plane, self.line, self.s_line, tree, w0
            )
        if "taper" in extras:
            K = self.gid.shape[1] - 1
            end = K + 1 if "floor" in extras else K
            k = np.arange(2, end)
            self.lines["orth_lines"] = (
                self.gid[:, 2:end],
                self.shift[:, 2:end],
                (1.0 - (k - 1) / (K - 1)) ** tune.orth_taper,
            )
            if "floor" in extras:
                self.lines.update(mesher._O_floors(topo, self.X))

    def reseed(self):
        """Find the samples of the blade's outline nearest its nodes and those
        outside them, which the sweeps step on from."""
        self.seg = tuple(
            self.tree.query(np.asarray(self.wall_points(k), dtype=DTYPE))[1]
            for k in (0, 1)
        )

    def polished(self, mesher, keep=False):
        """Worst corner [deg] and count of poor cells once the mesher's coarse
        polish has been over it, `X` left as it is unless `keep`."""
        tune, topo = mesher.tune, self.topo
        hold = self.gid[:, : tune.hold_coarse + 1].ravel()
        xy = topo.scatter(self.X)
        d = mesher._polish_shift(topo, hold, xy, tune.polish_coarse_rings)
        A = [_cell_angles(np.asarray(B, float)) for B in topo.scatter(self.X + d)]
        if keep:
            self.X = (self.X + d).astype(self.X.dtype)
        return min(float(a.min()) for a in A), sum(int((a < POOR).sum()) for a in A)

    def wall_points(self, k=0):
        """The nodes `k` lines off the blade, round it, (n, 2)."""
        return self.topo._values(
            np.asarray(self.X, float), self.gid[:, k], self.topo.shift[0][:, k]
        )

    def places_round(self):
        """Where the blade nodes lie round it, as arc lengths rising past the
        start."""
        S = self.s_line[-1]
        s0 = np.unwrap(_wall_arc(self.plane, self.wall_points()), period=S)
        s0[-1] = s0[0] + S
        return s0

    def arcs(self):
        """Where the blade nodes lie round it, and the feet of the
        perpendiculars from the nodes outside them, as arc lengths rising
        past the start."""
        S, s0 = self.s_line[-1], self.places_round()
        s1 = _wall_arc(self.plane, self.wall_points(1))
        return s0, s0 + (s1 - s0 + 0.5 * S) % S - 0.5 * S

    def wanted(self, s):
        """Cells wanted between the start of the blade and arc lengths `s`."""
        s_w, n_w = self.plane["wanted"]
        turn = np.floor(s / s_w[-1])
        return np.interp(s - turn * s_w[-1], s_w, n_w) + turn * n_w[-1]

    def _stars(self, rings):
        """The nodes round each corner of the O block, where five lines meet,
        within `rings` of it: their numbers and pitch shifts, the two lines
        either side of each, by order round the corner, and how near each is
        to the second; and how much of the corner's own move each takes, all
        next to it and none past the last ring."""
        topo, stars = self.topo, []
        fixed = np.zeros(topo.n_node, dtype=bool)
        fixed[topo.fixed] = True
        fixed[topo.slide] = True
        fixed[self.gid[:, 0]] = True
        for c in topo.irregular:
            lines, node, shift, pair, part, ring = {}, [], [], [], [], []
            for g, sh in zip(topo.gid, topo.shift):
                ni, nk = g.shape
                for i, k in np.argwhere(g == c):
                    for di, dk in itertools.product((1, -1), (1, -1)):
                        mi = (ni - 1 - i if di > 0 else i) // 2
                        mk = (nk - 1 - k if dk > 0 else k) // 2
                        mi, mk = min(rings, mi), min(rings, mk)
                        if mi < 1 or mk < 1:
                            continue
                        rel = sh - sh[i, k]
                        ends = [
                            (int(g[i + di, k]), int(rel[i + di, k])),
                            (int(g[i, k + dk]), int(rel[i, k + dk])),
                        ]
                        both = [lines.setdefault(e, len(lines)) for e in ends]
                        for a, b in itertools.product(range(mi + 1), range(mk + 1)):
                            if a + b == 0:
                                continue
                            ii, kk = i + di * a, k + dk * b
                            node.append(g[ii, kk])
                            shift.append(rel[ii, kk])
                            pair.append(both)
                            part.append(b / (a + b))
                            # Faded by the rings there are each way here
                            ring.append(max((a - 1) / mi, (b - 1) / mk, 0.0))
            # A node on a line is in the blocks either side: once only
            _, first = np.unique(node, return_index=True)
            node = np.array(node)[first]
            keep = ~fixed[node]
            first = first[keep]
            fade = 0.5 * (1.0 + np.cos(np.pi * np.array(ring)[first]))
            stars.append(
                {
                    "corner": int(c),
                    "lines": list(lines),
                    "node": node[keep],
                    "shift": np.array(shift)[first] * topo.pitch,
                    "pair": np.array(pair)[first],
                    "part": np.array(part)[first],
                    "fade": fade,
                }
            )
        return stars

    def _outside(self):
        """For each node of the O block's outer face, the node next out from it
        in the block beyond and what brings it beside in `y`, two at a corner,
        in two blocks, one twice elsewhere."""
        n, K = len(self.gid) - 1, self.gid.shape[1] - 1
        out = [[] for _ in range(n)]
        where = {int(node): i for i, node in enumerate(self.gid[:n, K])}
        here = self.shift[:n, K]
        pitch = self.topo.pitch
        for g, sh in zip(self.topo.gid[1:6], self.topo.shift[1:6]):
            for edge, inner, far in (
                (g[0], g[1], (sh[0], sh[1])),
                (g[-1], g[-2], (sh[-1], sh[-2])),
                (g[:, 0], g[:, 1], (sh[:, 0], sh[:, 1])),
                (g[:, -1], g[:, -2], (sh[:, -1], sh[:, -2])),
            ):
                hits = [where.get(int(node)) for node in edge]
                # An edge on the face, not one that only starts from it
                if sum(h is not None for h in hits) < 2:
                    continue
                for h, node, a, b in zip(hits, inner, *far):
                    if h is not None:
                        out[h].append((int(node), (b - a) * pitch + here[h]))
        two = [(o[0], o[-1]) for o in out]
        return (
            np.array([[a[0], b[0]] for a, b in two]),
            np.array([[a[1], b[1]] for a, b in two]),
        )

    def lengths(self):
        """The length of each line across the O block, and the length that
        `self.n_fine` cells growing at one rate from the wall cell to the cell
        next out, as refined, would fill: `rate` from each to the next."""
        n, K = len(self.gid) - 1, self.gid.shape[1] - 1
        P = np.stack([self.wall_points(k)[:n] for k in range(K + 1)], axis=1)
        L = np.linalg.norm(np.diff(P, axis=1), axis=-1).sum(1)
        node, dy = self.outside
        Q = np.asarray(self.X, float)[node]
        Q[..., 1] += dy
        h = 0.5 * np.linalg.norm(Q - P[:, None, K], axis=-1).mean(1)
        r = self.plane["cmap"].xr_from_mp(P[:, 0, 0])[:, 1]
        d = self.d_wall / r
        h = np.maximum(h, 1.02 * d)
        if self.n_fine is None:
            m = np.log(np.median(h / d)) / np.log(self.thick[1])
            self.n_fine = 4 * max(2, int(np.ceil(m / 4 - 0.25)))
        rate = (h / d) ** (1.0 / self.n_fine)
        return L, (h - d) / (rate - 1.0), rate, P

    def sweep(self, n, each=5):
        """Sweep `n` times, with `spacing` moving the blade nodes, with `even`
        the grid round the corners and with `thick` pulling on the lines across
        the O block, every `each`; return how far each node moved. With `pairs`,
        blade nodes are drawn level with those they face, too.

        Blade nodes balance a pull to the foot of the perpendicular from the
        node outside each, which squares the grid to the blade, with one to
        gaps all the same multiple of the cell wanted where they are. No node
        is tied to a place: they draw together wherever the edges are. See
        :func:`ember.elliptic.settle_sweeps`.
        """
        if self.spacing is None:
            return self._sweep(n)
        S = self.s_line[-1]
        stars = None
        if self.stars:
            cat = {
                k: np.concatenate([star[k] for star in self.stars])
                for k in ("node", "shift", "pair", "part", "fade")
            }
            lines = np.array([star["lines"] for star in self.stars])
            stars = (
                np.cumsum([0] + [len(star["node"]) for star in self.stars]),
                [star["corner"] for star in self.stars],
                lines[..., 0],
                lines[..., 1] * self.topo.pitch,
                cat["node"],
                cat["shift"],
                cat["pair"],
                cat["part"],
                cat["fade"],
                self.even[0],
                self.even[1],
            )
        lines = None
        if self.thick is not None:
            if self.n_fine is None:
                self.lengths()
            gid, shift = self.gid[:-1], self.shift[:-1]
            lines = (gid, shift, *self.outside, self.d_line, self.n_fine, self.thick[0])
        X, *seg = ember.elliptic.settle_sweeps(
            self.X,
            *self._system(),
            (
                self.gid[:, 0],
                self.gid[:, 1],
                self.shift[:, 0],
                self.shift[:, 1],
                self.line,
                self.s_line,
                *self.seg,
            ),
            n,
            orth=self.orth,
            relax=self.relax,
            spacing=(
                *self.plane["wanted"],
                self.spacing,
                self.spacing_mid,
                EDGE * S,
                self.plane["sigma_LE"] * S,
            ),
            stars=stars,
            every=each,
            lines=lines,
            pairs=self.pairs,
        )
        moved = np.linalg.norm(np.asarray(X, float) - np.asarray(self.X, float), axis=1)
        self.X, self.seg = X, tuple(seg)
        self.n_done += n
        return moved

    def _system(self):
        """The grid's equations, as the sweeps take them."""
        topo = self.topo
        W_irr, c_irr = topo.sweep_irr
        W_sl, c_sl = topo.sweep_slide
        return (
            topo.stencil_g,
            topo.stencil_s,
            topo.pitch,
            (topo.irregular, W_irr.indptr, W_irr.indices, W_irr.data, c_irr),
            (topo.slide, W_sl.indptr, W_sl.indices, W_sl.data, c_sl),
            self.corner,
        )

    def _sweep(self, n):
        """Sweep `n` times with no moves between."""
        gid, shift = self.gid, self.shift
        X, *seg = ember.elliptic.winslow_sweeps(
            self.X,
            *self._system(),
            (
                gid[:, 0],
                gid[:, 1],
                shift[:, 0],
                shift[:, 1],
                self.line,
                self.s_line,
                self.floor,
                *self.seg,
            ),
            n,
            self.orth,
            self.slide,
            relax=self.relax,
            **self.lines,
        )
        moved = np.linalg.norm(np.asarray(X, float) - np.asarray(self.X, float), axis=1)
        self.X, self.seg = X, tuple(seg)
        self.n_done += n
        return moved

    def settle(
        self, start=300, chunk=50, depth=10, tol=1e-4, stall=20, floor=1e-3, n_max=20000
    ):
        """Sweep until no node moves by more than `tol` of a cell a sweep,
        returning "settled"; or until the moves, under `floor`, have not
        shrunk for `stall` steps, "stalled", a few nodes then kept moving by
        round-off, not the grid; or, "not settled", for `n_max` sweeps.

        Plain sweeps leave a smooth error that takes tens of thousands to
        die away. Here `chunk` of them at a time are one step of a fixed
        point iteration, sped up by Anderson mixing over the last `depth`
        steps: the next start is the mix of them whose moves cancel best. A
        mixed start is held to within a cell or so of the swept one, and the
        memory dropped if the moves grow. Blade nodes are mixed by their arc
        lengths round it: mixed by their coordinates they leave the blade where
        it is tightly curved, and are put back somewhere else each time, which
        keeps the trailing edge from ever settling.
        """
        self.sweep(start)
        G, F, best = [], [], np.inf
        least, since = np.inf, 0
        while self.n_done < n_max:
            x = self._state()
            self.sweep(chunk)
            g = self._state(x)
            f = g - x
            move = np.abs(f).max() / self.h / chunk
            if move < tol:
                return "settled"
            since = 0 if move < 0.9 * least else since + 1
            least = min(least, move)
            if since >= stall and least < floor:
                return "stalled"
            if move > 2.0 * best:
                G, F, best = [], [], np.inf
            best = min(best, move)
            G, F = [*G, g][-depth - 1 :], [*F, f][-depth - 1 :]
            if len(G) < 2:
                continue
            dG, dF = np.diff(G, axis=0).T, np.diff(F, axis=0).T
            step = -dG @ np.linalg.lstsq(dF, f, rcond=1e-8)[0]
            step *= min(1.0, 1.5 * self.h / max(np.abs(step).max(), 1e-300))
            self._set_state(g + step)
        return "not settled"

    def _state(self, near=None):
        """The grid as one vector, the blade nodes by arc length, on the turn
        nearest those of state `near`."""
        X = np.array(self.X, dtype=float)
        wall = self.gid[:-1, 0]
        s, S = self.places_round()[:-1], self.s_line[-1]
        if near is not None:
            s = s - np.round((s - near.reshape(-1, 2)[wall, 0]) / S) * S
        X[wall, 0], X[wall, 1] = s, 0.0
        return X.ravel()

    def _set_state(self, v):
        """Put the grid where state `v` has it."""
        X = v.reshape(-1, 2).copy()
        wall = self.gid[:-1, 0]
        P = _at_arc(self.line, X[wall, 0] % self.s_line[-1])
        X[wall] = P - np.stack((np.zeros(len(wall)), self.shift[:-1, 0]), axis=-1)
        self.X = X.astype(self.X.dtype)

    def quality(self):
        """Worst corner [deg], the block it is in, and the share of cells poor."""
        A = [_cell_angles(np.asarray(B, float)) for B in self.topo.scatter(self.X)]
        i = int(np.argmin([a.min() for a in A]))
        bad = np.mean(np.concatenate([a.ravel() for a in A]) < POOR)
        return float(A[i].min()), LABELS[i], float(bad)

    def wall_gaps(self):
        """Least and greatest gap between blade nodes, over their mean, and the
        greatest ratio of one to the next."""
        P = self.topo._values(
            np.asarray(self.X, float), self.gid[:, 0], self.topo.shift[0][:, 0]
        )
        g = np.linalg.norm(np.diff(P, axis=0), axis=-1)
        ratio = np.maximum(g / np.roll(g, 1), np.roll(g, 1) / g)
        return tuple(
            float(x) for x in (g.min() / g.mean(), g.max() / g.mean(), ratio.max())
        )


def _midway(X):
    """Half way between each of evenly spaced nodes `X` (n, ...) and the next, by the
    monotone cubic through them, as :class:`scipy.interpolate.PchipInterpolator`."""
    m = np.diff(X, axis=0)
    a, b = m[:-1], m[1:]
    same = a * b > 0.0
    d = np.zeros_like(X)
    d[1:-1] = np.where(same, 2.0 * a * b / np.where(same, a + b, 1.0), 0.0)
    for i, (p, q) in ((0, (m[0], m[1])), (-1, (m[-1], m[-2]))):
        end = 0.5 * (3.0 * p - q)
        end = np.where(np.sign(end) != np.sign(p), 0.0, end)
        over = (np.sign(p) != np.sign(q)) & (np.abs(end) > 3.0 * np.abs(p))
        d[i] = np.where(over, 3.0 * p, end)
    return 0.5 * (X[1:] + X[:-1]) + 0.125 * (d[:-1] - d[1:])


def _split(X, breaks=None, axis=0):
    """Nodes `X` with another between each along `axis`, by a monotone cubic
    through the node numbers, in pieces between `breaks`."""
    X = np.moveaxis(X, axis, 0)
    ends = [0, *(breaks or []), len(X) - 1]
    out = [X[:1]]
    for a, b in itertools.pairwise(ends):
        if b > a:
            half = X[a : b + 1]
            mid = _midway(half) if b - a > 1 else half[:1] + 0.5 * (half[1:] - half[:1])
            both = np.empty((2 * (b - a), *X.shape[1:]))
            both[::2], both[1::2] = mid, half[1:]
            out.append(both)
    return np.moveaxis(np.concatenate(out), 0, axis)


LEVEL = 1.01
"""Growth of cells off the blade where a line has no need of more: they only
ever grow."""


THINNEST = 0.5
"""How thin the wall cell may be for a short line across the O block to meet the
cell beyond it, over the one wanted."""


def _line_cells(L, d, beyond, m):
    """Return `m` cells along each line off the blade of lengths `L`, (n, m),
    every one longer than the last, the last just as long as the cell `beyond`
    its end.

    A line too short to grow steadily from the wall cell `d` to that starts from
    a thinner cell, and grows steadily from it; down to :data:`THINNEST` of `d`,
    and then its last cell is what is shorter. One too long grows from `d` as
    fast as it must to reach that size and then keeps it, the least that its
    fastest growth can be. One longer than `m` of its last cell keeps the first
    and grows past the last, or if that first is over `d`, has them all scaled up.

    Each way meets the next where one gives over to it, or of two lines side by
    side that are nearly alike one would be spaced unlike the other.
    """
    up = np.arange(m)
    last = beyond
    steady = np.maximum(last / d, LEVEL**m) ** (1.0 / (m - 1))
    long = (d[:, None] * steady[:, None] ** up).sum(1) < L

    def at_rate(r):
        back = last[:, None] * r[:, None] ** (up - m + 1.0)
        grown = d[:, None] * r[:, None] ** up
        level = last[:, None] * LEVEL ** (up - m + 1.0)
        return np.where(long[:, None], np.minimum(grown, level), back)

    lo = np.where(long, np.log(steady), np.log(LEVEL))
    hi = np.full(len(L), np.log(20.0))
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        total = at_rate(np.exp(mid)).sum(1)
        # Faster is longer for a long line and shorter for a short one
        more = np.where(long, total < L, total > L)
        lo, hi = np.where(more, mid, lo), np.where(more, hi, mid)
    out = at_rate(np.exp(0.5 * (lo + hi)))
    level = last * LEVEL ** (1.0 - m)
    over = (out.sum(1) < L * (1.0 - 1e-9)) & (level < d)
    thin = over | (~long & (out[:, 0] < THINNEST * d))
    if thin.any():
        first = np.maximum(np.where(over, level, 0.0), THINNEST * d)[thin]
        lo, hi = np.full(len(first), np.log(LEVEL)), np.full(len(first), np.log(20.0))
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            less = (first[:, None] * np.exp(mid)[:, None] ** up).sum(1) < L[thin]
            lo, hi = np.where(less, mid, lo), np.where(less, hi, mid)
        out[thin] = first[:, None] * np.exp(0.5 * (lo + hi))[:, None] ** up
    return out * (L / out.sum(1))[:, None]


def _even_lines(cell):
    """The cells `cell` along the lines off the blade, (n, m), as fractions of
    each line evened over its neighbours, a Gaussian one line wide. The last line
    is the first again. Cells each longer than the last still are."""
    L = cell.sum(1)[:, None]
    part = scipy.ndimage.gaussian_filter1d((cell / L)[:-1], 1.0, axis=0, mode="wrap")
    return np.concatenate((part, part[:1])) * L


def refine(smoother, lay, growth=1.3, across=None):
    """Return the blocks of the settled grid refined: every cell split in two
    each way, the blade nodes put back on the blade, and the lines across the O
    block then spaced from the wall cell at the blade to the cell beyond its outer
    face. Also how many times its last cell the next one out is, the most that
    neighbouring cells differ along each line, and its first cell over the wall
    cell wanted."""
    B = [np.asarray(b, float) for b in smoother.topo.scatter(smoother.X)][:6]
    O, rest = B[0], [_split(_split(b), axis=1) for b in B[1:]]
    # Round the O block in pieces between its corners, as the blocks outside it
    # are, starting from one so the cut is inside a piece
    n = len(O) - 1
    i3, i4, i1, i2 = lay.i_corners_coarse()
    O = np.concatenate((O[i3:-1], O[: i3 + 1]))
    O = _split(O, [i4 - i3, i1 - i3, i2 - i3])
    O = np.concatenate((O[2 * (n - i3) : -1], O[: 2 * (n - i3) + 1]))
    # On the blade, at arc lengths between those of the nodes either side
    s = smoother.places_round()
    S, pad = smoother.s_line[-1], 4
    wide = np.concatenate((s[-1 - pad : -1] - S, s, s[1 : 1 + pad] + S))
    s = PchipInterpolator(np.arange(len(wide)) - pad, wide)(np.arange(2 * n + 1) / 2)
    off = _at_arc(smoother.line, s % S) - O[:, 0]
    K = O.shape[1] - 1
    O = O + off[:, None] * (1.0 - np.arange(K + 1) / K)[None, :, None]

    k = np.linspace(0.0, K, 16 * K + 1)
    fine = PchipInterpolator(np.arange(K + 1), O, axis=1)(k)
    arc = np.zeros(fine.shape[:2])
    arc[:, 1:] = np.cumsum(np.linalg.norm(np.diff(fine, axis=1), axis=-1), axis=1)
    L = arc[:, -1]
    r = smoother.plane["cmap"].xr_from_mp(fine[:, 0, 0])[:, 1]
    d = lay.d_wall / r
    split = dataclasses.replace(lay, nf_wall=tuple(2 * x for x in lay.n_wall))
    beyond = _beyond_O([O, *rest], split)

    some = (across,) if across else range(12, 41, 4)
    tries = [_even_lines(_line_cells(L, d, beyond, m)) for m in some]
    # As few cells as keep all but a twentieth of the lines to `growth`, or if
    # none do, as keep them lowest
    worst = [np.percentile(np.exp(np.diff(np.log(c))).max(1), 95) for c in tries]
    good = [q for q, w in enumerate(worst) if w <= growth]
    cell = tries[good[0] if good else int(np.argmin(worst))]
    m = cell.shape[1]
    at = np.concatenate((np.zeros((len(L), 1)), np.cumsum(cell, axis=1)), axis=1)
    at *= (L / at[:, -1])[:, None]
    new = np.empty((len(L), m + 1, 2))
    for i in range(len(L)):
        # Both coordinates at once
        new[i] = (
            np.interp(at[i], arc[i], fine[i] @ (1.0, 1j)).view(float).reshape(-1, 2)
        )
    g = np.diff(np.log(cell), axis=1).max(1)
    assert (np.diff(cell, axis=1) > 0.0).all()
    return [new, *rest], beyond / cell[:, -1], np.exp(g), cell[:, 0] / d


def steps(X, axis):
    """Most any cell of block `X` differs along `axis` from the next."""
    d = np.linalg.norm(np.diff(X, axis=axis), axis=-1)
    d = np.moveaxis(d, axis, 0)
    return float(np.maximum(d[1:] / d[:-1], d[:-1] / d[1:]).max())


def blade_quality(smoother):
    """How the blade's own nodes have come out.

    `size_LE`, `size_TE` and `size_max`: the gap at either edge, and the most
    anywhere, over the cell wanted there, as a multiple of the same for a
    ring spaced just as wanted. `ratio`: the most from one gap to the next.
    `off`: the most any line leans from the blade's normal at its foot [deg],
    at the wall, a quarter and half way across the O block; `off95`, all but
    the worst 5% of lines.
    """
    s0, _ = smoother.arcs()
    gaps = np.diff(s0)
    c = np.diff(smoother.wanted(s0))
    c = c / c.mean()
    S = smoother.s_line[-1]
    mid = (0.5 * (s0[1:] + s0[:-1])) % S

    def at(x):
        return float(c[np.argmin(np.abs((mid - x + 0.5 * S) % S - 0.5 * S))])

    ratio = np.maximum(gaps / np.roll(gaps, 1), np.roll(gaps, 1) / gaps)
    d = 1e-3 * S
    t = _at_arc(smoother.line, (s0 + d) % S) - _at_arc(smoother.line, (s0 - d) % S)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    K = smoother.gid.shape[1] - 1
    off, height = [], []
    nrm = np.stack((-t[:, 1], t[:, 0]), axis=1)
    for k in range(K):
        out = smoother.wall_points(k + 1) - smoother.wall_points()
        height.append(np.abs(np.sum(out * nrm, 1)) / smoother.plane["chord"])
        e = smoother.wall_points(k + 1) - smoother.wall_points(k)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        off.append(np.degrees(np.arcsin(np.clip(np.abs((e * t).sum(1)), 0.0, 1.0))))
    # Each line's lean where it passes 2% of chord off the blade
    k2 = np.minimum((np.array(height) < 0.02).sum(0), K - 1)
    lean = np.array(off)[k2, np.arange(len(k2))]
    off = [off[0], off[K // 4], off[K // 2]]
    outer = np.linalg.norm(np.diff(smoother.wall_points(K), axis=0), axis=1)
    thick = np.linalg.norm(smoother.wall_points(K) - smoother.wall_points(), axis=1)
    return {
        "ratio_outer": float(
            np.maximum(outer / np.roll(outer, 1), np.roll(outer, 1) / outer).max()
        ),
        "thick": [
            float(x) / smoother.plane["chord"]
            for x in np.percentile(thick, (0, 50, 100))
        ],
        "n_O": K,
        "lean": [float(np.percentile(lean, 95)), float(lean.max())],
        "poor_lean": float(np.mean(lean > 20.0)),
        "size_LE": at(smoother.plane["sigma_LE"] * S),
        "size_TE": at(0.0),
        "size_max": float(c.max()),
        "ratio": float(ratio.max()),
        "off": [float(x.max()) for x in off],
        "off95": [float(np.percentile(x, 95)) for x in off],
    }


def edge_turn(smoother):
    """Most the blade turns from one coarse cell to the next [deg]: round the
    leading and trailing edges, how well the nodes there resolve them."""
    P = smoother.topo._values(
        np.asarray(smoother.X, float),
        smoother.gid[:, 0],
        smoother.topo.shift[0][:, 0],
    )
    d = np.diff(P, axis=0)
    a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    return float(np.degrees(np.abs(np.diff(a)).max()))


def history(smoother, n_total, n_out=12):
    """Sweep on to `n_total`, printing the quality as it goes."""
    marks = np.unique(np.geomspace(100, n_total, n_out).astype(int))
    done = 0
    for m in marks:
        smoother.sweep(m - done - 1) if m - done > 1 else None
        moved = smoother.sweep(1)
        done = m
        wall = moved[smoother.gid[:, 0]].max() / smoother.h
        q, b, bad = smoother.quality()
        lo, hi, _ = smoother.wall_gaps()
        print(
            f"  {done:7d} sweeps: worst {q:5.1f} {b:4s} poor {100 * bad:5.2f}%  "
            f"per sweep: blade {wall:.1e} all {moved.max() / smoother.h:.1e} cells  "
            f"blade gaps {lo:.2f}-{hi:.2f} of mean",
            flush=True,
        )


def load(name):
    """The config dict of case `name`, of the sweep or the bench, or at the
    path it gives."""
    sys.path.insert(0, str(HERE))
    import ohp_mesh
    import ohp_sweep

    if name in ohp_mesh.CASES:
        return ohp_mesh.CASES[name]()
    for path in (Path(name), HERE.parent / "ohp_sweep" / name / "config.yaml"):
        if path.is_file():
            return yaml.safe_load(path.read_text())
    return ohp_sweep.cases(16, 0)[name]["doc"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--spf", type=float, nargs="+", default=[0.02, 0.5, 0.98])
    parser.add_argument("-n", type=int, help="this many plain sweeps, not settled")
    parser.add_argument("--history", action="store_true", help="show `-n` as it goes")
    parser.add_argument("--json", type=Path, help="directory to write results to")
    parser.add_argument(
        "--spacing", type=float, help="pull to the cells wanted along the blade"
    )
    parser.add_argument("--spacing-mid", type=float, help="the same, mid-blade")
    parser.add_argument(
        "--even",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 8),
        help="even the angles, the lengths, over this many rings, round corners",
    )
    parser.add_argument(
        "--thick",
        type=float,
        nargs=2,
        help="pull the O block's lines this much to lengths for this growth",
    )
    parser.add_argument("--extras", nargs="*", default=[], choices=EXTRAS)
    parser.add_argument(
        "--mesh",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="mesher setting",
    )
    parser.add_argument(
        "--counts", choices=("max", "mid"), help="the same counts at every span"
    )
    parser.add_argument(
        "--corners", choices=("mid", "ends", "mean"), help="the same at every span"
    )
    parser.add_argument("--slide", type=float, default=1.0)
    parser.add_argument("--relax", type=float, default=0.8)
    parser.add_argument("--configs", type=Path, help="directory of NAME/config.yaml")
    parser.add_argument(
        "--half", action="store_true", help="half the refined cells each way"
    )
    parser.add_argument(
        "--polish", action="store_true", help="polish it before it is refined"
    )
    parser.add_argument("--across", type=int, help="this many cells across the O block")
    parser.add_argument("--growth", type=float, default=1.3, help="off the blade")
    parser.add_argument("--refine", action="store_true", help="refine it after")
    args = parser.parse_args()
    global HALF  # noqa: PLW0603
    HALF = args.half
    warnings.simplefilter("ignore", RuntimeWarning)
    for name in args.cases:
        if args.configs:
            doc = yaml.safe_load((args.configs / name / "config.yaml").read_text())
        else:
            doc = load(name)
        for item in args.mesh:
            key, _, value = item.partition("=")
            set_option(doc["mesh"], key, yaml.safe_load(value))
        config = Config.from_dict(doc)
        machine = config.design()
        for i_row in range(len(machine.rows)):
            label = Path(name).stem
            if len(machine.rows) > 1:
                label += f"_row{i_row}"
            corners = counts = None
            if args.corners:
                corners = shared_corners(machine, config.mesh, i_row, args.corners)
            if args.counts:
                counts = shared_counts(
                    machine, config.mesh, i_row, args.counts, corners
                )
            like = None
            if counts:
                like = section(machine, config.mesh, i_row, 0.5, counts, corners)[2]
            for spf in args.spf:
                t = time.perf_counter()
                mesher, lay, plane = section(
                    machine, config.mesh, i_row, spf, counts, corners
                )
                s = Smoother(
                    mesher,
                    lay,
                    plane,
                    args.extras,
                    args.slide,
                    args.relax,
                    args.spacing,
                    args.spacing_mid,
                    like,
                    args.even,
                    args.thick,
                )
                settled = None
                turn = edge_turn(s)
                if args.history:
                    history(s, args.n or 50000)
                elif args.n:
                    s.sweep(args.n)
                else:
                    settled = s.settle()
                # The last move of the blade nodes left the lines off it unsquared
                s._sweep(1)
                worst, block, poor = s.quality()
                polished, n_poor = s.polished(mesher, args.polish)
                fine = None
                if args.refine:
                    F, out, g, wall = refine(s, lay, args.growth, args.across)
                    A = [_cell_angles(b) for b in F]
                    w = int(np.argmin([a.min() for a in A]))
                    gap = np.linalg.norm(np.diff(F[0][:, 0], axis=0), axis=-1)
                    way = np.diff(F[0][:, 0], axis=0)
                    way = np.unwrap(np.arctan2(way[:, 1], way[:, 0]))
                    S = s.s_line[-1]
                    at = (s.arcs()[0][0] + np.cumsum(gap)) / S
                    LE = int(
                        np.argmin(np.abs((at - plane["sigma_LE"] + 0.5) % 1 - 0.5))
                    )
                    fine = {
                        "worst": float(A[w].min()),
                        "block": LABELS[w],
                        "poor": int(sum((a < POOR).sum() for a in A)),
                        "wall_step": steps(F[0][:, :1], 0),
                        "step": max(
                            steps(F[0], 0),
                            *(steps(b, ax) for b in F[1:] for ax in (0, 1)),
                        ),
                        "grow": [float(x) for x in (g.min(), np.median(g), g.max())],
                        "beyond": [
                            float(x) for x in np.percentile(out, (0, 5, 50, 95, 100))
                        ],
                        "LE": float(gap[LE] / plane["chord"]),
                        "TE": float(gap.min() / plane["chord"]),
                        "largest": float(gap.max() / plane["chord"]),
                        "turn": float(np.degrees(np.abs(np.diff(way)).max())),
                        "wall": [
                            float(x) for x in np.percentile(wall, (0, 5, 50, 95, 100))
                        ],
                        "over": float(np.mean(np.maximum(g, 1 / g) > 1.3)),
                        "grow95": float(np.percentile(np.maximum(g, 1 / g), 95)),
                        "shapes": [[q - 1 for q in b.shape[:2]] for b in F],
                    }
                result = {
                    "case": label,
                    "spf": spf,
                    "worst": worst,
                    "block": block,
                    "poor": poor,
                    "polished": polished,
                    "fine": fine,
                    "n_poor": n_poor,
                    "settled": settled,
                    "n_sweep": s.n_done,
                    "time": time.perf_counter() - t,
                    "gaps": s.wall_gaps(),
                    **blade_quality(s),
                    # Blade nodes from the leading edge, and corners, in chords
                    "from_LE": (
                        (s.arcs()[0] - plane["sigma_LE"] * s.s_line[-1])
                        / plane["chord"]
                    ).tolist(),
                    "i_corners": [int(i) for i in lay.i_corners_coarse()],
                    "turn": (turn, edge_turn(s)),
                    "n_wall": lay.n_wall,
                    "corners": lay.corners,
                    "n_outline": len(s.line),
                }
                print(
                    f"{label:22s} spf {spf:.2f}: worst {worst:5.1f} deg in {block:4s} "
                    f"poor {100 * poor:5.2f}%  polished {polished:5.1f}, "
                    f"{n_poor} cells poor  {s.n_done} sweeps"
                    f"{f' ({settled})' if settled else ''}, "
                    f"{result['time']:.1f} s",
                    flush=True,
                )
                if args.json:
                    args.json.mkdir(parents=True, exist_ok=True)
                    out = args.json / f"{label}_{spf:g}.json"
                    out.write_text(json.dumps(result, default=float) + "\n")


if __name__ == "__main__":
    main()
