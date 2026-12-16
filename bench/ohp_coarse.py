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
from pykdtree.kdtree import KDTree

from ohp_mesh import set_option

from turbigen.config import Config
from turbigen.ohpmesh import (
    DTYPE,
    LABELS,
    ConformalMap,
    _at_arc,
    _cell_angles,
    _chord,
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


def section(machine, mesher, i_row, spf, counts=None, corners=None):
    """Return the algebraic grid of row `i_row` at `spf`, and its layout, its
    corners and its coarse counts its own unless given."""
    tune = dataclasses.replace(
        mesher.tune, corner_ref="spf", spf_corners=float(spf), tip_match=2
    )
    mesher = dataclasses.replace(mesher, tune=tune)
    blade = machine.rows[i_row].blade
    lay = mesher.layout(machine, i_row, mesher.wall_spacing(machine), np.array([spf]))
    cmap = ConformalMap(machine.annulus, spf, lay.m_in, lay.m_out)
    t_O = min(tune.t_O * lay.pitch, tune.t_O_chord * _true_chord(blade, spf))
    Hc = tune.coarse_factor * mesher.ds * _chord(blade, spf)
    lay = dataclasses.replace(lay, t_O=t_O, H_coarse=Hc)
    if corners is not None:
        lay = dataclasses.replace(lay, corners=corners)
    wall = mesher._wall(blade, cmap, t_O, lay.corners)
    density = mesher._wall_coarse_density(wall, lay)
    s = np.linspace(0.0, wall[1][-1], tune.n_wall)
    n = [max(1, round(_integral(s, density, a, b))) for a, b in _pairs(wall[1])]
    i3, _, i1, _ = lay.i_wall
    n[i3] = n[i1] = max(n[i3], n[i1], tune.n_side_min)
    lay = dataclasses.replace(lay, **(counts or {"n_wall": tuple(n)}))
    plane = mesher.plane(machine, i_row, lay, cmap, wall, density)
    # The cells wanted along the blade, counted from the middle of its trailing
    # edge: the places the nodes would take, spaced as asked, are a step apart
    n = np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(s))
    plane["wanted"] = (s, np.concatenate(([0.0], n)))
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
        even=(0.0, 0.0, 8),
    ):
        tune = mesher.tune
        # How the blocks join, found from nodes that coincide, which a badly
        # folded grid can have more of than it should: from plane `like`
        # instead, of the same counts, if given
        self.topo = _plane_topology((like or plane)["xy"], lay.pitch)
        topo = mesher._sweep_operators(self.topo, lay.corners)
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
        none = np.zeros(0, dtype=int)
        self.corner = (none, none, np.zeros(0), np.zeros(0))
        pitch = topo.pitch
        if "corner" in extras:
            cp = topo.sweep_corner
            self.corner = (cp["node"], cp["corner"], cp["shift"] * pitch, cp["f"])
        self.orth = tune.orth if "orth" in extras else 0.0
        self.lines = {}
        self.gid, self.shift = topo.gid[0], topo.shift[0] * pitch
        self.stars = self._stars(int(even[2])) if any(even[:2]) else []
        self.line = plane["wall"]
        self.s_line = ember.util.cum_arc_length(self.line)
        s_ref = plane["s_loop"]
        self.floor = np.concatenate(
            ([0.0], np.cumsum(mesher.tune.min_gap * np.diff(s_ref) * self.s_line[-1]))
        )
        tree = KDTree(np.asarray(self.line[:-1], dtype=DTYPE))
        self.seg = tuple(
            tree.query(
                np.asarray(
                    topo._values(self.X, self.gid[:, k], topo.shift[0][:, k]),
                    dtype=DTYPE,
                )
            )[1]
            for k in (0, 1)
        )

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

    def polished(self, mesher):
        """Worst corner [deg] and count of poor cells once the mesher's coarse
        polish has been over it, `X` left as it is."""
        tune, topo = mesher.tune, self.topo
        hold = self.gid[:, : tune.hold_coarse + 1].ravel()
        xy = topo.scatter(self.X)
        d = mesher._polish_shift(topo, hold, xy, tune.polish_coarse_rings)
        A = [_cell_angles(np.asarray(B, float)) for B in topo.scatter(self.X + d)]
        return min(float(a.min()) for a in A), sum(int((a < POOR).sum()) for a in A)

    def wall_points(self, k=0):
        """The nodes `k` lines off the blade, round it, (n, 2)."""
        return self.topo._values(
            np.asarray(self.X, float), self.gid[:, k], self.topo.shift[0][:, k]
        )

    def arcs(self):
        """Where the blade nodes lie round it, and the feet of the
        perpendiculars from the nodes outside them, as arc lengths rising
        past the start."""
        S = self.s_line[-1]
        s0 = np.unwrap(_wall_arc(self.plane, self.wall_points()), period=S)
        s0[-1] = s0[0] + S
        s1 = _wall_arc(self.plane, self.wall_points(1))
        return s0, s0 + (s1 - s0 + 0.5 * S) % S - 0.5 * S

    def wanted(self, s):
        """Cells wanted between the start of the blade and arc lengths `s`."""
        s_w, n_w = self.plane["wanted"]
        turn = np.floor(s / s_w[-1])
        return np.interp(s - turn * s_w[-1], s_w, n_w) + turn * n_w[-1]

    def space(self):
        """Move the blade nodes to balance two pulls: to the foot of the
        perpendicular from the node outside each, which squares the grid to
        the blade, and to gaps all the same multiple of the cell wanted where
        they are. No node is tied to a place: the nodes draw together wherever
        the edges are, and only the first pull sets which are there.

        Solved for the ring together, in cells wanted, `c`: the least of
        `sum (c - c_foot)^2 + spacing sum (gap - neighbour's gap)^2`, but for
        the second in differences of nodes, not gaps, so `spacing` is the
        square of the number of nodes over which unevenness is spread.
        """
        s0, s1 = self.arcs()
        n = len(s0) - 1
        s_w, n_w = self.plane["wanted"]
        total = n_w[-1]
        even = np.arange(n) * total / n
        foot = self.wanted(s1[:n]) - even
        # The pull on each gap, from `spacing` at the edges to `spacing_mid`
        # between them
        S = self.s_line[-1]
        mid = 0.5 * (s0[1:] + s0[:-1])
        edge = np.array([0.0, self.plane["sigma_LE"] * S])
        d = np.abs((mid[:, None] - edge + 0.5 * S) % S - 0.5 * S).min(1)
        w = self.spacing_mid + (self.spacing - self.spacing_mid) * np.exp(
            -((d / (EDGE * S)) ** 2)
        )
        A = np.diag(1.0 + w + np.roll(w, 1))
        i = np.arange(n)
        A[i, (i + 1) % n] -= w
        A[(i + 1) % n, i] -= w
        c = even + np.linalg.solve(A, foot)
        turn = np.floor(c / total)
        s = np.interp(c - turn * total, n_w, s_w)
        P = _at_arc(self.line, np.append(s, s[0]))
        X = np.array(self.X)
        X[self.gid[:, 0]] = P - np.stack((np.zeros(n + 1), self.shift[:, 0]), axis=-1)
        self.X = X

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

    def even_star(self, star):
        """Turn and stretch the grid round one corner towards five lines at
        even angles and as long as each other next to it, by the first two of
        `even` of the way, fading out over the rings."""
        X = np.array(self.X, dtype=float)
        c = X[star["corner"]]
        pitch = self.topo.pitch
        L = np.array([X[n] + [0.0, s * pitch] - c for n, s in star["lines"]])
        angle = np.arctan2(L[:, 1], L[:, 0])
        order = np.argsort(angle)
        m = len(order)
        want = np.empty(m)
        want[order] = 2.0 * np.pi * np.arange(m) / m
        turn = want - angle
        turn -= np.angle(np.exp(1j * turn).mean())
        turn = np.angle(np.exp(1j * turn))
        size = np.log(np.linalg.norm(L, axis=1))
        grow = size.mean() - size
        i, j = star["pair"].T
        w = star["part"]
        turn = star["fade"] * self.even[0] * ((1.0 - w) * turn[i] + w * turn[j])
        grow = star["fade"] * self.even[1] * ((1.0 - w) * grow[i] + w * grow[j])
        d = X[star["node"]] - c
        d[:, 1] += star["shift"]
        z = (d[:, 0] + 1j * d[:, 1]) * np.exp(grow + 1j * turn)
        X[star["node"]] = c + np.stack((z.real, z.imag - star["shift"]), axis=-1)
        self.X = X.astype(self.X.dtype)

    def sweep(self, n, each=5):
        """Sweep `n` times, with `spacing` moving the blade nodes every `each`;
        return how far each node moved."""
        if self.spacing is None:
            return self._sweep(n)
        X = np.array(self.X, dtype=float)
        while n > 0:
            # The last without `orth`, which puts the node outside on the
            # normal, its foot then wherever the blade node is already
            if min(n, each) > 1:
                self._sweep(min(n, each) - 1)
            orth, self.orth = self.orth, 0.0
            lines, self.lines = self.lines, {}
            self._sweep(1)
            self.orth, self.lines = orth, lines
            self.space()
            for star in self.stars:
                self.even_star(star)
            n -= each
        return np.linalg.norm(np.asarray(self.X, float) - X, axis=1)

    def _sweep(self, n):
        topo, gid, shift = self.topo, self.gid, self.shift
        W_irr, c_irr = topo.sweep_irr
        W_sl, c_sl = topo.sweep_slide
        X, *seg = ember.elliptic.winslow_sweeps(
            self.X,
            topo.stencil_g,
            topo.stencil_s,
            topo.pitch,
            (topo.irregular, W_irr.indptr, W_irr.indices, W_irr.data, c_irr),
            (topo.slide, W_sl.indptr, W_sl.indices, W_sl.data, c_sl),
            self.corner,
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
        s, S = self.arcs()[0][:-1], self.s_line[-1]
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
    args = parser.parse_args()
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
                polished, n_poor = s.polished(mesher)
                result = {
                    "case": label,
                    "spf": spf,
                    "worst": worst,
                    "block": block,
                    "poor": poor,
                    "polished": polished,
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
