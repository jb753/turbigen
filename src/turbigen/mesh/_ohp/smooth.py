"""Smoothing of the passage mesher's planes, coarse, all of a row's together.

A row is smoothed on a few sections of constant span fraction, each a grid of half
as many cells each way as it ends with. Every one starts from its algebraic grid.
Over and over, each is swept by :func:`ember._ohmesh.settle_sweeps`, which spaces the
nodes on the blade and evens the corners of the O block as it smooths, and is then
drawn a little of the way to the mean of those either side of it, until none moves:
:func:`settle`. The nodes of the planes between are put where curves up the span
through the smoothed ones have them, and every plane is split in two each way and its
O block spaced to the wall: :func:`refine`.
"""

import itertools
import logging
import os
from concurrent.futures import ThreadPoolExecutor

import ember._ohmesh
import ember.util
import numpy as np
from pykdtree.kdtree import KDTree

from turbigen.mesh._ohp.plane import (
    DTYPE,
    _at_arc,
    _beyond_O,
    _cell_angles,
    _plane_topology,
    _surfaces,
    _wall_arc,
)

# scipy is imported in the functions that use it, so that importing turbigen,
# as every command does, does not pay for it.

logger = logging.getLogger("turbigen")

SPACING, SPACING_MID = 3.0, 1.0
"""How hard the cells along the blade are held to the spacing wanted, by its edges and
between them, against one for squareness to the blade."""

LEAST = 0.5
"""The least a cell along the blade may be, over the one wanted. A trailing edge thin
against the wall cell is the nearest of the blade to a whole fan of nodes off it, and
squareness gathers as many on it: :data:`SPACING` has no more to say against a gap of
nothing than one a little short. Higher, and the grid is skewed to keep to it."""

EVEN, RINGS = 0.3, 4
"""How far, each time, the lines out of a corner of the O block are taken to even
angles and lengths, and over how many rings of nodes that fades."""

STRETCH = 0.1
"""How far, each time, the lines across the O block are taken to the length that cells
growing at one rate from the wall fill."""

GROWTH, LINES = 1.3, 80.0
"""Growth across the O block that so many per cent of the lines are kept to, by more
cells if need be. Not all of them: the few by its corners grow faster whatever the count,
and cells for their sake thicken the block, and crowd a tight passage."""

ACROSS = (8, 12, 16, 20, 24, 28, 32, 40, 48)
"""Cells across the O block to choose from."""

WALL = (0.8, 1.2)
"""Least and most the first cell off the blade may be, over the one wanted. The O block
is sized for the least, as a thicker one crowds the corners outside it, and lines with
room for more start from a longer cell."""

EDGE = 0.08
"""How far from the leading and trailing edges the blade's nodes are drawn to
the spacing wanted by the full pull, as a fraction of its perimeter."""
FIRST, CHUNK = 300, 50
"""Sweeps before anything is measured on the sections, and between one pull towards
each other and the next."""
TRIAL = 100
"""Sweeps of the middle section for each count of cells across the O block tried."""

PULL = 0.3
"""How far each pull takes a section to the mean of those either side of it. At half
way it flattens blades that change fast by the hub, down to folding their grid; at a
tenth the lines up the span kink twice as much."""
LEAN, WEIGHT = 15.0, 3.0
"""How far lines across the tip gap may lean [deg] before the blade nodes at their
ends are drawn level, and how hard, against one for squareness to the blade."""
LEVEL = 1.01
"""Growth of cells off the blade where a line has no need of more: they only
ever grow."""


class Section:
    """One plane's coarse grid as it is smoothed.

    Parameters
    ----------
    mesher : OHPassage
        For its settings.
    lay : _Layout
    plane : dict
        As :meth:`~turbigen.mesh._ohp.passage.OHPassage.section` returns it.
    same : Section, optional
        Another of the row, for how its blocks join and what follows from it, which
        do not change up the span and take long to find.
    """

    def __init__(self, mesher, lay, plane, same=None):
        if same:
            self.topo, self.stars = same.topo, same.stars
            self.outside = same.outside
        else:
            self.topo = _plane_topology(plane["xy"], lay.pitch)
            mesher._sweep_operators(self.topo)
        topo, pitch = self.topo, lay.pitch
        self.gid, self.shift = topo.gid[0], topo.shift[0] * pitch
        if not same:
            self.stars = self._stars(RINGS)
            self.outside = self._outside()
        self.mesher, self.lay, self.plane = mesher, lay, plane
        self.X = topo.gather(plane["xy"])
        # A length to measure moves by: the passage block's usual cell
        P = np.asarray(plane["xy"][1], dtype=float)
        self.h = float(np.median(np.linalg.norm(np.diff(P, axis=0), axis=-1)))
        self.n_done, self.pairs, self.n_fine = 0, None, None
        cp = topo.sweep_corner
        self.corner = (cp["node"], cp["corner"], cp["shift"] * pitch, cp["f"])
        self.line = plane["wall"]
        self.s_line = ember.util.cum_arc_length(self.line)
        self.d_line = lay.d_wall / plane["cmap"].xr_from_mp(self.line[:-1, 0])[:, 1]
        self.tree = KDTree(np.asarray(self.line[:-1], dtype=DTYPE))
        self.reseed()

    def reseed(self):
        """Find the samples of the blade's outline nearest its nodes and those
        outside them, which the sweeps step on from."""
        self.seg = tuple(
            self.tree.query(np.asarray(self.wall_points(k), dtype=DTYPE))[1]
            for k in (0, 1)
        )

    def poor(self):
        """The nodes of the cells the sweeps leave poor."""
        return self.mesher._poor_nodes(self.topo, self.topo.scatter(self.X))

    def polish(self, poor):
        """Polish the cells round nodes `poor`, the O block's first held."""
        tune, topo = self.mesher.tune, self.topo
        hold = self.gid[:, : tune.hold_coarse + 1].ravel()
        d = self.mesher._polish_shift(
            topo, poor, hold, topo.scatter(self.X), tune.polish_coarse_rings
        )
        self.X = (self.X + d).astype(self.X.dtype)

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
        d = self.lay.d_wall / r
        h = np.maximum(h, 1.02 * d)
        if self.n_fine is None:
            m = np.log(np.median(h / d)) / np.log(1.2)
            self.n_fine = 4 * max(2, int(np.ceil(m / 4 - 0.25)))
        rate = (h / d) ** (1.0 / self.n_fine)
        return L, (h - d) / (rate - 1.0), rate, P

    def sweep(self, n, each=5):
        """Sweep `n` times, the blade nodes, the corners and the lines across the O
        block moved every `each`.

        Blade nodes balance a pull to the foot of the perpendicular from the
        node outside each, which squares the grid to the blade, with one to
        gaps all the same multiple of the cell wanted where they are, and with
        `pairs` one to be level with the node each faces. No node is tied to a
        place: they draw together wherever the edges are.
        """
        pitch, S = self.topo.pitch, self.s_line[-1]
        cat = {
            k: np.concatenate([star[k] for star in self.stars])
            for k in ("node", "shift", "pair", "part", "fade")
        }
        lines = np.array([star["lines"] for star in self.stars])
        stars = (
            np.cumsum([0] + [len(star["node"]) for star in self.stars]),
            [star["corner"] for star in self.stars],
            lines[..., 0],
            lines[..., 1] * pitch,
            *(cat[k] for k in ("node", "shift", "pair", "part", "fade")),
            EVEN,
            EVEN,
        )
        if self.n_fine is None:
            self.lengths()
        gid, shift = self.gid, self.shift
        X, *seg = ember._ohmesh.settle_sweeps(
            self.X,
            *self._system(),
            (
                *(gid[:, 0], gid[:, 1], shift[:, 0], shift[:, 1]),
                *(self.line, self.s_line, *self.seg),
            ),
            n,
            orth=self.mesher.tune.orth,
            relax=self.mesher.tune.relax,
            spacing=(
                *self.plane["wanted"],
                *(SPACING, SPACING_MID, EDGE * S, self.plane["sigma_LE"] * S),
            ),
            stars=stars,
            every=each,
            lines=(
                *(gid[:-1], shift[:-1], *self.outside),
                *(WALL[0] * self.d_line, self.n_fine, STRETCH),
            ),
            pairs=self.pairs,
            least=LEAST,
        )
        self.X, self.seg = X, tuple(seg)
        self.n_done += n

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

    def worst(self, across):
        """The worst corner of any cell once refined [deg], the O block `across` cells:
        as smoothed, one can be good that is not once its lines are spaced."""
        return min(float(_cell_angles(B).min()) for B in refine(self, across)[0])


def n_thread():
    """Sections swept at a time: ``OMP_NUM_THREADS`` if it is set, else one.

    The same rule as ember's own kernels, so that one variable sets how many threads
    a run uses, and a batch of runs side by side does not start a pool per core in
    each. Only the first entry of a nested list such as ``4,2`` counts."""
    value = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    try:
        return max(1, int(value))
    except ValueError:
        return 1


def smooth(made, blade, spf, match):
    """Smooth sections `made` of a row at `spf`, all together, then polish each.
    Returns how many cells the O block is to have across, and how they settled.

    The same nodes are polished on every section, those near a cell poor on any: were
    each to choose its own, the lines up the span would kink where the choice changes.

    How many that is, and with `match` which blade nodes face each other, are found
    after the first :data:`FIRST` sweeps. The sections are swept :func:`n_thread` at a
    time."""
    with ThreadPoolExecutor(n_thread()) as pool:

        def sweep(n):
            list(pool.map(lambda s: s.sweep(n), made))

        sweep(FIRST)
        across = fewest_across(made[len(made) // 2])
        for s in made:
            s.n_fine = across
        if match:
            level_pairs(made, blade, spf)
        how = settle(made, sweep)
    # Numbered alike on every section, as they share one topology
    poor = np.unique(np.concatenate([s.poor() for s in made]))
    for s in made:
        s.polish(poor)
    return across, how


def settle(W, sweep, depth=10, tol=1e-4, stall=20, floor=1e-3, n_max=8000):
    """Sweep sections `W` with `sweep` and draw them together until no node moves by
    more than `tol` of a cell a sweep, returning "settled"; or until the moves, under
    `floor`, have not shrunk for `stall` steps, "stalled", a few nodes then kept moving
    by round-off, not the grid; or, "not settled", for `n_max` sweeps.

    Plain sweeps leave a smooth error that takes tens of thousands to die away. Here
    :data:`CHUNK` of them and one pull are a step of a fixed point iteration, sped up
    by Anderson mixing over the last `depth` steps, of all sections at once: the next
    start is the mix of them whose moves cancel best. It is held to within a cell or
    so of the swept one, and the memory dropped if the moves grow. Blade nodes are
    mixed by their arc lengths round it: by their coordinates they leave the blade
    where it is tightly curved."""
    n = W[0].X.size
    h = np.repeat([s.h for s in W], n)

    def state(near=None):
        parts = [None] * len(W) if near is None else near.reshape(len(W), n)
        return np.concatenate([s._state(x) for s, x in zip(W, parts)])

    G, F, best, least, since = [], [], np.inf, np.inf, 0
    while W[0].n_done < n_max:
        x = state()
        sweep(CHUNK)
        for s, at in zip(W, linked([places(s) for s in W], PULL)):
            put(s, *at)
        g = state(x)
        f = (g - x) / h
        move = np.abs(f).max() / CHUNK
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
        step *= min(1.0, 1.5 / max(np.abs(step / h).max(), 1e-300))
        for s, v in zip(W, (g + step).reshape(len(W), n)):
            s._set_state(v)
            s.reseed()
    return "not settled"


def levels(s, blade):
    """How far along the camber line from the leading edge places round section `s`
    are, less than nothing on the side the outline starts along, so that two are
    level if theirs add up to nothing; and the blade's thickness there. At the arc
    lengths its cells wanted are given at."""
    cmap, line, arc = s.plane["cmap"], np.asarray(s.line, dtype=float), s.s_line
    a, b = _surfaces(blade, cmap, cmap.spf)
    camber = 0.5 * (a + b)
    along = ember.util.cum_arc_length(camber)
    # On the nearer of the stretches either side of the nearest point of it
    seg = np.diff(camber, axis=0)
    i = KDTree(camber).query(line)[1].astype(int)
    k = np.clip(np.stack((i - 1, i)), 0, len(seg) - 1)
    rel = line - camber[k]
    u = np.clip((rel * seg[k]).sum(-1) / (seg[k] ** 2).sum(-1), 0.0, 1.0)
    side = ((rel - u[..., None] * seg[k]) ** 2).sum(-1).argmin(0)
    level = (along[k] + u * np.diff(along)[k])[side, np.arange(len(line))]
    # Rising all the way: round a blunt edge the level itself stands still
    rate = np.maximum(np.abs(np.diff(level)) / np.diff(arc), 0.05)
    at = np.concatenate(([0.0], np.cumsum(rate * np.diff(arc))))
    # Both sides as long as each other
    nose = np.interp(s.plane["sigma_LE"] * arc[-1], arc, at)
    at = np.where(at < nose, at / nose - 1.0, (at - nose) / (at[-1] - nose))
    at = np.interp(s.plane["wanted"][0], arc, along[-1] * at)
    return at, np.interp(np.abs(at), along, np.linalg.norm(a - b, axis=1))


def level_pairs(W, blade, spf):
    """Have the sweeps of sections `W`, at `spf`, draw blade nodes that face each other
    across the blade level, until lines between them lean no more than :data:`LEAN` at
    the casing, and further below it, to any at the hub: begun further up, the same
    shift is squeezed into less span, and skews and kinks the grid there."""
    made = [levels(s, blade) for s in W]

    # The pairing nearest level already at the casing
    s, (level, _) = W[-1], made[-1]
    turn, n = level[-1] - level[0], len(s.gid) - 1
    at = np.interp(s.places_round()[:n] % s.s_line[-1], s.plane["wanted"][0], level)
    out = [at + at[(K - np.arange(n)) % n] for K in range(n)]
    K = int(np.argmin([np.abs(x - turn * np.round(x / turn)).max() for x in out]))

    lean = 90.0 - (90.0 - LEAN) * spf * spf * (3.0 - 2.0 * spf)
    for j in np.flatnonzero(spf > 0.0):
        level, thick = made[j]
        W[j].pairs = (K, level, np.tan(np.radians(lean[j])) * thick, WEIGHT)


def fewest_across(s):
    """The fewest of :data:`ACROSS` cells across the O block that keep
    :data:`LINES` per cent of the lines of section `s` to :data:`GROWTH`, with the block sized
    for them; else the most. The section is swept on a little for each."""
    for m in ACROSS:
        s.n_fine = m
        s.sweep(TRIAL)
        if np.percentile(refine(s, m)[1], LINES) <= GROWTH:
            return m
    return ACROSS[-1]


def linked(at, share):
    """The places `at` of evenly spaced sections, as :func:`places` gives them,
    but for the first and last taken `share` of the way to the mean of those
    either side."""
    out = [at[0]]
    for a, b, c in zip(at, at[1:], at[2:]):
        # The blade's nodes on the turn nearest
        arc = [x[1] - np.round(x[1][0] - b[1][0]) for x in (a, c)]
        out.append(
            (
                (1.0 - share) * b[0] + 0.5 * share * (a[0] + c[0]),
                (1.0 - share) * b[1] + 0.5 * share * (arc[0] + arc[1]),
            )
        )
    return [*out, at[-1]]


def places(s):
    """Where the nodes of section `s` are, in coordinates that change smoothly up
    the span: along the annulus and round it, (n_node, 2), and the blade's nodes
    from its leading edge, as a fraction of the way round."""
    X = np.asarray(s.X, float)
    m = s.plane["cmap"].m_from_mp(X[:, 0])
    arc = s.places_round() / s.s_line[-1] - s.plane["sigma_LE"]
    return np.stack((m, X[:, 1]), axis=-1), arc


def put(s, at, arc):
    """Put the nodes of section `s` at the places `at` and `arc`, as
    :func:`places` gives them: the blade's on the blade, and the lines off it
    across the O block moved with them, less the further out."""
    cmap = s.plane["cmap"]
    X = np.stack((cmap.mp_from_m(at[:, 0]), at[:, 1]), axis=-1)
    S, gid, shift = s.s_line[-1], s.gid, s.shift
    P = _at_arc(s.line, ((arc + s.plane["sigma_LE"]) * S) % S)
    n, K = len(gid) - 1, gid.shape[1] - 1
    back = P[:n] - np.stack((np.zeros(n), shift[:n, 0]), axis=-1)
    off = back - X[gid[:n, 0]]
    for k in range(K):
        X[gid[:n, k]] += off * (1.0 - k / K)
    X[gid[:n, 0]] = back
    s.X = X.astype(DTYPE)
    s.reseed()


def between(spf, at):
    """Return a function of span fraction giving the places of :func:`places` on cubic
    splines up the span through those of `at`, at `spf`."""
    from scipy.interpolate import CubicSpline

    arc = np.stack([b for _, b in at])
    # On the turn nearest the section before
    for j in range(1, len(arc)):
        arc[j] -= np.round(arc[j, 0] - arc[j - 1, 0])
    nodes, blade = CubicSpline(spf, np.stack([a for a, _ in at])), CubicSpline(spf, arc)
    return lambda x: (nodes(x), blade(x))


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


def _line_cells(L, d, beyond, m):
    """Return `m` cells along each line off the blade of lengths `L`, (n, m), every one
    longer than the last, the last just as long as the cell `beyond` its end.

    They grow at one rate, from as near the wall cell `d` as fills the line, within
    :data:`WALL` of it. A line too short for the least grows from that as it can, and its
    last cell is what is shorter. One too long for the most grows as fast as it must to
    reach the size beyond and then keeps it, the least that its fastest growth can be; if
    that is over :data:`GROWTH`, it goes past that size by as many times as it is over.

    Each way meets the next where one gives over to it, or of two lines side by side that
    are nearly alike one would be spaced unlike the other.
    """
    up, last = np.arange(m), beyond

    def bisect(lo, hi, less):
        """Where `less`, of logarithms between `lo` and `hi`, stops."""
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = np.where(less(mid), mid, lo), np.where(less(mid), hi, mid)
        return np.exp(0.5 * (lo + hi))

    def steady(x):
        rate = np.maximum(last / x, LEVEL ** (m - 1)) ** (1.0 / (m - 1))
        return x[:, None] * rate[:, None] ** up

    n = len(L)
    least, most = (np.full(n, np.log(w)) for w in WALL)
    first = d * bisect(least, most, lambda q: steady(d * np.exp(q)).sum(1) < L)
    out = steady(first)
    slow, fast = np.full(n, np.log(LEVEL)), np.full(n, np.log(20.0))

    short = out.sum(1) > L * (1.0 + 1e-6)
    if short.any():
        x = first[short, None]
        rate = bisect(
            slow[short],
            fast[short],
            lambda q: (x * np.exp(q)[:, None] ** up).sum(1) < L[short],
        )
        out[short] = x * rate[:, None] ** up
    long = out.sum(1) < L * (1.0 - 1e-6)
    if long.any():
        x, level = first[long, None], last[long, None] * LEVEL ** (up - m + 1.0)

        def grown(q):
            rate = np.exp(q)[:, None]
            return np.minimum(x * rate**up, level * np.maximum(rate / GROWTH, 1.0))

        rate = bisect(slow[long], fast[long], lambda q: grown(q).sum(1) < L[long])
        out[long] = grown(np.log(rate))
    return out * (L / out.sum(1))[:, None]


def _even_lines(cell):
    """The cells `cell` along the lines off the blade, (n, m), as fractions of
    each line evened over its neighbours, a Gaussian one line wide. The last line
    is the first again. Cells each longer than the last still are."""
    from scipy.ndimage import gaussian_filter1d

    L = cell.sum(1)[:, None]
    part = gaussian_filter1d((cell / L)[:-1], 1.0, axis=0, mode="wrap")
    return np.concatenate((part, part[:1])) * L


def refine(s, across):
    """Return the blocks of section `s`, as smoothed, refined: every cell split in two
    each way, the blade nodes put back on the blade, and the lines across the O
    block then spaced, in `across` cells, from the wall cell at the blade to the cell
    beyond its outer face. Also the most that neighbouring cells differ along each of
    those lines."""
    from scipy.interpolate import PchipInterpolator

    lay = s.lay
    B = [np.asarray(b, float) for b in s.topo.scatter(s.X)][:6]
    O, rest = B[0], [_split(_split(b), axis=1) for b in B[1:]]
    # Round the O block in pieces between its corners, as the blocks outside it
    # are, starting from one so the cut is inside a piece
    n = len(O) - 1
    i3, i4, i1, i2 = lay.i_corners_coarse()
    O = np.concatenate((O[i3:-1], O[: i3 + 1]))
    O = _split(O, [i4 - i3, i1 - i3, i2 - i3])
    O = np.concatenate((O[2 * (n - i3) : -1], O[: 2 * (n - i3) + 1]))
    # On the blade, at arc lengths between those of the nodes either side
    arc = s.places_round()
    S, pad = s.s_line[-1], 4
    wide = np.concatenate((arc[-1 - pad : -1] - S, arc, arc[1 : 1 + pad] + S))
    arc = PchipInterpolator(np.arange(len(wide)) - pad, wide)(np.arange(2 * n + 1) / 2)
    off = _at_arc(s.line, arc % S) - O[:, 0]
    K = O.shape[1] - 1
    O = O + off[:, None] * (1.0 - np.arange(K + 1) / K)[None, :, None]

    k = np.linspace(0.0, K, 16 * K + 1)
    fine = PchipInterpolator(np.arange(K + 1), O, axis=1)(k)
    arc = np.zeros(fine.shape[:2])
    arc[:, 1:] = np.cumsum(np.linalg.norm(np.diff(fine, axis=1), axis=-1), axis=1)
    L = arc[:, -1]
    d = lay.d_wall / s.plane["cmap"].xr_from_mp(fine[:, 0, 0])[:, 1]
    cell = _even_lines(_line_cells(L, d, _beyond_O([O, *rest], lay), across))
    at = np.concatenate((np.zeros((len(L), 1)), np.cumsum(cell, axis=1)), axis=1)
    at *= (L / at[:, -1])[:, None]
    new = np.empty((len(L), across + 1, 2))
    for i in range(len(L)):
        # Both coordinates at once
        new[i] = (
            np.interp(at[i], arc[i], fine[i] @ (1.0, 1j)).view(float).reshape(-1, 2)
        )
    grow = np.exp(np.diff(np.log(cell), axis=1).max(1))
    return [new, *rest], grow


def recut(F, plane, j, corners, multiple=4):
    """Return the refined planes `F` with the cut through the O block moved, a multiple
    of `multiple` cells, to the node nearest the middle of the trailing edge on plane
    `j`, which `plane` is; and how many nodes on it is. The blade's nodes have slid
    from where they were built, and the blocks of a tip gap are built about the cut.

    It stops `multiple` cells short of the O block's first and last `corners`, which
    the patches either side of the cut run to: a cut on a corner leaves one of them no
    cells. The cut need not be at the trailing edge, but the further off it is, the more
    skewed the blocks of the gap."""
    W, tail = F[j][0][:, 0], plane["wall"][0]
    n = len(W) - 1
    i = int(np.argmin(np.linalg.norm(W[:n] - tail, axis=1)))
    i = int(round(i / multiple) * multiple)
    # Back, if nearer that way
    i = i - n if i > n // 2 else i
    nearest = i
    i = max(max(corners) - n + multiple, min(i, min(corners) - multiple))
    if abs(nearest - i) > multiple:
        logger.warning(
            f"The cut through the O block is {abs(nearest - i)} cells from the middle "
            "of the trailing edge, as near as the corners of the block allow, which "
            "skews the blocks of the tip gap."
        )
    out = [[np.concatenate((B[0][i % n : -1], B[0][: i % n + 1])), *B[1:]] for B in F]
    return out, i
