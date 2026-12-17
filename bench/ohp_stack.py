"""Stack the passage mesher's sections up the span, by smoothing a few of them.

Smooths the coarse grid of evenly spaced sections of one row, as
`ohp_coarse.py` does with the settings found there, then takes every other one
away and puts it back from those left: each node's place a smooth curve in span,
the blade's nodes by arc length round the blade and then put on it. Both are
refined alike and compared, the one put back against the one smoothed.

Usage::

    uv run python bench/ohp_stack.py turb_008_rotor
    uv run python bench/ohp_stack.py turb_008_rotor --planes 33 --every 4
"""

import argparse
import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ember.block
import numpy as np
import ohp_coarse
import ohp_ends
import ohp_tip
import yaml
from ohp_coarse import POOR, Smoother, load, refine, section, set_option, steps
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline, PchipInterpolator, make_lsq_spline

from turbigen.config import Config
from turbigen.ohpmesh import LABELS, _at_arc, _cell_angles, _closed_wall, _surfaces

SETTINGS = {"cor_fac": 0.7, "cor_fac_mid": 0.7, "polish_below": 45.0}
"""Mesher settings the sections are smoothed with."""

SMOOTH = {
    "extras": ("corner", "orth"),
    "spacing": 3.0,
    "spacing_mid": 1.0,
    "even": (0.3, 0.3, 4),
    "thick": (0.1, 1.2),
}
"""How :class:`ohp_coarse.Smoother` smooths them."""


class Row:
    """One row's sections, sharing their counts and where their corners start."""

    def __init__(self, machine, mesher, i_row=0):
        self.args = machine, mesher, i_row
        self.corners = ohp_coarse.shared_corners(*self.args, "mean")
        self.counts = ohp_coarse.shared_counts(*self.args, "max", self.corners)
        self.like = self._section(0.5)[2]

    def _section(self, spf):
        return section(*self.args, spf, self.counts, self.corners)

    def start(self, spf):
        """A section's smoother, not yet swept, and its layout and mesher."""
        mesher, lay, plane = self._section(spf)
        return Smoother(mesher, lay, plane, like=self.like, **SMOOTH), lay, mesher

    def smooth_all(self, spf, warm=True, link=(5, 20), threads=4, pair=None):
        """Every section of `spf` smoothed and polished, its layout and how it
        settled.

        First out from the middle one either way, each started from the one
        before, in about half the sweeps it would take from scratch. Each still
        comes to rest a little apart from the next, and the lines up the span
        kink. So then `link[0]` times over, all are swept `link[1]` times and
        each is put half way to the mean of those either side of it, which
        leaves what changes steadily up the span alone. `threads` at a time."""
        made = [self.start(x) for x in spf]
        W = [s for s, _, _ in made]
        mid, how = len(W) // 2, {}
        W[mid].settle()
        # The lines across the O block go to the length that suits four cells
        # fewer than it is refined to, on every section: to that for as many,
        # they crowd the corners outside it
        self.across = fewest_across([made[mid]])
        for s in W:
            s.n_fine = self.across - 4
        how[mid] = W[mid].settle(start=50)

        def march(way):
            last = mid
            for j in way:
                if warm:
                    put(W[j], *places(W[last]))
                how[j] = W[j].settle(start=50 if warm else 300)
                last = j

        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(march, (range(mid + 1, len(W)), range(mid - 1, -1, -1))))
            for _ in range(link[0] if pair is None else 0):
                for s, at in zip(W, linked([places(s) for s in W])):
                    put(s, *at)
                list(pool.map(lambda s: s.sweep(link[1]), W))
            if pair is not None:
                self.pairs = level_pairs(self, W, spf, pool, link, **pair)
        if link[0]:
            for s, at in zip(W, linked([places(s) for s in W])):
                put(s, *at)
        for s, _, mesher in made:
            s.polished(mesher, keep=True)
        return [(s, lay, how[j]) for j, (s, lay, _) in enumerate(made)]


class Pairs:
    """Which of a section's blade nodes face each other across it, and how to bring
    them level along its camber line.

    Places round the blade are measured along the camber line from the leading
    edge, less than nothing on the side the outline starts along: so two nodes are
    level if theirs add up to nothing."""

    def __init__(self, s, blade):
        cmap, line = s.plane["cmap"], np.asarray(s.line, dtype=float)
        a, b = _surfaces(blade, cmap, cmap.spf)
        camber = 0.5 * (a + b)
        along = ember.util.cum_arc_length(camber)
        self.length = along[-1]
        seg = np.diff(camber, axis=0)
        rel = line[:, None] - camber[None, :-1]
        u = np.clip((rel * seg).sum(-1) / (seg**2).sum(-1), 0.0, 1.0)
        k = ((rel - u[..., None] * seg) ** 2).sum(-1).argmin(1)
        level = along[k] + u[np.arange(len(k)), k] * np.diff(along)[k]
        arc, S = s.s_line, s.s_line[-1]
        LE = s.plane["sigma_LE"] * S
        # Rising all the way, at no less than half the rate of the arc: round a
        # blunt edge the level stands still, and a little of it would be a long
        # way round. Both sides as long as each other
        rate = np.maximum(np.abs(np.diff(level)) / np.diff(arc), 0.5)
        at = np.concatenate(([0.0], np.cumsum(rate * np.diff(arc))))
        nose = np.interp(LE, arc, at)
        low, high = at[arc < LE], at[arc >= LE]
        self.arc = np.concatenate((arc[arc < LE], [LE], arc[arc >= LE]))
        self.at = self.length * np.concatenate(
            (low / nose - 1.0, [0.0], (high - nose) / (at[-1] - nose))
        )
        self.at += 1e-12 * np.arange(len(self.at))
        self.turn = self.at[-1] - self.at[0]
        self.thick = along, np.linalg.norm(a - b, axis=1)
        self.S = S

    def place(self, arc):
        turns = np.floor(arc / self.S)
        return np.interp(arc - turns * self.S, self.arc, self.at) + turns * self.turn

    def back(self, at):
        turns = np.floor((at - self.at[0]) / self.turn)
        return np.interp(at - turns * self.turn, self.at, self.arc) + turns * self.S

    def excess(self, at, K, lean):
        """How much more than lines leaning `lean` [deg] would leave it each of
        nodes `at`, (n,), is out of level with the one it faces, node `K` less its
        own."""
        n = len(at)
        other = K - np.arange(n)
        out = at + at[other % n] + (other // n) * self.turn
        room = np.tan(np.radians(lean)) * np.interp(np.abs(at), *self.thick)
        return np.sign(out) * np.maximum(np.abs(out) - room, 0.0)


def level_pairs(
    row,
    W,
    spf,
    pool,
    link,
    lean=15.0,
    start=0.5,
    rounds=120,
    sweeps=10,
    share=1.0,
    even=3.0,
):
    """Sweep sections `W` on, linked, with blade nodes facing each other across the
    blade brought level but for lines leaning `lean` [deg] at the casing, and more
    below it to any at span fraction `start`. Returns which face which: node `i`,
    node `K - i`; and how far from level they end at the casing, in thicknesses."""
    blade = row.args[0].rows[row.args[2]].blade
    P = list(pool.map(lambda s: Pairs(s, blade), W))
    tip, n = P[-1], len(W[-1].gid) - 1
    at = tip.place(W[-1].arcs()[0][:n])
    # The nodes nearest the leading edge, and half way round from it
    over = [np.abs(tip.excess(at, K, 0.0)).max() for K in range(n)]
    K = int(np.argmin(over))
    if start > 0.0:
        up = np.clip((spf - start) / (1.0 - start), 0.0, 1.0)
        leans = 90.0 - (90.0 - lean) * up * up * (3.0 - 2.0 * up)
    else:
        leans = np.full(len(spf), lean)

    def go(j):
        s, p = W[j], P[j]
        s.sweep(sweeps)
        if leans[j] > 89.0:
            return
        where, arc = places(s)
        turned = p.place((arc + s.plane["sigma_LE"]) * p.S)
        e = p.excess(turned[:n], K, leans[j])
        # Evened over the nodes beside, or the spacing steps
        e = gaussian_filter1d(share * e, even, mode="wrap")
        new = turned[:n] - 0.5 * e
        # Never past each other
        new = np.maximum.accumulate(new + 0.0)
        new = np.append(new, new[0] + p.turn)
        put(s, where, p.back(new) / p.S - s.plane["sigma_LE"])

    # Linked only towards the end, as often as with nothing to bring level, and
    # those far from the casing left alone till then: where the blade twists fast
    # every link costs a little
    moving = [j for j in range(len(W)) if leans[j] <= 89.0]
    every = max(1, link[1] // sweeps)
    last = link[0] * every
    for k in range(rounds + last):
        linking = k >= rounds
        if linking and (k - rounds) % every == 0:
            for s, to in zip(W, linked([places(s) for s in W])):
                put(s, *to)
        list(pool.map(go, range(len(W)) if linking else moving))
    at = tip.place(W[-1].arcs()[0][:n])
    left = np.abs(tip.excess(at, K, lean)).max()
    return {"K": K, "first": min(over), "left": left, "thick": tip.thick[1].max()}


def fewest_across(made, growth=1.3):
    """The fewest cells across the O block, 12 or 16, that keep all but a
    twentieth of the lines of each section of `made` to `growth`; else 16."""
    for m in (12, 16):
        if all(judge(s, lay, m)[1]["grow"] <= growth for s, lay, *_ in made):
            return m
    return m


def linked(at, share=0.5):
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
    arc = s.arcs()[0] / s.s_line[-1] - s.plane["sigma_LE"]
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
    s.X = X.astype(np.float32)
    s.reseed()
    return float(np.linalg.norm(off, axis=1).max() / s.h)


def _fit(n):
    """A cubic spline of `n` coefficients nearest the points it is given, the
    ends of the span met exactly."""

    def curve(x, Y):
        knots = np.linspace(x[0], x[-1], n - 2)
        knots = np.concatenate(([x[0]] * 3, knots, [x[-1]] * 3))
        w = np.ones(len(x))
        w[[0, -1]] = 1e3
        return make_lsq_spline(x, Y, knots, 3, w=w)

    return curve


def between(spf, at, curve):
    """Return a function of span giving the places of :func:`places` on curves
    through those of `at`, at span fractions `spf`, or, if `curve` is a number,
    on the nearest cubic splines of so many coefficients."""
    if str(curve).isdigit():
        kind = _fit(int(curve))
    else:
        kind = {"spline": CubicSpline, "pchip": PchipInterpolator}[curve]
    A = np.stack([a for a, _ in at])
    arc = np.stack([b for _, b in at])
    # On the turn nearest the section before
    for j in range(1, len(arc)):
        arc[j] -= np.round(arc[j, 0] - arc[j - 1, 0])
    f, g = kind(spf, A), kind(spf, arc)
    return lambda x: (f(x), g(x))


def judge(s, lay, across):
    """Section `s` refined, and what there is to say of it."""
    F, out, grow, wall = refine(s, lay, across=across)
    A = [_cell_angles(b) for b in F]
    w = int(np.argmin([a.min() for a in A]))
    return F, {
        "worst": float(A[w].min()),
        "block": LABELS[w],
        "poor": int(sum((a < POOR).sum() for a in A)),
        "step": steps(F[0][:, :1], 0),
        "grow": float(np.percentile(grow, 95)),
        "beyond": float(np.percentile(out, 95)),
        "wall": float(wall.min()),
    }


def recut(F, plane, j, multiple=4):
    """The refined planes `F` with the cut through the O block moved, a multiple
    of `multiple` cells, to the node nearest the middle of the trailing edge on
    plane `j`, which `plane` is. The blade's nodes have slid from where they were
    built, up to 26 cells, and the blocks of a tip gap are built about the cut."""
    W, tail = F[j][0][:, 0], plane["wall"][0]
    n = len(W) - 1
    i = int(np.argmin(np.linalg.norm(W[:n] - tail, axis=1)))
    i = int(round(i / multiple) * multiple) % n
    return [[np.concatenate((B[0][i:-1], B[0][: i + 1])), *B[1:]] for B in F]


def tip_gap_searched(row, mesher, lay, planes, F, jtip):
    """As :func:`tip_gap`, by `ohp_tip.py`."""
    blade = row.args[0].rows[row.args[2]].blade
    t = time.perf_counter()
    given = ohp_tip.given(blade, lay, planes[jtip:], F[jtip:])
    blocks, corners, _, tried = ohp_tip.gap(
        given, match=bool(getattr(row, "pairs", None))
    )
    print(f"  tip gap: {tried} grids tried, {time.perf_counter() - t:.1f} s")
    return blocks, corners, corners[0]


def tip_gap(row, mesher, lay, planes, F, jtip):
    """The O and H blocks of the tip gap, (ni, n_plane, nk, 2) in the coordinates
    of each plane, as the mesher builds them inside the blade faces of the refined
    planes `F` from `jtip` up, and how its H block's corners and cut are numbered.
    Not matched node for node along the front and the upper side."""
    blade = row.args[0].rows[row.args[2]].blade
    even = []
    for plane in planes[jtip:]:
        wall = _closed_wall(blade, plane["cmap"])[0]
        s = np.linspace(0.0, ember.util.arc_length(wall), mesher.tune.n_wall)
        even.append({**plane, "wall": _at_arc(wall, s)})
    gap, corners, k_cut = mesher._tip_gap(blade, lay, even, F[jtip:])
    return [np.stack(b, axis=1) for b in zip(*gap)], corners, k_cut


def to_clearance(row, mesher, lay, blocks, spf, jtip):
    """`blocks` (ni, nj, nk, 3) with the top of the blade moved along the lines up
    the span to the row's own clearance, as the mesher does last."""
    machine, _, i_row = row.args
    made = []
    for xrt in blocks:
        block = ember.block.Block(shape=xrt.shape[:3])
        block.set_xrt(np.asarray(xrt, dtype=np.float32))
        made.append(block)
    mesher._warp_row_tip(machine, i_row, lay, made, spf, jtip)
    return [np.asarray(b.xrt, dtype=float) for b in made]


def stack(
    row,
    spf,
    done,
    across,
    curve="spline",
    untwist=ohp_ends.UNTWIST,
    jtip=None,
    build_gap=tip_gap_searched,
):
    """Return the refined blocks of `row` in 3D, (ni, nj, nk, 3) each of axial,
    radial and angular coordinates, on span fractions `spf`, from the smoothed
    sections `done` by span fraction, then the inlet and outlet, and what there is
    to say of those two. With the plane `jtip` at the top of the blade, the two
    blocks of the tip gap after them."""
    at = between(np.array(list(done)), [places(s) for s in done.values()], curve)
    planes, F = [], []
    for x in spf:
        s, lay, mesher = row.start(x)
        put(s, *at(x))
        F.append(refine(s, lay, across=across)[0])
        planes.append(s.plane)
    if jtip is not None:
        F = recut(F, planes[jtip], jtip)
    blocks = [np.stack(b, axis=1) for b in zip(*F)]
    said = {}
    for end in ("in", "out"):
        B, said[end] = ohp_ends.extrude(
            F, planes, lay, mesher.tune, end == "in", untwist
        )
        blocks.append(B)
    if jtip is not None:
        tip, said["corners"], said["k_cut"] = build_gap(
            row, mesher, lay, planes, F, jtip
        )
        blocks += tip

    def in_3d(b):
        on = planes[-b.shape[1] :]
        xr = [p["cmap"].xr_from_mp(b[:, j, :, 0]) for j, p in enumerate(on)]
        return np.concatenate((np.stack(xr, axis=1), b[..., 1:]), axis=-1)

    blocks = [in_3d(b) for b in blocks]
    if jtip is not None:
        blocks = to_clearance(row, mesher, lay, blocks, spf, jtip)
    return blocks, said


def judge_3d(blocks, spf):
    """What there is to say of blocks (ni, nj, nk, 3): cells of no volume or
    less, the worst corner on a section, how far the lines up the span lean from
    square to those along and across, and how far they bend from one plane to the
    next, all [deg], and where up the span the last two are."""
    out = {"folded": 0, "corner": 90.0, "lean": 0.0, "bend": 0.0}
    n_lean = n_all = 0
    for xrt in blocks:
        block = ember.block.Block(shape=xrt.shape[:3])
        block.set_xrt(np.asarray(xrt, dtype=np.float32))
        out["folded"] += int((block.vol <= 0.0).sum())
        x, r, t = np.moveaxis(xrt, -1, 0)
        X = np.stack((x, r * np.cos(t), r * np.sin(t)), axis=-1)
        for j in range(X.shape[1]):
            out["corner"] = min(out["corner"], float(_cell_angles(X[:, j]).min()))
        up = np.diff(X, axis=1)
        up /= np.linalg.norm(up, axis=-1, keepdims=True)
        for axis in (0, 2):
            along = np.gradient(X, axis=axis)
            along /= np.linalg.norm(along, axis=-1, keepdims=True)
            mid = 0.5 * (along[:, 1:] + along[:, :-1])
            lean = np.degrees(np.arcsin(np.clip(np.abs(np.sum(up * mid, -1)), 0, 1)))
            n_lean += int((lean > 45.0).sum())
            n_all += lean.size
            if lean.max() > out["lean"]:
                out["lean"] = float(lean.max())
                out["lean_at"] = float(
                    spf[np.unravel_index(lean.argmax(), lean.shape)[1]]
                )
        bend = np.degrees(np.arccos(np.clip(np.sum(up[:, 1:] * up[:, :-1], -1), -1, 1)))
        if bend.max() > out["bend"]:
            out["bend"] = float(bend.max())
            out["bend_at"] = float(
                spf[np.unravel_index(bend.argmax(), bend.shape)[1] + 1]
            )
    out["leaning"] = n_lean / n_all
    out["cells"] = int(sum(np.prod(np.array(b.shape[:3]) - 1) for b in blocks))
    return out


def judge_cut(blocks):
    """Where the inlet and outlet of `blocks` meet the rest: how far the lines
    along the row bend there [deg], and how many times longer or shorter one cell
    is than the next, each at 95% of the nodes and at most."""
    X = []
    for b in blocks:
        x, r, t = np.moveaxis(b, -1, 0)
        X.append(np.stack((x, r * np.cos(t), r * np.sin(t)), axis=-1))
    _, _, LE, Pin, TE, Pout, up, dn = X
    inside = np.concatenate((Pin[1], LE[1][:, 1:]), axis=1) - up[-1]
    behind = dn[0] - np.concatenate((Pout[-2], TE[-2][:, 1:]), axis=1)
    bend, step = [], []
    for a, b in ((up[-1] - up[-2], inside), (behind, dn[1] - dn[0])):
        la, lb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
        c = np.clip(np.sum(a * b, -1) / (la * lb), -1.0, 1.0)
        bend.append(np.degrees(np.arccos(c)).ravel())
        step.append(np.exp(np.abs(np.log(la / lb))).ravel())
    return {
        k: [float(np.percentile(np.concatenate(v), 95)), float(np.concatenate(v).max())]
        for k, v in (("bend", bend), ("step", step))
    }


def judge_gap(O, H, corners=None):
    """What there is to say of the blocks (ni, nj, nk, 3) of a tip gap: their
    worst corners on a section and cells folded, and the most any cell is longer
    or shorter than the next along each."""
    out = {}
    for name, B in (("O", O), ("H", H)):
        q = judge_3d([B], np.arange(B.shape[1]))
        x, r, t = np.moveaxis(B, -1, 0)
        X = np.stack((x, r * np.cos(t), r * np.sin(t)), axis=-1)
        step = []
        for axis in (0, 2):
            L = np.linalg.norm(np.diff(X, axis=axis), axis=-1)
            step.append(float(np.exp(np.abs(np.diff(np.log(L), axis=axis)).max())))
        out[name] = {k: q[k] for k in ("folded", "corner", "bend", "cells")}
        out[name].update(step=step, shape=list(B.shape[:3]))
    return out


def compare(name, doc, row, done, across, args):
    """Stack `row` and print what it is like beside the mesher's own mesh of it,
    both with no tip gap unless asked for."""
    machine, mesher, i_row = row.args
    spf, jtip = mesher._span_grid(machine, mesher.wall_spacing(machine))
    if not (args.tip and machine.rows[i_row].tip_gap):
        jtip = None
    t = time.perf_counter()
    mine, said = stack(row, spf, done, across, args.curve, args.untwist, jtip)
    t_stack = time.perf_counter() - t

    doc = yaml.safe_load(yaml.safe_dump(doc))
    for blade in doc["blades"]:
        if jtip is None:
            blade["tip"] = 0.0
    for key in SETTINGS:
        doc["mesh"].get("tune", {}).pop(key, None)
    config = Config.from_dict(doc)
    other = config.design()
    t = time.perf_counter()
    blocks = config.mesh.forward(other, config.mesh.wall_spacing(other))
    t_own = time.perf_counter() - t
    theirs = [np.asarray(b.xrt, dtype=float) for b in blocks]
    spf_own, _ = config.mesh._span_grid(other, config.mesh.wall_spacing(other))
    for who, B, x, t in (("new", mine, spf, t_stack), ("now", theirs, spf_own, t_own)):
        B, tip = B[:8], B[8:]
        q = judge_3d(B, x)
        print(
            f"{Path(name).stem:22s} {who}: {q['folded']} folded, corner "
            f"{q['corner']:.1f}, lean {q['lean']:.0f} at {q['lean_at']:.2f} "
            f"({100 * q['leaning']:.2f}% over 45), bend {q['bend']:.1f} at "
            f"{q['bend_at']:.2f}, {B[0].shape[1]} planes, {q['cells'] / 1e6:.2f}M cells, "
            f"{t:.0f} s",
            flush=True,
        )
        e, c = judge_3d(B[6:], x), judge_cut(B)
        print(
            f"{'':22s}   ends: corner {e['corner']:.1f}, lean {e['lean']:.0f} "
            f"({100 * e['leaning']:.1f}% over 45), cells along {len(B[6]) - 1} and "
            f"{len(B[7]) - 1}; at the cut 95% bend {c['bend'][0]:.1f}, step "
            f"{c['step'][0]:.2f}",
            flush=True,
        )
        for k, g in (judge_gap(*tip) if tip else {}).items():
            print(
                f"{'':22s}   gap {k}: {g['folded']} folded, corner {g['corner']:.1f}, "
                f"steps {g['step'][0]:.2f} along and {g['step'][1]:.2f} across, "
                f"{' x '.join(str(n - 1) for n in g['shape'])} cells",
                flush=True,
            )
    for end in ("in", "out"):
        q = said[end]
        print(
            f"{'':22s}   {end}: {q['length']:.2f} chords, hub to casing round "
            f"{q['twist_cut']:.2f} chords at the cut, {q['twist_end']:.2f} at the end "
            f"({q['twist_held']:.2f} if not slid), {100 * q['share']:.0f}% undone"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--planes", type=int, default=17, help="sections smoothed")
    parser.add_argument("--every", type=int, default=2, help="keep one in this many")
    parser.add_argument(
        "--cold", action="store_true", help="smooth every section from scratch"
    )
    parser.add_argument(
        "--link",
        type=int,
        nargs=2,
        default=(5, 20),
        metavar=("TIMES", "SWEEPS"),
        help="smooth the sections together, after each by itself; 0 0 not to",
    )
    parser.add_argument(
        "--untwist",
        type=float,
        default=ohp_ends.UNTWIST,
        help="most the inlet and outlet turn to bring the lines up the span radial",
    )
    parser.add_argument("--tip", action="store_true", help="with its tip gap")
    parser.add_argument(
        "--match", action="store_true", help="the gap's blocks node for node all round"
    )
    parser.add_argument("--threads", type=int, default=4, help="sections at a time")
    parser.add_argument("--curve", default="spline", help="spline, pchip or a number")
    parser.add_argument(
        "--stack", action="store_true", help="the row in 3D, beside the mesher's own"
    )
    parser.add_argument("--configs", type=Path, help="directory of NAME/config.yaml")
    parser.add_argument("--json", type=Path, help="directory to write results to")
    args = parser.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)
    ohp_coarse.HALF = True
    for name in args.cases:
        path = args.configs / name / "config.yaml" if args.configs else None
        doc = yaml.safe_load(path.read_text()) if path else load(name)
        for key, value in SETTINGS.items():
            set_option(doc["mesh"], key, value)
        config = Config.from_dict(doc)
        t = time.perf_counter()
        row = Row(config.design(), config.mesh)
        spf = np.linspace(0.0, 1.0, args.planes)
        pair = {} if args.match else None
        done = row.smooth_all(spf, not args.cold, args.link, args.threads, pair)
        n = [s.n_done for s, _, _ in done]
        print(f"{Path(name).stem}: {sum(n)} sweeps, {max(n)} at most in a section")
        t_smooth = time.perf_counter() - t

        across = row.across
        grow = max(judge(s, lay, across)[1]["grow"] for s, lay, _ in done)
        print(f"  {across} across the O block, growth {grow:.2f}; would now have")
        print(f"  {fewest_across(done)} by the same rule on every section")
        if args.stack:
            compare(
                name, doc, row, dict(zip(spf, [s for s, _, _ in done])), across, args
            )
            print(f"  {t_smooth:.0f} s smoothing")
            continue

        kept = np.arange(0, args.planes, args.every)
        curve = between(spf[kept], [places(done[j][0]) for j in kept], args.curve)
        label = Path(name).stem
        results = []
        for j, (ref, lay, how) in enumerate(done):
            G, want = judge(ref, lay, across)
            if j in kept:
                results.append({"spf": spf[j], "kept": True, "smoothed": want})
                continue
            s, _, _ = row.start(spf[j])
            moved = put(s, *curve(spf[j]))
            got_F, got = judge(s, lay, across)
            # How far each node is from where smoothing puts it, in cells there
            off = np.linalg.norm(np.asarray(s.X, float) - ref.X, axis=1) / s.h
            gaps = np.diff(ref.arcs()[0])
            slid = np.abs(
                (s.arcs()[0] - ref.arcs()[0] + 0.5 * s.s_line[-1]) % s.s_line[-1]
                - 0.5 * s.s_line[-1]
            )[:-1] / np.minimum(gaps, np.roll(gaps, 1))
            result = {
                "case": label,
                "spf": spf[j],
                "kept": False,
                "off": [
                    float(np.median(off)),
                    float(np.percentile(off, 95)),
                    float(off.max()),
                ],
                "slid": float(slid.max()),
                "to_blade": moved,
                "coarse": [ref.quality()[0], s.quality()[0]],
                "smoothed": want,
                "put": got,
                "settled": how,
            }
            results.append(result)
            print(
                f"{label:22s} spf {spf[j]:.3f}: off {off.max():5.2f} cells (95% "
                f"{np.percentile(off, 95):.2f}), along blade {slid.max():.2f} | coarse "
                f"{ref.quality()[0]:.1f} > {s.quality()[0]:.1f} | refined "
                f"{want['worst']:.1f} > {got['worst']:.1f} {got['block']} poor "
                f"{got['poor']} | step {want['step']:.2f} > {got['step']:.2f} | grow "
                f"{want['grow']:.2f} > {got['grow']:.2f}",
                flush=True,
            )
        print(f"{label}: {across} across the O block, {t_smooth:.0f} s smoothing")
        if args.json:
            args.json.mkdir(parents=True, exist_ok=True)
            out = args.json / f"{label}.json"
            out.write_text(json.dumps(results, default=float) + "\n")


if __name__ == "__main__":
    main()
