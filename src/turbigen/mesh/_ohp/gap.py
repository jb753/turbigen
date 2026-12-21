"""The two blocks of a tip gap, from a few numbers, the best of them searched for.

Inside the outline the blade would have over the gap go an O block and an H block,
built in one go by :func:`ember._ohmesh.gap_blocks` from eight numbers and from which
nodes of the outline the H block's corners are at:

- the O block's inner face is the outline offset inwards, and across the nose and
  tail two straight lines, the H block's ends, between four of its nodes;
- the H block's lines join nodes level with each other along the camber line, or
  node for node where the gap matches all round;
- what is sought is the least of the worst corners and steps in size, smoothed.

They are sought on the plane at the top of the blade, and used on every one above.
Where three cells meet, at the corners of the H block, none can be closer to square
than 60 deg, at 120 deg each.
"""

import itertools
import logging

import ember._ohmesh
import ember.util
import numpy as np

from turbigen.mesh._ohp.plane import _at_arc, _closed_wall, _surfaces, _wall_arc
from turbigen.mesh._ohp.smooth import GROWTH, LINES

logger = logging.getLogger("turbigen")

ROUND = (12, 16, 20, 24, 28, 32, 36)
"""Cells round the nose, and the tail, to choose from: the H block's across."""

START = np.array([0.36, 0.2, -0.12, 0.13, -0.22, 0.6, 0.06, 0.45])
STEP = np.array([0.06, 0.1, 0.1, 0.1, 0.1, 0.25, 0.1, 0.25])
LOW = np.array([0.05, -1.5, -1.5, -1.5, -1.5, 0.05, 0.0, 0.0])
HIGH = np.array([0.45, 1.5, 1.5, 1.5, 1.5, 2.0, 1.0, 1.0])
"""Where the search for the numbers starts, how far its first steps go, and what it is
kept between: see :mod:`ember._ohmesh` for what they are."""


def _outline(blade, cmap, W, d_wall, n_O):
    """What the kernels need of the blade on one plane, with nodes `W` on it, for `n_O`
    cells across the O block."""
    wall = _closed_wall(blade, cmap)[0]
    sides = _surfaces(blade, cmap, cmap.spf)
    wall = _at_arc(wall, np.linspace(0.0, ember.util.arc_length(wall), 2001))
    s, S = _wall_arc({"wall": wall}, W), ember.util.arc_length(wall)
    # The offset face, at places all round the outline
    grid = np.linspace(0.0, S, 801)
    P, eps = _at_arc(wall, grid % S), S / 800
    t = _at_arc(wall, (grid + eps) % S) - _at_arc(wall, (grid - eps) % S)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    inward = np.stack((t[:, 1], -t[:, 0]), axis=1)
    if np.sum(inward * (P.mean(0) - P)) < 0.0:
        inward = -inward
    camber = 0.5 * (sides[0] + sides[1])
    camber = _at_arc(camber, np.linspace(0.0, ember.util.arc_length(camber), 201))
    normal = np.stack([np.interp(s % S, grid, v) for v in inward.T], axis=-1)
    d = d_wall / cmap.xr_from_mp(W[:, 0])[:, 1]
    along = ember.util.cum_arc_length(camber)
    return ember._ohmesh.gap_outline(
        W, s, normal, d, P, inward, S, wall, camber, along, START[0], n_O
    )


def cells_across(outline, most):
    """The fewest cells across the O block, a multiple of four from eight to `most`, that
    need grow by no more than :data:`~turbigen.mesh._ohp.smooth.GROWTH` from the wall cell on
    :data:`~turbigen.mesh._ohp.smooth.LINES` per cent of its lines, as the block round the
    blade is given. A thin blade's are short, and more would only be finer than the wall."""
    r = np.interp(
        outline.s / outline.S % 1.0, np.linspace(0, 1, len(outline.r)), outline.r
    )
    # As thick as the kernels make it from the first numbers tried
    L = ((2.0 * START[0] * outline.r_max) ** -4 + (0.5 * r) ** -4) ** -0.25
    n = np.log1p(L * (GROWTH - 1.0) / outline.d_wall) / np.log(GROWTH)
    return int(np.clip(4 * np.ceil(np.percentile(n, LINES) / 4), 8, most))


def tip_gap(blade, d_wall, cmaps, nodes, match, n_O, even=False):
    """Return the O and H blocks, (ni, n_plane, nk, 2) each, of the gap over `blade` on
    the planes of `cmaps`, the first at its top, inside the blade faces `nodes` of the
    O block round it, the O block `n_O` cells across at most; and which of those nodes
    the H block's corners are at, A and B along the lower side, C and D along the upper.
    With `match`, which takes nodes
    that are level across the blade, they meet node for node on every side. With `even`,
    for a mesh to be resampled, corners are at every fourth node only: each stretch
    between them is resampled to a round count, and an odd one jumps in spacing."""
    W = np.asarray(nodes[0], dtype=float)
    n_O = cells_across(_outline(blade, cmaps[0], W, d_wall, n_O), n_O)
    planes = [
        _outline(blade, c, np.asarray(W, dtype=float), d_wall, n_O)
        for c, W in zip(cmaps, nodes)
    ]
    score, corners, x = search(planes[0], match, even)
    made = [ember._ohmesh.gap_blocks(p, corners, x, match) for p in planes]
    bad = [c.spf for c, m in zip(cmaps, made) if m is None]
    if bad:
        raise ValueError(
            f"No tip gap blocks at span fractions {bad} from what suits the top of the "
            "blade."
        )
    logger.debug(f"Tip gap: corners {corners}, score {score:.1f}, numbers {x}")
    return [np.stack(b, axis=1) for b in zip(*made)], corners


def search(outline, match, even=False, n_step=120, n_hop=40):
    """Return the best score, corners and numbers for `outline`: all choices of corners
    from the same numbers, then the numbers for the best of those, then the corners
    again around it. With `match`, only corners with as many cells between them on
    either side; with `even`, only those at every fourth node."""
    from scipy.optimize import minimize

    n, nose = len(outline.nodes) - 1, int(np.argmin(outline.nodes[:, 0]))

    def legal(c):
        iA, iB, iC, iD = c
        return (
            0 < iA < iB - 4
            and iC + 4 < iD < n
            and iC - iB == iA + n - iD
            and (not match or iB - iA == iD - iC)
            # The H block's length, for multigrid to halve twice
            and not (iB - iA) % 4
            and not (even and (iA % 4 or iC % 4 or iD % 4))
        )

    def value(c, x):
        if (x < LOW).any() or (x > HIGH).any():
            off = np.maximum(LOW - x, 0.0) + np.maximum(x - HIGH, 0.0)
            return 1e3 * (1.0 + off.sum())
        return ember._ohmesh.gap_score(outline, c, x, match)

    def best_for(c, x, steps=n_step):
        start = np.concatenate(
            (x[None], x + np.diag(np.where(x + STEP > HIGH, -STEP, STEP)))
        )
        out = minimize(
            lambda q: value(c, q),
            x,
            method="Nelder-Mead",
            options={"maxfev": steps, "initial_simplex": start, "adaptive": True},
        )
        return out.fun, c, out.x

    some = []
    for m, a, b in itertools.product(ROUND, range(-6, 7), range(-6, 7)):
        iA, iB = m // 2 + a, nose - m // 2 + b
        c = (iA, iB, iB + m, n + iA - m)
        if legal(c):
            some.append((value(c, START), c))
    if match:
        for m, iA in itertools.product(ROUND, range(1, max(ROUND))):
            side = (n - 2 * m) // 2
            c = (iA, iA + side, iA + side + m, n + iA - m)
            if legal(c):
                some.append((value(c, START), c))
    if not some:
        raise ValueError(f"No corners for a tip gap among {n} nodes round the blade.")
    found = best_for(min(some, key=lambda q: q[0])[1], START)
    for hop in (4,) if even else (2, 1):
        for _ in range(6):
            _, (iA, iB, iC, iD), x = found
            near = [
                (iA + a, iB + b, iC + b, iD + a)
                for a, b in (
                    ((hop, hop), (-hop, -hop))
                    if match
                    else ((hop, hop), (-hop, -hop), (4, 0), (-4, 0), (0, 4), (0, -4))
                )
            ]
            tries = [best_for(c, x, n_hop) for c in near if legal(c)]
            if not tries:
                break
            new = min(tries, key=lambda q: q[0])
            if new[0] >= found[0] - 0.05:
                break
            found = new
    return best_for(found[1], found[2])
