"""A tip gap whose blocks all meet node for node, for solvers with no other way.

As `ohp_tip.py`, but for the H block, which can only meet the O block all round
with as many cells on one side of the blade as the other. The blade's nodes do not
come so, and moving them skews the passage. Here four blocks take its place, and
the cells one side has over the other turn back on themselves inside them::

     C---c---T1--------L--------T2---d---D     the side with more cells
     | left  |       middle     |  right |
    BL-------Q1----------------Q2-------BR
     |               main                |
     B-----------------L-----------------A     the side with fewer

Any four corners will do with `c + d` the cells one side has over the other, and
`c - d` those round the tail over those round the nose. Three cells meet at Q1 and
Q2 and at the corners, where none can do better than 60 deg, five at BL and BR.

Usage::

    uv run python bench/ohp_tip_match.py
    uv run python bench/ohp_tip_match.py turb_008_rotor -o tip.pdf
"""

import argparse
import itertools
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import ohp_tip
from ohp_tip import _most, skew, step, worst
from scipy.optimize import minimize

NAMES = (*ohp_tip.NAMES, "Q1_in", "Q1_up", "Q2_in", "Q2_up", "middle")
START = np.array([*ohp_tip.START, 0.0, 0.0, 0.0, 0.0, 0.6])
STEP = np.array([*ohp_tip.STEP, 0.25, 0.15, 0.25, 0.15, 0.12])
LOW = np.array([*ohp_tip.LOW, -3.0, -0.8, -3.0, -0.8, 0.2])
HIGH = np.array([*ohp_tip.HIGH, 3.0, 0.8, 3.0, 0.8, 0.9])
"""Those of `ohp_tip.py`, then where Q1 and Q2 are from the line between, along the
blade and across it, in widths of the core there, and how far across that line is."""

LABELS = ("O", "main", "middle", "left", "right")


def _coons(a, b, c, d):
    """The block (ni, nk, 2) between edges `a`, `b` along `i` at either end of `k`,
    and `c`, `d` along `k` at either end of `i`."""
    u = np.linspace(0.0, 1.0, len(a))[:, None, None]
    v = np.linspace(0.0, 1.0, len(c))[None, :, None]
    along = (1.0 - v) * a[:, None] + v * b[:, None]
    across = (1.0 - u) * c[None] + u * d[None]
    ends = (1.0 - u) * ((1.0 - v) * a[0] + v * b[0]) + u * (
        (1.0 - v) * a[-1] + v * b[-1]
    )
    return along + across - ends


def _edge(P, Q, like):
    """Nodes from `P` to `Q`, half evenly and half as those of `like` are."""
    s = np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(like, axis=0), axis=1)))
    )
    f = 0.5 * s / s[-1] + 0.5 * np.linspace(0.0, 1.0, len(like))
    return P + f[:, None] * (Q - P)


class Matched:
    """The gap's blocks on one plane."""

    def __init__(self, planes):
        self.section = ohp_tip.Section(**planes)
        self.n = self.section.n

    def counts(self, corners, h):
        """Cells `c`, `d` and those from B to BL and A to BR, or None."""
        iA, iB, iC, iD = corners
        L, U = iB - iA, iD - iC
        nose, tail = iC - iB, iA + self.n - iD
        c2, d2 = U - L + tail - nose, U - L - tail + nose
        if c2 % 2 or c2 < 4 or d2 < 4 or nose - h < 1 or tail - h < 1:
            return None
        return c2 // 2, d2 // 2, nose - h, tail - h

    def build(self, corners, h, x):
        """The five blocks, or None."""
        count = self.counts(corners, h)
        if count is None:
            return None
        c, d, m_nose, m_tail = count
        iA, iB, iC, iD = corners
        # Its H block is not wanted, but cheap
        made = self.section.k.gap_blocks(
            *self.section.args, corners, x[:8], False, ni=iB - iA + 1, nk=iC - iB + 1
        )
        O = made[0]
        if not O[0, 0].any() and not O[-1, -1].any():
            return None
        face = O[:, 0]
        lower = face[iA : iB + 1][::-1]
        nose = face[iB : iC + 1]
        tail = np.concatenate((face[iD:-1], face[: iA + 1]))[::-1]
        far = face[iC : iD + 1]
        BL, BR = nose[m_nose], tail[m_tail]
        top = far[c : len(far) - d]
        L = len(lower) - 1

        # The line Q1 to Q2, part of the way across, its ends moved
        line = lower + x[12] * (top - lower)
        go = np.concatenate(
            ([0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
        )
        w1 = np.linalg.norm(top[0] - lower[0])
        w2 = np.linalg.norm(top[-1] - lower[-1])
        width1, width2 = (
            np.linalg.norm(nose[-1] - nose[0]),
            np.linalg.norm(tail[-1] - tail[0]),
        )
        for at, end, w, width, (q_in, q_up) in (
            (go, 0, w1, width1, x[8:10]),
            (go[-1] - go, -1, w2, width2, x[10:12]),
        ):
            ahead = line[3] - line[0] if end == 0 else line[-4] - line[-1]
            ahead = ahead / np.linalg.norm(ahead)
            up = (top[end] - lower[end]) / w
            line = line + np.exp(-((at / (1.5 * width)) ** 2))[:, None] * (
                width * (q_in * ahead + q_up * up)
            )
        Q1, Q2 = line[0], line[-1]
        left = _coons(
            _edge(Q1, BL, far[: c + 1][::-1])[::-1],
            far[: c + 1],
            nose[m_nose:],
            _edge(Q1, top[0], nose[m_nose:]),
        )
        right = _coons(
            _edge(Q2, BR, far[len(far) - 1 - d :]),
            far[len(far) - 1 - d :],
            _edge(Q2, top[-1], tail[m_tail:]),
            tail[m_tail:],
        )
        # The middle and main blocks, straight across, then their ends put right
        middle = _ends(line, top, left[-1], right[0])
        first = np.concatenate((nose[:m_nose], left[:, 0]))
        last = np.concatenate((tail[:m_tail], right[::-1, 0]))
        if len(first) != len(last):
            return None
        main = _ends(lower, line, first, last)
        assert len(main) == L + 1
        return O, main, middle, left, right

    def score(self, corners, h, x, by_step=8.0):
        blocks = self.build(corners, h, x)
        if blocks is None:
            return 1e3
        off = np.concatenate([skew(B).ravel() for B in blocks])
        steps = []
        for b, B in enumerate(blocks):
            for axis in (0,) if b == 0 else (0, 1):
                L = np.linalg.norm(np.diff(B, axis=axis), axis=-1)
                if L.min() <= 0.0:
                    return 1e3
                steps.append(np.abs(np.diff(np.log(L), axis=axis)).ravel())
        return _most(off, 2.0) + by_step * _most(np.concatenate(steps), 0.1)


def _ends(a, b, first, last):
    """Lines straight from each of `a` to each of `b`, spaced as `first` and `last`
    are near the ends, which they are at them."""
    k = np.linspace(0.0, 1.0, len(first))[None, :, None]
    B = a[:, None] + k * (b - a)[:, None]
    go = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))))
    w = [
        max(np.linalg.norm(np.diff(e, axis=0), axis=1).sum(), 1e-12)
        for e in (first, last)
    ]
    near = np.exp(-((go / w[0]) ** 2))
    back = np.exp(-(((go[-1] - go) / w[1]) ** 2))
    near[-1] = back[0] = 0.0
    B = B + near[:, None, None] * (first - B[0])
    return B + back[:, None, None] * (last - B[-1])


def search(plane, n_keep=4, n_step=500, n_hop=150):
    """The best corners, count `h` and numbers, and how many grids were tried."""
    n, nose = plane.n, plane.section.i_nose
    tried = 0

    def legal(q):
        (iA, iB, iC, iD), h = q
        if not (0 < iA < iB - 4 and iC + 4 < iD < n and iB < iC):
            return False
        return plane.counts((iA, iB, iC, iD), h) is not None

    def value(q, x):
        nonlocal tried
        tried += 1
        out = np.maximum(LOW - x, 0.0) + np.maximum(x - HIGH, 0.0)
        if out.any():
            return 1e3 * (1.0 + out.sum())
        return plane.score(*q, x)

    def best_for(q, x, steps):
        start = np.concatenate(
            (x[None], x + np.diag(np.where(x + STEP > HIGH, -STEP, STEP)))
        )
        out = minimize(
            lambda y: value(q, y),
            x,
            method="Nelder-Mead",
            options={"maxfev": steps, "initial_simplex": start, "adaptive": True},
        )
        return out.fun, q, out.x

    some = []
    for m1, m2, a, b, h in itertools.product(
        (8, 12, 16, 20, 24), (8, 12, 16, 20, 24), (-2, 0, 2), (-2, 0, 2), (4, 8)
    ):
        iA, iB = m2 // 2 + a, nose - m1 // 2 + b
        q = ((iA, iB, iB + m1, n + iA - m2), h)
        if legal(q):
            some.append((value(q, START), q))
    some.sort(key=lambda v: v[0])
    keep = {}
    for v in some:
        (iA, iB, iC, iD), _ = v[1]
        keep.setdefault((iC - iB, iA + n - iD), v)
    keep = sorted(keep.values(), key=lambda v: v[0])[:n_keep]
    found = min((best_for(q, START, n_step) for _, q in keep), key=lambda v: v[0])
    moves = [(1, 0, 0, 1), (0, 1, 1, 0), (1, 0, 0, -1), (0, 1, -1, 0)]
    for hop in (2, 1):
        for _ in range(5):
            _, (corners, h), x = found
            near = [
                (tuple(int(c + s * hop * e) for c, e in zip(corners, way)), h)
                for way in moves
                for s in (1, -1)
            ] + [(corners, h + s * hop) for s in (1, -1)]
            tries = [best_for(q, x, n_hop) for q in near if legal(q)]
            new = min(tries, key=lambda v: v[0], default=found)
            if new[0] >= found[0] - 0.1:
                break
            found = new
    return best_for(found[1], found[2], n_step), tried


def run(name):
    warnings.simplefilter("ignore")
    planes = ohp_tip.cases(name)["planes"]
    t = time.perf_counter()
    made = [Matched(p) for p in planes]
    (_, (corners, h), x), tried = search(made[0])
    blocks = [m.build(corners, h, x) for m in made]
    return (
        name,
        blocks,
        corners,
        h,
        x,
        tried,
        time.perf_counter() - t,
        made[0].counts(corners, h),
    )


def plot(results, path):
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, axes = plt.subplots(
        len(results), 3, figsize=(24, 8 * len(results)), squeeze=False
    )
    for row, (name, planes, *_) in zip(axes, results):
        blocks = planes[0]
        ends = (None, blocks[1][0], blocks[1][-1])
        for ax, end in zip(row, ends):
            for B, color in zip(blocks, ("C0", "0.4", "C1", "C2", "C3")):
                ax.plot(B[..., 0], B[..., 1], color=color, lw=0.5)
                ax.plot(B[..., 0].T, B[..., 1].T, color=color, lw=0.5)
            if end is not None:
                mid = end.mean(0)
                z = 1.6 * np.abs(end - mid).max()
                ax.set_xlim(mid[0] - z, mid[0] + z)
                ax.set_ylim(mid[1] - z, mid[1] + z)
            ax.set_aspect("equal")
        row[0].set_title(
            name
            + " "
            + ", ".join(f"{k} {worst(B):.0f}" for k, B in zip(LABELS, blocks))
        )
    fig.tight_layout()
    fig.savefig(path, dpi=60)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="*", default=ohp_tip.CASES)
    parser.add_argument("-o", type=Path, help="to plot to")
    args = parser.parse_args()
    ohp_tip.kernels()
    with Pool(min(8, len(args.cases))) as pool:
        results = pool.map(run, args.cases, chunksize=1)
    for name, planes, corners, h, x, tried, t, count in results:
        bad = [j for j, b in enumerate(planes) if b is None]
        good = [b for b in planes if b is not None]
        print(
            f"{name:22s} corners {corners}, c {count[0]}, d {count[1]}, h {h}, "
            f"{tried} grids, {t:.0f} s"
            + (f"; NOT BUILT on planes {bad}" if bad else "")
        )
        for b, label in enumerate(LABELS):
            print(
                f"{'':8s}{label:7s}{planes[0][b].shape[0] - 1:4d} x {planes[0][b].shape[1] - 1:2d}: "
                f"{worst(planes[0][b]):5.1f} at the tip, {min(worst(p[b]) for p in good):5.1f} "
                f"to the casing; steps {step(planes[0][b])[0]:.2f}, {step(planes[0][b])[1]:.2f}"
            )
        print(f"{'':8s}" + ", ".join(f"{k} {v:.2f}" for k, v in zip(NAMES, x)))
    if args.o:
        plot(results, args.o)


if __name__ == "__main__":
    main()
