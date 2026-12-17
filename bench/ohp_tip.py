"""A tip gap's two blocks from a few lengths, the best of them found by trial.

On the one plane at the top of the blade. The blade's outline and its nodes are
given, by `ohp_stack.py`'s grid, cached the first time. Inside them go an O block
and an H block, as the mesher has them, but built in one go from numbers that are
searched for, :data:`NAMES`, instead of set and then mended:

- the O block's inner face is the outline offset inwards, and across the nose and
  tail two straight lines, the H block's ends, between four of its nodes;
- the H block's lines join nodes level with each other along the camber line;
- what is sought is the least of the worst corners and steps in size, smoothed.

Where three cells meet, at the corners of the H block, no corner of theirs can be
closer to square than 60 deg on :func:`worst`'s scale, at 120 deg each.

Usage::

    uv run python bench/ohp_tip.py                 # eight rows
    uv run python bench/ohp_tip.py turb_008_rotor -o tip.pdf
"""

import argparse
import hashlib
import importlib
import itertools
import pickle
import subprocess
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import ember.util
import numpy as np
from scipy.optimize import minimize

from turbigen import ohpmesh

CACHE = Path(__file__).parent / ".ohp_gap_cache"
CONFIGS = Path("runs/ohp_cap_check/sweep_fix")
CASES = (
    "turb_005_rotor",
    "turb_008_rotor",
    "turb_012_rotor",
    "comp_002_rotor",
    "comp_009_rotor",
    "comp_015_rotor",
    "radial_compressor_ohp",
    "radial_turbine_ohp",
)

N_O = 8
"""Cells across the O block."""

ROUND = (12, 16, 20, 24, 28, 32, 36)
"""Cells round the nose, and the tail, to choose from: the H block's across."""

NAMES = ("t_O", "A", "B", "C", "D", "reach", "even", "square")
START = np.array([0.36, 0.2, -0.12, 0.13, -0.22, 0.6, 0.06, 0.45])
STEP = np.array([0.06, 0.1, 0.1, 0.1, 0.1, 0.25, 0.1, 0.25])
LOW = np.array([0.05, -1.5, -1.5, -1.5, -1.5, 0.05, 0.0, 0.0])
HIGH = np.array([0.45, 1.5, 1.5, 1.5, 1.5, 2.0, 1.0, 1.0])
"""The numbers sought: the O block's thickness over the blade's greatest; how far each of its corners is along the
inner face from the foot of its node's normal, in half widths of the blade there,
and over how many of them that fades along the side; how evenly the nodes round the
nose and tail are spread, from as they are on the outline; and how much the O
block's lines bend to leave the outline square."""


def cases(name):
    """What the gap of row `name` is built from, meshed once and then kept."""
    path = CACHE / f"tip_planes_{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    import ohp_coarse  # noqa: PLC0415
    import ohp_stack  # noqa: PLC0415
    import yaml  # noqa: PLC0415

    from turbigen.config import Config  # noqa: PLC0415

    ohp_coarse.HALF = True
    file = CONFIGS / name / "config.yaml"
    if not file.exists():
        file = Path(__file__).parent / "cases" / f"{name}.yaml"
    doc = yaml.safe_load(file.read_text())
    for key, value in ohp_stack.SETTINGS.items():
        ohp_coarse.set_option(doc["mesh"], key, value)
    config = Config.from_dict(doc)
    machine = config.design()
    row = ohp_stack.Row(machine, config.mesh)
    spf, jtip = config.mesh._span_grid(machine, config.mesh.wall_spacing(machine))
    sections = np.linspace(0.0, 1.0, 17)
    done = row.smooth_all(sections)
    kept = {}
    build = ohp_stack.tip_gap

    def keep(row, mesher, lay, planes, F, jtip):
        made = build(row, mesher, lay, planes, F, jtip)
        kept.update(
            planes=given(machine.rows[0].blade, lay, planes[jtip:], F[jtip:]),
            before=made[0],
        )
        return made

    ohp_stack.stack(
        row,
        spf,
        dict(zip(sections, [d[0] for d in done])),
        row.across,
        jtip=jtip,
        build_gap=keep,
    )
    CACHE.mkdir(exist_ok=True)
    path.write_bytes(pickle.dumps(kept))
    return kept


def given(blade, lay, planes, F):
    """What :class:`Section` needs of each of `planes`, refined to blocks `F`."""
    out = []
    for plane, blocks in zip(planes, F):
        wall = ohpmesh._closed_wall(blade, plane["cmap"])[0]
        s = np.linspace(0.0, ember.util.arc_length(wall), 2001)
        W = np.asarray(blocks[0][:, 0], dtype=float)
        out.append(
            {
                "W": W,
                "wall": ohpmesh._at_arc(wall, s),
                "sides": ohpmesh._surfaces(blade, plane["cmap"], plane["cmap"].spf),
                "d_wall": lay.d_wall / plane["cmap"].xr_from_mp(W[:, 0])[:, 1],
            }
        )
    return out


def gap(planes, match=False, **how):
    """The O and H blocks (ni, n_plane, nk, 2) on every one of `planes`, as
    :func:`given` has them, from the corners and numbers best on the first, and
    those, and how many grids were tried."""
    sections = [Section(**p) for p in planes]
    (_, corners, x), tried = search(sections[0], match=match, **how)
    made = [s.blocks(corners, x, match) for s in sections]
    if any(m is None for m in made):
        bad = [j for j, m in enumerate(made) if m is None]
        raise ValueError(f"No tip gap from the same numbers on planes {bad} of it.")
    return [np.stack(b, axis=1) for b in zip(*made)], corners, x, tried


def kernels():
    """`ohp_tip.f90` compiled, the first time and whenever it has changed."""
    source = Path(__file__).with_suffix(".f90")
    mark = hashlib.sha1(source.read_bytes()).hexdigest()[:10]
    name = f"ohp_tip_{mark}"
    if not list(CACHE.glob(f"{name}*.so")):
        CACHE.mkdir(exist_ok=True)
        flags = "-O3 -march=native -funroll-loops"
        subprocess.run(
            [sys.executable, "-m", "numpy.f2py", "-c", "--backend", "meson"]
            + [f"--f90flags={flags}", "-m", name, str(source)],
            cwd=CACHE,
            check=True,
            capture_output=True,
        )
    sys.path.insert(0, str(CACHE))
    return importlib.import_module(name)


def _ratios(n=N_O, m=400):
    """First cells, as fractions of a line, and the places of its `n + 1` nodes,
    growing at one rate from each."""
    rate = np.linspace(1.0, 4.0, m)
    cell = rate[:, None] ** np.arange(n)
    at = np.cumsum(cell / cell.sum(1, keepdims=True), axis=1)
    at = np.concatenate((np.zeros((m, 1)), at), axis=1)
    return at[::-1, 1], at[::-1]


class Section:
    """The blade at the top, and the gap's blocks inside it from any numbers."""

    def __init__(self, W, wall, sides, d_wall):
        self.W, self.d_wall = W, d_wall
        self.n = len(W) - 1
        self.s = ohpmesh._wall_arc({"wall": wall}, W)
        self.S = ember.util.arc_length(wall)
        # The offset face, at places all round the outline, twice and a bit
        self.grid = np.linspace(0.0, self.S, 801)
        P = ohpmesh._at_arc(wall, self.grid % self.S)
        eps = self.S / 800
        t = ohpmesh._at_arc(wall, (self.grid + eps) % self.S)
        t -= ohpmesh._at_arc(wall, (self.grid - eps) % self.S)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        self.inward = np.stack((t[:, 1], -t[:, 0]), axis=1)
        if np.sum(self.inward * (P.mean(0) - P)) < 0.0:
            self.inward = -self.inward
        self.P = P
        camber = 0.5 * (sides[0] + sides[1])
        s = np.linspace(0.0, ember.util.arc_length(camber), 201)
        self.camber = ohpmesh._at_arc(camber, s)
        self.s_camber = ember.util.cum_arc_length(self.camber)
        self.normal_W = self._at(self.s, self.inward)
        self.i_nose = int(np.argmin(W[:, 0]))
        self.first, self.places = _ratios()
        # How far along the camber the offset face is, at a usual thickness: only
        # to pair the nodes across by, and slow to find for every grid tried
        self.k = kernels()
        self.r, self.along, self.r_max = self.k.radius_level(
            P, self.inward, wall, START[0], self.s_camber, self.camber
        )
        self.args = (
            *(np.asfortranarray(a) for a in (W, self.s, self.normal_W, d_wall, P)),
            *(np.asfortranarray(a) for a in (self.inward, self.r, self.along)),
            *(self.S, self.r_max, self.first, np.asfortranarray(self.places)),
        )

    def blocks(self, corners, x, match=False):
        """As :meth:`build`, compiled."""
        iA, iB, iC, _ = corners
        O, H, ok = self.k.gap_blocks(
            *self.args, corners, x, match, ni=iB - iA + 1, nk=iC - iB + 1
        )
        return (O, H) if ok else None

    def score(self, corners, x, match=False, by_step=8.0):
        """As :func:`score` of :meth:`build`, compiled."""
        return self.k.gap_score(*self.args, corners, x, match, by_step)

    def _at(self, s, values):
        s = np.mod(s, self.S)
        return np.stack([np.interp(s, self.grid, v) for v in values.T], axis=-1)

    def inner(self, s, t_O):
        """The outline at arc lengths `s` offset inwards, by `t_O` of the blade's
        greatest thickness or half the way to the middle if less, rounded off."""
        a, b = 2.0 * t_O * self.r_max, 0.5 * np.interp(s % self.S, self.grid, self.r)
        return (
            self._at(s, self.P)
            + self._at(s, self.inward) * ((a**-4.0 + b**-4.0) ** -0.25)[..., None]
        )

    def level(self, P):
        """How far along the camber line points `P` are."""
        seg = np.diff(self.camber, axis=0)
        rel = P[:, None] - self.camber[None, :-1]
        u = np.clip((rel * seg).sum(-1) / (seg**2).sum(-1), 0.0, 1.0)
        near = ((rel - u[..., None] * seg) ** 2).sum(-1).argmin(1)
        i = np.arange(len(P))
        return self.s_camber[near] + u[i, near] * np.diff(self.s_camber)[near]

    def build(self, corners, x):
        """The O block (n + 1, 9, 2), from its inner face out, and the H block,
        from the nose and from the side the outline starts along, or None if the
        numbers put them out of order."""
        iA, iB, iC, iD = corners
        t_O, *slides, reach, even, square = x
        W, s, n = self.W, self.s, self.n
        half = np.interp(s[list(corners)] % self.S, self.grid, self.r)
        moved = s.copy()
        for (i, j), (a, b) in (((iA, iB), (0, 1)), ((iC, iD), (2, 3))):
            here = s[i : j + 1]
            moved[i : j + 1] += slides[a] * half[a] * np.exp(
                -(here - s[i]) / (reach * half[a])
            ) + slides[b] * half[b] * np.exp((here - s[j]) / (reach * half[b]))
            if (np.diff(moved[i : j + 1]) <= 0.0).any():
                return None
        face = self.inner(moved, t_O)

        # The ends, straight from side to side, and their nodes
        def end(P, Q, along):
            f = (along - along[0]) / (along[-1] - along[0])
            f = even * np.linspace(0.0, 1.0, len(f)) + (1.0 - even) * f
            return P + f[:, None] * (Q - P)

        nose = end(face[iB], face[iC], s[iB : iC + 1])
        round_tail = np.concatenate((s[iD:], s[1 : iA + 1] + self.S))
        tail = end(face[iD], face[iA], round_tail)
        face[iB : iC + 1] = nose
        face[iD:] = tail[: n - iD + 1]
        face[: iA + 1] = tail[n - iD :]

        # Lines out to the outline, bent to meet it square
        L = np.linalg.norm(W - face, axis=1)
        mid = W + (0.5 * square * L)[:, None] * self.normal_W
        mid = mid + 0.5 * (1.0 - square) * (face - W)
        first = np.clip(self.d_wall / L, self.first[0], self.first[-1])
        u = np.stack([np.interp(first, self.first, p) for p in self.places.T], axis=1)
        u = u[..., None]
        O = (1.0 - u) ** 2 * W[:, None] + 2.0 * u * (1.0 - u) * mid[:, None]
        O = (O + u**2 * face[:, None])[:, ::-1]

        # The H block: nodes on the far side level with those on this, from its
        # nose corner to its tail one, then straight across, the ends spaced as theirs
        lower = face[iA : iB + 1][::-1]
        far = face[iC : iD + 1]
        c_lo, c_far = (
            np.interp(q % self.S, self.grid, self.along)
            for q in (moved[iA : iB + 1][::-1], moved[iC : iD + 1])
        )
        if (np.diff(c_lo) <= 0.0).any() or (np.diff(c_far) <= 0.0).any():
            return None
        span = c_lo[-1] - c_lo[0]
        f = (c_lo - c_lo[0]) / span
        a, b = (c_far[0] - c_lo[0]) / span, (c_far[-1] - c_lo[-1]) / span
        fade = max(0.5 * (half[1] + half[2]) / span, 0.02) * 4.0
        at = f + a * np.exp(-f / fade) + b * np.exp((f - 1.0) / fade)
        at = np.clip(at, a, 1.0 + b)
        at[0], at[-1] = a, 1.0 + b
        if (np.diff(at) <= 0.0).any():
            return None
        c_far = (c_far - c_lo[0]) / span
        # Between its nodes on the offset face itself, not chords of it
        s_far = np.interp(at, c_far, moved[iC : iD + 1])
        upper = self.inner(s_far, t_O)
        upper[[0, -1]] = far[[0, -1]]
        m = len(nose)
        k = np.linspace(0.0, 1.0, m)
        H = lower[:, None] + k[None, :, None] * (upper - lower)[:, None]
        width = np.linalg.norm(upper - lower, axis=1)
        go = np.concatenate(
            ([0.0], np.cumsum(np.linalg.norm(np.diff(lower, axis=0), axis=1)))
        )
        near = np.exp(-((go / width[0]) ** 2))
        back = np.exp(-(((go[-1] - go) / width[-1]) ** 2))
        near[-1] = back[0] = 0.0
        H = H + near[:, None, None] * (nose - H[0])
        H = H + back[:, None, None] * (tail[::-1] - H[-1])
        return O, H


def skew(B):
    """How far every corner of block `B` (ni, nk, 2) is from square [deg], over 90
    if it is folded."""
    di, dk = np.diff(B, axis=0), np.diff(B, axis=1)
    out = []
    for u in (di[:, :-1], di[:, 1:]):
        for v in (dk[:-1], dk[1:]):
            cross = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
            out.append(np.abs(90.0 - np.degrees(np.arctan2(cross, (u * v).sum(-1)))))
    return np.stack(out)


def worst(B):
    """The worst corner of `B`, 90 if square, none or less if folded."""
    return 90.0 - float(skew(B).max())


def step(B):
    """The most any cell is longer or shorter than the next, along and across."""
    out = []
    for axis in (0, 1):
        L = np.linalg.norm(np.diff(B, axis=axis), axis=-1)
        out.append(float(np.exp(np.abs(np.diff(np.log(L), axis=axis)).max())))
    return out


def _most(x, scale):
    """A smooth greatest of `x`, over it by a little for every other near it."""
    top = x.max()
    return top + scale * np.log(np.exp((x - top) / scale).sum())


def score(blocks, by_step=8.0):
    """What is made least: the greatest departure from square [deg], smoothed, and
    `by_step` for every factor of e that cells side by side differ by."""
    if blocks is None:
        return 1e3
    L = [np.linalg.norm(np.diff(B, axis=0), axis=-1) for B in blocks]
    if min(x.min() for x in L) <= 0.0:
        return 1e3
    # Over both blocks at once: each by itself, one is made better than it need be
    # at the other's cost
    off = np.concatenate([skew(B).ravel() for B in blocks])
    steps = np.concatenate([np.abs(np.diff(np.log(x), axis=0)).ravel() for x in L])
    return _most(off, 2.0) + by_step * _most(steps, 0.1)


def search(section, n_keep=1, n_step=120, n_hop=40, match=False):
    """The best corners and numbers for `section`, and how many grids were tried:
    all choices of corners from the same numbers, then the numbers for the best
    few of those, then the corners again around the best. With `match`, only
    corners with as many cells between them on either side."""
    n, nose = section.n, section.i_nose
    tried = 0

    def legal(c):
        iA, iB, iC, iD = c
        return (
            0 < iA < iB - 4
            and iC + 4 < iD < n
            and iC - iB == iA + n - iD
            and (not match or iB - iA == iD - iC)
        )

    def value(c, x):
        nonlocal tried
        tried += 1
        if (x < LOW).any() or (x > HIGH).any():
            off = np.maximum(LOW - x, 0.0) + np.maximum(x - HIGH, 0.0)
            return 1e3 * (1.0 + off.sum())
        return section.score(c, x, match)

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
    for m, a, b in itertools.product(ROUND, range(-6, 7, 2), range(-6, 7, 2)):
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
    some.sort(key=lambda q: q[0])
    # The best for each count, so that one count does not take every place
    keep = {}
    for q in some:
        keep.setdefault(q[1][2] - q[1][1], q)
    keep = sorted(keep.values(), key=lambda q: q[0])[:n_keep]
    found = min((best_for(c, START) for _, c in keep), key=lambda q: q[0])
    for hop in (2, 1):
        for _ in range(6):
            _, (iA, iB, iC, iD), x = found
            near = [
                (iA + a, iB + b, iC + b, iD + a)
                for a, b in (
                    ((hop, hop), (-hop, -hop))
                    if match
                    else ((hop, 0), (-hop, 0), (0, hop), (0, -hop))
                )
            ]
            tries = [best_for(c, x, n_hop) for c in near if legal(c)]
            new = min(tries, key=lambda q: q[0])
            if new[0] >= found[0] - 0.05:
                break
            found = new
    return best_for(found[1], found[2]), tried


def run(job):
    """Search for a row's gap."""
    name, how = job
    warnings.simplefilter("ignore")
    kept = cases(name)
    t = time.perf_counter()
    blocks, corners, x, tried = gap(kept["planes"], **how)
    return name, kept["before"], blocks, corners, x, tried, time.perf_counter() - t


def plot(results, path):
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, axes = plt.subplots(
        len(results), 4, figsize=(22, 5.5 * len(results)), squeeze=False
    )
    for row, (name, before, blocks, *_) in zip(axes, results):
        for a, pair in enumerate((before, blocks)):
            O, H = (b[:, 0] for b in pair)
            for b, i in enumerate((int(np.argmin(O[:, -1, 0])), 0)):
                ax = row[2 * b + a]
                for B, color in ((O, "C0"), (H, "0.35")):
                    ax.plot(B[..., 0], B[..., 1], color=color, lw=0.5)
                    ax.plot(B[..., 0].T, B[..., 1].T, color=color, lw=0.5)
                P = O[i, -1]
                z = (
                    1.6 * np.linalg.norm(H[0, 0] - H[0, -1])
                    if b == 0
                    else (2.2 * np.linalg.norm(H[-1, 0] - H[-1, -1]))
                )
                z = max(
                    z, 1.3 * np.linalg.norm(P - (H[0] if b == 0 else H[-1]).mean(0))
                )
                ax.set_xlim(P[0] - z, P[0] + z)
                ax.set_ylim(P[1] - z, P[1] + z)
                ax.set_aspect("equal")
                ax.set_title(
                    f"{name} {'now' if a == 0 else 'searched'}, "
                    f"{'nose' if b == 0 else 'tail'}: O {worst(O):.0f}, H {worst(H):.0f}"
                )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="*", default=CASES)
    parser.add_argument("-o", type=Path, help="PDF to plot to")
    parser.add_argument("--keep", type=int, default=1, help="counts searched from")
    parser.add_argument("--steps", type=int, default=120, help="grids tried from each")
    parser.add_argument("--hop", type=int, default=40, help="and from each move")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    # Once, and not by every process at the same time
    kernels()
    with Pool(min(args.jobs, len(args.cases))) as pool:
        how = {"n_keep": args.keep, "n_step": args.steps, "n_hop": args.hop}
        results = pool.map(run, [(c, how) for c in args.cases], chunksize=1)
    for name, before, blocks, corners, x, tried, t in results:
        print(
            f"{name:22s} corners {corners} of {len(blocks[0]) - 1}, {tried} grids, {t:.1f} s"
        )
        for what, B0, B in zip("OH", before, blocks):
            on = [[worst(b[:, j]) for j in range(b.shape[1])] for b in (B0, B)]
            print(
                f"{'':10s}{what} worst {on[0][0]:5.1f} > {on[1][0]:5.1f} at the tip, "
                f"{min(on[0]):5.1f} > {min(on[1]):5.1f} up to the casing; steps along "
                f"{max(step(B0[:, j])[0] for j in range(B.shape[1])):5.2f} > "
                f"{max(step(B[:, j])[0] for j in range(B.shape[1])):5.2f}"
            )
        print(f"{'':10s}" + ", ".join(f"{k} {v:.2f}" for k, v in zip(NAMES, x)))
    if args.o:
        plot(results, args.o)


if __name__ == "__main__":
    main()
