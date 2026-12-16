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
from pathlib import Path

import ember.block
import numpy as np
import ohp_coarse
import yaml
from ohp_coarse import POOR, Smoother, load, refine, section, set_option, steps
from scipy.interpolate import CubicSpline, PchipInterpolator, make_lsq_spline

from turbigen.config import Config
from turbigen.ohpmesh import LABELS, _at_arc, _cell_angles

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

    def smooth(self, spf, near=None):
        """The same once settled and polished, started from section `near` as it
        settled, if given. Also that, before the polish."""
        s, lay, mesher = self.start(spf)
        if near is None:
            how = s.settle()
        else:
            put(s, *near)
            how = s.settle(start=50)
        s._sweep(1)
        rest = places(s)
        s.polished(mesher, keep=True)
        return s, lay, how, rest

    def smooth_all(self, spf, warm=True):
        """Every section of `spf`, out from the middle one either way, each
        started from the one before, so that they come to rest alike: started
        apart, each stops a cell or so from where the next does."""
        mid = len(spf) // 2
        done = {mid: self.smooth(spf[mid])}
        for way in (range(mid + 1, len(spf)), range(mid - 1, -1, -1)):
            last = mid
            for j in way:
                near = done[last][3] if warm else None
                done[j] = self.smooth(spf[j], near)
                last = j
        return [done[j][:3] for j in range(len(spf))]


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


def stack(row, spf, done, across, curve="spline"):
    """Return the refined blocks of `row` in 3D, (ni, nj, nk, 3) each of axial,
    radial and angular coordinates, on span fractions `spf`, from the smoothed
    sections `done` by span fraction. Without the inlet and outlet blocks."""
    at = between(np.array(list(done)), [places(s) for s in done.values()], curve)
    planes = []
    for x in spf:
        s, lay, _ = row.start(x)
        put(s, *at(x))
        F = refine(s, lay, across=across)[0]
        cmap = s.plane["cmap"]
        planes.append(
            [np.concatenate((cmap.xr_from_mp(b[..., 0]), b[..., 1:]), -1) for b in F]
        )
    return [np.stack(b, axis=1) for b in zip(*planes)]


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


def compare(name, doc, row, done, across, args):
    """Stack `row` and print what it is like beside the mesher's own mesh of it,
    both with no tip gap."""
    machine, mesher, _ = row.args
    spf, _ = mesher._span_grid(machine, mesher.wall_spacing(machine))
    t = time.perf_counter()
    mine = stack(row, spf, done, across, args.curve)
    t_stack = time.perf_counter() - t

    doc = yaml.safe_load(yaml.safe_dump(doc))
    for blade in doc["blades"]:
        blade["tip"] = 0.0
    for key in SETTINGS:
        doc["mesh"].get("tune", {}).pop(key, None)
    config = Config.from_dict(doc)
    other = config.design()
    t = time.perf_counter()
    blocks = config.mesh.forward(other, config.mesh.wall_spacing(other))
    t_own = time.perf_counter() - t
    theirs = [np.asarray(b.xrt, dtype=float) for b in blocks][:6]
    spf_own, _ = config.mesh._span_grid(other, config.mesh.wall_spacing(other))
    for who, B, x, t in (("new", mine, spf, t_stack), ("now", theirs, spf_own, t_own)):
        q = judge_3d(B, x)
        print(
            f"{Path(name).stem:22s} {who}: {q['folded']} folded, corner "
            f"{q['corner']:.1f}, lean {q['lean']:.0f} at {q['lean_at']:.2f} "
            f"({100 * q['leaning']:.2f}% over 45), bend {q['bend']:.1f} at "
            f"{q['bend_at']:.2f}, {B[0].shape[1]} planes, {q['cells'] / 1e6:.2f}M cells, "
            f"{t:.0f} s",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--planes", type=int, default=17, help="sections smoothed")
    parser.add_argument("--every", type=int, default=2, help="keep one in this many")
    parser.add_argument(
        "--cold", action="store_true", help="smooth every section from scratch"
    )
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
        done = row.smooth_all(spf, not args.cold)
        n = [s.n_done for s, _, _ in done]
        print(f"{Path(name).stem}: {sum(n)} sweeps, {max(n)} at most in a section")
        t_smooth = time.perf_counter() - t

        # The fewest cells across the O block that suit every section
        tries = {
            m: max(judge(s, lay, m)[1]["grow"] for s, lay, _ in done) for m in (12, 16)
        }
        across = next((m for m, g in tries.items() if g <= 1.3), 16)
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
