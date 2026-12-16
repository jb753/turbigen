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

import numpy as np
import ohp_coarse
import yaml
from ohp_coarse import POOR, Smoother, load, refine, section, set_option, steps
from scipy.interpolate import CubicSpline, PchipInterpolator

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

    def smooth(self, spf):
        """The same once settled and polished."""
        s, lay, mesher = self.start(spf)
        how = s.settle()
        s._sweep(1)
        s.polished(mesher, keep=True)
        return s, lay, how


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


def between(spf, at, curve):
    """Return a function of span giving the places of :func:`places` on curves
    through those of `at`, at span fractions `spf`."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--planes", type=int, default=17, help="sections smoothed")
    parser.add_argument("--every", type=int, default=2, help="keep one in this many")
    parser.add_argument("--curve", choices=("spline", "pchip"), default="spline")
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
        done = [row.smooth(x) for x in spf]
        t_smooth = time.perf_counter() - t

        # The fewest cells across the O block that suit every section
        tries = {
            m: max(judge(s, lay, m)[1]["grow"] for s, lay, _ in done) for m in (12, 16)
        }
        across = next((m for m, g in tries.items() if g <= 1.3), 16)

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
                "off": [float(np.median(off)), float(np.percentile(off, 95)), float(off.max())],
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
