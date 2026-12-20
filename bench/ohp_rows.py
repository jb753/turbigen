"""Mesh random rows and stages with the passage mesher, and say how good they are.

The cases are those of :func:`ohp_sweep.mixed`: each a stage or a single row, with
ducts and a gap between rows of random lengths; and those of :func:`ohp_sweep.edges`:
rotors with noses and trailing edges from thick to thin. What is found of each mesh is kept
in a file of its own, and not made again if it is there.

Usage::

    uv run python bench/ohp_rows.py -n 32              # 32 designs a machine
    uv run python bench/ohp_rows.py --only comp_001_stage --again
    uv run python bench/ohp_rows.py -n 32 --summary    # of what there is
"""

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import ember.block
import numpy as np
import ohp_stage  # noqa: F401
import ohp_sweep

from turbigen._mesh.clusterfunc.exceptions import ClusteringException
from turbigen.config import Config
from turbigen._mesh.ohpplane import _cell_angles

OUT = Path("runs/ohp_rows")
POOR = 30.0


def cartesian(b):
    x, r, t = np.moveaxis(b, -1, 0)
    return np.stack((x, r * np.cos(t), r * np.sin(t)), axis=-1)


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


def judge_steps(blocks):
    """The most any cell of `blocks` (ni, nj, nk, 3) is longer or shorter than the
    next, along the grid lines on a section and up the span."""
    out = []
    for axes in ((0, 2), (1,)):
        most = 1.0
        for X in map(cartesian, blocks):
            for axis in axes:
                d = np.log(np.linalg.norm(np.diff(X, axis=axis), axis=-1))
                if d.shape[axis] > 1:
                    most = max(most, np.exp(np.abs(np.diff(d, axis=axis)).max()))
        out.append(float(most))
    return out


def judge_wall(O, d_wall):
    """How long the first cells off the blade are over the `d_wall` wanted, at the
    middle, and the share within a fifth of it; the growth across the O block `O` that all
    but a twentieth of its lines keep to; and the cells across it."""
    d = np.linalg.norm(np.diff(cartesian(O), axis=2), axis=-1)
    first = d[..., 0] / d_wall
    grow = np.abs(np.diff(np.log(d), axis=2)).max(2)
    return {
        "first": float(np.median(first)),
        "near": float(((first > 0.79) & (first < 1.21)).mean()),
        "grow": float(np.exp(np.percentile(grow, 95))),
        "across": d.shape[2],
    }


def judge_row(B, spf):
    """What there is to say of one row's blocks: of the six round the blade, the
    two beyond, and of the tip gap."""
    out = {}
    for name, some in (("main", B[:6]), ("ends", B[6:8])):
        q = judge_3d(some, spf)
        out[name] = {k: q[k] for k in ("corner", "folded", "bend", "lean", "cells")}
        out[name]["step"], out[name]["step_span"] = judge_steps(some)
        out[name]["poor"] = int(
            sum(
                (_cell_angles(X[:, j]) < POOR).sum()
                for X in map(cartesian, some)
                for j in range(X.shape[1])
            )
        )
    out["cut"] = judge_cut(B[:8])["step"][0]
    if len(B) > 8:
        g = judge_gap(*B[8:])
        out["gap"] = {
            "corner": min(g[k]["corner"] for k in "OH"),
            "folded": g["O"]["folded"] + g["H"]["folded"],
            "step": max(g[k]["step"][0] for k in "OH"),
            "grow": g["O"]["step"][1],
        }
    return out


def judge_mixing(before, after):
    """How two rows meet at the mixing plane between them: how far the nodes of one
    are off the line across the pitch the other's are on, over the span; and how
    many times longer the cells are on one side than the other, the most of any
    plane's mean."""
    a, b = before[7], after[6]
    span = float(np.ptp(a[-1, :, 0, 1]))
    at = [X[..., :2].mean(1) for X in (a[-1], b[0])]
    off = max(
        float(np.abs(X[..., :2] - m[:, None]).max()) for X in (a[-1], b[0]) for m in at
    )
    d = [
        np.linalg.norm(np.diff(cartesian(X), axis=0), axis=-1).mean(-1)
        for X in (a[-2:], b[:2])
    ]
    return {
        "off": off / span,
        "step": float(np.exp(np.abs(np.log(d[0] / d[1])).max())),
    }


def job(args):
    name, case, folder = args
    path = folder / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    out = {"case": name, "gaps": case["design"]["gaps"]}
    t = time.perf_counter()
    try:
        config = Config.from_dict(case["doc"])
        machine, mesher = config.design(), config.mesh
        spacing = mesher.wall_spacing(machine)
        flat = [np.asarray(b.xrt, float) for b in mesher.forward(machine, spacing)]
        out["t"] = time.perf_counter() - t
        spf, _ = mesher._span_grid(machine, spacing)
        rows = []
        for row in machine.rows:
            m = 10 if row.tip_gap else 8
            rows.append(flat[:m])
            flat = flat[m:]
        out["rows"] = [judge_row(B, spf) for B in rows]
        for row, B, d in zip(out["rows"], rows, spacing.surface):
            row["wall"] = judge_wall(B[0], float(d))
        out["mixing"] = [judge_mixing(a, b) for a, b in zip(rows[:-1], rows[1:])]
    except (Exception, ClusteringException) as e:
        # A clustering failure is a BaseException, which would end this process and
        # leave the pool to wait for it for good
        out["error"] = f"{type(e).__name__}: {e}"
    path.write_text(json.dumps(out, default=float) + "\n")
    return out


def summary(results):
    """Print what there is to say of all the results together."""
    for kind in ("rotor", "stator", "stage", "edges"):
        q = [r for r in results if r["case"].endswith(kind)]
        bad = [r for r in q if "error" in r]
        rows = [x for r in q if "error" not in r for x in r["rows"]]
        if not rows:
            print(f"{kind:6s}: {len(q)} cases, {len(bad)} failed")
            continue

        def of(part, key):
            return np.array([x[part][key] for x in rows if part in x])

        main, ends = of("main", "corner"), of("ends", "corner")
        parts = ("main", "ends", "gap")
        text = (
            f"{kind:6s}: {len(q)} cases, {len(bad)} failed, "
            f"{sum(of(k, 'folded').sum() for k in parts)} folded | main "
            f"{np.median(main):.0f}, {main.min():.0f}, {(main < POOR).sum()} rows "
            f"under {POOR:.0f} | ends {np.median(ends):.0f}, {ends.min():.0f} | "
            f"bend {np.median(of('main', 'bend')):.0f}, "
            f"{of('main', 'bend').max():.0f} main, "
            f"{np.median(of('ends', 'bend')):.0f}, {of('ends', 'bend').max():.0f} "
            f"ends | at the cut {max(x['cut'] for x in rows):.2f} | "
        )
        gap = of("gap", "corner")
        if len(gap):
            grow = of("gap", "grow")
            text += (
                f"gap {np.median(gap):.0f}, {gap.min():.0f}, growth off the edge "
                f"{np.median(grow):.2f}, {grow.max():.2f} | "
            )
        mix = [m for r in q if "error" not in r for m in r["mixing"]]
        if mix:
            step = [m["step"] for m in mix]
            text += (
                f"mixing off {max(m['off'] for m in mix):.1e} of span, step "
                f"{np.median(step):.2f}, {max(step):.2f} | "
            )
        cells = sum(of(k, "cells").sum() for k in ("main", "ends"))
        t = np.median([r["t"] for r in q if "error" not in r])
        print(text + f"{cells / 1e6:.0f}M cells, {t:.0f} s")
        for r in bad:
            print(f"    {r['case']}: {r['error'][:150]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-n", type=int, default=32, help="designs a machine")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", nargs="+", help="cases by name")
    parser.add_argument("-j", "--jobs", type=int, default=16)
    parser.add_argument("-o", type=Path, default=OUT)
    parser.add_argument("--again", action="store_true", help="even if there")
    parser.add_argument("--summary", action="store_true", help="make none")
    args = parser.parse_args()
    args.o.mkdir(parents=True, exist_ok=True)
    cases = ohp_sweep.mixed(args.n, args.seed) | ohp_sweep.edges(args.n, args.seed)
    if args.only:
        cases = {k: cases[k] for k in args.only}
    jobs = [(k, c, args.o) for k, c in cases.items()]
    if args.again:
        for k in cases:
            (args.o / f"{k}.json").unlink(missing_ok=True)
    if args.summary:
        jobs = [j for j in jobs if (args.o / f"{j[0]}.json").exists()]
    results = []
    with Pool(min(args.jobs, max(len(jobs), 1))) as pool:
        for r in pool.imap_unordered(job, jobs, chunksize=1):
            results.append(r)
            if args.summary:
                continue
            got = r.get("error") or ", ".join(
                f"main {x['main']['corner']:.0f} ends {x['ends']['corner']:.0f}"
                for x in r["rows"]
            )
            print(f"{r['case']:18s} {got[:150]}", flush=True)
    summary(results)


if __name__ == "__main__":
    main()
