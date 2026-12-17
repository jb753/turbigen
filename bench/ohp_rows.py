"""Mesh random rows and stages with `ohp_stack.py` and with the mesher, and compare.

The cases are those of :func:`ohp_sweep.mixed`: each a stage or a single row, with
ducts and a gap between rows of random lengths. What is found of each mesh is kept
in a file of its own, and not made again if it is there.

Usage::

    uv run python bench/ohp_rows.py -n 32              # 32 designs a machine
    uv run python bench/ohp_rows.py --only comp_001_stage --again
    uv run python bench/ohp_rows.py -n 32 --summary    # of what there is
"""

import argparse
import contextlib
import io
import json
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import ohp_coarse
import ohp_stack
import ohp_stage  # noqa: F401
import ohp_sweep
import ohp_tip
import yaml

from turbigen.clusterfunc.exceptions import ClusteringException
from turbigen.config import Config

OUT = Path("runs/ohp_rows")
POOR = 30.0


def cartesian(b):
    x, r, t = np.moveaxis(b, -1, 0)
    return np.stack((x, r * np.cos(t), r * np.sin(t)), axis=-1)


def judge_row(B, spf):
    """What there is to say of one row's blocks: of the six round the blade, the
    two beyond, and of the tip gap."""
    out = {}
    for name, some in (("main", B[:6]), ("ends", B[6:8])):
        q = ohp_stack.judge_3d(some, spf)
        out[name] = {k: q[k] for k in ("corner", "folded", "bend", "lean", "cells")}
        out[name]["poor"] = int(
            sum(
                (ohp_stack._cell_angles(X[:, j]) < POOR).sum()
                for X in map(cartesian, some)
                for j in range(X.shape[1])
            )
        )
    out["cut"] = ohp_stack.judge_cut(B[:8])["step"][0]
    if len(B) > 8:
        g = ohp_stack.judge_gap(*B[8:])
        out["gap"] = {
            "corner": min(g[k]["corner"] for k in "OH"),
            "folded": g["O"]["folded"] + g["H"]["folded"],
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
    name, case, who, folder = args
    path = folder / f"{name}.{who}.json"
    if path.exists():
        return json.loads(path.read_text())
    warnings.simplefilter("ignore")
    out = {"case": name, "who": who, "gaps": case["design"]["gaps"]}
    doc = yaml.safe_load(yaml.safe_dump(case["doc"]))
    t = time.perf_counter()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            if who == "new":
                ohp_coarse.HALF = True
                for key, value in ohp_stack.SETTINGS.items():
                    ohp_coarse.set_option(doc["mesh"], key, value)
                config = Config.from_dict(doc)
                machine = config.design()
                rows, spf, out["said"] = ohp_stack.mesh_rows(
                    machine, config.mesh, threads=1
                )
            else:
                config = Config.from_dict(doc)
                machine = config.design()
                spacing = config.mesh.wall_spacing(machine)
                flat = [
                    np.asarray(b.xrt, dtype=float)
                    for b in config.mesh.forward(machine, spacing)
                ]
                spf, _ = config.mesh._span_grid(machine, spacing)
                rows = []
                for row in machine.rows:
                    m = 10 if row.tip_gap else 8
                    rows.append(flat[:m])
                    flat = flat[m:]
        out["t"] = time.perf_counter() - t
        out["rows"] = [judge_row(B, spf) for B in rows]
        out["mixing"] = [judge_mixing(a, b) for a, b in zip(rows[:-1], rows[1:])]
    except (Exception, ClusteringException) as e:
        # A clustering failure is a BaseException, which would end this process and
        # leave the pool to wait for it for good
        out["error"] = f"{type(e).__name__}: {e}"
    path.write_text(json.dumps(out, default=float) + "\n")
    return out


def summary(results):
    """Print what there is to say of all the results together."""
    for kind in ("rotor", "stator", "stage"):
        for who in ("now", "new"):
            q = [r for r in results if r["case"].endswith(kind) and r["who"] == who]
            bad = [r for r in q if "error" in r]
            rows = [x for r in q if "error" not in r for x in r["rows"]]
            if not rows:
                print(f"{kind:6s} {who}: {len(q)} cases, {len(bad)} failed")
                continue

            def of(part, key):
                return np.array([x[part][key] for x in rows if part in x])

            main, ends = of("main", "corner"), of("ends", "corner")
            parts = ("main", "ends", "gap")
            text = (
                f"{kind:6s} {who}: {len(q)} cases, {len(bad)} failed, "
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
                text += f"gap {np.median(gap):.0f}, {gap.min():.0f} | "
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
    parser.add_argument("--who", nargs="+", default=("now", "new"))
    parser.add_argument("-j", "--jobs", type=int, default=16)
    parser.add_argument("-o", type=Path, default=OUT)
    parser.add_argument("--pull", type=float, default=ohp_stack.PULL)
    parser.add_argument("--again", action="store_true", help="even if there")
    parser.add_argument("--summary", action="store_true", help="make none")
    args = parser.parse_args()
    args.o.mkdir(parents=True, exist_ok=True)
    cases = ohp_sweep.mixed(args.n, args.seed)
    if args.only:
        cases = {k: cases[k] for k in args.only}
    jobs = [(k, c, who, args.o) for who in args.who for k, c in cases.items()]
    if args.again:
        for k, _, who, _ in jobs:
            (args.o / f"{k}.{who}.json").unlink(missing_ok=True)
    if args.summary:
        jobs = [j for j in jobs if (args.o / f"{j[0]}.{j[2]}.json").exists()]
    ohp_tip.kernels()
    ohp_stack.PULL = args.pull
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
            print(f"{r['case']:18s} {r['who']}: {got[:150]}", flush=True)
    summary(results)


if __name__ == "__main__":
    main()
