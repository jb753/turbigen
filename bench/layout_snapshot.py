"""Record, and compare against, every array the coordinate layout can change.

A refactor of the layout of coordinate arrays should change no number. This
records what every producer and consumer of coordinates gives on a fixed set
of cases, and compares a later run with it: the same shape and dtype, and
values equal to within a few ulp of the largest in the array, which is what a
reduction taken in another order moves. Arrays not exactly equal are counted
and listed apart from those that differ.

Arrays are recorded with their components last. Where a producer still gives
them first, `_last` turns them round here, and goes as the producer flips.

Usage::

    uv run python bench/layout_snapshot.py --record   # write the snapshot
    uv run python bench/layout_snapshot.py            # compare with it
    uv run python bench/layout_snapshot.py hmesh      # only the groups named
    uv run python bench/layout_snapshot.py ohpmesh --cases cascade_ohp
    uv run python bench/layout_snapshot.py --jobs 5   # meshes in parallel
    uv run python bench/layout_snapshot.py --tune     # the mesher's options

With `--tune`, the passage mesher is run cheaply with the options the other
cases leave off, recorded in a second file; only that these repeat matters,
not that the meshes are good.
"""

# The imports follow the thread counts, which they read
# ruff: noqa: E402

import os

# One thread, so that a march and a sparse solve repeat to the last bit; set
# before anything that reads them is imported
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import concurrent.futures
import copy
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tests" / "turbigen"))

import matplotlib.pyplot as plt
import ohp_mesh
from test_cli import RUN_CASE

import turbigen.blade
import turbigen.util
from turbigen import (
    Config,
    guess,
    loading,
    mixout,
    nozzle,
    pipeline,
    post,
    warm_field,
)
from turbigen.mesh import _i_at_m
from turbigen.result import Result

SNAPSHOT = HERE / "layout_snapshot.npz"
TUNE_SNAPSHOT = HERE / "layout_snapshot_tune.npz"

N_ULP = 8
"""Difference passed as rounding, in ulp of the largest value of an array."""

GROUPS = ("annulus", "blade", "hmesh", "ohpmesh", "guess", "post", "measure")


def _last(a):
    """Return `a`, whose components are on its first axis, with them last."""
    return np.moveaxis(np.asarray(a), 0, -1)


def _example(name):
    return yaml.safe_load((HERE.parent / "examples" / f"{name}.yaml").read_text())


def _sections(doc):
    return {k: doc[k] for k in (*ohp_mesh.SECTIONS, "spanwise") if k in doc}


def _axial_h():
    return _sections(
        yaml.safe_load((HERE / "cases" / "axial_turbine.yaml").read_text())
    )


def _cascade_h(**mesh):
    doc = _sections(_example("turbine_cascade"))
    doc["mesh"] = {**doc["mesh"], **mesh}
    return doc


# The cases meshed, each with the mesh group its blocks are recorded under.
# `designs` are those whose annulus and blades are recorded, one per design.
MESH_CASES = {
    "axial_h": ("hmesh", _axial_h),
    "cascade_h": ("hmesh", _cascade_h),
    # A duct downstream relaxed in span, which places its nodes by inverting
    # the annulus
    "cascade_h_relax": (
        "hmesh",
        lambda: _cascade_h(m_relax_out=2.0, frac_relax_out=0.7),
    ),
    "axial_ohp": ("ohpmesh", ohp_mesh.CASES["axial"]),
    "axial_gap_ohp": ("ohpmesh", ohp_mesh.CASES["axial_gap"]),
    "cascade_ohp": ("ohpmesh", ohp_mesh.CASES["cascade"]),
    "radial_ohp": (
        "ohpmesh",
        lambda: _sections(_example("radial_compressor")),
    ),
    "sweep3_ohp": ("ohpmesh", ohp_mesh.CASES["sweep3_0001"]),
}


def _cheap(case, **tune):
    """Return the passage mesh case `case` meshed coarsely and swept briefly,
    with the options `tune`."""
    doc = ohp_mesh.CASES[case]()
    cheap = {"n_span_smooth": 3, "n_sweep": 600, "slide_warm": 200}
    doc["mesh"] = {**doc["mesh"], "dspf_mid": 0.1, "tune": {**cheap, **tune}}
    return doc


TUNE_CASES = {
    name: ("ohpmesh", lambda case=case, tune=tune: _cheap(case, **tune))
    for name, case, tune in (
        ("theta_lean", "cascade", {"theta_even": True, "side_corner_cells": 0.33}),
        ("theta_axial", "axial", {"theta_even": True, "theta_lean": 0.0}),
        ("relax_cascade", "cascade", {"relax_pitch": True, "geometric_ends": False}),
        (
            "relax_axial",
            "axial",
            {"relax_pitch": True, "side_corner_cells": 0.33, "corner_ref": "spf"},
        ),
        ("gap_match1", "axial_gap", {"tip_match": 1}),
        (
            "gap_match2",
            "axial_gap",
            {"tip_match": 2, "geometric_ends": False, "o_cap": 3.0},
        ),
    )
}

DESIGN_CASES = {
    "axial": _axial_h,
    "cascade": _cascade_h,
    "radial": lambda: _sections(_example("radial_compressor")),
    "sweep3": ohp_mesh.CASES["sweep3_0001"],
}


class Snapshot(dict):
    """Arrays by `case/group/name`."""

    def __init__(self):
        super().__init__()
        self.prefix = ""

    def add(self, name, value):
        key = f"{self.prefix}/{name}"
        if key in self:
            raise ValueError(f"{key} recorded twice")
        if isinstance(value, (tuple, list)):
            for i, item in enumerate(value):
                self.add(f"{name}/{i}", item)
            return
        self[key] = np.array(value)

    def attempt(self, name, function):
        """Record what `function` returns, or what it raises."""
        try:
            value = function()
        except Exception as err:
            self.add(f"{name}/error", f"{type(err).__name__}")
            return
        self.add(name, value)


#
# DESIGN GROUPS
#


def record_annulus(snap, machine):
    annulus = machine.annulus
    m = np.linspace(0.0, annulus.m_max, 41)
    spf = np.linspace(-0.05, 1.05, 12)
    xr = annulus.evaluate_xr(m[:, None], spf[None, :])
    snap.add("xr", xr)
    snap.add("xr_scalar", annulus.evaluate_xr(1.3, 0.4))
    snap.add("xr_span", annulus.evaluate_xr(1.3, spf))
    for dtype in (np.float64, np.float32):
        snap.add(f"mspf_{dtype.__name__}", annulus.evaluate_mspf(xr.astype(dtype)))
    snap.add("cut_planes", np.stack(machine.cut_planes()))
    snap.add("chords", annulus.evaluate_chords(0.3))
    snap.add("span", annulus.evaluate_span(m))
    snap.add("Am", annulus.evaluate_Am(m))
    snap.add("r_rms", annulus.r_rms)
    snap.add("htr", annulus.htr)
    snap.add("m_s", annulus._m_s)

    centre, t, n, span, area = nozzle.outlet_line(annulus)
    snap.add("outlet_line", (centre, t, n, span, area))
    snap.attempt("nozzle_duct", lambda: nozzle._duct(annulus, 0.5)[3:])

    interp = machine.mean_line.interpolate_to(annulus, m)
    for prop in ("r", "Vx", "Vr", "Vt", "P"):
        snap.add(f"interpolate_to/{prop}", getattr(interp, prop))

    for i in range(annulus.n_row):
        row = annulus.extract_row(i)
        mr = np.linspace(-0.5, 1.5, 17)
        row_xr = row.evaluate_xr(mr, 0.7)
        snap.add(f"row{i}/xr", row_xr)
        snap.add(f"row{i}/mspf", row.evaluate_mspf(row_xr))
        snap.add(f"row{i}/section_line", row.section_line(0.35, -0.05, 0.1))
        snap.add(f"row{i}/swept_m", row.evaluate_swept_m(mr, 0.35, -0.05, 0.1))
        snap.add(f"row{i}/unswept_m", row.evaluate_unswept_m(mr, 0.35, -0.05, 0.1))


def record_blade(snap, machine):
    for i, row in enumerate(machine.rows):
        blade = row.blade
        theta = blade._surface_theta
        snap.add(f"row{i}/surface_theta", theta.values)
        for spf in (*blade.spf, 0.0, 0.63, 1.0):
            at = f"row{i}/spf{float(spf):.3f}"
            snap.add(f"{at}/camber", blade.evaluate_camber(spf))
            m = np.linspace(0.0, 1.0, 7)
            snap.add(f"{at}/camber_at_m", blade.evaluate_camber(spf, m))
            snap.add(f"{at}/camber_at_one", blade.evaluate_camber(spf, 0.4))
            sections = blade.evaluate_section(spf)
            for side, section in enumerate(sections):
                snap.add(f"{at}/section{side}", section)
                snap.add(f"{at}/xrrt{side}", turbigen.blade.to_xrrt(section))
            snap.add(f"{at}/camber_length", blade.evaluate_camber_length(spf))
            snap.add(f"{at}/surface_length", blade.evaluate_surface_length(spf))
            snap.add(f"{at}/arc_length", blade.evaluate_arc_length(spf))
            snap.add(f"{at}/chord", blade.evaluate_chord(spf))
            # Points just off each surface, placed back onto it
            for side, section in enumerate(sections):
                point = turbigen.blade.to_xrrt(section)[150] + 1e-4
                snap.add(
                    f"{at}/locate{side}",
                    loading.locate_arc_length(blade, spf, point),
                )


#
# MESH GROUPS
#


def record_grid(snap, grid):
    for block in grid:
        for name in ("x", "r", "t"):
            snap.add(f"{block.label}/{name}", getattr(block, name))


def record_guess(snap, grid):
    for block in grid:
        snap.add(f"{block.label}/conserved", block.conserved)


def record_mesh_helpers(snap, machine, grid):
    for i_block, block in enumerate(grid):
        for j in (0, -1):
            snap.attempt(
                f"i_at_m/{i_block}/{j}",
                lambda: _i_at_m(block, machine.annulus, j, 1.4),
            )


#
# SOLVED GROUPS
#


def _solve(doc):
    config = Config.from_dict(copy.deepcopy(doc))
    _, machine, grid = pipeline.prepare(config)
    history = config.solver.solve(grid)
    actual, Ds_mix = mixout.mean_line(grid, machine)
    result = Result(
        machine=machine,
        grid=grid,
        actual=actual,
        Ds_mix=Ds_mix,
        converged=True,
        history=history,
    )
    return config, result


def _solved_cases():
    """The marched cascade of the command line tests, and the axial turbine
    marched as briefly, for what only two rows have."""
    axial = _axial_h()
    axial["mesh"] = {**axial["mesh"], "resolution_factor": 0.25}
    axial["solver"] = {"type": "ember", "n_step": 10, "n_step_log": 10}
    return {"run": yaml.safe_load(RUN_CASE), "axial_solved": axial}


def _figure_data(snap, name, figures):
    snap.add(f"{name}/n_figure", len(figures))
    for i_fig, fig in enumerate(figures):
        for i_ax, ax in enumerate(fig.axes):
            at = f"{name}/fig{i_fig}/ax{i_ax}"
            snap.add(f"{at}/limits", np.array((*ax.get_xlim(), *ax.get_ylim())))
            for i, line in enumerate(ax.lines):
                snap.add(f"{at}/line{i}", np.asarray(line.get_xydata(), dtype=float))
            for i, coll in enumerate(ax.collections):
                snap.add(
                    f"{at}/coll{i}/offsets",
                    np.ma.filled(np.ma.asarray(coll.get_offsets(), float), np.nan),
                )
                paths = [p.vertices for p in coll.get_paths()]
                if paths:
                    snap.add(f"{at}/coll{i}/paths", np.concatenate(paths))
            for i, patch in enumerate(ax.patches):
                path = patch.get_patch_transform().transform_path(patch.get_path())
                snap.add(f"{at}/patch{i}", path.vertices)
            for i, text in enumerate(ax.texts):
                snap.add(f"{at}/text{i}", np.array(text.get_position(), dtype=float))
    plt.close("all")


def _plots():
    return {
        "annulus": post.AnnulusPlot(show_axis=True, m_cut=(1.0, 2.0)),
        "annulus_default": post.AnnulusPlot(),
        "sections": post.SectionsPlot(),
        "camber": post.CamberPlot(),
        "thickness": post.ThicknessPlot(),
        "triangle": post.VelocityTrianglePlot(),
        "convergence": post.ConvergencePlot(),
        "surface": post.SurfacePlot(),
        "yplus": post.YplusPlot(),
        "shape_factor": post.ShapeFactorPlot(),
        "mesh": post.MeshPlot(),
        "contour": post.ContourPlot(),
        "spanwise": post.SpanwisePlot(),
        "spanwise_targets": post.SpanwiseTargetPlot(),
        "station_contour": post.StationContourPlot(),
    }


def record_post(snap, config, result):
    for name, plot in _plots().items():
        try:
            with post.styled():
                figures = plot.report(config, result)
        except Exception as err:
            snap.add(f"{name}/error", type(err).__name__)
            plt.close("all")
            continue
        _figure_data(snap, name, figures)


ITERATORS = (
    {"type": "deviation"},
    {"type": "incidence"},
    {"type": "mean_line", "variables": ["Ys"]},
    {"type": "Re_surf", "target": 4.0e5},
    {"type": "repeat", "order": 3},
    {"type": "spanwise_inflow"},
    {"type": "spanwise_work"},
    {"type": "spanwise_swirl"},
    {"type": "clark_profile"},
)

METRICS = (
    {"type": "surface_dissipation"},
    {"type": "diffusion_factor", "spf": [0.3, 0.5]},
    {"type": "loss_breakdown"},
    {"type": "loss_budget"},
    {"type": "loss_span"},
)


def record_measure(snap, doc, config, result):
    machine, grid = result.machine, result.grid
    surfaces = turbigen.util.cut_blade_surfs(grid)
    H = turbigen.util.blade_shape_factor(grid)
    yplus = turbigen.util.blade_yplus(grid)

    for i_row in range(len(machine.rows)):
        for spf in (0.2, 0.5, 0.8):
            at = f"row{i_row}/spf{spf}"
            if surfaces[i_row] is not None:
                surface = surfaces[i_row][0]
                cut, xr = turbigen.util.cut_section(
                    surface, machine.annulus, i_row, spf
                )
                snap.add(f"{at}/cut_xr", xr)
                if cut is not None:
                    snap.add(f"{at}/cut_xrt", cut.xrt)
                    snap.add(f"{at}/cut_conserved", cut.conserved)
                    snap.attempt(
                        f"{at}/cut_field",
                        lambda: turbigen.util.cut_field(surface, yplus[i_row][0], xr),
                    )
            snap.attempt(
                f"{at}/suction_surface",
                lambda: turbigen.util.suction_surface(
                    grid, machine, i_row, spf, H=H, surfaces=surfaces
                ),
            )

            def measured():
                s = loading.surfaces(result, i_row, spf)
                return (*s.z, *s.ma, s.ma_TE, s.length_ratio, s.Co)

            snap.attempt(f"{at}/surfaces", measured)

            def clark():
                c = loading.measure_clark_profile(result, i_row, spf, [0.2, 0.7])
                return (c.z, c.fac, c.Co, c.length_ratio)

            snap.attempt(f"{at}/clark", clark)

    for spec in METRICS:
        with_metric = Config.from_dict({**copy.deepcopy(doc), "metrics": [spec]})

        def values(m=with_metric.metrics[0], c=with_metric):
            out = m.evaluate(c, result)
            return tuple(np.asarray(out[k], dtype=float) for k in sorted(out))

        snap.attempt(f"metric/{spec['type']}", values)

    for spec in ITERATORS:

        def error(spec=spec):
            with_iterator = Config.from_dict(
                {**copy.deepcopy(doc), "iterate": {"correct": [spec]}}
            )
            out = with_iterator.iterate.correct[0].error(with_iterator, result)
            return tuple(np.asarray(out[k], dtype=float) for k in sorted(out))

        snap.attempt(f"iterator/{spec['type']}", error)

    for prop in ("r", "Vx", "Vt", "P", "s", "ho"):
        snap.add(f"actual/{prop}", getattr(result.actual.flat, prop))

    delta = warm_field._station_delta(machine.mean_line.flat, result.actual.flat)
    _, delta_fine = warm_field._interpolator(machine, delta)
    for name, value in delta_fine.items():
        snap.add(f"warm_field/{name}", value)


def record_morph(snap, result):
    """A nozzle squeezed into a copy of the solved grid, after everything
    else has read it."""
    grid = result.grid
    operating_point = pipeline.bconds.OperatingPoint(nozzle_area=0.8)

    def morphed():
        nozzle.morph(grid, result.machine, operating_point)
        return tuple(np.array(block.xrt) for block in grid)

    snap.attempt("morph", morphed)


#
# DRIVER
#


def record_mesh_case(case, groups, tune):
    """Return the arrays of the groups wanted of one case meshed."""
    # Set here too, for a worker that did not run `main`
    warnings.simplefilter("ignore", RuntimeWarning)
    mesher, make = (TUNE_CASES if tune else MESH_CASES)[case]
    snap = Snapshot()
    print(f"Meshing {case}...", flush=True)
    config = Config.from_dict(make())
    _, machine, grid = pipeline.prepare(config)
    if mesher in groups:
        snap.prefix = f"{case}/{mesher}"
        record_grid(snap, grid)
        record_mesh_helpers(snap, machine, grid)
    if "guess" in groups:
        snap.prefix = f"{case}/guess"
        record_guess(snap, grid)
        guess.apply(grid, machine)
        snap.prefix = f"{case}/guess/again"
        record_guess(snap, grid)
    return dict(snap)


def record(groups, cases=None, jobs=1, tune=False):
    snap = Snapshot()
    table = TUNE_CASES if tune else MESH_CASES
    # The designs and solved cases only in a run of every case
    whole = cases is None and not tune

    if whole and {"annulus", "blade"} & groups:
        for case, make in DESIGN_CASES.items():
            print(f"Designing {case}...", flush=True)
            machine = Config.from_dict(make()).design()
            if "annulus" in groups:
                snap.prefix = f"{case}/annulus"
                record_annulus(snap, machine)
            if "blade" in groups:
                snap.prefix = f"{case}/blade"
                record_blade(snap, machine)

    names = [
        case
        for case, (mesher, _) in table.items()
        if {mesher, "guess"} & groups and (cases is None or case in cases)
    ]
    if jobs > 1 and len(names) > 1:
        with concurrent.futures.ProcessPoolExecutor(jobs) as pool:
            done = pool.map(
                record_mesh_case, names, [groups] * len(names), [tune] * len(names)
            )
            for part in done:
                snap.update(part)
    else:
        for case in names:
            snap.update(record_mesh_case(case, groups, tune))

    if whole and {"post", "measure"} & groups:
        for case, doc in _solved_cases().items():
            print(f"Marching {case}...", flush=True)
            config, result = _solve(doc)
            if "post" in groups:
                snap.prefix = f"{case}/post"
                record_post(snap, config, result)
            if "measure" in groups:
                snap.prefix = f"{case}/measure"
                record_measure(snap, doc, config, result)
                record_morph(snap, result)

    return snap


def _difference(now, then):
    """Return how `now` differs from `then`, or None if it does not, and
    whether the difference is only rounding."""
    if now.shape != then.shape:
        return f"shape {now.shape}, was {then.shape}", False
    if now.dtype.kind != then.dtype.kind or (
        now.dtype.kind in "fc" and now.dtype != then.dtype
    ):
        return f"dtype {now.dtype}, was {then.dtype}", False
    inexact = now.dtype.kind in "fc"
    if np.array_equal(now, then, equal_nan=inexact):
        return None, False
    differs = now != then
    if inexact:
        differs &= ~(np.isnan(now) & np.isnan(then))
    first = tuple(int(i) for i in np.argwhere(differs)[0])
    if not inexact:
        return (
            f"first differs at {first}: {now[differs][0]} was {then[differs][0]}",
            False,
        )
    size = np.abs(now[differs] - then[differs]).max()
    scale = np.abs(then[np.isfinite(then)]).max(initial=0.0)
    n_ulp = size / np.spacing(then.dtype.type(scale))
    message = f"max |a - b| = {size:.3g} ({n_ulp:.3g} ulp), first at {first}"
    return message, bool(n_ulp <= N_ULP)


def compare(snap, groups, path, cases=None):
    """Print every key that differs from the snapshot; return how many differ
    by more than rounding."""
    bad, rounded = [], []
    with np.load(path) as stored:
        expected = {
            k
            for k in stored.files
            if k.split("/")[1] in groups and (cases is None or k.split("/")[0] in cases)
        }
        for key in sorted(expected | set(snap)):
            if key not in snap:
                message, rounding = "missing", False
            elif key not in expected:
                message, rounding = "not in the snapshot", False
            else:
                message, rounding = _difference(snap[key], stored[key])
            if message:
                (rounded if rounding else bad).append(f"{key}: {message}")
    for line in bad[:40]:
        print(line)
    if rounded:
        print(f"{len(rounded)} differ by rounding only, the first of them:")
        for line in rounded[:10]:
            print(f"  {line}")
    print(f"{len(snap)} arrays compared, {len(bad)} differ.")
    return len(bad)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "groups", nargs="*", help=f"any of {', '.join(GROUPS)}; all if none"
    )
    parser.add_argument("--record", action="store_true", help="write the snapshot")
    parser.add_argument("--cases", help="only these meshed cases, separated by commas")
    parser.add_argument("--jobs", type=int, default=1, help="meshes at once")
    parser.add_argument(
        "--tune", action="store_true", help="the mesher's options, in their own file"
    )
    args = parser.parse_args()
    unknown = set(args.groups) - set(GROUPS)
    if unknown:
        parser.error(f"no such group: {', '.join(sorted(unknown))}")
    if args.record and (args.groups or args.cases):
        parser.error("the snapshot is recorded whole")
    groups = set(args.groups or (("ohpmesh",) if args.tune else GROUPS))
    cases = None
    if args.cases:
        cases = set(args.cases.split(","))
        missing = cases - set(TUNE_CASES if args.tune else MESH_CASES)
        if missing:
            parser.error(f"no such case: {', '.join(sorted(missing))}")
    path = TUNE_SNAPSHOT if args.tune else SNAPSHOT
    # The mesher's polish overflows on the cells it is unfolding, harmlessly
    warnings.simplefilter("ignore", RuntimeWarning)

    snap = record(groups, cases, args.jobs, args.tune)
    if args.record:
        np.savez_compressed(path, **snap)
        print(f"Recorded {len(snap)} arrays in {path.name}.")
        return 0
    return 1 if compare(snap, groups, path, cases) else 0


if __name__ == "__main__":
    sys.exit(main())
