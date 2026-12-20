"""Copy a sweep of runs written under an older config schema, migrating it.

    uv run python bin/migrate_sweep3.py SRC DST [--fields root|all|none]

Reads SRC and never writes to it. Every run directory under SRC (one holding
an `input.yaml`, `output.yaml` or `datum.yaml`, outside `backup_*`) is
recreated under DST at the same relative path, with:

- its configs migrated to the current schema (the rules are in `migrate`),
  and checked by reading them back strictly;
- `conv.cnv`, `log_turbigen.txt` and `post.pdf` copied as they are;
- `restart.npz` copied from the run's own directory (`--fields root`, the
  default), from its iterations too (`all`), or not at all (`none`).

Results are brought to the current layout too: the mixed-out mean line moves
to `result.mixed_out`, and `result.actual` is filled in from it as a run now
writes it.

    uv run python bin/migrate_sweep3.py --refresh DST

does the same in place to a copy already migrated, writing only under DST:
every config is migrated again by the current rules, and the results filled
in. Then

    uv run python bin/migrate_sweep3.py --reports DST [--jobs N]

draws the report of every run under DST that kept its field, `restart.npz`,
replacing its `post.json.gz`. The report is drawn into a scratch directory and only
`post.json.gz` is moved in, so the copied `post.pdf` stays the one the original
solve drew.

A datum config, `datum.yaml`, is migrated under its own name. One with an
answer beside it (the old `datum_run`) also gets an `input.yaml`, which is
what the current layout names a run by; the sweep's own datum does not, not
being a run.

Files that still fail to read after migrating are listed at the end, with the
reason, and copied unmigrated with a `.unmigrated` suffix so nothing is lost.
"""

import argparse
import collections
import copy
import logging
import shutil
import sys
from pathlib import Path

import ember.yaml_util

CONFIGS = ("input.yaml", "output.yaml", "datum.yaml")
"""Config files migrated."""

COPIED = ("conv.cnv", "log_turbigen.txt", "post.pdf")
"""Files copied unchanged."""

SKIPPED_DIRS = ("backup_", "__pycache__", "figures")
"""Directory name prefixes not walked."""

SPAN_PLOTS = ("surface", "sections", "camber", "thickness")
"""Plots that chose their own span fractions until the cuts chose them all."""

REMOVED_PLOT_SETTINGS = {
    "surface": ("offset",),
    "station_contour": ("offset",),
    "contour": ("spf",),
    "mesh": ("spf",),
    "yplus": ("spf",),
    "shape_factor": ("spf",),
    "spanwise": ("m_cut",),
}
"""Plot settings that went when plots began drawing the saved cuts."""


#
# THE RULES
#


def migrate(data):
    """Return a copy of the config dict `data` in the current schema.

    Each rule is a schema change since the sweep was run, in the order they
    were made. A `result:` section, if any, is carried over untouched.
    """
    data = copy.deepcopy(data)
    blades = data.get("blades") or []

    # 749fc37: the vortex exponent moved from each blade to one `spanwise:`
    # design for the whole machine
    exponents = {
        blade.pop("vortex_exponent") for blade in blades if "vortex_exponent" in blade
    }
    if len(exponents) > 1:
        raise ValueError(f"rows disagree on vortex_exponent: {sorted(exponents)}")
    if exponents and "spanwise" not in data:
        data["spanwise"] = {"type": "vortex_expon", "n": exponents.pop()}

    for i_row, blade in enumerate(blades):
        # 7297dae: sections are swept and leaned instead
        offset = blade.pop("theta_offset", 0.0)
        if offset:
            raise ValueError(f"blades[{i_row}].theta_offset={offset} has no equivalent")

        # 23dd923: one `tip`, a fraction of a named reference length
        tips = {
            reference: blade.pop(old)
            for old, reference in (
                ("tip_span", "span_avg"),
                ("tip_chord", "chord_mid"),
                ("tip_metre", "metre"),
            )
            if old in blade
        }
        given = {reference: value for reference, value in tips.items() if value}
        if len(given) > 1:
            raise ValueError(f"blades[{i_row}] gives more than one tip length: {given}")
        if given:
            ((reference, value),) = given.items()
            blade["tip"] = value
            if reference != "span_avg":
                blade.setdefault("reference_length", {})["tip"] = reference
        elif tips:
            blade.setdefault("tip", 0.0)

        # 9298667: the pressure-side circumferential blend became opt-in, so a
        # blade made with it says so
        for section in blade.get("sections") or []:
            thickness = section.get("thickness") or {}
            if thickness.get("type") == "clark":
                thickness.setdefault("blend_circum", True)

    # 929741d, 6328a53, 51d99cc: the H mesher sizes its trailing edge on the
    # mid-chord cell and switches the cusp on with `ni_cusp`
    mesh = data.get("mesh") or {}
    if mesh.get("type") == "h":
        for key in ("AR_cusp", "dm_TE", "ni_TE"):
            mesh.pop(key, None)
        # 6328a53: `ni_cusp` counts cells, a multiple of eight, where it
        # counted points: the old 9 is the new default 8
        if "ni_cusp" in mesh:
            cells = max(int(mesh["ni_cusp"]) - 1, 1)
            mesh["ni_cusp"] = 8 * -(-cells // 8)

    # `n_step_dt` came after these solves, which recomputed the time step
    # every step, as the SFD filter they use now insists. A file rewritten by
    # a later report names the default of the time, 5, which never ran
    solver = data.get("solver") or {}
    if solver.get("gain_filt"):
        solver["n_step_dt"] = 1

    # 3822bf0: the `metrics:` key and every metric are gone
    data.pop("metrics", None)

    # Plots no longer choose their own span fractions: what the plots of a row
    # asked for becomes the cuts', the one choice every plot and section reads
    spans = []
    for processor in data.get("post_process") or []:
        if processor.get("type") in SPAN_PLOTS and "spf" in processor:
            spans += [float(s) for s in processor.pop("spf") or ()]
    if spans:
        cuts = data.get("cuts") or {}
        if not cuts.get("spf"):
            cuts["spf"] = sorted(set(spans))
        data["cuts"] = cuts

    # 9581e34: plots draw the saved cuts rather than choosing their own
    for processor in data.get("post_process") or []:
        for key in REMOVED_PLOT_SETTINGS.get(processor.get("type"), ()):
            processor.pop(key, None)

    # The repeat iterator reads the exit plane every other consumer does, so
    # it has no `offset` of its own
    for iterator in (data.get("iterate") or {}).get("correct") or []:
        if iterator.get("type") == "repeat":
            iterator.pop("offset", None)

    # The mixed-out mean line is `result.mixed_out`; `result.actual` is what
    # it achieved in the design's terms, filled in by `add_actual`
    result = data.get("result")
    if isinstance(result, dict) and "actual" in result and "mixed_out" not in result:
        result["mixed_out"] = result.pop("actual")

    return data


def add_actual(path):
    """Fill in `result.actual` of the case file at `path` from its mixed-out
    mean line, as a run now writes it. Returns whether it had one to fill."""
    from turbigen import case
    from turbigen._run import pipeline

    config, result = case.read(path, design=False)
    if result is None or result.mixed_out is None:
        return False
    data = ember.yaml_util.read_yaml(path)
    data["result"]["actual"] = {
        name: _plain(value)
        for name, value in pipeline.actual_of(config, result.mixed_out).items()
    }
    ember.yaml_util.write_yaml(data, path)
    return True


def _plain(value):
    """A float, or nested lists of them, as YAML writes plainly."""
    import numpy as np

    array = np.asarray(value, dtype=float)
    return float(array) if array.ndim == 0 else array.tolist()


#
# COPYING
#


def run_directories(src):
    """Yield every directory under `src` holding a config, sorted."""
    for path in sorted(src.rglob("*.yaml")):
        relative = path.relative_to(src)
        if any(part.startswith(SKIPPED_DIRS) for part in relative.parts[:-1]):
            continue
        if path.name in CONFIGS:
            yield path.parent


def check(path):
    """Raise if `path` does not read under the current schema."""
    from turbigen import case
    from turbigen.config import Config

    if path.name == "datum.yaml":
        # A datum carries `batch:`, which a run's config does not
        data = ember.yaml_util.read_yaml(path)
        data.pop("batch", None)
        data.pop("result", None)
        Config.from_dict(data)
    else:
        case.read(path, design=False)


def copy_run(directory, src, dst, fields, failures):
    """Recreate one run directory under `dst`. Returns the bytes copied."""
    target = dst / directory.relative_to(src)
    target.mkdir(parents=True, exist_ok=True)
    copied = 0

    for name in CONFIGS:
        source = directory / name
        if not source.is_file():
            continue
        data = ember.yaml_util.read_yaml(source)
        try:
            migrated = migrate(data)
            ember.yaml_util.write_yaml(migrated, target / name)
            check(target / name)
            if "result" in migrated:
                add_actual(target / name)
        except Exception as err:
            failures[_short(err)].append(str(source))
            (target / name).unlink(missing_ok=True)
            shutil.copy2(source, target / f"{name}.unmigrated")
            continue

        # The current layout names a run by its `input.yaml`; a datum with an
        # answer beside it was run in place
        if (
            name == "datum.yaml"
            and (directory / "output.yaml").is_file()
            and not (directory / "input.yaml").is_file()
        ):
            migrated.pop("batch", None)
            migrated.pop("result", None)
            ember.yaml_util.write_yaml(migrated, target / "input.yaml")

    is_iteration = directory.name.startswith("iter_")
    names = list(COPIED)
    if fields == "all" or (fields == "root" and not is_iteration):
        names.append("restart.npz")
    for name in names:
        source = directory / name
        if source.is_file():
            shutil.copy2(source, target / name)
            copied += source.stat().st_size

    return copied


def _short(err):
    """The first line of an error, for grouping failures by cause."""
    return f"{type(err).__name__}: {str(err).splitlines()[0][:200]}"


def _check_dst(dst, src):
    """Refuse to write under the original `src`."""
    dst = dst.resolve()
    if src is not None and dst.is_relative_to(src.resolve()):
        sys.exit("This rewrites files, so must not be given the original.")
    return dst


def refresh(dst, src):
    """Bring a copy already migrated into `dst` up to date in place: every
    config by the rules of `migrate`, read back strictly, and the results by
    `add_actual`. Only `dst` is written; one inside `src` is refused."""
    dst = _check_dst(dst, src)
    changed = filled = failed = 0
    for name in CONFIGS:
        for path in sorted(dst.rglob(name)):
            if any(part.startswith(SKIPPED_DIRS) for part in path.parts):
                continue
            try:
                data = ember.yaml_util.read_yaml(path)
                migrated = migrate(copy.deepcopy(data))
                if migrated != data:
                    ember.yaml_util.write_yaml(migrated, path)
                    changed += 1
                if name == "output.yaml":
                    filled += add_actual(path)
                check(path)
            except Exception as err:
                failed += 1
                print(f"  {path}: {_short(err)}")
    print(
        f"Migrated {changed} configs under {dst}, filled in result.actual in "
        f"{filled}; {failed} failed."
    )


def _report(directory):
    """Draw the report of the run in `directory` into a scratch directory and
    move its `post.json.gz` in. Returns None, or why it failed."""
    import subprocess
    import tempfile

    config = directory / "output.yaml"
    if not config.is_file():
        config = directory / "input.yaml"
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "report"
        done = subprocess.run(
            [
                Path(sys.executable).parent / "turbigen",
                "report",
                str(config),
                "-o",
                str(out),
            ],
            capture_output=True,
            text=True,
        )
        drawn = out / "post.json.gz"
        if done.returncode or not drawn.is_file():
            lines = (done.stderr or done.stdout).strip().splitlines()
            return lines[-1][:200] if lines else f"exit {done.returncode}"
        shutil.move(drawn, directory / "post.json.gz")
    return None


def reports(dst, src, jobs):
    """Redraw the report of every run under `dst` that kept its field."""
    import concurrent.futures

    dst = _check_dst(dst, src)
    directories = sorted(
        path.parent
        for path in dst.rglob("restart.npz")
        if not any(part.startswith(SKIPPED_DIRS) for part in path.parts)
    )
    # An old post.json.gz is of plots that no longer read, so none is left behind
    for directory in directories:
        (directory / "post.json.gz").unlink(missing_ok=True)
    failures = collections.defaultdict(list)
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        for i, (directory, why) in enumerate(
            zip(directories, pool.map(_report, directories))
        ):
            if why:
                failures[why].append(directory)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(directories)} reports")
    n_failed = sum(len(paths) for paths in failures.values())
    print(
        f"Drew {len(directories) - n_failed} of {len(directories)} reports under {dst}."
    )
    for why, paths in sorted(failures.items(), key=lambda item: -len(item[1])):
        print(f"  {len(paths)} x {why}\n      e.g. {paths[0]}")


def main():
    if "--refresh" in sys.argv or "--reports" in sys.argv:
        parser = argparse.ArgumentParser(
            description="Refresh a migrated copy in place, or redraw its reports."
        )
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument("--refresh", type=Path)
        group.add_argument("--reports", type=Path)
        parser.add_argument(
            "--original", type=Path, default=Path("../ember-paper/sweep3")
        )
        parser.add_argument("--jobs", type=int, default=8)
        args = parser.parse_args()
        logging.disable(logging.WARNING)
        if args.refresh:
            refresh(args.refresh, args.original)
        else:
            reports(args.reports, args.original, args.jobs)
        return

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--fields", choices=("root", "all", "none"), default="root")
    parser.add_argument(
        "--only", help="relative path of one run directory, to try a single case"
    )
    args = parser.parse_args()

    logging.disable(logging.WARNING)
    src = args.src.resolve()
    dst = args.dst.resolve()
    if dst == src or dst.is_relative_to(src) or src.is_relative_to(dst):
        sys.exit("DST must be outside SRC, and SRC outside DST.")

    directories = list(dict.fromkeys(run_directories(src)))
    if args.only:
        only = (src / args.only).resolve()
        directories = [d for d in directories if d == only or d.is_relative_to(only)]

    failures = collections.defaultdict(list)
    total = 0
    for i, directory in enumerate(directories):
        total += copy_run(directory, src, dst, args.fields, failures)
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(directories)} directories, {total / 1e9:.2f} GB")

    n_failed = sum(len(paths) for paths in failures.values())
    print(
        f"Copied {len(directories)} directories into {dst}, "
        f"{total / 1e9:.2f} GB of fields; {n_failed} configs did not migrate."
    )
    for reason, paths in sorted(failures.items(), key=lambda item: -len(item[1])):
        print(f"  {len(paths)} x {reason}\n      e.g. {paths[0]}")


if __name__ == "__main__":
    main()
