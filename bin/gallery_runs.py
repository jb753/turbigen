"""Run the gallery's examples and keep what the docs' run browser reads.

Each example in :data:`EXAMPLES` is iterated from ``examples/<name>.yaml``
into a work directory, and of every directory of the run -- its own and each
``iter_NNNN`` -- only :data:`KEEP` is copied into ``doc/gallery/<name>``,
laid out as the run was. That is the run's config, which is how
:func:`turbigen.runs.find` recognises a run, and the files the browser reads,
:data:`turbigen.serve.SERVED`: tens of kilobytes, against the megabytes of a
field, a grid and the cuts. ``doc/gallery`` is committed; the docs build
exports it into the site with :func:`turbigen.serve.export`.

Usage::

    uv run python bin/gallery_runs.py [NAME ...] [--work DIR]
    uv run python bin/gallery_runs.py NAME --source DIR

With no names, every example. ``--source`` keeps an existing run of one
example, from its output directory, instead of running it again.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from turbigen import serve

REPO = Path(__file__).resolve().parents[1]
GALLERY = REPO / "doc" / "gallery"

EXAMPLES = (
    "compressor_cascade",
    "turbine_cascade",
    "axial_turbine",
    "axial_compressor",
    "radial_compressor",
    "radial_turbine",
)
"""The examples the docs' gallery shows, in the order it shows them."""

KEEP = ("input.yaml", *serve.SERVED)
"""What is kept of each directory of a run."""


def run(name, work):
    """Iterate example `name` into `work`; return its output directory."""
    out = Path(work) / name
    command = [
        sys.executable,
        "-c",
        "from turbigen.cli import main; raise SystemExit(main())",
        "iterate",
        str(REPO / "examples" / f"{name}.yaml"),
        "-o",
        str(out),
    ]
    # A design loop that did not settle exits 2, and is kept all the same:
    # the browser shows how far it got
    result = subprocess.run(command, check=False)
    if result.returncode not in (0, 2):
        raise RuntimeError(f"{name} failed with exit code {result.returncode}.")
    return out


def keep(name, source):
    """Copy :data:`KEEP` of every directory of the run at `source` into the
    gallery under `name`, replacing what was there."""
    source = Path(source)
    target = GALLERY / name
    if target.exists():
        shutil.rmtree(target)
    directories = [source, *sorted(source.glob("iter_*"))]
    copied = 0
    for directory in directories:
        for file in KEEP:
            path = directory / file
            if path.is_file():
                destination = target / directory.relative_to(source) / file
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
                copied += 1
    print(f"{name}: kept {copied} files from {source}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="*", default=list(EXAMPLES))
    parser.add_argument("--work", help="where to run; a temporary directory if unset")
    parser.add_argument("--source", help="an existing run of the one example named")
    args = parser.parse_args()

    unknown = sorted(set(args.names) - set(EXAMPLES))
    if unknown:
        parser.error(f"not gallery examples: {unknown}; choose from {EXAMPLES}")
    if args.source:
        if len(args.names) != 1:
            parser.error("--source keeps the run of exactly one example")
        keep(args.names[0], args.source)
        return

    with tempfile.TemporaryDirectory() as scratch:
        work = Path(args.work or scratch)
        for name in args.names:
            keep(name, run(name, work))


if __name__ == "__main__":
    main()
