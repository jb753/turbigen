"""Run the CFD steps of the tutorial and keep what its page shows of them.

The other steps are run as the docs build, but these take minutes each, so
what they print and draw is recorded here and committed: the transcript as
``run.txt`` beside the step's ``case.yaml``, and the figures in
``doc/_static``. Record them again when a step's case changes, or what a run
prints does.

Usage::

    uv run python bin/tutorial_runs.py [STEP ...]
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STATIC = REPO / "doc" / "_static"

READER = "/home/you/tutorial"
"""Where the reader has the case, as the other transcripts are shown."""

STEPS = {
    "step6": ("convergence_0", "span_contour_0"),
    "step7": ("span_contour_0",),
}
"""The figures the page shows of each step, by post-processor and number."""


def _write(path, text):
    """Write `text` without trailing spaces, which the commit hooks would strip."""
    path.write_text("\n".join(line.rstrip() for line in text.splitlines()) + "\n")


def record(step):
    """Run `step` in a copy of its directory, and keep its transcript and figures."""
    source = REPO / "tutorial" / step
    with tempfile.TemporaryDirectory() as tmp:
        case = Path(tmp) / step
        case.mkdir()
        shutil.copy(source / "case.yaml", case)
        shutil.copytree(source / "turbigen_plugins", case / "turbigen_plugins")
        command = [
            sys.executable,
            "-c",
            "from turbigen._cli.main import main; raise SystemExit(main())",
            "run",
            "--svg",
            "case.yaml",
        ]
        done = subprocess.run(
            command,
            cwd=case,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        text = done.stdout.replace(str(case.resolve()), READER)
        _write(source / "run.txt", text.replace(str(case), READER))

        for figure in STEPS[step]:
            (svg,) = case.glob(f"post_*_{figure}.svg")
            _write(STATIC / f"tut_{step}_{figure}.svg", svg.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("steps", nargs="*", metavar="STEP", help="default: all")
    steps = parser.parse_args().steps or list(STEPS)
    if unknown := set(steps) - set(STEPS):
        parser.error(f"no such CFD step: {', '.join(sorted(unknown))}")
    with ThreadPoolExecutor() as pool:
        list(pool.map(record, steps))


if __name__ == "__main__":
    main()
