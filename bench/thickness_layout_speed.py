"""CPU time of laying out a blade section, for the thickness layout changes.

Not a test: timings on a shared node are too noisy to assert on. Reports the
best of many repeats of ``Blade.evaluate_section`` on a one-section blade of
the test machine, with every cached part of the section forgotten between
repeats, as a mesher meeting a new span fraction would find it, stepping
through the span as a mesher does and, for comparison, forgetting all of the
last span too. A Clark
thickness, which names no chordwise positions, so the same script runs on the
code before and after they were renamed.

    uv run python bench/thickness_layout_speed.py [repository root]

The optional root is a checkout whose ``tests`` to take the test machine
from; put its ``src`` first on ``PYTHONPATH`` to time that checkout's code.
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "tests" / "turbigen"), str(ROOT / "tests" / "reference")]

import test_blade  # noqa: E402

import turbigen  # noqa: E402
from turbigen.config import Config  # noqa: E402

N_REPEAT = 50

THICKNESS = {
    "type": "clark",
    "R_LE": 0.04,
    "coeff": [[0.1, 0.05, 0.0], [0.05, 0.02, 0.0]],
    "t_TE": 0.02,
    "tanwedge": 0.2,
}


def blade(round_TE):
    section = {
        "spf": 0.5,
        "dchi_LE": -8.0,
        "dchi_TE": 0.0,
        "camber": test_blade.CAMBER,
        "thickness": {**THICKNESS, "round_TE": round_TE},
    }
    config = Config.from_dict(
        {
            "fluid": test_blade.FLUID,
            "mean_line": test_blade.MEAN_LINE,
            "annulus": test_blade.ANNULUS,
            "blades": [
                {"sections": [section], "count": {"type": "Nb", "Nb": 40}},
                test_blade.blade(),
            ],
        }
    )
    return config.design().rows[0].blade


def best(bld, cold=False):
    """Least time to lay out a section at a span not yet seen, stepping a
    hundredth of span each time as a mesher does; `cold` forgets the last
    span's fit too, so each starts from nothing."""
    least = np.inf
    for k in range(N_REPEAT):
        bld.__dict__.pop("_by_spf", None)
        bld.__dict__.pop("_section_by_spf", None)
        if cold:
            bld.__dict__.pop("_fit_guess", None)
        spf = 0.4 + 0.01 * (k % 21)
        t = time.process_time()
        bld.evaluate_section(spf)
        least = min(least, time.process_time() - t)
    return least


if __name__ == "__main__":
    print(turbigen.__file__)
    for round_TE in (False, True):
        bld = blade(round_TE)
        bld.evaluate_section(0.5)
        print(
            f"  round_TE={round_TE}: {1e3 * best(bld):.2f} ms, "
            f"cold {1e3 * best(bld, cold=True):.2f} ms"
        )
