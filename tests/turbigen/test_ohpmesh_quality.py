"""The quality of the passage mesher's grids on cases that are hard for it.

Three are as bad as any of the random rows and stages of ``bench/ohp_rows.py`` in some
way, as the head of each config in ``tests/data/ohp_hard`` says; the radial machines, from
``bench/cases``, have the sharpest kinks of all. What that bench measures
of each is held here to what it was when last looked at, :data:`WAS`, so that a change
to the mesher that makes a grid worse is seen, though no cell is folded. If a change is
worth a worse number, or makes one better, put the new one in.
"""

import sys
from pathlib import Path

import ember.patch
import numpy as np
import pytest
import yaml

from turbigen.config import Config

REPO = Path(__file__).resolve().parents[2]
CASES = REPO / "tests" / "data" / "ohp_hard", REPO / "bench" / "cases"

SLACK = {"corner": 1.5, "bend": 1.5, "step": 0.1, "step_span": 0.05, "cut": 0.1}
"""How much worse than it was each may be: corners and kinks in degrees, and steps as
the ratio of a cell to the next."""

WAS = {
    "comp_022_stage": [
        {
            "main": {"corner": 35.7, "bend": 7.1, "step": 2.41, "step_span": 1.21},
            "ends": {"corner": 62.0, "bend": 2.4, "step": 1.20, "step_span": 1.15},
            "gap": {"corner": 45.7, "step": 1.97},
            "cut": 1.09,
        },
        {
            "main": {"corner": 36.3, "bend": 7.3, "step": 2.24, "step_span": 1.23},
            "ends": {"corner": 61.4, "bend": 3.2, "step": 1.28, "step_span": 1.17},
            "cut": 1.13,
        },
    ],
    "turb_022_stage": [
        {
            "main": {"corner": 46.5, "bend": 5.2, "step": 1.59, "step_span": 1.11},
            "ends": {"corner": 64.5, "bend": 0.8, "step": 1.10, "step_span": 1.11},
            "cut": 1.61,
        },
        {
            "main": {"corner": 34.0, "bend": 12.4, "step": 2.35, "step_span": 1.15},
            "ends": {"corner": 62.0, "bend": 3.8, "step": 1.24, "step_span": 1.11},
            "gap": {"corner": 49.7, "step": 1.79},
            "cut": 1.24,
        },
    ],
    "turb_007_rotor": [
        {
            "main": {"corner": 42.3, "bend": 0.7, "step": 1.59, "step_span": 1.12},
            "ends": {"corner": 84.2, "bend": 0.1, "step": 1.09, "step_span": 1.12},
            "gap": {"corner": 56.1, "step": 1.81},
            "cut": 1.06,
        }
    ],
    "radial_compressor_ohp": [
        {
            "main": {"corner": 43.8, "bend": 22.8, "step": 1.81, "step_span": 1.32},
            "ends": {"corner": 69.6, "bend": 4.8, "step": 1.07, "step_span": 1.24},
            "gap": {"corner": 44.9, "step": 1.75},
            "cut": 1.03,
        }
    ],
    "radial_turbine_ohp": [
        {
            "main": {"corner": 37.7, "bend": 14.9, "step": 2.38, "step_span": 1.31},
            "ends": {"corner": 73.8, "bend": 3.1, "step": 1.18, "step_span": 1.16},
            "gap": {"corner": 44.2, "step": 1.72},
            "cut": 1.10,
        }
    ],
}
"""Of each row of each case, of the blocks round the blade, those out to the ends of the
row and the tip gap's: the worst corner, the sharpest kink in a spanwise line, and the
most one cell differs from the next on a section and up the span; and the same where
the blocks out to the ends start, at 95% of the nodes."""

UNMATCHED = {"turb_007_rotor"}
"""Cases whose tip gap is too skewed if matched all round."""


@pytest.fixture(scope="module")
def bench():
    """The bench's measures, and the stage design its cases use."""
    sys.path.insert(0, str(REPO / "bench"))
    try:
        import ohp_rows

        yield ohp_rows
    finally:
        sys.path.remove(str(REPO / "bench"))


@pytest.mark.parametrize("name", WAS)
def test_a_hard_case_is_meshed_as_well_as_it_was(bench, name):
    path = next(p for d in CASES if (p := d / f"{name}.yaml").is_file())
    config = Config.from_dict(yaml.safe_load(path.read_text()))
    machine, mesher = config.design(), config.mesh
    spacing = mesher.wall_spacing(machine)
    grid = mesher.forward(machine, spacing)
    spf, _ = mesher._span_grid(machine, spacing)

    rows, left = [], [np.asarray(b.xrt, dtype=float) for b in grid]
    for row in machine.rows:
        n = 10 if row.tip_gap else 8
        rows.append(left[:n])
        left = left[n:]
    got = [bench.judge_row(blocks, spf) for blocks in rows]

    worse = []
    for i, (now, was) in enumerate(zip(got, WAS[name], strict=True)):
        for part, old in was.items():
            if part == "cut":
                now_part, old = {"cut": now["cut"]}, {"cut": old}
            else:
                now_part = now[part]
                assert not now_part["folded"], f"folded cells in row {i} {part}"
            for what, v in old.items():
                off = now_part[what] - v
                if (-off if what == "corner" else off) > SLACK[what]:
                    worse.append(f"row {i} {part} {what}: {v} > {now_part[what]:.2f}")
    assert not worse, "\n".join(["Worse than it was:", *worse])

    for before, after in zip(rows[:-1], rows[1:]):
        assert bench.judge_mixing(before, after)["off"] < 1e-5

    nonmatch = [
        p for b in grid for p in b.patches if isinstance(p, ember.patch.NonMatchPatch)
    ]
    assert bool(nonmatch) == (name in UNMATCHED)
