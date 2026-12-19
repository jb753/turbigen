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

from turbigen import ohpgap
from turbigen.config import Config

REPO = Path(__file__).resolve().parents[2]
CASES = REPO / "tests" / "data" / "ohp_hard", REPO / "bench" / "cases"

SLACK = {
    "corner": 1.5,
    "bend": 1.5,
    "step": 0.1,
    "step_span": 0.05,
    "near": 0.03,
    "grow": 0.05,
    "cut": 0.1,
}
"""How much worse than it was each may be: corners and kinks in degrees, steps and
growth as the ratio of a cell to the next, and `near` as a share of the blade."""

LESS = {"corner", "near"}
"""Measures that are worse the less they are."""

WAS = {
    "comp_022_stage": [
        {
            "main": {"corner": 31.9, "bend": 6.8, "step": 2.44, "step_span": 1.14},
            "ends": {"corner": 62.0, "bend": 2.1, "step": 1.22, "step_span": 1.14},
            "gap": {"corner": 48.4, "step": 2.00},
            "wall": {"near": 0.98, "grow": 1.26},
            "cut": 1.10,
        },
        {
            "main": {"corner": 33.8, "bend": 6.7, "step": 2.00, "step_span": 1.13},
            "ends": {"corner": 61.3, "bend": 2.6, "step": 1.09, "step_span": 1.16},
            "wall": {"near": 0.98, "grow": 1.28},
            "cut": 1.14,
        },
    ],
    "turb_022_stage": [
        {
            "main": {"corner": 46.6, "bend": 5.2, "step": 1.51, "step_span": 1.11},
            "ends": {"corner": 64.6, "bend": 1.0, "step": 1.10, "step_span": 1.11},
            "wall": {"near": 0.97, "grow": 1.38},
            "cut": 1.60,
        },
        {
            "main": {"corner": 32.6, "bend": 11.4, "step": 2.35, "step_span": 1.13},
            "ends": {"corner": 62.1, "bend": 2.4, "step": 1.25, "step_span": 1.11},
            "gap": {"corner": 50.1, "step": 1.87},
            "wall": {"near": 0.95, "grow": 1.38},
            "cut": 1.24,
        },
    ],
    "turb_007_rotor": [
        {
            "main": {"corner": 42.0, "bend": 1.1, "step": 1.58, "step_span": 1.12},
            "ends": {"corner": 84.2, "bend": 0.1, "step": 1.08, "step_span": 1.12},
            "gap": {"corner": 52.9, "step": 2.05},
            "wall": {"near": 0.99, "grow": 1.24},
            "cut": 1.06,
        },
    ],
    "radial_compressor_ohp": [
        {
            "main": {"corner": 40.5, "bend": 25.7, "step": 1.91, "step_span": 1.33},
            "ends": {"corner": 69.5, "bend": 2.4, "step": 1.06, "step_span": 1.24},
            "gap": {"corner": 46.0, "step": 1.82},
            "wall": {"near": 1.00, "grow": 1.30},
            "cut": 1.03,
        },
    ],
    "radial_turbine_ohp": [
        {
            "main": {"corner": 36.9, "bend": 17.6, "step": 2.66, "step_span": 1.28},
            "ends": {"corner": 72.1, "bend": 3.5, "step": 1.18, "step_span": 1.16},
            "gap": {"corner": 44.7, "step": 1.90},
            "wall": {"near": 1.00, "grow": 1.29},
            "cut": 1.10,
        },
    ],
}
"""Of each row of each case, of the blocks round the blade, those out to the ends of the
row and the tip gap's: the worst corner, the sharpest kink in a spanwise line, and the
most one cell differs from the next on a section and up the span; the share of the blade
whose first cell off it is within a fifth of that asked for, and the growth from there that
all but a twentieth of the lines keep to; and the step where the blocks out to the ends
start, at 95% of the nodes."""

GAP_GROWTH = 1.8
"""Most a cell across the O block of a tip gap may be longer than the one outside it."""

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
def test_a_hard_case_is_meshed_as_well_as_it_was(bench, name, monkeypatch):
    search, outlines = ohpgap.search, []

    def spy(outline, match, even=False):
        outlines.append((outline, match))
        return search(outline, match, even)

    monkeypatch.setattr(ohpgap, "search", spy)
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
    for row, blocks, d_wall in zip(got, rows, spacing.surface, strict=True):
        row["wall"] = bench.judge_wall(blocks[0], d_wall)
        if "gap" in row:
            assert 8 < blocks[8].shape[2] <= blocks[0].shape[2]
            assert row["gap"]["grow"] < GAP_GROWTH

    # For a mesh to be resampled, corners where a stretch between them halves twice
    for outline, match in outlines:
        _, corners, _ = search(outline, match, even=True)
        assert not any(c % 4 for c in corners)
        # And for a finer wall more cells across the gap, not ones that grow faster
        fine = outline._replace(d_wall=outline.d_wall / 100.0)
        assert 12 <= ohpgap.cells_across(fine, 48) > ohpgap.cells_across(outline, 48)
        assert ohpgap.cells_across(fine, 12) == 12

    worse = []
    for i, (now, was) in enumerate(zip(got, WAS[name], strict=True)):
        for part, old in was.items():
            if part == "cut":
                now_part, old = {"cut": now["cut"]}, {"cut": old}
            else:
                now_part = now[part]
                assert not now_part.get("folded"), f"folded cells in row {i} {part}"
            for what, v in old.items():
                off = now_part[what] - v
                if (-off if what in LESS else off) > SLACK[what]:
                    worse.append(f"row {i} {part} {what}: {v} > {now_part[what]:.2f}")
    assert not worse, "\n".join(["Worse than it was:", *worse])

    for before, after in zip(rows[:-1], rows[1:]):
        assert bench.judge_mixing(before, after)["off"] < 1e-5

    nonmatch = [
        p for b in grid for p in b.patches if isinstance(p, ember.patch.NonMatchPatch)
    ]
    assert bool(nonmatch) == (name in UNMATCHED)
