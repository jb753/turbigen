"""The passage mesher's grids of cases that are hard for it, and everything a grid of it
must be.

Three are as bad as any of the random rows and stages of ``bench/ohp_rows.py`` in some
way, as the head of each config in ``tests/data/ohp_hard`` says; the radial machines, from
``bench/cases``, have the sharpest kinks of all. What that bench measures
of each is held here to what it was when last looked at, :data:`WAS`, so that a change
to the mesher that makes a grid worse is seen, though no cell is folded. If a change is
worth a worse number, or makes one better, put the new one in.

Meshing is the whole cost, so each case is meshed once, as a run meshes it, and every
check of an OHP grid is made of it there: the blocks and how they join, the tip gap,
the blade surfaces and endwalls read off it, and the cuts taken from it; and of the
cheapest, the flow guessed on it. Each check is a function of the case, run in turn,
and a case fails once, naming every check that did not hold.
"""

import sys
from pathlib import Path

import ember.patch
import numpy as np
import pytest
import yaml

from turbigen._solution import surfaces
from turbigen._run import bconds
from turbigen._solution.cuts import Cuts, span_curve
from turbigen.mesh._ohp import gap as ohpgap
from turbigen.mesh._ohp.plane import _cell_angles
from turbigen._run import guess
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
            "main": {"corner": 35.5, "bend": 5.6, "step": 2.44, "step_span": 1.13},
            "ends": {"corner": 62.0, "bend": 2.1, "step": 1.22, "step_span": 1.14},
            "gap": {"corner": 48.4, "step": 2.00},
            "wall": {"near": 0.99, "grow": 1.26},
            "cut": 1.09,
        },
        {
            "main": {"corner": 35.5, "bend": 4.2, "step": 2.15, "step_span": 1.13},
            "ends": {"corner": 61.3, "bend": 2.0, "step": 1.28, "step_span": 1.14},
            "wall": {"near": 0.99, "grow": 1.28},
            "cut": 1.13,
        },
    ],
    "turb_022_stage": [
        {
            "main": {"corner": 49.9, "bend": 1.2, "step": 1.46, "step_span": 1.11},
            "ends": {"corner": 64.6, "bend": 1.0, "step": 1.10, "step_span": 1.11},
            "wall": {"near": 0.98, "grow": 1.38},
            "cut": 1.58,
        },
        {
            "main": {"corner": 32.9, "bend": 11.4, "step": 2.34, "step_span": 1.13},
            "ends": {"corner": 62.1, "bend": 2.2, "step": 1.25, "step_span": 1.11},
            "gap": {"corner": 50.1, "step": 1.76},
            "wall": {"near": 0.95, "grow": 1.38},
            "cut": 1.24,
        },
    ],
    "turb_007_rotor": [
        {
            "main": {"corner": 43.5, "bend": 0.8, "step": 1.52, "step_span": 1.12},
            "ends": {"corner": 84.2, "bend": 0.1, "step": 1.08, "step_span": 1.12},
            "gap": {"corner": 55.4, "step": 1.77},
            "wall": {"near": 0.99, "grow": 1.24},
            "cut": 1.06,
        },
    ],
    "radial_compressor_ohp": [
        {
            "main": {"corner": 46.3, "bend": 14.7, "step": 1.91, "step_span": 1.27},
            "ends": {"corner": 69.5, "bend": 1.3, "step": 1.06, "step_span": 1.24},
            "gap": {"corner": 46.7, "step": 1.76},
            "wall": {"near": 1.00, "grow": 1.30},
            "cut": 1.03,
        },
    ],
    "radial_turbine_ohp": [
        {
            "main": {"corner": 38.2, "bend": 15.1, "step": 2.37, "step_span": 1.38},
            "ends": {"corner": 72.1, "bend": 3.5, "step": 1.18, "step_span": 1.16},
            "gap": {"corner": 44.7, "step": 1.80},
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


STRETCHES = {
    "radial_turbine_ohp": ("row0_up", "stationary_hub_in"),
    "radial_compressor_ohp": ("row0_dn", "stationary_hub_out"),
}
"""The block and patch of each case's `mesh.endwalls` stretch: its vaneless space's hub
standing still to the leading edge, or its diffuser's from the trailing edge."""


GUESSED = {"turb_007_rotor"}
"""The case a flow is guessed on, the cheapest to mesh, for the checks that read one.
The guess depends on the grid only through how its blocks run, which every OHP grid
has alike, so one rotor is enough, and the guess is several seconds of each case."""

RADIAL = {"radial_turbine_ohp", "radial_compressor_ohp"}
"""Cases of radial machines, whose meridional plane :func:`check_lean` cannot read."""


def blocks_of_row(grid, i_row):
    """Return the blocks of a row, by name."""
    return {
        b.label.split("_", 1)[1]: b for b in grid if b.label.startswith(f"row{i_row}_")
    }


def gap_rows(machine):
    return [i for i, row in enumerate(machine.rows) if row.tip_gap]


#
# What any OHP grid must be, each a function of a case
#


def check_blocks(name, machine, grid, flowed):
    """Eight blocks a row, two more over a tip gap, theirs shorter up the span, and
    every cell of positive volume."""
    assert [len(r) for r in grid.rows] == [
        10 if row.tip_gap else 8 for row in machine.rows
    ]
    for i_row in gap_rows(machine):
        row = blocks_of_row(grid, i_row)
        for name_ in ("tipO", "tipH"):
            assert row[name_].shape[1] < row["O"].shape[1]
    for block in grid:
        assert (block.vol > 0.0).all(), block.label


def check_periodic(name, machine, grid, flowed):
    """Every periodic patch pairs, and the periodic surface of each row runs unbroken
    from its inlet to its outlet, the five blocks along the bottom of the passage
    joined into one."""
    pairs = grid.connectivity.periodic.pair()
    assert len(pairs) == sum(len(block.patches.periodic) for block in grid)
    along = ("up", "Pin", "P", "Pout", "dn")
    for i_row, periodic in enumerate(surfaces.cut_periodic(grid)):
        (surface,) = periodic
        blocks = blocks_of_row(grid, i_row)
        assert surface.shape == (
            sum(blocks[b].shape[0] for b in along) - (len(along) - 1),
            blocks["P"].shape[1],
        )
        np.testing.assert_allclose(surface.xrt[0], blocks["up"][0, :, 0].xrt)
        np.testing.assert_allclose(surface.xrt[-1], blocks["dn"][-1, :, 0].xrt)


def check_gap(name, machine, grid, flowed):
    """The gap's O block is the outline of the O block over it, node for node; the gap
    is the row's clearance along every line across it, in eights of cells up the span;
    and its H block meets its O block node for node all round, or, where that would be
    too skewed, by non-matching interfaces on its upper side, and perhaps its front,
    that all pair."""
    for i_row in gap_rows(machine):
        row = blocks_of_row(grid, i_row)
        O, tO, tH = row["O"], row["tipO"], row["tipH"]
        jtip = O.shape[1] - tO.shape[1]
        assert tO.shape[0] == O.shape[0]
        np.testing.assert_array_equal(tO.xrt[:, :, -1], O.xrt[:, jtip:, 0])

        gap = machine.rows[i_row].tip_gap
        for block in (tO, tH):
            x, r = (np.asarray(c, dtype=float) for c in (block.x, block.r))
            length = np.hypot(np.diff(x, axis=1), np.diff(r, axis=1)).sum(axis=1)
            np.testing.assert_allclose(length, gap, rtol=1e-2)
        for block in row.values():
            assert not (block.shape[1] - 1) % 8, block.label

        nonmatch = [
            p
            for b in (tO, tH)
            for p in b.patches
            if isinstance(p, ember.patch.NonMatchPatch)
        ]
        assert len(grid.connectivity.nonmatch.pair()) == len(nonmatch)
        if name in UNMATCHED:
            labels = {p.label for p in nonmatch}
            assert "tip_upper" in labels
            assert labels <= {"tip_upper", "tip_front"}
            continue
        assert not nonmatch
        # Both sides of each lie on one curve, so every node of the O block's inner
        # face lies on the H block's edges to well within the size of a cell
        xy = lambda xrt: np.stack((xrt[..., 0], xrt[..., 1] * xrt[..., 2]), axis=-1)
        inner = xy(tO.xrt[:, :, 0])
        H = xy(tH.xrt)
        edges = [H[:, :, 0], H[:, :, -1], H[0].swapaxes(0, 1), H[-1].swapaxes(0, 1)]
        for j in range(inner.shape[1]):
            a = np.concatenate([e[:-1, j] for e in edges])
            seg = np.concatenate([e[1:, j] for e in edges]) - a
            P = inner[:, j]
            t = np.einsum("pij,ij->pi", P[:, None] - a[None], seg)
            t = np.clip(t / np.sum(seg**2, axis=-1), 0.0, 1.0)
            foot = a[None] + t[..., None] * seg
            dist = np.linalg.norm(P[:, None] - foot, axis=-1)
            cell = np.linalg.norm(seg, axis=-1)[dist.argmin(axis=1)]
            assert (dist.min(axis=1) < 0.05 * cell).all(), j


def check_blade_and_casing(name, machine, grid, flowed):
    """The blade surface of a row with a gap stops at the top of the blade, whose tip is
    both blocks of the gap; and the casing over such a row stands still, in every block
    of it, and over a row without one turns with it."""
    surfs, tips = surfaces.cut_blade_surfs(grid), surfaces.cut_blade_tips(grid)
    for i_row, row_ in enumerate(machine.rows):
        row = blocks_of_row(grid, i_row)
        casing = [
            p.label
            for b in row.values()
            for p in b.patches.rotating
            if p.label == "casing"
        ]
        if row_.tip_gap:
            jtip = row["O"].shape[1] - row["tipO"].shape[1]
            assert len(surfs[i_row]) == 1
            assert surfs[i_row][0].shape[1] == jtip + 1
            assert len(tips[i_row]) == 2
            assert len(casing) == len(row), i_row
        else:
            assert surfs[i_row][0].shape[1] == row["O"].shape[1]
            assert tips[i_row] == []
            assert not casing, i_row


def check_stretch(name, machine, grid, flowed):
    """A `mesh.endwalls` stretch stands still from the inlet to the grid line nearest
    the leading edge the inlet block allows, or from the first grid line of the outlet
    block to the outlet."""
    if name not in STRETCHES:
        return
    label, patch_label = STRETCHES[name]
    block = grid[label]
    rotating = {p.label: p for p in block.patches if type(p).__name__ == "RotatingPatch"}
    patch = rotating[patch_label]
    assert (patch.jst, patch.jen) == (0, 0)
    if patch_label.endswith("_in"):
        assert patch.ist == 0
        assert patch.ien == block.shape[0] - 2
    else:
        assert patch.ist == 1
        assert patch.ien in (-1, block.shape[0] - 1)


def check_lean(name, machine, grid, flowed):
    """Spanwise lines behind and round the blade of an axial row do not lean over along
    the stream: each plane is meshed on its own, and stations out of step from one plane
    to the next once leant them to within 11 degrees of the wall.

    The angle is between the `i` and `j` lines in the meridional plane, which measures a
    lean only where `i` runs downstream. Round the edges of a radial blade those lines
    run nearly across the pitch, at almost constant `x` and `r`, so it is not taken
    there."""
    if name in RADIAL:
        return
    for block in grid:
        if block.label.split("_")[1] not in ("P", "LE", "Pin", "TE", "Pout"):
            continue
        xr = np.stack((block.x, block.r), axis=-1).astype(float)
        di = xr[2:, 1:-1] - xr[:-2, 1:-1]
        dj = xr[1:-1, 2:] - xr[1:-1, :-2]
        cos = np.abs(np.sum(di * dj, axis=-1))
        cos /= np.linalg.norm(di, axis=-1) * np.linalg.norm(dj, axis=-1)
        worst = np.degrees(np.arccos(np.clip(cos, 0.0, 1.0))).min()
        assert worst > 30.0, block.label


def check_guess(name, machine, grid, flowed):
    """Of a case in :data:`GUESSED`, the guess follows the mean line's swirl in every
    block, whichever way its `i` runs, where once it took either sign round the blade
    and started a rotor supersonic; the swirl before the blend onto the blade
    surfaces, which turns the flow round the leading edges, and the speed after it.
    The swirl is held to the mean line's, which is its swirl at the root-mean-square
    radius."""
    if flowed is None:
        return
    field = guess._Field(machine)
    Vt = np.asarray(machine.mean_line.Vt)
    lo, hi = Vt.min(), Vt.max()
    slack = 0.15 * (hi - lo)
    for block in flowed:
        m, spf = field.mspf(block.xrt[..., :2].reshape(-1, 2))
        _, _, Vxrt = field.evaluate(m, spf, block.r.reshape(-1).astype(float))
        assert lo - slack < Vxrt[:, 2].min(), block.label
        assert Vxrt[:, 2].max() < hi + slack, block.label
        W = np.sqrt(block.Vx**2 + block.Vr**2 + (block.Vt - block.U) ** 2)
        assert (W / block.a).max() < 1.05, block.label


def check_section_walls(name, machine, grid, flowed):
    """The traverse planes and a blade-to-blade cut are taken, as a cut needs only the
    grid's coordinates, and on the cut every blade is wrapped all round by a closed O
    block with a node for each of the blade's own; where a flow was guessed, the walls
    :func:`surfaces.section_walls` reads off those blocks have finite y+."""
    cut = Cuts.from_grid(grid if flowed is None else flowed, machine, CONFIGS[name].cuts)
    annulus = machine.annulus
    section = cut.section[0]
    assert cut.edges == [None] * len(machine.rows)
    wrapped = {}
    for piece in section.pieces:
        xrt = np.asarray(piece.xrt, dtype=float)
        if np.allclose(xrt[0], xrt[-1]):
            wrapped[surfaces._piece_row(annulus, xrt[:, 0, :2].mean(axis=0))] = piece
    for i_row in range(len(machine.rows)):
        (surface,) = cut.blade[i_row]
        assert wrapped[i_row].shape[0] == surface.shape[0], i_row
    if flowed is None:
        return
    walls = surfaces.section_walls(
        section.pieces, span_curve(annulus, section.spf), annulus, cut.edges
    )
    for i_row, (wall, yplus, _) in enumerate(walls):
        (surface,) = cut.blade[i_row]
        assert wall.shape == (surface.shape[0], 1)
        assert np.all(np.isfinite(yplus))


CHECKS = (
    check_blocks,
    check_periodic,
    check_gap,
    check_blade_and_casing,
    check_stretch,
    check_lean,
    check_guess,
    check_section_walls,
)
"""Everything an OHP grid must be, checked of every case."""

CONFIGS = {}
"""Each case's config, as read, for a check that needs more than its machine."""


@pytest.mark.slow
@pytest.mark.parametrize("name", WAS)
def test_a_hard_case_is_meshed_as_well_as_it_was(bench, name, monkeypatch):
    search, outlines = ohpgap.search, []

    def spy(outline, match, even=False):
        outlines.append((outline, match))
        return search(outline, match, even)

    monkeypatch.setattr(ohpgap, "search", spy)
    path = next(p for d in CASES if (p := d / f"{name}.yaml").is_file())
    config = CONFIGS[name] = Config.from_dict(yaml.safe_load(path.read_text()))
    machine, mesher = config.design(), config.mesh
    spacing = mesher.wall_spacing(machine)
    # Finished as a run's is, so what is read off it is what a run reads
    grid = mesher.mesh(machine)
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

    failed = []
    for i, (now, was) in enumerate(zip(got, WAS[name], strict=True)):
        for part, old in was.items():
            if part == "cut":
                now_part, old = {"cut": now["cut"]}, {"cut": old}
            else:
                now_part = now[part]
                if now_part.get("folded"):
                    failed.append(f"folded cells in row {i} {part}")
            for what, v in old.items():
                off = now_part[what] - v
                if (-off if what in LESS else off) > SLACK[what]:
                    failed.append(
                        f"worse than it was: row {i} {part} {what}: "
                        f"{v} > {now_part[what]:.2f}"
                    )

    for before, after in zip(rows[:-1], rows[1:]):
        if bench.judge_mixing(before, after)["off"] >= 1e-5:
            failed.append("the rows do not meet at the mixing plane")

    nonmatch = [
        p for b in grid for p in b.patches if isinstance(p, ember.patch.NonMatchPatch)
    ]
    if bool(nonmatch) != (name in UNMATCHED):
        failed.append(f"non-matching interfaces: {len(nonmatch)}")

    # The flow a run starts from, for the checks that read one, of one case only
    flowed = None
    if name in GUESSED:
        flowed = grid.copy()
        bconds.apply(flowed, machine)
        guess.apply(flowed, machine)
    for check in CHECKS:
        try:
            check(name, machine, grid, flowed)
        except AssertionError as err:
            failed.append(f"{check.__name__}: {err}")

    assert not failed, "\n".join(failed)
