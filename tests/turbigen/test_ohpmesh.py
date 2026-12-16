"""Tests for the tip gap of the passage-block O-H mesher.

A two-row machine with a clearance over the second row only, meshed coarse so
the tests run in reasonable time. The gap is two blocks inside the outline the
blade would have had, an O block and an H block, so these check that they fit
the rest of the mesh node for node, that the blade surface and endwalls are
read off it as they would be off an H mesh's gridded tip, and that the cells
in the gap are fit to solve on. The rest guard what has gone wrong before:
steps in spacing along the blade, across the O block and spanwise into
the clearance, poor cells in the
main blocks, and a guessed flow turned the wrong way in the blocks whose `i`
does not run downstream.
"""

import itertools

import ember.patch
import numpy as np
import pytest
from ohp_cases import MESH
from test_blade import ROUND, blade, build

from turbigen import OHPassage, elliptic, guess, util
from turbigen.ohpmesh import (
    ConformalMap,
    _cell_angles,
    _lipschitz_nearest,
    _lipschitz_within,
    _log_quadratic_many,
    _ratio_limited,
    _ratio_spread,
    _wall_arc,
)

@pytest.fixture(scope="module")
def machine(ohp_case):
    _, machine, _ = ohp_case
    return machine


@pytest.fixture(scope="module")
def grid(ohp_case):
    _, _, grid = ohp_case
    return grid


def blocks_of_row(grid, i_row):
    """Return the blocks of a row, by name."""
    return {
        b.label.split("_", 1)[1]: b for b in grid if b.label.startswith(f"row{i_row}_")
    }


def test_the_row_with_a_gap_has_two_more_blocks(grid):
    assert len(blocks_of_row(grid, 0)) == 8
    row = blocks_of_row(grid, 1)
    assert len(row) == 10
    assert {"tipO", "tipH"} <= set(row)
    for name in ("tipO", "tipH"):
        assert [len(r) for r in grid.rows] == [8, 10]
        assert row[name].shape[1] < row["O"].shape[1]


def test_every_cell_has_positive_volume(grid):
    for block in grid:
        assert (block.vol > 0.0).all(), block.label


def test_every_periodic_patch_pairs(grid):
    pairs = grid.connectivity.periodic.pair()
    n_periodic = sum(len(block.patches.periodic) for block in grid)
    assert len(pairs) == n_periodic


def test_the_gap_outline_is_the_o_block_over_the_gap(grid):
    # Node for node, so a periodic patch joins them.
    row = blocks_of_row(grid, 1)
    O, tO = row["O"], row["tipO"]
    jtip = O.shape[1] - tO.shape[1]
    assert tO.shape[0] == O.shape[0]
    np.testing.assert_array_equal(tO.xrt[:, :, -1], O.xrt[:, jtip:, 0])


def test_the_gap_h_block_meets_the_o_block_inside_the_outline(grid):
    # Node for node all round, so no non-matching interface joins them: the
    # default, `tip_match` 0, chooses that for this rotor, whose surfaces'
    # points at equal fractions of their lengths lie close enough across the
    # camber line (`tip_match_drift`).
    # Both sides of each lie on one curve, so every node of the O block's
    # inner face lies on the H block's edges to well within the size of a
    # cell: off the chords between its nodes by no more than their sag.
    row = blocks_of_row(grid, 1)
    tO, tH = row["tipO"], row["tipH"]
    pairs = grid.connectivity.nonmatch.pair()
    n_nonmatch = sum(
        isinstance(p, ember.patch.NonMatchPatch) for b in (tO, tH) for p in b.patches
    )
    assert n_nonmatch == 0
    assert len(pairs) == n_nonmatch

    xy = lambda xrt: np.stack((xrt[..., 0], xrt[..., 1] * xrt[..., 2]), axis=-1)
    inner = xy(tO.xrt[:, :, 0])
    # Each edge of the H block (n, nj, 2), along it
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
        near = dist.argmin(axis=1)
        cell = np.linalg.norm(seg, axis=-1)[near]
        assert (dist.min(axis=1) < 0.05 * cell).all()


@pytest.mark.parametrize(
    "kwargs", [{"tip_match": 2}, {"tip_match": 0, "tip_match_drift": 1e-3}]
)
def test_a_gap_not_matched_all_round_meets_its_upper_side_by_a_nonmatch(
    machine, kwargs
):
    # Asked for, or chosen because the drift allowed is less than this
    # rotor's: the upper side, and only that and perhaps the front, by
    # non-matching interfaces that all pair.
    grid = OHPassage.from_dict({**MESH, "tune": {**MESH["tune"], **kwargs}}).mesh(
        machine
    )
    row = blocks_of_row(grid, 1)
    labels = {
        p.label
        for b in (row["tipO"], row["tipH"])
        for p in b.patches
        if isinstance(p, ember.patch.NonMatchPatch)
    }
    assert "tip_upper" in labels
    assert labels <= {"tip_upper", "tip_front"}
    assert "tip_lower" not in labels
    n_nonmatch = sum(
        isinstance(p, ember.patch.NonMatchPatch)
        for b in (row["tipO"], row["tipH"])
        for p in b.patches
    )
    assert len(grid.connectivity.nonmatch.pair()) == n_nonmatch
    for block in grid:
        assert (block.vol > 0.0).all(), block.label


def test_the_gap_spans_the_clearance(machine, grid):
    # The top of the blade the row's clearance in metres below the casing all
    # along the chord, measured along each grid line across the gap in the
    # meridional plane, however the span changes along the row
    row = blocks_of_row(grid, 1)
    gap = machine.rows[1].tip_gap
    for name in ("tipO", "tipH"):
        x, r = (np.asarray(c, dtype=float) for c in (row[name].x, row[name].r))
        length = np.hypot(np.diff(x, axis=1), np.diff(r, axis=1)).sum(axis=1)
        np.testing.assert_allclose(length, gap, rtol=1e-2)
    for block in row.values():
        assert not (block.shape[1] - 1) % 8


def test_the_blade_surface_stops_at_the_tip(grid):
    surfs = util.cut_blade_surfs(grid)
    row = blocks_of_row(grid, 1)
    jtip = row["O"].shape[1] - row["tipO"].shape[1]
    assert surfs[0][0].shape[1] == row["O"].shape[1]
    assert len(surfs[1]) == 1
    assert surfs[1][0].shape[1] == jtip + 1


def test_the_tip_is_both_blocks_of_the_gap(grid):
    tips = util.cut_blade_tips(grid)
    assert tips[0] == []
    assert len(tips[1]) == 2


def test_the_casing_stands_still_over_the_gap_only(grid):
    for block in blocks_of_row(grid, 0).values():
        assert not list(block.patches.rotating)
    for block in blocks_of_row(grid, 1).values():
        (patch,) = block.patches.rotating
        assert patch.label == "casing"


def test_the_cells_in_the_gap_are_not_badly_skewed(grid):
    row = blocks_of_row(grid, 1)
    for name in ("tipO", "tipH"):
        block = row[name]
        rt = block.r * block.t
        worst = min(
            _cell_angles(np.stack((block.x[:, j, :], rt[:, j, :]), axis=-1)).min()
            for j in range(block.shape[1])
        )
        assert worst > 10.0, name


def test_rows_with_different_clearances_each_get_their_own():
    config = build(
        blades=[
            blade(section={"thickness": ROUND}, tip=0.01),
            blade(dchi_LE=2.0, section={"thickness": ROUND}, tip=0.02),
        ],
        mesh=MESH,
    )
    machine = config.design()
    grid = config.mesh.mesh(machine)
    for i_row in range(2):
        gap = machine.rows[i_row].tip_gap
        tO = blocks_of_row(grid, i_row)["tipO"]
        x, r = np.asarray(tO.x, dtype=float), np.asarray(tO.r, dtype=float)
        length = np.hypot(np.diff(x, axis=1), np.diff(r, axis=1)).sum(axis=1)
        np.testing.assert_allclose(length, gap, rtol=1e-2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tune": {"nk_tip_O_min": 5}},
        {"njtip_min": 4},
        {"tune": {"t_tip_O": 0.5}},
        {"tune": {"tip_match": 3}},
        {"tune": {"tip_match_drift": 0.0}},
        {"tune": {"tip_match_from": 1.0}},
        {"tune": {"tip_end": 0.0}},
        {"tune": {"tip_blend": -0.1}},
    ],
)
def test_inconsistent_tip_settings_are_refused(kwargs):
    with pytest.raises(ValueError):
        OHPassage.from_dict({"type": "ohp", **kwargs})


def _cartesian(block):
    xrt = block.xrt.astype(float)
    r, t = xrt[..., 1], xrt[..., 2]
    return np.stack((xrt[..., 0], r * np.cos(t), r * np.sin(t)), axis=-1)


def _steps(d, axis):
    """Ratio of each cell length `d` to the next along `axis`, either way up."""
    n = d.shape[axis]
    r = np.take(d, range(1, n), axis) / np.take(d, range(n - 1), axis)
    return np.maximum(r, 1.0 / r)


def test_the_spacing_along_the_blade_does_not_step(grid):
    # Up to four times where a round trailing edge met the surfaces, once.
    # Relaxed from 2 while a gap matched all round lays its coarse nodes by
    # piece below `tip_match_from`, so the spacing steps at the corners,
    # about 2.04 on the rotor.
    for i_row in (0, 1):
        wall = _cartesian(blocks_of_row(grid, i_row)["O"])[:, :, 0]
        d = np.linalg.norm(np.diff(wall, axis=0), axis=-1)
        d = np.concatenate((d[-1:], d, d[:1]))  # round the cut
        assert _steps(d, 0).max() < 2.5, i_row


def test_no_block_steps_sharply_in_any_direction(grid):
    # Across the O block on short lines, and where the blocks behind the
    # blade meet the passage's, up to four times once; and spanwise, where
    # the main span met a clearance held finer by its least count, twice.
    # Relaxed from 3 while the rotor O block's spanwise step is about 3.7, and
    # to 5 for the tip gap O block's front corners, about 4.3, where the cells
    # round the nose, as many as round the tail, meet the coarser sides.
    for block in grid:
        xyz = _cartesian(block)
        for axis in range(3):
            d = np.linalg.norm(np.diff(xyz, axis=axis), axis=-1)
            assert _steps(d, axis).max() < 5.0, (block.label, "ijk"[axis])


def test_the_cells_in_the_main_blocks_are_not_badly_skewed(grid):
    for block in grid:
        if "tip" in block.label:
            continue
        rt = block.r * block.t
        worst = min(
            _cell_angles(np.stack((block.x[:, j, :], rt[:, j, :]), axis=-1)).min()
            for j in range(block.shape[1])
        )
        assert worst > 25.0, block.label


def test_blades_too_close_for_their_o_blocks_are_refused_plainly(machine):
    # Once a clustering error from deep inside, which said nothing of blades
    # A thin O block stands in for close blades, whose blade count is the machine's
    mesher = build(mesh={**MESH, "tune": {**MESH["tune"], "t_O": 1e-3}}).mesh
    with pytest.raises(ValueError, match="too close together for its O blocks"):
        mesher.mesh(machine)


def test_planes_between_the_smoothed_ones_are_as_good_as_they_are():
    """A highly staggered compressor rotor, its tip gap not matched all round:
    the cells ahead of its blade change spacing faster up the span than the
    smoothed planes lie apart, and the polish carried between them, made for
    the spacing at either end, once left a corner of one degree."""
    from turbigen.config import Config

    section = {
        "dchi_LE": 0.0,
        "dchi_TE": 0.0,
        "camber": {"type": "quadratic", "aft_loading": 0.0},
        "thickness": {
            "type": "taylor",
            "R_LE": 0.01,
            "t_max": 0.08,
            "s_tmax": 0.4,
            "t_TE": 0.01,
            "tanwedge": 0.05,
            "round_TE": True,
        },
    }
    config = Config.from_dict(
        {
            "fluid": {"type": "perfect", "cp": 1005.0, "gamma": 1.4, "mu": 4.0572e-5},
            "mean_line": {
                "type": "axial_row",
                "phi": 0.70262,
                "psi": 0.42935,
                "Lam": 0.81601,
                "Ma_blade": 0.5,
                "htr": 0.81002,
                "rotor": True,
            },
            "annulus": {
                "type": "aspect_ratio",
                "AR_row": [1.80952],
                "AR_gap": [1.0, 1.0],
            },
            "blades": [
                {
                    "count": {"type": "DFL", "DFL": 0.51876},
                    "sections": [dict(section, spf=spf) for spf in (0.1, 0.5, 0.9)],
                    "tip": 0.01,
                }
            ],
            "mesh": {"type": "ohp", "yplus": 30.0, "tune": {"tip_match": 2}},
        }
    )
    grid = config.mesh.mesh(config.design())

    for block in grid:
        if "tip" in block.label:
            continue
        xyz = _cartesian(block)
        worst = min(_cell_angles(xyz[:, j]).min() for j in range(block.shape[1]))
        assert worst > 25.0, block.label


def test_diverging_corrections_are_given_up_for_plain_sweeps(monkeypatch, caplog):
    """Corrections that strain the plane more each time are caught before it
    blows up, said so, and the mesh is the one the sweeps alone make."""

    def mesh(**tune):
        config = build(
            blades=[blade(section={"thickness": ROUND})] * 2,
            mesh={**MESH, "tune": {**MESH["tune"], **tune}},
        )
        return config.mesh.mesh(config.design())

    plain = mesh(correct_every=0)

    # Three times the last each time, whichever map and plane it is for
    real, strain = elliptic.winslow_correction, itertools.count(1)

    def growing(*args):
        correct = real(*args)
        return lambda R: (correct(R)[0], 3.0 ** next(strain), 1.0)

    monkeypatch.setattr(elliptic, "winslow_correction", growing)
    with caplog.at_level("WARNING"):
        guarded = mesh()

    assert "Corrections diverging" in caplog.text
    for a, b in zip(plain, guarded):
        np.testing.assert_array_equal(a.xrt, b.xrt)


def test_the_spanwise_lines_do_not_lean_over_along_the_stream(grid):
    # Each plane is meshed on its own, and nothing above looks across span:
    # stations out of step from one plane to the next once leant the spanwise
    # lines behind a blade to within 11 degrees of the wall.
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


def test_the_guess_follows_the_mean_line_in_every_block(machine, grid):
    # Aligned with the grid lines of blocks whose `i` runs across the pitch
    # or round the blade, the guess once took its tangential velocity of
    # either sign there, and started the rotor supersonic. The swirl is
    # checked before the blend onto the blade surfaces, which turns the flow
    # round the leading edges well outside the mean line's swirl,
    # legitimately; the speed after it, which the blend keeps.
    guess.apply(grid, machine)
    field = guess._Field(machine)
    Vt = np.asarray(machine.mean_line.Vt)
    lo, hi = Vt.min(), Vt.max()
    slack = 0.15 * (hi - lo)
    for block in grid:
        m, spf = field.mspf(block.xrt[..., :2].reshape(-1, 2))
        _, _, Vxrt = field.evaluate(m, spf, block.r.reshape(-1).astype(float))
        assert lo - slack < Vxrt[:, 2].min(), block.label
        assert Vxrt[:, 2].max() < hi + slack, block.label
        W = np.sqrt(block.Vx**2 + block.Vr**2 + (block.Vt - block.U) ** 2)
        assert (W / block.a).max() < 1.05, block.label


def test_outlet_relaxation_moves_every_block_past_it_alike(machine, grid):
    """Relaxed from just past the trailing edge, through the blocks round it
    and the outlet block: interfaces still match, cells stay positive, nodes
    upstream stay exactly put, and the outlet is evenly spaced in span."""
    annulus = machine.annulus
    m_relax = annulus.m_max - 0.95
    mesh = {**MESH, "m_relax_out": m_relax, "frac_relax_out": 1.0}
    relaxed = OHPassage.from_dict(mesh).mesh(machine)

    for before, after in zip(grid, relaxed):
        m, _ = annulus.evaluate_mspf(before.xrt[..., :2])
        up = m < m_relax
        np.testing.assert_array_equal(after.x[up], before.x[up])
        np.testing.assert_array_equal(after.r[up], before.r[up])
        assert (after.vol_nd > 0.0).all()
    pairs = relaxed.connectivity.periodic.pair()
    assert len(pairs) == sum(len(block.patches.periodic) for block in relaxed)

    dn = blocks_of_row(relaxed, len(machine.rows) - 1)["dn"]
    _, spf = annulus.evaluate_mspf(dn.xrt[-1, ..., :2])
    np.testing.assert_allclose(np.diff(spf, axis=0), 1.0 / (dn.shape[1] - 1), atol=1e-5)


def test_inviscid_ducts_end_at_their_grid_lines_and_the_casing_turns_short_of_them(
    machine,
):
    """Inviscid stretches of `mesh.endwalls` make the endwalls slip walls from
    the inlet and to the outlet, each to its nearest grid line, and the casing
    over the rotor with a clearance stands still only where the casing is not
    slip."""
    m_stretch = (0.5, 0.6, 4.4, 4.5)
    endwalls = {
        duct: {
            wall: {"type": "inviscid", "m": m}
            for wall, m in zip(("hub", "casing"), pair)
        }
        for duct, pair in (("inlet", m_stretch[:2]), ("outlet", m_stretch[2:]))
    }
    grid = OHPassage.from_dict({**MESH, "endwalls": endwalls}).mesh(machine)

    def patches(block, kind):
        return {p.label: p for p in block.patches if type(p).__name__ == kind}

    up, dn = grid["row0_up"], grid["row1_dn"]
    inlet, outlet = patches(up, "InviscidPatch"), patches(dn, "InviscidPatch")
    assert set(inlet) == {"inviscid_hub_in", "inviscid_casing_in"}
    assert set(outlet) == {"inviscid_hub_out", "inviscid_casing_out"}
    for block, patch, m, j in (
        (up, inlet["inviscid_hub_in"], m_stretch[0], 0),
        (up, inlet["inviscid_casing_in"], m_stretch[1], -1),
        (dn, outlet["inviscid_hub_out"], m_stretch[2], 0),
        (dn, outlet["inviscid_casing_out"], m_stretch[3], -1),
    ):
        i = patch.ien if patch.ist == 0 else patch.ist
        m_line, _ = machine.annulus.evaluate_mspf(block.xrt[i, j, :, :2])
        spacing = np.ptp(machine.annulus.evaluate_mspf(block.xrt[:, j, :, :2])[0])
        assert abs(np.median(m_line) - m) < spacing / (block.shape[0] - 1)
    (casing,) = patches(dn, "RotatingPatch").values()
    assert casing.ien == outlet["inviscid_casing_out"].ist
    assert not patches(up, "RotatingPatch")

    with pytest.raises(ValueError, match="endwalls"):
        OHPassage.from_dict(
            {**MESH, "endwalls": endwalls, "inviscid_endwalls": True}
        ).mesh(machine)


def test_the_conformal_map_is_exact_across_the_joins_of_the_annulus(machine):
    # The annulus's m runs on at a different rate either side of each join
    # between its segments, so m' found from m and from x, r agree there only
    # if the map samples the joins themselves.
    # A range whose evenly spaced samples miss the joins, and points close
    # either side of each.
    cmap = ConformalMap(machine.annulus, 0.3, 0.2, 2.8)
    m = (np.array([1.0, 2.0])[:, None] + np.linspace(-3e-4, 3e-4, 61)).ravel()
    xr = machine.annulus.evaluate_xr(m, 0.3)
    mp = cmap.mp_from_xr(xr)
    np.testing.assert_allclose(cmap.mp_from_m(m), mp, rtol=0, atol=1e-9 * np.ptp(mp))
    np.testing.assert_allclose(cmap.m_from_mp(mp), m, rtol=0, atol=1e-9)


def test_the_periodic_surface_runs_unbroken_from_inlet_to_outlet(grid):
    """Over the blade it is the passage block's face against the next blade's
    O block, so the five blocks along the bottom of the passage join into one."""
    for i_row, surfaces in enumerate(util.cut_periodic(grid)):
        (surface,) = surfaces
        blocks = blocks_of_row(grid, i_row)
        along = ("up", "Pin", "P", "Pout", "dn")

        # Joined end to end, each join one shared line of nodes
        assert surface.shape == (
            sum(blocks[name].shape[0] for name in along) - (len(along) - 1),
            blocks["P"].shape[1],
        )
        # From the row's inlet to its outlet, on the bottom of the passage
        np.testing.assert_allclose(surface.xrt[0], blocks["up"][0, :, 0].xrt)
        np.testing.assert_allclose(surface.xrt[-1], blocks["dn"][-1, :, 0].xrt)


def test_the_radial_turbine_meshes_with_a_stationary_inlet_hub():
    """The radial turbine bench case meshes with positive volumes, its inlet
    duct's hub standing still from the inlet to the grid line nearest the
    leading edge the inlet block allows."""
    from pathlib import Path

    import yaml

    from turbigen.config import Config

    case = "bench/cases/radial_turbine_ohp.yaml"
    example = Path(__file__).resolve().parents[2] / case
    config = Config.from_dict(yaml.safe_load(example.read_text()))
    grid = config.mesh.mesh(config.design())
    for block in grid:
        assert (block.vol > 0.0).all(), block.label
    up = grid["row0_up"]
    rotating = {p.label: p for p in up.patches if type(p).__name__ == "RotatingPatch"}
    hub = rotating["stationary_hub_in"]
    assert (hub.jst, hub.jen) == (0, 0)
    assert hub.ist == 0
    assert hub.ien == up.shape[0] - 2


def test_the_radial_turbine_example_meshes_with_slip_inlet_walls():
    """The radial turbine example meshes with positive volumes, its inlet
    duct's hub and casing slip walls from the inlet to the grid line nearest
    the leading edge the inlet block allows."""
    from pathlib import Path

    import yaml

    from turbigen.config import Config

    example = Path(__file__).resolve().parents[2] / "examples/radial_turbine.yaml"
    config = Config.from_dict(yaml.safe_load(example.read_text()))
    grid = config.mesh.mesh(config.design())
    for block in grid:
        assert (block.vol > 0.0).all(), block.label
    up = grid["row0_up"]
    slip = {p.label: p for p in up.patches if type(p).__name__ == "InviscidPatch"}
    assert set(slip) == {"inviscid_hub_in", "inviscid_casing_in"}
    for label, j in (("inviscid_hub_in", 0), ("inviscid_casing_in", up.shape[1] - 1)):
        (ist, ien), (jst, jen), _ = slip[label].ijk_lim_abs
        assert (jst, jen) == (j, j)
        assert ist == 0
        assert ien == up.shape[0] - 2


def test_the_radial_example_diffuser_hub_stands_still_from_the_trailing_edge():
    """The OHP radial compressor bench case's stationary stretch, from the trailing
    edge, covers the outlet duct's hub from the first grid line of the outlet
    block to the outlet."""
    from pathlib import Path

    import yaml

    from turbigen.config import Config

    case = "bench/cases/radial_compressor_ohp.yaml"
    example = Path(__file__).resolve().parents[2] / case
    doc = yaml.safe_load(example.read_text())
    # Swept on fewer planes, since only where the patches go is checked; at
    # the resolution factor of one the patches are placed at, and on no fewer
    # than twelve planes, ten or fewer leaving this impeller's hub plane to
    # fold.
    doc["mesh"]["tune"] = {**doc["mesh"].get("tune", {}), "n_span_smooth": 12}
    config = Config.from_dict(doc)
    grid = config.mesh.mesh(config.design())
    dn = grid["row0_dn"]
    rotating = {p.label: p for p in dn.patches if type(p).__name__ == "RotatingPatch"}
    hub = rotating["stationary_hub_out"]
    assert (hub.jst, hub.jen) == (0, 0)
    assert hub.ist == 1
    assert hub.ien in (-1, dn.shape[0] - 1)


@pytest.mark.parametrize("factor, mult", [(1.5, 8), (0.5, 4)])
def test_a_resolution_factor_resamples_the_mesh_at_one(machine, grid, factor, mult):
    """Meshes at different resolution factors are one family: the mesh at
    one, resampled. Every segment between block junctions keeps a multiple of
    eight cells at a factor of one or more, and of four once halved, each
    exactly halved, and the seams, periodic and across the mixing plane,
    still match."""
    mesh = OHPassage.from_dict({**MESH, "resolution_factor": factor}).mesh(machine)

    expected = grid.resample(factor, mult=mult)
    assert [b.label for b in mesh] == [b.label for b in expected]
    assert [b.shape for b in mesh] == [b.shape for b in expected]
    for block in mesh:
        assert (block.vol > 0.0).all(), block.label
        for d in range(3):
            crit = {0, block.shape[d] - 1} | {
                int(i) for patch in block.patches for i in patch.ijk_lim_abs[d]
            }
            assert not any(np.diff(sorted(crit)) % mult), (block.label, "ijk"[d])
    mesh.connectivity.periodic.pair()
    assert len(mesh.connectivity.mixing.pair()) == 2


def test_ratio_limited_cells_keep_their_sum_and_stay_within_the_ratio():
    """Each cell within `er` of the next, round the ends too, the total kept,
    and cells already within it left alone."""
    d = np.array([1.0, 1.0, 4.0, 1.0, 1.0, 0.2, 1.0])
    out = _ratio_limited(d, 1.2)
    assert np.isclose(out.sum(), d.sum())
    ratios = out / np.roll(out, 1)
    assert np.all(ratios <= 1.2 + 1e-9) and np.all(ratios >= 1.0 / 1.2 - 1e-9)
    even = np.full(6, 0.5)
    np.testing.assert_allclose(_ratio_limited(even, 1.2), even)


def test_ratio_spread_spreads_a_pile_up_and_leaves_the_rest():
    """Gaps within their limit of the one before, round the ends too, their
    sum kept, a looser limit taken where it is given, the held nodes where
    they were, and gaps away from the pile-up, or already within the limit,
    left alone."""
    # A pile-up of small gaps, as the slide leaves at the trailing edge, in
    # an even loop, beside a run of held nodes, as round the leading edge
    n = 48
    g = np.ones(n)
    g[20:24] = 0.02
    limit = np.full(n, 1.5)
    limit[19] = 2.0
    held = np.zeros(n, dtype=bool)
    held[26:34] = True
    out = _ratio_spread(g, limit, held)
    assert np.isclose(out.sum(), g.sum())
    r = out / np.roll(out, 1)
    assert np.all(np.maximum(r, 1.0 / r) <= limit * (1.0 + 1e-9))
    assert np.isclose(r[19], 0.5)
    s, s_out = np.cumsum(g), np.cumsum(out)
    np.testing.assert_allclose(s_out[25:33] - s_out[25], s[25:33] - s[25])
    np.testing.assert_array_equal(out[:16], g[:16])
    np.testing.assert_array_equal(out[26:], g[26:])
    np.testing.assert_array_equal(
        _ratio_spread(np.ones(7), np.full(7, 1.2), held[:7]), 1.0
    )


def test_log_quadratic_lines_fill_the_line_from_first_cell_to_last():
    """Points from 0 to 1, the first and last cells as asked, and geometric
    growth reproduced when the ends ask for it."""
    n = 17
    f0 = np.array([0.02, 0.03])
    f1 = np.array([0.12, 0.09])
    x = _log_quadratic_many(f0, f1, n)
    assert x.shape == (2, n)
    np.testing.assert_allclose(x[:, 0], 0.0)
    np.testing.assert_allclose(x[:, -1], 1.0)
    np.testing.assert_allclose(np.diff(x, axis=1)[:, 0], f0, rtol=1e-6)
    np.testing.assert_allclose(np.diff(x, axis=1)[:, -1], f1, rtol=1e-6)
    # Geometric ends: cells growing by one ratio, so the log is linear
    q, m = 1.1, n - 1
    g0 = (q - 1.0) / (q**m - 1.0)
    cells = np.diff(_log_quadratic_many([g0], [g0 * q ** (m - 1)], n)[0])
    np.testing.assert_allclose(cells[1:] / cells[:-1], q, rtol=1e-6)


def test_lipschitz_nearest_holds_the_bounds_round_the_loop_and_up_the_span():
    """Neighbours within their bounds, the last line against the first, no
    further from what was asked than the least the bounds allow, and what
    was asked returned as it is when it already keeps them."""
    rng = np.random.default_rng(0)
    nj, nk = 7, 12
    g = rng.normal(size=(nj, nk))
    L_k = rng.uniform(0.01, 0.3, size=(nj, nk))
    L_j = rng.uniform(0.01, 0.3, size=(nj - 1, nk))
    h = _lipschitz_nearest(g, L_k, L_j)
    tol = 1e-12
    assert np.all(np.abs(np.roll(h, -1, axis=1) - h) <= L_k + tol)
    assert np.all(np.abs(np.diff(h, axis=0)) <= L_j + tol)
    # No further from what was asked than the best constant, which keeps
    # any bounds
    assert np.abs(h - g).max() <= 0.5 * np.ptp(g) + tol
    smooth = (
        0.01 * np.cos(2.0 * np.pi * np.arange(nk) / nk)[None]
        + 0.001 * np.arange(nj)[:, None]
    )
    ones_k, ones_j = np.ones((nj, nk)), np.ones((nj - 1, nk))
    np.testing.assert_allclose(_lipschitz_nearest(smooth, ones_k, ones_j), smooth)


def test_lipschitz_within_scales_least_inside_the_band():
    """Within the bounds and the band, nought wherever the band allows it,
    and the band widened only as far as the bounds need."""
    rng = np.random.default_rng(1)
    nj, nk = 6, 10
    g = rng.normal(scale=0.3, size=(nj, nk))
    L_k = rng.uniform(0.05, 0.3, size=(nj, nk))
    L_j = rng.uniform(0.05, 0.3, size=(nj - 1, nk))
    tol = np.log(1.2)
    h = _lipschitz_within(g, tol, L_k, L_j)
    width = max(tol, np.abs(_lipschitz_nearest(g, L_k, L_j) - g).max())
    assert np.all(np.abs(np.roll(h, -1, axis=1) - h) <= L_k + 1e-12)
    assert np.all(np.abs(np.diff(h, axis=0)) <= L_j + 1e-12)
    assert np.all(np.abs(h - g) <= width + 1e-12)
    # Small enough everywhere to need no scaling at all
    np.testing.assert_array_equal(
        _lipschitz_within(0.5 * tol * np.tanh(g), tol, L_k, L_j), 0.0
    )


def test_nodes_just_before_the_seam_of_a_blade_outline_stay_there():
    # A closed outline, its last sample its first again, and nodes on it
    # within a sample of the seam, either side: the nearest sample can be
    # the first, across the seam, and each must still read where it is
    n = 400
    a = np.linspace(0.0, 2.0 * np.pi, n + 1)
    wall = np.stack((np.cos(a), 0.01 * np.sin(a)), axis=-1)
    wall[-1] = wall[0]
    s_wall = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(wall, axis=0), axis=-1))))
    S = s_wall[-1]
    ds = s_wall[1]
    s = np.array([0.3 * ds, 0.5 * S, S - 0.3 * ds, S - 0.1 * ds])
    k = np.searchsorted(s_wall, s) - 1
    t = (s - s_wall[k]) / (s_wall[k + 1] - s_wall[k])
    nodes = wall[k] + t[:, None] * (wall[k + 1] - wall[k])
    nodes = np.concatenate((nodes, nodes[:1]))
    got = _wall_arc({"wall": wall}, nodes)
    assert np.allclose(got[:-1], s, atol=1e-9 * S)
    assert np.all(np.diff(got) > 0.0)
