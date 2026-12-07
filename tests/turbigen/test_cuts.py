"""Tests for cutting a solved grid once, and saving and reading the cuts.

Test cases:
- test_the_designed_sections_leave_out_the_endwalls: and explicit ones are held off
- test_a_span_fraction_off_the_span_is_refused: as the config loads
- test_every_cut_is_taken: one per station, per row and per section
- test_the_hub_and_casing_are_the_endwalls_apart: each piece on one of them
- test_the_cuts_carry_no_patches: so nothing of the grid comes with them
- test_a_round_trip_keeps_the_flow: to within single precision
- test_a_round_trip_keeps_the_layout: the nesting, the scalars and the edges
- test_a_file_of_another_format_is_refused: rather than misread
- test_a_diverged_field_reads_back_without_a_field: rather than refused
- test_cuts_of_another_design_are_not_read: the stamp decides
- test_a_plane_that_misses_the_grid_names_its_station: ember's error does not
- test_an_extruded_section_keeps_the_cut_in_its_middle: one cell thick
- test_a_section_wall_is_the_blade_surface: the same nodes as the surface cut
- test_a_section_wall_wraps_an_ohp_blade: the O block's own nodes
- test_a_run_saves_its_cuts_and_a_report_reads_them: with no grid at all
"""

import numpy as np
import pytest
from test_blade import ROUND, blade, build
from test_cli import RUN_CASE
from test_mesh import MESH, TIP

from turbigen import H, bconds, cli, guess, pipeline, restart, util
from turbigen.cuts import CUTS_NAME, CutSpec, Cuts, load_beside, span_curve


@pytest.fixture(scope="module")
def case():
    """A two-row H mesh whose second row has a tip gap, with a guess in it."""
    config = build(blades=TIP, mesh=MESH)
    machine = config.design()
    grid = H(**{k: v for k, v in MESH.items() if k != "type"}).mesh(machine)
    bconds.apply_rotation(grid, machine.mean_line.Omega[0])
    guess.apply(grid, machine)
    return config, machine, grid


@pytest.fixture(scope="module")
def cuts(case):
    config, machine, grid = case
    return Cuts.from_grid(grid, machine, config.cuts)


def test_the_designed_sections_leave_out_the_endwalls(case):
    _, machine, _ = case
    designed = sorted({float(s) for row in machine.rows for s in row.blade.spf})
    inner = [s for s in designed if 0.0 < s < 1.0]
    assert CutSpec().section_spf(machine) == tuple(inner)
    assert CutSpec(spf=(0.0, 0.5, 1.0)).section_spf(machine) == (1e-4, 0.5, 1.0 - 1e-4)


def test_a_span_fraction_off_the_span_is_refused():
    with pytest.raises(ValueError, match="0 <= spf <= 1"):
        CutSpec(spf=(1.5,))


def test_every_cut_is_taken(case, cuts):
    _, machine, grid = case
    n_row = len(grid.rows)
    assert len(cuts.plane) == 2 * n_row
    assert len(cuts.blade) == len(cuts.hub) == len(cuts.casing) == n_row
    assert len(cuts.tip) == len(cuts.periodic) == len(cuts.edges) == n_row
    assert [s.spf for s in cuts.section] == list(CutSpec().section_spf(machine))
    np.testing.assert_array_equal(
        cuts.Omega, [float(blocks[0].Omega) for blocks in grid.rows]
    )
    # An H mesh has its blade edges, which a section of it is read by
    assert all(edges is not None for edges in cuts.edges)


def test_the_hub_and_casing_are_the_endwalls_apart(case, cuts):
    """Every endwall piece is on exactly one of the two, and the casing over a
    gridded clearance is on the casing."""
    _, _, grid = case
    for i_row, walls in enumerate(util.cut_endwalls(grid)):
        hub, casing = cuts.hub[i_row], cuts.casing[i_row]
        assert len(hub) + len(casing) == len(walls)
        assert all(float(w.r.mean()) < float(c.r.min()) for w in hub for c in casing)


def test_the_cuts_carry_no_patches(cuts):
    for block in (*cuts.plane, *cuts.section[0].pieces):
        assert len(block.patches) == 0


def test_a_round_trip_keeps_the_flow(case, cuts, tmp_path):
    _, machine, _ = case
    path = tmp_path / CUTS_NAME
    cuts.save(path)
    back = Cuts.load(path, machine.mean_line.fluid)

    for a, b in zip(cuts.plane, back.plane):
        for prop in ("x", "r", "t", "P", "T", "Vx", "Vr", "Vt"):
            x, y = np.asarray(getattr(a, prop)), np.asarray(getattr(b, prop))
            np.testing.assert_allclose(y, x, rtol=1e-6, atol=1e-6 * np.abs(x).max())


def test_a_round_trip_keeps_the_layout(case, cuts, tmp_path):
    _, machine, _ = case
    path = tmp_path / CUTS_NAME
    cuts.save(path, stamp="abc")
    back = Cuts.load(path, machine.mean_line.fluid)

    assert Cuts.read_stamp(path) == "abc"
    assert [s.spf for s in back.section] == [s.spf for s in cuts.section]
    assert [len(s.pieces) for s in back.section] == [len(s.pieces) for s in cuts.section]
    assert [len(walls) for walls in back.hub] == [len(w) for w in cuts.hub]
    assert [len(walls) for walls in back.casing] == [len(w) for w in cuts.casing]
    assert [tuple(e) for e in back.edges] == [tuple(e) for e in cuts.edges]
    np.testing.assert_array_equal(back.Omega, cuts.Omega)
    for a, b in zip(cuts.plane, back.plane):
        assert (a.shape, float(a.Omega), int(a.Nb)) == (b.shape, float(b.Omega), int(b.Nb))


def test_a_file_of_another_format_is_refused(case, cuts, tmp_path):
    _, machine, _ = case
    path = tmp_path / CUTS_NAME
    cuts.save(path)
    data = dict(np.load(path))
    data["manifest"] = np.array(str(data["manifest"]).replace('"format": 2', '"format": 99'))
    np.savez_compressed(path, **data)

    with pytest.raises(ValueError, match="format 99"):
        Cuts.load(path, machine.mean_line.fluid)


def test_a_diverged_field_reads_back_without_a_field(case, cuts, tmp_path):
    _, machine, _ = case
    path = tmp_path / CUTS_NAME
    cuts.save(path)
    data = dict(np.load(path))
    data["b0/conserved"] = np.full_like(data["b0/conserved"], np.nan)
    np.savez_compressed(path, **data)

    back = Cuts.load(path, machine.mean_line.fluid)
    (first,) = back.blade[0]
    np.testing.assert_allclose(first.x, cuts.blade[0][0].x)
    with pytest.raises(ValueError, match="not been initialised"):
        first.rho


def test_cuts_of_another_design_are_not_read(tmp_path):
    config = build(blades=TIP, mesh=MESH)
    machine = config.design()
    path = tmp_path / "input.yaml"
    path.write_text("")
    assert load_beside(path, config, machine) is None

    _, machine, grid = pipeline.prepare(config)
    cut = Cuts.from_grid(grid, machine, config.cuts)
    cut.save(tmp_path / CUTS_NAME, stamp="another design")
    assert load_beside(path, config, machine) is None

    cut.save(tmp_path / CUTS_NAME, stamp=restart.design_stamp(config))
    assert load_beside(path, config, machine) is not None


def test_a_plane_that_misses_the_grid_names_its_station(case, monkeypatch):
    _, machine, grid = case
    x_min = min(float(block.x.min()) for block in grid)
    planes = [np.array(xr, dtype=float) for xr in machine.cut_planes()]
    planes[0][:, 0] = x_min - 1.0
    monkeypatch.setattr(type(machine), "cut_planes", lambda self, offset=None: planes)

    with pytest.raises(ValueError, match="station 0"):
        Cuts.from_grid(grid, machine)


def test_an_extruded_section_keeps_the_cut_in_its_middle(case, cuts):
    _, machine, _ = case
    section = cuts.section[0]
    piece = section.pieces[0]
    B = util.extrude(piece, span_curve(machine.annulus, section.spf))

    ni, nk = piece.shape
    assert B.shape == (ni, util.N_EXTRUDE, nk)
    np.testing.assert_allclose(B.xrt[:, util.N_EXTRUDE // 2], piece.xrt, atol=1e-6)
    # The layers are apart in the meridional plane, not in theta
    np.testing.assert_allclose(B.t[:, 0], B.t[:, -1])
    assert np.all(np.linalg.norm(B.xrt[:, -1, :, :2] - B.xrt[:, 0, :, :2], axis=-1) > 0)


def test_a_section_wall_is_the_blade_surface(case, cuts):
    _, machine, _ = case
    annulus = machine.annulus
    section = cuts.section[0]
    walls = util.section_walls(
        section.pieces, span_curve(annulus, section.spf), annulus, cuts.edges
    )

    for i_row, found in enumerate(walls):
        if found is None:
            continue
        wall, yplus, H = found
        surface, _ = util.cut_section(cuts.blade[i_row][0], annulus, i_row, section.spf)
        assert wall.shape == surface.shape
        assert yplus.shape == H.shape == wall.shape[:1]
        np.testing.assert_allclose(wall.P, surface.P, rtol=1e-5)
        assert np.all(np.isfinite(yplus)) and np.all(yplus > 0.0)


def test_a_section_wall_wraps_an_ohp_blade():
    config = build(
        blades=[blade(section={"thickness": ROUND})] * 2,
        mesh={"type": "ohp", "dspf_mid": 0.1, "resolution_factor": 0.5},
    )
    _, machine, grid = pipeline.prepare(config)
    cut = Cuts.from_grid(grid, machine, config.cuts)
    annulus = machine.annulus
    section = cut.section[0]

    walls = util.section_walls(
        section.pieces, span_curve(annulus, section.spf), annulus, cut.edges
    )

    assert cut.edges == [None, None]
    for i_row, (wall, yplus, _) in enumerate(walls):
        (surface,) = cut.blade[i_row]
        assert wall.shape == (surface.shape[0], 1)
        assert np.all(np.isfinite(yplus))


def test_a_run_saves_its_cuts_and_a_report_reads_them(tmp_path, monkeypatch):
    directory = tmp_path / "cascade"
    directory.mkdir()
    path = directory / "input.yaml"
    path.write_text(RUN_CASE)

    assert cli.main(["run", str(path)]) == 0
    saved = directory / CUTS_NAME
    assert saved.is_file()
    assert Cuts.read_stamp(saved) == restart.read_stamp(directory / cli.RESTART_NAME)

    # Drawn from the cuts alone: nothing is meshed
    def unmeshed(*args, **kwargs):
        raise AssertionError("A report of saved cuts meshed the case.")

    monkeypatch.setattr(pipeline, "prepare", unmeshed)
    (directory / "post.pdf").unlink()
    assert cli.main(["report", str(path)]) == 0
    assert (directory / "post.pdf").is_file()
