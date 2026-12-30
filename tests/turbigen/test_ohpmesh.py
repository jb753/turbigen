"""Tests of the passage-block O-H mesher that need no mesh of a hard case.

What every OHP grid must be is checked of the regression cases in
``test_ohpmesh_quality.py``, each meshed once. Here: settings refused before
anything is meshed, the conformal map, the seam of a blade outline, the radial
turbine example, whose trailing edge is the thinnest the mesher meets, and the
family of meshes at different resolution factors.
"""

import numpy as np
import ohp_cases
import pytest
from ohp_cases import MESH
from test_blade import build

from turbigen.mesh._ohp import smooth as ohpsmooth
from turbigen.mesh._ohp import warp as ohpwarp
from turbigen.mesh._ohp.passage import OHPassage
from turbigen.mesh._ohp.plane import ConformalMap, _cell_angles, _wall_arc


@pytest.fixture(scope="module")
def machine():
    """The small two-row case's machine: designing it is cheap, and these tests mesh
    it only with settings of their own, or not at all."""
    return ohp_cases.config().design()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"njtip_min": 4},
        {"tune": {"tip_match": 3}},
        {"tune": {"tip_match_least": 60.0}},
        {"tune": {"n_nose_match": 3}},
        {"tune": {"n_span_smooth": 2}},
    ],
)
def test_inconsistent_tip_settings_are_refused(kwargs):
    with pytest.raises(ValueError):
        OHPassage.from_dict({"type": "ohp", **kwargs})


def test_blades_too_close_for_their_o_blocks_are_refused_plainly(machine):
    # Once a clustering error from deep inside, which said nothing of blades
    # A thin O block stands in for close blades, whose blade count is the machine's
    mesher = build(mesh={**MESH, "tune": {**MESH["tune"], "t_O": 1e-3}}).mesh
    with pytest.raises(ValueError, match="too close together for its O blocks"):
        mesher.mesh(machine)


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


@pytest.mark.slow
def test_the_radial_turbine_example_meshes_with_slip_inlet_walls(monkeypatch):
    """The radial turbine example meshes with positive volumes, its inlet
    duct's hub and casing slip walls from the inlet to the grid line nearest
    the leading edge the inlet block allows. Its trailing edge is as thin as two wall
    cells, and its nodes are not crowded there: no cell along the blade is much
    shorter than half the one wanted."""
    from pathlib import Path

    import yaml

    from turbigen.mesh._ohp import smooth as ohpsmooth
    from turbigen.config import Config

    smooth, shortest = ohpsmooth.smooth, []

    def spy(made, *args):
        out = smooth(made, *args)
        for section in made:
            s, wanted = section.plane["wanted"]
            at, S = section.places_round(), section.s_line[-1]
            c = np.interp(at % S, s, wanted) + np.floor(at / S) * wanted[-1]
            shortest.append(np.diff(c).min() * (len(c) - 1) / wanted[-1])
        return out

    monkeypatch.setattr(ohpsmooth, "smooth", spy)

    example = Path(__file__).resolve().parents[2] / "examples/radial_turbine.yaml"
    config = Config.from_dict(yaml.safe_load(example.read_text()))
    grid = config.mesh.mesh(config.design())
    assert min(shortest) > 0.4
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


@pytest.fixture(scope="module")
def resampled_base(build_once, machine):
    """The mesh at a resolution factor of one laid out for resampling, as every
    other factor starts from it: built once per run, since it is the same mesh
    whatever the factor, and costs a whole mesh."""
    base = OHPassage.from_dict(MESH)
    return build_once(
        "ohp_resampled_base",
        lambda: base._mesh(machine, base.wall_spacing(machine), resampled=True),
    )


@pytest.mark.parametrize("factor, mult", [(1.5, 4), (0.5, 2)])
def test_a_resolution_factor_resamples_the_mesh_at_one(
    machine, resampled_base, monkeypatch, factor, mult
):
    """Meshes at different resolution factors are one family: the mesh at
    one, resampled. Every segment between block junctions keeps a multiple of
    four cells at a factor of one or more, and of two once halved, each
    exactly halved, and the seams, periodic and across the mixing plane,
    still match."""
    # Meshed the public way, with only the mesh at one it resamples shared
    real = OHPassage._mesh

    def shared(self, machine, spacing, resampled=False):
        if resampled:
            return resampled_base.copy()
        return real(self, machine, spacing, resampled)

    monkeypatch.setattr(OHPassage, "_mesh", shared)
    mesh = OHPassage.from_dict({**MESH, "resolution_factor": factor}).mesh(machine)

    # The mesh at one, resampled, is what every other factor is
    expected = resampled_base.resample(factor, mult=mult)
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


def test_the_trailing_edge_can_be_left_out_of_wall_distance(machine, resampled_base):
    """With `wall_TE` off, distance is to the sides of the blade and the endwalls:
    not zero within the trailing edge, zero on the rest of the blade, and nowhere
    less than with it on. The trailing edge is a wall again afterwards."""
    grid = resampled_base.copy()
    grid.set_L_ref(1.0)
    patches = [list(b.patches) for b in grid]
    walls = [b._get_face_wall_arrays() for b in grid]
    OHPassage.from_dict(MESH).wall_distance(grid, machine)
    counted = [np.array(b.wdist) for b in grid]
    OHPassage.from_dict({**MESH, "wall_TE": False}).wall_distance(grid, machine)

    for block, before, wall, wdist in zip(grid, patches, walls, counted):
        assert [id(p) for p in block.patches] == [id(p) for p in before]
        for after, was in zip(block._get_face_wall_arrays(), wall):
            np.testing.assert_array_equal(after, was)
        assert (block.wdist >= wdist).all(), block.label

    # The second row has a tip gap, over which the O block's face is no wall
    for i_row, row in enumerate(machine.rows):
        block = grid[f"row{i_row}_O"]
        blade = block._get_face_wall_arrays()[2][0, :, 0] == 0
        assert blade.all() == (not row.tip_gap)
        for j in range(1, block.shape[1] - 1):
            # The edge of the tip is left out: the tip itself is still a wall
            if not blade[j - 1 : j + 1].all():
                continue
            xr = np.stack((block.x[:, j, 0], block.r[:, j, 0]), axis=-1).astype(float)
            m, spf = machine.annulus.evaluate_mspf(xr)
            # Where the trailing edge begins, on the side it does so first
            m_TE = min(
                np.interp(cap, row.blade.M_EVAL, surf[:, 3])
                for surf, cap in zip(
                    row.blade.evaluate_section(spf[0]),
                    row.blade.evaluate_TE_cap(spf[0]),
                )
            )
            off = block.wdist[:, j, 0] > 0.0
            assert off.sum() > 4, (i_row, j)
            assert (m[off] > m_TE).all(), (i_row, j)
            # One stretch of the closed line round the blade, wherever its cut is
            assert np.count_nonzero(np.diff(off[:-1], append=off[0])) == 2, (i_row, j)


@pytest.mark.parametrize(
    "slid, cut, warns",
    [
        (0, 0, False),
        (16, 16, False),
        # On the corner, once a patch of no cells that ember refused
        (20, 16, False),
        (32, 16, True),
        (-72, -72, False),
        (-76, -72, False),
        (-88, -72, True),
    ],
)
def test_the_cut_of_an_o_block_stops_short_of_its_corners(slid, cut, warns, caplog):
    """The cut follows the trailing edge, `slid` nodes round the blade, as far as four
    cells from the corners either side of it, and says so if left far from it."""
    # The counts of a rotor whose nodes slid until its cut met the first corner
    n, corners = 248, (20, 68, 124, 172)
    angle = 2.0 * np.pi * np.arange(n + 1) / n
    round_blade = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    round_blade[-1] = round_blade[0]
    O = round_blade[:, None] * np.array([1.0, 1.1])[:, None]
    P = np.zeros((2, 2, 2))
    plane = {"wall": round_blade[[slid % n]]}

    with caplog.at_level("WARNING", logger="turbigen"):
        ((moved, other),), i = ohpsmooth.recut([[O, P]], plane, 0, corners)

    assert i == cut
    assert bool(caplog.records) == warns
    assert other is P
    np.testing.assert_array_equal(moved, O[(np.arange(n + 1) + cut) % n])


@pytest.fixture(scope="module")
def reference(resampled_base, machine):
    """The small case's grid ready to be warped."""
    return ohpwarp.Reference(resampled_base, machine)


def _off_blade(block, machine, i_row, j):
    """How far the nodes on the blade are from it on plane `j` [m]."""
    row = machine.rows[i_row]
    nodes = np.stack([block.x[:, j, 0], block.r[:, j, 0], block.t[:, j, 0]], -1)
    nodes = nodes.astype(float)
    m, spf = machine.annulus.evaluate_mspf(nodes[:, :2])
    r, pitch = nodes[:, 1].mean(), 2.0 * np.pi / row.n_blade
    curve = np.concatenate(row.blade.evaluate_section(np.clip(spf.mean(), 0, 1)))
    chord = machine.annulus.evaluate_chords(0.5)[2 * i_row + 1]
    curve = np.stack([curve[:, 3] * chord, curve[:, 2] * r], -1)
    turn = np.round((nodes[:, 2].mean() * r - curve[:, 1].mean()) / (r * pitch))
    at = np.stack([m * chord, (nodes[:, 2] - turn * pitch) * r], -1)
    i, f = ohpwarp._nearest(at, curve)
    return np.linalg.norm(ohpwarp._along(curve, i, f) - at, axis=1).max()


def test_a_grid_warped_onto_its_own_machine_does_not_move(reference, machine):
    warped = reference.onto(machine)
    for block, was in zip(warped, reference.grid, strict=True):
        span = np.ptp(was.r)
        np.testing.assert_allclose(block.x, was.x, rtol=0, atol=1e-6 * span)
        np.testing.assert_allclose(block.rt, was.rt, rtol=0, atol=2e-6 * span)


def test_a_warped_grid_is_one_of_the_machine_it_was_warped_onto(reference):
    """Its blade, blade count, annulus and tip gap are the new machine's, and it
    passes for a grid generated there; the one it came from is untouched."""
    before = [np.array(b.xrt) for b in reference.grid]
    moved = ohp_cases.config()
    data = moved.to_dict()
    data["blades"][0]["sections"][0]["dchi_LE"] += 2.0
    data["blades"][0]["count"]["Co"] *= 1.05
    data["blades"][1]["sections"][0]["dchi_TE"] -= 1.0
    data["blades"][1]["tip"] *= 1.05
    data["annulus"]["cx_row"] = [1.02 * c for c in data["annulus"]["cx_row"]]
    moved = type(moved).from_dict(data)
    machine = moved.design()

    grid = moved.mesh.finish(reference.onto(machine), machine)

    for block, was, xrt in zip(grid, reference.grid, before, strict=True):
        assert block.shape == was.shape
        assert (block.vol > 0.0).all() and np.isfinite(block.wdist).all()
        np.testing.assert_array_equal(was.xrt, xrt)
    assert len(grid.connectivity.mixing.pair()) == 2
    for i_row, row in enumerate(machine.rows):
        block = grid[f"row{i_row}_O"]
        assert block.Nb == row.n_blade
        chord = row.blade.evaluate_chord(0.5)
        for j in (0, block.shape[1] // 3, block.shape[1] // 2):
            assert _off_blade(block, machine, i_row, j) < 1e-3 * chord, (i_row, j)

    # The gap, from the top of the blade to the casing
    block = grid["row1_O"]
    jtip = block.shape[1] - grid["row1_tipO"].shape[1]
    top, casing = (
        np.stack([block.x[:, j, 0], block.r[:, j, 0]], -1) for j in (jtip, -1)
    )
    gap = np.linalg.norm(casing - top, axis=-1)
    np.testing.assert_allclose(gap, machine.rows[1].tip_gap, rtol=1e-2)


def test_a_grid_is_not_warped_past_its_least_corner(reference, machine, monkeypatch):
    monkeypatch.setattr(ohpwarp, "CORNER_MIN", reference.rows[1].corner + 1.0)
    assert reference.onto(machine) is None


def test_the_worst_corner_is_the_meshers_own_and_sees_a_fold():
    rng = np.random.default_rng(0)
    m, t = np.meshgrid(np.arange(9.0), np.arange(7.0), indexing="ij")
    flat = np.stack([m, t], -1)[:, None] + rng.uniform(-0.2, 0.2, (9, 3, 7, 2))
    xrt = np.stack([flat[..., 0], np.ones(flat.shape[:-1]), flat[..., 1]], -1)

    worst = ohpwarp.worst_corner(xrt, flat, 1.0)
    assert worst == pytest.approx(_cell_angles(np.moveaxis(flat, 1, 2)).min(), abs=0.01)

    folded = flat.copy()
    folded[4, 1, 3] = folded[6, 1, 3]
    xrt = np.stack([folded[..., 0], np.ones(flat.shape[:-1]), folded[..., 1]], -1)
    assert ohpwarp.worst_corner(xrt, folded, 1.0) == -1.0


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
