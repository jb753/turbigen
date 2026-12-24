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

from turbigen.mesh._ohp.passage import OHPassage
from turbigen.mesh._ohp.plane import ConformalMap, _wall_arc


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
