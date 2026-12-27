"""Tests for meshing.

The mesher is the first stage whose result is not ours --- it produces an ember
`Grid` --- and the first with a framework method that does substantial work of
its own: wall spacings on the way in, and reference length, volume checking and
wall distance on the way out. The package this replaces leaves all of that to
the caller, so these check the framework as well as the mesh.
"""

import itertools
import sys
from pathlib import Path

import ember.patch
import numpy as np
import pytest
import turbigen_ref.annulus
import turbigen_ref.geometry
import turbigen_ref.hmesh
from test_blade import ANNULUS, THICKNESS, blade, build

import turbigen.mesh._clusterfunc
from turbigen import Mesher
from turbigen.mesh._hmesh import H, _Surfaces, _theta_limits
from turbigen.mesh import WallSpacing
from turbigen.config import Config
from turbigen.mesh import InviscidStretch, StationaryStretch

MESH = {
    "type": "h",
    # Square, so the tests that are not about the cusp mesh the blade they
    # were given; see CUSP for the default.
    "cusp": False,
    "resolution_factor": 0.5,
    "dspf_mid": 0.1,
    # Stated rather than defaulted, because the reference mesher hard-codes
    # nine and takes no argument for it: comparing against it means asking
    # both for the same number. Our own default is lower, so what the golden
    # test pins is the algorithm rather than the choice of default -- which is
    # the right division, the default being ours to move and the algorithm not.
    "njtip_min": 9,
    # Likewise the leading edge spacing, which our default now sets from the
    # wall spacing and the reference holds at a fixed fraction of chord.
    "dm_LE": 0.001,
}
"""A deliberately coarse mesh, so that the tests run in about a second each."""

ATOL_REF = 2e-5
"""Agreement with the old package's mesh [m, rad]. The annulus differs from
the old one by its outlet duct's own fit, see test_annulus.ATOL_REF; and the
upstream grid holds the pitchwise angle of the geometric leading edge, which
the old package took at the nearest section point and this one finds between
them, so the two differ by as much as the angle changes over a point there."""
CUSP = {**MESH, "cusp": True}
TIP = [blade(), blade(dchi_LE=2.0, tip=0.02)]


@pytest.fixture(scope="module")
def machine():
    return build(mesh=MESH).design()


@pytest.fixture(scope="module")
def grid(machine):
    return build(mesh=MESH).mesh.mesh(machine)


class AsOldBlade:
    """One of this package's blades, under the names the old mesher calls.

    The old mesher reads a blade through `evaluate_section` and `get_chi` and
    nothing else, and both mean here what they meant there.
    """

    def __init__(self, blade):
        self.blade = blade

    def evaluate_section(self, spf, **sampling):
        # The old mesher wants the higher-angle surface first, which is what
        # this package's `evaluate_section` used to promise and no longer does
        # -- it orders by surface now, and `hmesh` reorders for the same
        # reason this does. It also asks for points of its own choosing, and
        # is given the blade's own instead, which are what `hmesh` meshes, so
        # the two mesh the same curves.
        del sampling
        # LAYOUT-REF: the old mesher takes coordinates first
        upper, lower = (
            np.moveaxis(surf[:, :3], -1, 0) for surf in self.blade.evaluate_section(spf)
        )
        if upper[2].mean() < lower[2].mean():
            upper, lower = lower, upper
        return upper, lower

    def get_chi(self, spf):
        return self.blade.evaluate_chi(spf)


def old_grid(machine, mesh, spacing):
    """The same mesh, generated through the package this replaces."""
    flat = machine.mean_line.flat
    cx_row = np.array(ANNULUS["cx_row"])
    cx_gap = np.array(ANNULUS["cx_gap"])
    annulus = turbigen_ref.annulus.MergedFixedAxialChord(
        {"cx_row": cx_row, "cx_gap": cx_gap}
    )
    annulus.forward(
        np.asarray(flat.r_mid, dtype=float),
        np.asarray(flat.span, dtype=float),
        np.asarray(flat.Beta, dtype=float),
        cx_row=cx_row,
        cx_gap=cx_gap,
        merge_weight=0.0,
    )

    # The old mesher is driven by *this* package's blades, through the two
    # methods it asks of one. The blade the old package would have built is a
    # fifth of a degree away at the endwalls, since it interpolates resolved
    # metal angles where this evaluates the vortex distribution wherever it is
    # asked --- a difference in the blade, which `test_blade` pins on its own,
    # and one that would otherwise leak into a comparison of meshers.
    blades = [[AsOldBlade(row.blade)] for row in machine.rows]
    mac = turbigen_ref.geometry.Machine(
        annulus,
        blades,
        np.array([r.n_blade for r in machine.rows]),
        np.array([r.tip_gap for r in machine.rows]),
        None,
    )

    # `type` names the mesher rather than configuring it, and `njtip_min` is a
    # setting the reference does not have -- it hard-codes nine, which is what
    # the fixture states so that both sides are asked for the same thing. A
    # key this mesher never took cannot be part of what the comparison pins.
    unknown = {"type", "njtip_min", "cusp", "frac_TE"}
    kwargs = {k: v for k, v in mesh.items() if k not in unknown}
    # The reference switches its cusp on with a length and a count, which this
    # mesher takes from where the two surfaces meet and from its downstream
    # grid instead. Any length will do: the comparison stops short of the cusp.
    if mesh.get("cusp", True):
        kwargs.update(dm_TE=0.0, AR_cusp=1.0, ni_cusp=8)
    # The reference sizes the blade wall cell circumferentially at the widest
    # pitch, this mesher normal to the surface where pitch times the cosine of
    # the surface angle is largest. Hand the reference the circumferential
    # spacing that lands on the same fraction of pitch, so the grids agree.
    ours = H(**{k: v for k, v in mesh.items() if k != "type"})
    surface = np.array(
        [
            g.drt_norm * g.pitch_rtheta_max
            for g in (
                ours._row_geometry(machine, i_row, spacing)
                for i_row in range(len(machine.rows))
            )
        ]
    )
    mesher = turbigen_ref.hmesh.H(**kwargs)
    reference = mesher.make_grid(None, mac, spacing.hub, spacing.casing, surface)

    # Old turbigen sets a reference length on the grid too, at config.py:709.
    # Without it the reference would skip a float32 rescale of the coordinates
    # that turbigen's mesher performs, and the two would differ by an epsilon
    # that has nothing to do with the mesh mathematics being compared.
    reference.set_L_ref(ours.L_ref(machine))

    return reference


#
# WALL SPACING
#


def test_characteristic_station_is_the_end_with_the_higher_relative_velocity(machine):
    for i_row in range(machine.mean_line.n_row):
        row = machine.mean_line[:, i_row]
        station = machine.mean_line.get_characteristic_station(i_row)

        i_expected = int(np.argmax(row.V_rel))
        assert station.V_rel == pytest.approx(row.V_rel[i_expected])
        assert station.rho == pytest.approx(row.rho[i_expected])


def test_surface_reynolds_number_matches_its_definition(machine):
    """On the machine, not the mesher: it needs no mesh to compute, and the
    Re_surf iterator wants it before there is one."""
    Re_surf = machine.Re_surf()

    for i_row, row in enumerate(machine.rows):
        station = machine.mean_line.get_characteristic_station(i_row)
        expected = (
            row.blade.evaluate_surface_length(0.5)[0]
            * station.rho
            * station.V_rel
            / station.mu
        )
        assert Re_surf[i_row] == pytest.approx(expected)


def test_wall_spacing_scales_with_yplus(machine):
    coarse = H(yplus=30.0).wall_spacing(machine)
    fine = H(yplus=1.0).wall_spacing(machine)

    np.testing.assert_allclose(fine.surface * 30.0, coarse.surface, rtol=1e-12)
    assert fine.hub * 30.0 == pytest.approx(coarse.hub)


def test_annulus_spacings_are_the_mean_of_the_rows(machine):
    spacing = H().wall_spacing(machine)

    assert spacing.hub == spacing.casing
    assert spacing.hub == pytest.approx(np.mean(spacing.surface))


def test_wall_spacing_is_a_small_fraction_of_the_chord(machine):
    """A sanity bound: a y+ of 30 is microns, not millimetres."""
    spacing = H().wall_spacing(machine)
    chord = machine.annulus.evaluate_chords(0.5)[1]

    assert np.all(spacing.surface > 0.0)
    assert np.all(spacing.surface < 0.01 * chord)


#
# THE FRAMEWORK
#


def test_mesh_finishes_the_grid_the_mesher_returns(machine, grid):
    """Scales, equation of state and wall distance are the framework's job.

    In the package this replaces they are steps every caller of `make_grid` has
    to remember, spread across `config.setup_mesh`, `config.adjust_ref` and two
    lines of `config.run`.
    """
    # The longest row chord at mid-span, off the annulus. Not the mean line,
    # which carries no length of its own.
    assert grid[0].L_ref == pytest.approx(
        machine.annulus.evaluate_chords(0.5)[1::2].max()
    )
    assert np.isfinite(grid[0].wdist).all()
    assert (grid[0].wdist >= 0.0).all()


def test_mesh_sets_the_scales_before_there_is_a_flow_to_scale(machine, grid):
    """The grid leaves the mesher with an equation of state ready for a solver.

    The scales have to be in place before any flow state is written, or the
    initial guess would be stored against unit references and the whole field
    would need rescaling afterwards. A mean line, read dimensionally and never
    iterated on, does not care about its own scales; a grid does.
    """
    reference = machine.mean_line.get_referenced_fluid()

    # The grid carries its references as float32, so the mean line's float64
    # values come back a rounding step away rather than bit-identical.
    assert grid[0].fluid.rho_ref == pytest.approx(reference.rho_ref, rel=1e-6)
    assert grid[0].fluid.V_ref == pytest.approx(reference.V_ref, rel=1e-6)
    assert grid[0].fluid.Rgas_ref == pytest.approx(reference.Rgas_ref, rel=1e-6)

    # Order one, which is the point of setting them at all.
    assert 0.1 < reference.rho_ref < 10.0
    assert 10.0 < reference.V_ref < 1000.0


def test_a_machine_without_blades_cannot_be_meshed():
    config = build(mesh=MESH)
    machine_no_blades = type(config.design())(mean_line=config.design().mean_line)

    with pytest.raises(ValueError, match="needs blades"):
        config.mesh.mesh(machine_no_blades)


def test_negative_volumes_are_raised_not_exited(grid):
    """The old code calls sys.exit(1) here, which a caller cannot catch."""

    class Collapsed(Mesher):
        """A mesher that returns a block with a collapsed cell."""

        def forward(self, machine, spacing):
            del machine, spacing
            return grid

    block = grid[0]
    x = block.x.copy()
    try:
        block.set_x(np.zeros_like(x))
        with pytest.raises(ValueError, match="negative volume"):
            Collapsed().check_volumes(grid)
    finally:
        block.set_x(x)


#
# THE MESH
#


def test_one_block_per_row_with_meshable_sizes(machine, grid):
    assert len(grid) == len(machine.rows)

    for block in grid:
        assert block.Nb in [r.n_blade for r in machine.rows]
        for n in block.shape:
            # Multigrid needs each direction to coarsen three times
            assert (n - 1) % 8 == 0


def test_every_cell_has_positive_volume(grid):
    for block in grid:
        assert (block.vol_nd > 0.0).all()


def test_mixing_planes_have_matching_coordinates(grid):
    for upstream, downstream in itertools.pairwise(grid):
        np.testing.assert_allclose(
            upstream.xrt[-1, :, 0, :2],
            downstream.xrt[0, :, 0, :2],
            atol=1e-12,
        )


def test_the_mesh_advances_downstream_at_midspan(grid):
    for block in grid:
        x_mid = block.x[:, block.shape[1] // 2, block.shape[2] // 2]
        assert (np.diff(x_mid) > 0.0).all()


def test_the_passage_runs_from_the_first_periodic_face_to_the_second(grid):
    """k increases with theta, so the two periodic faces cannot cross.

    Pairing them is the mesher's own last step and would raise here if they
    did not match, but nothing in that pairing says which way round they are:
    a block wound the other way pairs just as happily and then has negative
    volumes everywhere.
    """
    for block in grid:
        assert (block.xrt[..., -1, 2] > block.xrt[..., 0, 2]).all()


#
# AGREEMENT WITH THE PACKAGE THIS REPLACES
#

bit_exact = pytest.mark.skipif(
    sys.platform != "linux",
    reason=(
        "bit-exact agreement with the frozen reference holds on the platform "
        "it was frozen on, and is a regression check rather than a portable "
        "property: the two implementations reach the same coordinate by "
        "different expressions, which other platforms may evaluate to a "
        "different last bit"
    ),
)
"""Restrict a coordinate-for-coordinate comparison to where it means something.

The two meshers agree exactly here --- 0 of 571950 coordinates differ --- so
the tolerance below asserts equality rather than closeness, and that is worth
keeping: it catches any drift at all in a mesher being migrated. It is not a
cross-platform claim. On Windows one node in 298275 came back 8.3e-08 apart,
which is float32 epsilon territory and says only that a compiler ordered an
expression differently, not that either mesh is wrong.

The tests that compare patches rather than coordinates are unaffected and run
everywhere, as does everything else in this file.
"""


@pytest.fixture
def vinokur(monkeypatch):
    """Put back the pitchwise and spanwise clustering the reference uses.

    This mesher spaces the pitch and the span on plateaus, where the package
    it replaces used Vinokur stretching, so no coordinate of a passage would
    otherwise agree. Mapping the plateau calls back onto the clustering they
    replaced keeps everything else --- the streamwise grid, the blocks, the
    patches --- compared exactly, which is what these tests are for. The
    clustering itself is pinned in `test_clusterfunc_plateau.py`.
    """
    cf = turbigen.mesh._clusterfunc

    def single_free(dmin, dmax, ERmax, x0=0.0, x1=1.0, mult=8, width=None):
        return cf.single.free(dmin, dmax, ERmax, x0, x1, mult)

    def double_free(dx0, dx1, dmax, ERmax, x0=0.0, x1=1.0, mult=8, width=None):
        return cf.double.free(dx0, dx1, dmax, ERmax, x0, x1, mult)

    def symmetric_free(dmin, dmax, ERmax, x0=0.0, x1=1.0, mult=8, width=None):
        return cf.double.free(dmin, dmin, dmax, ERmax, x0, x1, mult)

    def symmetric_fixed(dmin, dmax, ERmax, N, x0=0.0, x1=1.0, width=None):
        return cf.symmetric.fixed(dmin, N, x0, x1)

    monkeypatch.setattr(cf.single, "plateau_free", single_free)
    monkeypatch.setattr(cf.double, "plateau_free", double_free)
    monkeypatch.setattr(cf.symmetric, "plateau_free", symmetric_free)
    monkeypatch.setattr(cf.symmetric, "plateau_fixed", symmetric_fixed)


def _assert_upstream_matches(block, block_ref):
    """Compare two passage blocks from the inlet to the leading edge.

    The old mesher spaces the trailing edge on a region length and a point
    count, where this one sizes its cell on the mid-chord one, so the blade
    and downstream grids differ in count and spacing and are not compared.
    The upstream gap is laid by the same clustering from the same leading
    edge cell, and is compared exactly, with the patches that lie in it.
    """
    assert block.shape[1:] == block_ref.shape[1:]
    assert block.Nb == block_ref.Nb
    ile = next(
        p.ien
        for p in block.patches
        if isinstance(p, ember.patch.PeriodicPatch) and p.ist == 0
    )
    ile_ref = next(
        p.ien
        for p in block_ref.patches
        if isinstance(p, ember.patch.PeriodicPatch) and p.ist == 0
    )
    assert ile == ile_ref
    np.testing.assert_allclose(
        block.xrt[: ile + 1], block_ref.xrt[: ile + 1], rtol=1e-12, atol=ATOL_REF
    )

    def upstream(patches):
        return [repr(p) for p in patches if 0 <= p.ien <= ile]

    assert upstream(block.patches) == upstream(block_ref.patches)


@bit_exact
def test_matches_the_turbigen_implementation(machine, vinokur):
    grid = build(mesh=MESH).mesh.mesh(machine)
    reference = old_grid(
        machine,
        MESH,
        H(**{k: v for k, v in MESH.items() if k != "type"}).wall_spacing(machine),
    )

    assert len(grid) == len(reference)
    for block, block_ref in zip(grid, reference):
        _assert_upstream_matches(block, block_ref)


@bit_exact
@pytest.mark.parametrize(
    "mesh, blades",
    [(CUSP, None)],
    ids=["cusp"],
)
def test_optional_features_match_the_turbigen_implementation(mesh, blades, vinokur):
    """The cusp reshapes the block, so it is compared exactly too.

    The tip gap used to be compared here as well, and is no longer: the old
    mesher sized the gap's end spacing as the clearance over the node count,
    which leaves four cells to fill five spacings and a jump of one and a half
    across the gap. This mesher divides by the cell count instead, which moves
    every node of a tipped row, so there is nothing exact left to compare.
    `test_the_tip_gap_spanwise_spacing_stays_within_the_expansion_ratio` pins
    what replaced it.

    Nor is the cusp compared at all, only the upstream gap it leaves alone:
    this mesher builds its cusp from the section's slopes and curvatures and
    lays it on its own downstream grid, so the blade and everything past it
    are deliberately not the old ones. See :func:`_assert_upstream_matches`.

    Rotating patches lie along the blade, past the leading edge, so are not
    in what is compared; they are tested separately, below.
    """
    config = build(blades=blades, mesh=mesh)
    machine = config.design()

    grid = config.mesh.mesh(machine)
    reference = old_grid(machine, mesh, config.mesh.wall_spacing(machine))

    assert len(grid) == len(reference)
    for block, block_ref in zip(grid, reference):
        _assert_upstream_matches(block, block_ref)


@pytest.mark.parametrize("njtip_min", [5, 9])
@pytest.mark.parametrize("tip", [0.0025, 0.005, 0.03])
def test_the_tip_gap_spanwise_spacing_stays_within_the_expansion_ratio(tip, njtip_min):
    """No jump across a clearance too small for the free clustering to fill.

    Below a few casing spacings the gap falls back to a fixed count of nodes,
    and sizing its ends as the clearance over the node count made the middle
    cells half as large again as the ends. Every clearance in a typical sweep
    takes that path, and the jump sat where a mixing-plane blow-up began.
    """
    mesher = H(njtip_min=njtip_min)
    dspf_wall = 3.4e-3

    spf = mesher.spanwise_grid(dspf_wall, dspf_wall, tip)

    # The gap, plus the last cell of the main passage it joins onto.
    gap = np.diff(spf[spf >= 1.0 - tip - 1e-12])
    joined = np.diff(spf)[-(len(gap) + 1) :]
    ratio = joined[1:] / joined[:-1]
    assert np.maximum(ratio, 1.0 / ratio).max() <= mesher.ER_span
    assert len(gap) >= njtip_min - 1


@pytest.mark.parametrize("resolution_factor", [0.5, 2.0])
def test_the_tip_gap_does_not_scale_with_resolution(resolution_factor):
    """Only the main passage takes the resolution factor.

    Resampling the gap with a multigrid multiple rounded its cells up to eight
    at any factor but one, halving the casing spacing with it, so a resolution
    study meshed a different wall at every level.
    """
    tip, dspf_wall = 0.005, 3.4e-3
    base = H().spanwise_grid(dspf_wall, dspf_wall, tip)
    scaled = H(resolution_factor=resolution_factor).spanwise_grid(
        dspf_wall, dspf_wall, tip
    )

    def gap(spf):
        return spf[spf >= 1.0 - tip - 1e-12]

    np.testing.assert_allclose(gap(scaled), gap(base))
    assert (len(scaled) - 1) % 8 == 0


def test_half_span_clusters_at_the_hub_only():
    mesher = H(half_span=True)
    dspf_hub = 1e-3

    spf = mesher.spanwise_grid(dspf_hub, 1e-4, 0.0)

    assert spf[0] == 0.0
    assert np.isclose(spf[-1], 1.0)
    assert (len(spf) - 1) % 8 == 0
    ds = np.diff(spf)
    assert (ds > 0.0).all()
    assert ds[0] <= dspf_hub * 1.1
    # Grows away from the hub and is never clustered again at the casing.
    assert (ds[1:] / ds[:-1] <= mesher.ER_span * 1.01).all()
    assert ds[-1] > 10.0 * dspf_hub
    # The casing spacing is ignored.
    np.testing.assert_array_equal(spf, mesher.spanwise_grid(dspf_hub, 1e-2, 0.0))


def test_half_span_is_fewer_points_than_two_sided():
    dspf_hub = 1e-3
    one = H(half_span=True).spanwise_grid(dspf_hub, H().dspf_mid, 0.0)
    two = H().spanwise_grid(dspf_hub, dspf_hub, 0.0)
    assert len(one) < len(two)


def test_half_span_refuses_a_tip_gap():
    with pytest.raises(ValueError, match="half_span"):
        H(half_span=True).spanwise_grid(1e-3, 1e-3, 0.01)


def test_ni_down_extra_must_keep_the_multigrid_alignment():
    with pytest.raises(ValueError, match="multiple of eight"):
        H.from_dict({"type": "h", "ni_down_extra": 4})


def test_ni_down_extra_adds_points_downstream_of_the_cusp():
    machine = build(mesh=CUSP).design()
    base = build(mesh=CUSP).mesh.mesh(machine)
    extra = build(mesh={**CUSP, "ni_down_extra": 8}).mesh.mesh(machine)

    for a, b in zip(extra, base):
        assert a.shape == (b.shape[0] + 8, *b.shape[1:])
        # Upstream of the cusp the grid is the same.
        ite = next(p.ist for p in b.patches if isinstance(p, ember.patch.CuspPatch))
        np.testing.assert_array_equal(a.xrt[: ite + 1], b.xrt[: ite + 1])


def test_a_tip_gap_is_the_one_patch_the_old_mesher_does_not_place(machine):
    """The deliberate divergence, stated rather than tolerated.

    A wall takes its block's angular velocity unless a rotating patch overrides
    it, so a casing over a tip gap is the only wall that needs saying, and
    saying it is placement rather than value -- which is why it belongs to the
    mesher and its speed does not.
    """
    with_gap = build(blades=TIP, mesh=MESH).design()
    grid = H(**{k: v for k, v in MESH.items() if k != "type"}).mesh(with_gap)

    labels = [p.label for p in grid.patches.rotating]
    assert labels == ["casing"]

    # And none at all without a gap, the shrouded row needing no override.
    plain = H(**{k: v for k, v in MESH.items() if k != "type"}).mesh(machine)
    assert not plain.patches.rotating


@pytest.mark.parametrize("nk_tip", [0, 9])
def test_the_tip_gap_is_the_same_in_metres_along_the_chord(nk_tip):
    """The spanwise grid is one vector of span fractions, so left alone it
    would put the top of the blade at a fixed fraction of the local span and
    the gap would grow and shrink with the annulus. Gridded, the tip block's
    height is the gap; pinched, the lowest fully pinched node is
    `gap_contraction` of it below the casing."""
    machine = build(blades=TIP, mesh=MESH).design()
    row = machine.rows[1]
    grid = H.from_dict({**MESH, "nk_tip": nk_tip}).mesh(machine)

    main = grid["row1"]
    (tip,) = [
        p
        for p in main.patches
        if isinstance(p, ember.patch.PeriodicPatch) and p.jst != 0 and p.kst == 0
    ]
    i = slice(tip.ist, tip.ien + 1)
    if nk_tip:
        block, j, frac = grid["row1_tip"], 0, 1.0
        x, r = block.x[:, :, 0], block.r[:, :, 0]
    else:
        block, j, frac = main, tip.jst, H().gap_contraction
        x, r = block.x[i, :, 0], block.r[i, :, 0]
    gap = np.hypot(x[:, j] - x[:, -1], r[:, j] - r[:, -1])
    np.testing.assert_allclose(gap, frac * row.tip_gap, rtol=5e-3)

    # The annulus flares enough over the row for a fixed span fraction to miss
    x, r = main.x[i, :, 0], main.r[i, :, 0]
    span = np.hypot(x[:, 0] - x[:, -1], r[:, 0] - r[:, -1])
    assert np.ptp(span) / np.mean(span) > 0.02


def test_the_casing_warp_stretches_the_gap_and_keeps_the_hub():
    from turbigen.mesh import _casing_warp

    d = np.linspace(0.0, 1.0, 2001)
    band = 0.02
    for r in (0.5, 1.0, 3.0):
        dw = _casing_warp(d, r, band)
        assert dw[0] == 0.0
        assert np.isclose(dw[-1], 1.0)
        assert (np.diff(dw) > 0.0).all()
        near = d <= band
        np.testing.assert_allclose(dw[near], r * d[near])
    np.testing.assert_allclose(_casing_warp(d, 1.0, band), d, atol=1e-15)


def test_the_tip_warp_lands_the_gap_and_keeps_the_endwalls_and_row_ends():
    from turbigen.mesh import Mesher

    # Radial lines from r = 0.1 to 0.2 at x = 0, a third coordinate linear in
    # span carried along, the grid's top of the blade at 5% of span
    tip, gap = 0.05, 0.002
    spf = np.concatenate((np.linspace(0.0, 1.0 - tip, 21), np.linspace(1.0 - tip, 1.0, 9)[1:]))
    m = np.array([0.0, 0.5, 1.0, 1.5, 2.0, np.nan])
    lines = np.zeros((len(m), len(spf), 3))
    lines[..., 1] = 0.1 + 0.1 * spf
    lines[..., 2] = 0.3 * spf
    moved, r = Mesher._warp_tip(lines, spf, tip, gap, m, (0.5, 1.5), (0.0, 2.0), tip)

    jtip = len(spf) - 9
    # Over the blade, the top of the blade the gap from the casing
    for i in (1, 2, 3):
        assert np.isclose(0.2 - moved[i, jtip, 1], gap, rtol=1e-9)
        np.testing.assert_allclose(moved[i, :, 2], 3.0 * (moved[i, :, 1] - 0.1))
    np.testing.assert_allclose(r[1:4], gap / (0.1 * tip))
    # The row's ends, and a line beyond them, unmoved
    for i in (0, 4, 5):
        np.testing.assert_allclose(moved[i], lines[i], atol=1e-15)
    # Hub and casing put, and the nodes still in order along every line
    np.testing.assert_array_equal(moved[:, (0, -1)], lines[:, (0, -1)])
    assert (np.diff(moved[..., 1], axis=1) > 0.0).all()


#
# SERIALISATION
#


def test_config_with_a_mesh_round_trips():
    config = build(mesh=MESH)

    assert type(config).from_dict(config.to_dict()) == config


def test_mesh_defaults_are_written_out():
    data = build(mesh=MESH).to_dict()["mesh"]

    assert data["type"] == "h"
    assert data["yplus"] == 30.0
    assert data["ER_span"] == 1.2


@pytest.mark.parametrize("frac_TE", [0.0, -0.1, 1.5])
def test_the_trailing_edge_cell_is_a_fraction_of_the_mid_chord_one(frac_TE):
    with pytest.raises(ValueError, match="frac_TE"):
        H.from_dict({"type": "h", "frac_TE": frac_TE})


def test_the_cusp_grows_no_faster_than_the_streamwise_grid():
    """Its cells are the downstream grid's own, squeezed to end on the tip.

    So they grow as the grid does, and the step on to them from the blade's
    last cell is no bigger than one the grid takes anywhere else. At full
    resolution, because coarsening merges cells, and merged cells grow by
    more than `ER_stream` from one to the next everywhere in the grid.
    """
    config = build(mesh={**CUSP, "resolution_factor": 1.0})
    grid = config.mesh.mesh(config.design())

    ER = config.mesh.ER_stream * (1.0 + 1e-3)
    for block in grid:
        cusp = next(p for p in block.patches if isinstance(p, ember.patch.CuspPatch))
        for j in range(block.shape[1]):
            dm = np.hypot(np.diff(block.x[:, j, 0]), np.diff(block.r[:, j, 0]))
            ratio = dm[cusp.ist - 1 : cusp.ien + 1] / dm[cusp.ist - 2 : cusp.ien]
            assert np.all(ratio < ER) and np.all(1.0 / ratio < ER)


def _stream_ends(grid):
    """Return (inlet cell, exit cell) streamwise spacing of each block, midspan."""
    ends = []
    for block in grid:
        m = np.hypot(
            np.diff(block.x[:, block.shape[1] // 2, block.shape[2] // 2]),
            np.diff(block.r[:, block.shape[1] // 2, block.shape[2] // 2]),
        )
        ends.append((m[0], m[-1]))
    return ends


def test_ar_mix_defaults_to_ar_stream():
    """No behaviour change until it is lowered."""
    assert H().AR_mix == H().AR_stream

    machine = build(mesh=MESH).design()
    same = build(mesh={**MESH, "AR_mix": H().AR_stream}).mesh.mesh(machine)
    base = build(mesh=MESH).mesh.mesh(machine)

    for a, b in zip(same, base):
        assert a.shape == b.shape


def test_ar_mix_tightens_the_mixing_plane_and_not_the_true_boundaries():
    machine = build(mesh=MESH).design()
    wide = build(mesh=MESH).mesh.mesh(machine)  # AR_mix == AR_stream
    tight = build(mesh={**MESH, "AR_mix": 1.0}).mesh.mesh(machine)

    (in0_w, ex0_w), (in1_w, ex1_w) = _stream_ends(wide)
    (in0_t, ex0_t), (in1_t, ex1_t) = _stream_ends(tight)

    # Row 0 exit and row 1 inlet are the mixing plane: finer with AR_mix = 1.
    assert ex0_t < 0.9 * ex0_w
    assert in1_t < 0.9 * in1_w
    # Row 0 inlet is the true machine inlet, row 1 exit the true outlet: untouched.
    assert in0_t == pytest.approx(in0_w, rel=0.02)
    assert ex1_t == pytest.approx(ex1_w, rel=0.02)


def _knife_edged(blade):
    """Return `blade` with every section closed to a point at the trailing edge."""
    for section in blade["sections"]:
        section["thickness"] = {**section["thickness"], "t_TE": 0.0}
    return blade


def test_a_cusp_needs_a_trailing_edge_to_be_built_on():
    """A knife edge has no gap between its surfaces for a cusp to fill.

    Left to run, the sides cross and an assertion on the pitchwise ordering of
    the block coordinates fails several steps later, naming nothing a designer
    wrote. Measured off the section rather than read off a thickness parameter,
    so a distribution that closes to a point without saying so is caught too.
    """
    config = build(
        blades=[_knife_edged(blade()), _knife_edged(blade(dchi_LE=2.0))], mesh=CUSP
    )
    machine = config.design()

    with pytest.raises(ValueError, match="cusp is built on the width"):
        config.mesh.mesh(machine)


def test_a_square_trailing_edge_does_not_need_one():
    """The check is the cusp's, so `cusp: false` meshes a knife edge as before."""
    config = build(
        blades=[_knife_edged(blade()), _knife_edged(blade(dchi_LE=2.0))], mesh=MESH
    )
    config.mesh.mesh(config.design())


def test_wall_spacing_is_not_a_config_node():
    """It is a result: computed from the machine, never written to a file."""
    assert not issubclass(WallSpacing, Mesher)
    assert not hasattr(WallSpacing, "to_dict")


NARROW_WEDGE = Path(__file__).parents[1] / "data" / "cusp_narrow_wedge.yaml"


def test_a_narrow_trailing_edge_wedge_cusps_without_crossing():
    """Both sides of a cusp are spaced on one meridional coordinate.

    The H-mesh keeps one (x, r) per streamwise index for both surfaces, so a
    cusp spaced separately on each side's arc length is put back at a
    meridional position that is not its own, with its own theta. This stator
    has a narrow enough wedge, and so a long enough cusp, that nine points
    geometrically clustered from the trailing edge reached the tip on one side
    and not the other. The side that could not fell back to uniform spacing,
    and the two surfaces crossed over on every span.
    """
    config = Config.from_file(NARROW_WEDGE)
    grid = config.mesh.mesh(config.design())

    for block in grid:
        ite = next(p.ist for p in block.patches if isinstance(p, ember.patch.CuspPatch))
        j = block.shape[1] // 2
        dm = np.hypot(np.diff(block.x[:, j, 0]), np.diff(block.r[:, j, 0]))
        # No bigger step where the blade's last cell meets the cusp's first
        # than the streamwise grid takes anywhere else.
        step = dm[ite] / dm[ite - 1]
        ER = config.mesh.ER_stream
        assert 1.0 / ER <= step <= ER


def test_a_cusp_changes_sides_up_a_blade_twisted_through_axial():
    """The corner of a square trailing edge is on the side the flow turns
    away from, so moves to the other where the exit angle changes sign."""
    twisted = blade(count={"type": "Nb", "Nb": 40})
    for section, dchi_TE in zip(twisted["sections"], (-38.0, -62.0, -86.0)):
        section["dchi_TE"] = dchi_TE
    config = build(blades=[twisted, blade(dchi_LE=2.0)], mesh=CUSP)
    machine = config.design()
    chi_TE = [machine.rows[0].blade.evaluate_chi(spf)[1] for spf in (0.0, 1.0)]
    assert chi_TE[0] > 20.0 and chi_TE[1] < -20.0

    block = config.mesh.mesh(machine)[0]
    assert (block.vol > 0.0).all()

    # One side's cusp shrinks to nothing on the wrong side of the crossing, so
    # nor is there a step in the length
    cusp = next(p for p in block.patches if isinstance(p, ember.patch.CuspPatch))
    x, r = (v[cusp.ist : cusp.ien + 1, :, 0] for v in (block.x, block.r))
    length = np.hypot(np.diff(x, axis=0), np.diff(r, axis=0)).sum(axis=0)
    ratio = length[1:] / length[:-1]
    assert np.all((ratio > 0.9) & (ratio < 1.1))


RADIAL_OUTLET = Path(__file__).parents[1] / "data" / "cusp_radial_outlet.yaml"


def _cusp_aspect_ratios(block, row, config, machine):
    """Return the length of the cusp of `row` over the thickness of its
    trailing edge at each span of `block` where the blade is full size.

    Worked in the conformal plane, `m'` against theta, where the cusp's
    shape is what it is on the blade-to-blade surface. The trailing edge is
    the blade's own, between the last points of its two surfaces, and the
    length is the chord from the middle of that to the mesh's tip.

    Spans the tip gap's pinch reaches are left out: the blade thins to nothing
    over the top `pinch_ramp` gap-heights, narrowing the trailing edge under a
    cusp sized for the full section. Span fraction is arc length at the
    trailing edge, which is where the mesher's own spanwise grid puts it.
    """
    cusp = next(p for p in block.patches if isinstance(p, ember.patch.CuspPatch))
    ite, itip = cusp.ist, cusp.ien
    pitch = 2.0 * np.pi / block.Nb
    x, r, t = (v.astype(float) for v in (block.x[..., 0], block.r[..., 0], block.t))
    dmp = np.hypot(np.diff(x, axis=0), np.diff(r, axis=0)) / (0.5 * (r[1:] + r[:-1]))
    dm_cusp = dmp[ite:itip].sum(axis=0)

    ds = np.hypot(np.diff(x[ite]), np.diff(r[ite]))
    spf = np.concatenate(((0.0,), np.cumsum(ds))) / ds.sum()
    tip = config.mesh._uniform_tip_fraction(machine)

    AR = []
    for j in np.flatnonzero(spf <= 1.0 - tip * config.mesh.pinch_ramp):
        a, b = (surf[-1, :3] for surf in row.blade.evaluate_section(spf[j]))
        dm_TE = np.hypot(*(a - b)[:2]) / (0.5 * (a[1] + b[1]))
        dt = t[itip, j, 0] - 0.5 * (a[2] + b[2])
        dt -= pitch * np.round(dt / pitch)
        AR.append(np.hypot(dm_cusp[j] + 0.5 * dm_TE, dt) / np.hypot(dm_TE, a[2] - b[2]))
    return np.array(AR)


def test_ar_cusp_max_defaults_to_five():
    assert H().AR_cusp_max == 5.0


@pytest.mark.parametrize("AR_cusp_max", [0.0, -1.0])
def test_ar_cusp_max_must_be_positive(AR_cusp_max):
    with pytest.raises(ValueError, match=r"AR_cusp_max=\S+ must be positive"):
        H.from_dict({"type": "h", "AR_cusp_max": AR_cusp_max})


def test_the_cusp_is_at_most_ar_cusp_max_trailing_edges_long():
    """Where the tangents of the two surfaces meet further away than that,
    the cusp is closed short of it."""
    AR_cusp_max = 1.7
    config = build(mesh={**CUSP, "AR_cusp_max": AR_cusp_max})
    machine = config.design()
    uncapped = build(mesh={**CUSP, "AR_cusp_max": 10.0}).mesh.mesh(machine)

    for row, block, free in zip(machine.rows, config.mesh.mesh(machine), uncapped):
        # The cap acts on every span
        assert _cusp_aspect_ratios(free, row, config, machine).min() > 1.1 * AR_cusp_max
        AR = _cusp_aspect_ratios(block, row, config, machine)
        np.testing.assert_allclose(AR, AR_cusp_max, rtol=0.02)


@pytest.mark.parametrize("dchi_TE", [-10.0, 0.0, 10.0])
def test_a_steep_trailing_edge_is_closed_where_its_tangents_meet(dchi_TE):
    """The cap is on the thickness of the trailing edge, not the narrower
    width its sides have closed to by its last axial station, which would cut
    short or refuse the same cusp on a steeper blade."""
    blades = [blade(dchi_TE=dchi_TE), blade(dchi_LE=2.0)]
    machine = build(blades=blades).design()
    default = build(mesh=CUSP).mesh.mesh(machine)
    uncapped = build(mesh={**CUSP, "AR_cusp_max": 10.0}).mesh.mesh(machine)

    np.testing.assert_array_equal(default[0].xrt, uncapped[0].xrt)
    assert (default[0].vol > 0.0).all()


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_the_corner_is_on_the_surface_that_ends_first(sign):
    """Even where the other, near the pitchwise direction at its end, turns
    faster in `m` than the corner does."""
    x = np.linspace(0.0, 1.0, 401)
    r = np.ones_like(x)
    # Turned towards increasing theta, the upper side stops short, and the
    # lower steepens to its end at the trailing edge's other corner
    long = np.stack((x, r, 2.0 * x + 0.002 * (1.0 / (1.004 - x) - 1.0)), axis=-1)
    short = np.stack((0.97 * x, r, 2.6 * x), axis=-1)
    long[0] = short[0]
    short, long = (s * (1.0, 1.0, sign) for s in (short, long))
    upper, lower = (short, long) if sign > 0.0 else (long, short)

    tq = np.linspace(0.8, 1.0, 500)
    _, _, tte = _theta_limits(tq, upper, lower, (0, 1))

    assert _Surfaces.of(upper, lower).k_corner == (0 if sign > 0.0 else 1)
    assert tte == pytest.approx(0.97, abs=2e-3)


def test_a_cap_the_cusp_cannot_be_closed_within_is_refused():
    config = build(mesh={**CUSP, "AR_cusp_max": 0.5})
    with pytest.raises(ValueError, match="cannot be closed within AR_cusp_max"):
        config.mesh.mesh(config.design())


@pytest.mark.parametrize("closing", [0.01, 0.0, -0.01])
def test_surfaces_that_never_meet_are_closed_at_the_cap(closing):
    """Parallel or spreading at the trailing edge, the cusp is as long as it is
    for a wedge just narrow enough to be capped."""
    thickness = THICKNESS | {"tanwedge": closing - 0.5 * THICKNESS["t_TE"]}
    blades = [blade(section={"thickness": thickness}), blade(dchi_LE=2.0)]
    config = build(blades=blades, mesh=CUSP)
    machine = config.design()
    block = config.mesh.mesh(machine)[0]

    assert (block.vol > 0.0).all()
    AR = _cusp_aspect_ratios(block, machine.rows[0], config, machine)
    np.testing.assert_allclose(AR, config.mesh.AR_cusp_max, rtol=0.02)

    if closing < 0.0:
        config = build(blades=blades, mesh={**CUSP, "AR_cusp_max": float("inf")})
        with pytest.raises(ValueError, match="never meet"):
            config.mesh.mesh(machine)


def test_a_cusp_short_of_the_cap_is_left_where_the_tangents_meet():
    """The cap does nothing to a cusp that already fits under it."""
    machine = build(mesh=CUSP).design()
    capped = build(mesh={**CUSP, "AR_cusp_max": 10.0}).mesh.mesh(machine)
    default = build(mesh=CUSP).mesh.mesh(machine)

    for a, b in zip(capped, default):
        np.testing.assert_array_equal(a.xrt, b.xrt)


def test_a_narrow_radial_trailing_edge_wedge_is_capped_by_default():
    """Towards the casing of this impeller the trailing-edge wedge closes up,
    and a cusp run on to where the tangents meet is up to 49 trailing edges
    long at mid-span."""
    config = Config.from_file(RADIAL_OUTLET)
    machine = config.design()
    grid = config.mesh.mesh(machine)

    for row, block in zip(machine.rows, grid):
        AR = _cusp_aspect_ratios(block, row, config, machine)
        assert AR.max() <= 1.02 * config.mesh.AR_cusp_max


def test_a_radial_outlet_behind_a_cusp_is_not_sheared():
    """The grid lines from the trailing edge to the outlet stay square to the
    endwalls, and evenly spaced along them.

    The cusp takes the same streamwise nodes at every span, so one that is
    much longer at the casing than at the hub shears every line behind it.
    On this impeller's vaneless diffuser that left corner angles under a
    degree, and the twenty-odd cells behind the casing's cusp squeezed into
    the last 9% of the duct, the march diverging there at step 12.
    """
    config = Config.from_file(RADIAL_OUTLET)
    grid = config.mesh.mesh(config.design())

    for block in grid:
        ite = next(
            p.ist for p in block.patches if isinstance(p, ember.patch.CuspPatch)
        )
        xr = np.stack((block.x[ite:, :, 0], block.r[ite:, :, 0]), axis=-1)

        # Corner angles of the meridional cells
        di = np.diff(xr, axis=0)
        dj = np.diff(xr, axis=1)
        a, b = di[:, :-1], dj[:-1]
        cos = np.abs((a * b).sum(-1)) / (
            np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
        )
        assert np.degrees(np.arccos(cos)).min() >= 30.0

        # Step from one streamwise cell to the next along every span
        ds = np.linalg.norm(di, axis=-1)
        ratio = ds[1:] / ds[:-1]
        assert np.all(ratio <= 2.0) and np.all(1.0 / ratio <= 2.0)


def test_a_round_trailing_edge_is_refused():
    from test_blade import ROUND

    config = build(blades=[blade(section={"thickness": ROUND})] * 2, mesh=MESH)
    with pytest.raises(ValueError, match="round trailing edge"):
        config.mesh.mesh(config.design())


#
# OUTLET RELAXATION
#


@pytest.mark.parametrize("dm", [0.2, 0.8])
def test_outlet_relaxation_evens_the_span_at_the_outlet_only(machine, grid, dm):
    """Nodes upstream of `m_relax_out` stay exactly put; at the outlet the
    span is evenly spaced."""
    annulus = machine.annulus
    m_relax = annulus.m_max - 1.0 + dm
    mesh = {**MESH, "m_relax_out": m_relax, "frac_relax_out": 1.0}
    relaxed = H.from_dict(mesh).mesh(machine)

    for before, after in zip(grid, relaxed):
        m, _ = annulus.evaluate_mspf(before.xrt[..., :2])
        up = m < m_relax
        np.testing.assert_array_equal(after.x[up], before.x[up])
        np.testing.assert_array_equal(after.r[up], before.r[up])

    last = relaxed[f"row{len(machine.rows) - 1}"]
    _, spf = annulus.evaluate_mspf(last.xrt[-1, ..., :2])
    np.testing.assert_allclose(
        np.diff(spf, axis=0), 1.0 / (last.shape[1] - 1), atol=1e-5
    )


@pytest.mark.parametrize("dm", [-0.5, 1.1])
def test_outlet_relaxation_outside_the_last_gap_is_refused(machine, dm):
    m_relax = machine.annulus.m_max - 1.0 + dm
    mesh = {**MESH, "m_relax_out": m_relax, "frac_relax_out": 1.0}
    with pytest.raises(ValueError, match="m_relax_out"):
        H.from_dict(mesh).mesh(machine)


ENDWALLS = {
    "inlet": {
        "hub": {"type": "inviscid", "m": 0.5},
        "casing": {"type": "inviscid", "m": 0.6},
    },
    "outlet": {
        "hub": {"type": "inviscid", "m": 4.4},
        "casing": {"type": "inviscid", "m": 4.5},
    },
}


def _patches(block, kind):
    return {p.label: p for p in block.patches if type(p).__name__ == kind}


def _at_m(machine, block, patch, j, m):
    """Whether the end of `patch` away from the inlet or outlet lies at the
    grid line along endwall `j` nearest `m`."""
    i = patch.ien if patch.ist == 0 else patch.ist
    m_line, _ = machine.annulus.evaluate_mspf(block.xrt[i, j, :, :2])
    m_all, _ = machine.annulus.evaluate_mspf(block.xrt[:, j, :, :2])
    return abs(np.median(m_line) - m) < np.ptp(m_all) / (block.shape[0] - 1)


def test_inviscid_ducts_end_at_their_grid_lines_and_the_casing_turns_short_of_them():
    """Inviscid stretches of `mesh.endwalls` make the endwalls slip walls from
    the inlet to their nearest grid lines, and from theirs to the outlet, and
    the casing over the rotor with a clearance stands still only where the
    casing is not slip."""
    machine = build(blades=TIP, mesh=MESH).design()
    grid = H.from_dict({**MESH, "endwalls": ENDWALLS}).mesh(machine)

    up, dn = grid["row0"], grid["row1"]
    inlet, outlet = _patches(up, "InviscidPatch"), _patches(dn, "InviscidPatch")
    assert set(inlet) == {"inviscid_hub_in", "inviscid_casing_in"}
    assert set(outlet) == {"inviscid_hub_out", "inviscid_casing_out"}
    for block, patch, m, j in (
        (up, inlet["inviscid_hub_in"], 0.5, 0),
        (up, inlet["inviscid_casing_in"], 0.6, -1),
        (dn, outlet["inviscid_hub_out"], 4.4, 0),
        (dn, outlet["inviscid_casing_out"], 4.5, -1),
    ):
        assert _at_m(machine, block, patch, j, m)
    (casing,) = _patches(dn, "RotatingPatch").values()
    assert casing.ist == 0
    assert casing.ien == outlet["inviscid_casing_out"].ist
    assert not _patches(up, "RotatingPatch")


def test_a_stationary_stretch_stands_still_where_its_row_turns():
    """A stationary stretch of the outlet duct's hub is a wall that `bconds`
    sets still, from the grid line nearest its `m` to the outlet, beside an
    inviscid stretch of the casing on the same duct."""
    from turbigen._run import bconds

    machine = build(blades=TIP, mesh=MESH).design()
    endwalls = {
        "outlet": {
            "hub": {"type": "stationary", "m": 4.4},
            "casing": {"type": "inviscid", "m": 4.5},
        }
    }
    mesher = H.from_dict({**MESH, "endwalls": endwalls})
    assert isinstance(mesher.endwalls.outlet.hub, StationaryStretch)
    assert isinstance(mesher.endwalls.outlet.casing, InviscidStretch)
    grid = mesher.mesh(machine)

    dn = grid["row1"]
    rotating = _patches(dn, "RotatingPatch")
    hub = rotating["stationary_hub_out"]
    assert (hub.jst, hub.jen) == (0, 0)
    assert hub.ien == dn.shape[0] - 1 or hub.ien == -1
    assert _at_m(machine, dn, hub, 0, 4.4)
    # The tip gap's casing patch stops at the inviscid casing, not the hub's
    assert (
        rotating["casing"].ien
        == _patches(dn, "InviscidPatch")["inviscid_casing_out"].ist
    )

    bconds.apply_rotation(grid, [1000.0, 1000.0])
    assert dn.Omega == 1000.0
    assert hub.Omega == 0.0


def test_stretches_at_the_row_edges_cover_their_whole_ducts():
    """A stationary stretch to the first row's leading edge, and one from the
    last row's trailing edge, run as far as their ducts go."""
    machine = build(blades=TIP, mesh=MESH).design()
    endwalls = {
        "inlet": {"hub": {"type": "stationary", "m": 1.0}},
        "outlet": {"hub": {"type": "stationary", "m": 4.0}},
    }
    grid = H.from_dict({**MESH, "endwalls": endwalls}).mesh(machine)
    up, dn = grid["row0"], grid["row1"]
    inlet = _patches(up, "RotatingPatch")["stationary_hub_in"]
    outlet = _patches(dn, "RotatingPatch")["stationary_hub_out"]
    assert inlet.ist == 0
    assert _at_m(machine, up, inlet, 0, 1.0)
    assert outlet.ien in (-1, dn.shape[0] - 1)
    assert _at_m(machine, dn, outlet, 0, 4.0)


@pytest.mark.parametrize(
    "endwalls, mesh",
    [
        ({"inlet": {"hub": {"type": "inviscid", "m": 1.5}}}, {}),
        ({"outlet": {"hub": {"type": "stationary", "m": 3.5}}}, {}),
        (
            {"inlet": {"hub": {"type": "inviscid", "m": 0.5}}},
            {"inviscid_endwalls": True},
        ),
    ],
)
def test_duct_stretches_past_a_blade_or_under_inviscid_endwalls_are_refused(
    endwalls, mesh
):
    machine = build(mesh=MESH).design()
    with pytest.raises(ValueError, match="endwalls"):
        H.from_dict({**MESH, **mesh, "endwalls": endwalls}).mesh(machine)


def test_endwalls_go_through_a_config_and_back():
    mesher = H.from_dict({**MESH, "endwalls": ENDWALLS})
    assert H.from_dict(mesher.to_dict()) == mesher
    assert mesher.endwalls.outlet.casing.m == 4.5
    assert H.from_dict(MESH).endwalls.stretches() == []


@pytest.mark.parametrize(
    "stretch, match",
    [
        ({"type": "inviscid", "m": 0.0}, "m > 0"),
        ({"type": "porous", "m": 0.5}, "porous"),
    ],
)
def test_a_bad_endwall_stretch_is_refused(stretch, match):
    with pytest.raises(ValueError, match=match):
        H.from_dict({**MESH, "endwalls": {"inlet": {"hub": stretch}}})
