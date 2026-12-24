"""Tests for the blade surface and endwall cuts of a solved grid.

A tip gap is the case worth meshing for: it is what tells the
blade surface apart from the k faces above it, and what the endwalls have to
be indifferent to.
"""

import types

import ember.block
import ember.fluid
import ember.patch
import ember.util
import numpy as np
import pytest
from test_blade import build
from test_mesh import CUSP, MESH, TIP

from turbigen._run import bconds
from turbigen.mesh._hmesh import H
from turbigen._solution import surfaces
from turbigen._run import guess


@pytest.fixture(scope="module")
def machine():
    """A two-row design whose second row has a tip gap."""
    return build(blades=TIP, mesh=MESH).design()


@pytest.fixture(scope="module")
def grid(machine):
    """Meshed and turning, the case that could break the hub-to-casing convention.

    Rotation is applied because a `RotatingPatch` leaves `Omega` at NaN until
    `bconds` values it, and the meridional guess because a cut of a wall with
    no field in it has no state to read. A grid that reaches any of this has
    been through both.
    """
    grid = H(**{k: v for k, v in MESH.items() if k != "type"}).mesh(machine)
    bconds.apply_rotation(grid, machine.mean_line.Omega[0])
    guess.apply(grid, machine)
    return grid


def test_a_cut_landing_on_a_gridline_is_found_on_every_line(grid):
    """The case a strict sign change misses, and it is the common one.

    A mesh with an odd number of spanwise nodes puts a gridline on mid-span,
    so a curve through nodes is what asking for `spf=0.5` usually does. Each
    crossing then lies on a node shared by two segments of the line, and must
    be found once, at that node, rather than on neither segment or on both.
    """
    face = grid[0][:, :, 0]
    nj = face.shape[1]
    j_node = nj // 2

    # The curve through a row of nodes of the face, rather than a span
    # fraction that might happen to fall between two.
    xr_node = np.asarray(face.xrt[:, j_node, :2])
    j_field = np.broadcast_to(np.arange(nj, dtype=float), face.shape)

    (j_cut,) = surfaces._span_cut(face, xr_node, j_field)

    np.testing.assert_allclose(j_cut, j_node, atol=1e-9)


@pytest.mark.parametrize("nudge", [-1e-16, -1e-18, 1e-18, 1e-16])
def test_a_cut_on_a_gridline_is_found_however_it_is_rounded(nudge):
    """A crossing a rounding error off a node is off the end of both segments
    that meet there, or was: whole sections went missing by it."""
    rng = np.random.default_rng(0)
    ni, nj = 400, 9
    r = np.sort(rng.uniform(0.9, 1.0, (ni, nj)), axis=1)
    x = np.linspace(0.0, 0.1, ni)[:, None] + rng.uniform(-1e-3, 1e-3, (ni, nj))
    face = ember.block.Block(shape=(ni, nj))
    face.set_xrt(np.stack([x, r, np.zeros_like(x)], axis=-1))

    # Through a node of every line, as near as it can be written
    xr = np.asarray(face.xrt[:, nj // 2, :2], dtype=float) + nudge
    xr = xr[np.argsort(xr[:, 0])]
    (r_cut,) = surfaces._span_cut(face, xr, face.r)

    assert np.isfinite(r_cut).all()


def test_hub_and_casing_are_one_per_block(grid):
    """One list per row of each, a piece of hub and of casing per block."""
    hub, casing = surfaces.cut_hub_casing(grid)
    assert len(hub) == len(casing) == grid.n_row
    for row_block, row_hub, row_casing in zip(grid.rows, hub, casing):
        assert len(row_hub) == len(row_casing) == len(row_block)


def test_hub_and_casing_span_the_passage(grid):
    """Hub below casing, and both at the extremes of the block's radii."""
    hub, casing = surfaces.cut_hub_casing(grid)
    for row_block, row_hub, row_casing in zip(grid.rows, hub, casing):
        for block, h, c in zip(row_block, row_hub, row_casing):
            np.testing.assert_allclose(h.r, block.r[:, 0, :])
            np.testing.assert_allclose(c.r, block.r[:, -1, :])
            assert h.r.max() < c.r.min()


def test_an_endwall_cut_has_an_area(grid):
    """Returned 2D, which is what `dA_quad` wants, with no squeeze in the way."""
    hub, casing = surfaces.cut_hub_casing(grid)
    for cut in hub[0] + casing[0]:
        assert cut.ndim == 2
        assert cut.dA_quad.shape == (cut.shape[0] - 1, cut.shape[1] - 1, 3)


def test_an_offset_reads_off_the_wall(grid):
    """One cell in from each surface, on the side the surface is on."""
    hub, casing = surfaces.cut_hub_casing(grid)
    hub_off, casing_off = surfaces.cut_hub_casing(grid, offset=1)
    for row_wall, row_inner in zip(hub, hub_off):
        for wall, inner in zip(row_wall, row_inner):
            assert (inner.r > wall.r).all()
    for row_wall, row_inner in zip(casing, casing_off):
        for wall, inner in zip(row_wall, row_inner):
            assert (inner.r < wall.r).all()


def _wall_cells(block):
    """Spanwise cells of one blade side that are wall, from ember's own mask.

    A ``k`` face is wall wherever no patch covers it, so a cell is blade if it
    is wall at any chordwise position: the periodics upstream and downstream of
    the blade span the whole span and mark nothing, and the tip patch marks the
    gap. Derived from the patches rather than from the trim's own arithmetic,
    which is the point of using it to check the trim.
    """
    _, _, kwall = block._get_face_wall_arrays()
    return (kwall[:, :, 0] == 0).any(axis=0)


def test_a_clearance_gap_is_trimmed_off_the_blade(grid):
    """The gap is flow, not wall, so it is not part of the blade surface."""
    shrouded, gapped = surfaces.cut_blade_surfs(grid)

    # The shrouded row runs wall to wall, so its surface keeps the whole span.
    assert shrouded[0].shape[1] == grid[0].shape[1]
    assert gapped[0].shape[1] < grid[1].shape[1]


def test_the_trim_keeps_exactly_the_wall(grid):
    """Every cell kept is wall and every cell dropped is not.

    The bound is a node count and the mask is a cell count, so this is where an
    off-by-one would show: a blade node belongs to the surface if it touches a
    wall cell, which puts the last node one past the last wall cell -- the tip
    edge is blade, the gap above it is not.
    """
    for block, surface in zip(grid, [row[0] for row in surfaces.cut_blade_surfs(grid)]):
        wall = _wall_cells(block)
        n_cell = surface.shape[1] - 1

        assert wall[:n_cell].all(), "a cell that is not wall was kept"
        assert not wall[n_cell:].any(), "a wall cell was trimmed away"


def test_no_blade_surface_above_a_clearance_gap(grid, machine):
    """A section over the tip finds nothing, rather than the flow passing over."""
    surface = surfaces.cut_blade_surfs(grid)[1][0]

    def cut(spf):
        return surfaces.cut_section(surface, machine.annulus, 1, spf)[0]

    assert cut(0.5) is not None
    assert cut(1.0) is None


#
# WHICH FRAME A WALL CUT IS IN
#


def _with_rotating(grid, *specs):
    """The stator block of a copy of `grid`, given extra rotating patches.

    The stator is chosen because it carries none of its own, so whatever the
    test adds is the whole story on that face.
    """
    grid = grid.copy()
    block = grid[0]
    for Omega, kwargs in specs:
        patch = ember.patch.RotatingPatch(**kwargs)
        block.patches.append(patch)
        patch.set_Omega(Omega)
    return block


def test_a_wall_turns_with_its_block(grid):
    """No rotating patch on a face means it takes the block's own speed."""
    for block in grid:
        assert surfaces._wall_Omega(block, 1, False) == float(block.Omega)
        assert surfaces._wall_Omega(block, 2, False) == float(block.Omega)
        assert surfaces._wall_Omega(block, 2, True) == float(block.Omega)


def test_a_casing_over_a_gap_stands_still(grid):
    """The one wall a turbigen mesh gives a speed of its own."""
    shrouded, gapped = grid

    assert surfaces._wall_Omega(shrouded, 1, True) == float(shrouded.Omega)

    assert float(gapped.Omega) > 0.0
    assert surfaces._wall_Omega(gapped, 1, True) == 0.0


def test_a_face_with_two_speeds_is_refused(grid):
    """Two patches disagreeing cannot be reduced to the one number a cut wants."""
    block = _with_rotating(
        grid,
        (100.0, {"i": (0, 20), "j": -1}),
        (200.0, {"i": (20, 80), "j": -1}),
    )

    with pytest.raises(ValueError, match="more than one wall speed"):
        surfaces._wall_Omega(block, 1, True)


def test_a_partly_covered_face_is_refused(grid):
    """What a patch leaves uncovered still turns with the block, so that is two
    speeds as surely as two patches are."""
    block = _with_rotating(grid, (100.0, {"i": (0, 20), "j": -1}))

    with pytest.raises(ValueError, match="more than one wall speed"):
        surfaces._wall_Omega(block, 1, True)


def test_a_fully_covered_face_takes_the_patch_speed(grid):
    """One patch spanning the face is the case that resolves."""
    block = _with_rotating(grid, (100.0, {"j": -1}))

    assert surfaces._wall_Omega(block, 1, True) == 100.0


def _cells(index):
    """Return how many cells a piece's node slices bound."""
    return (index[0].stop - index[0].start - 1) * (index[1].stop - index[1].start - 1)


def test_a_face_of_one_speed_is_one_piece(grid):
    """No patch, or one spanning the face, leaves nothing to split."""
    block = grid[0]
    ni, _, nk = block.shape
    assert surfaces._wall_pieces(block, 1, False) == [
        ((slice(0, ni), slice(0, nk)), float(block.Omega))
    ]

    block = _with_rotating(grid, (100.0, {"j": -1}))
    assert surfaces._wall_pieces(block, 1, True) == [
        ((slice(0, ni), slice(0, nk)), 100.0)
    ]


def test_a_face_splits_where_its_speed_changes(grid):
    """A patch over the first stretch of a face, as a stationary duct hub has
    behind a rotor: two pieces meeting on the line of nodes at its edge."""
    block = _with_rotating(grid, (100.0, {"i": (0, 20), "j": -1}))
    ni, _, nk = block.shape

    pieces = surfaces._wall_pieces(block, 1, True)

    assert pieces == [
        ((slice(0, 21), slice(0, nk)), 100.0),
        ((slice(20, ni), slice(0, nk)), float(block.Omega)),
    ]


def test_a_face_splits_both_ways(grid):
    """A patch over a corner of a face leaves rectangles of one speed each,
    together covering every cell exactly once."""
    block = _with_rotating(grid, (100.0, {"i": (0, 20), "j": -1, "k": (0, 5)}))
    ni, _, nk = block.shape

    pieces = surfaces._wall_pieces(block, 1, True)

    assert len(pieces) == 4
    assert sum(_cells(index) for index, _ in pieces) == (ni - 1) * (nk - 1)
    speeds = {(index[0].start, index[1].start): Omega for index, Omega in pieces}
    assert speeds[(0, 0)] == 100.0
    assert [speeds[k] for k in ((0, 5), (20, 0), (20, 5))] == [float(block.Omega)] * 3


def test_an_endwall_of_two_speeds_is_two_cuts(grid):
    """Each piece is its own cut in its own frame, and the pieces tile the
    face: their areas add up to the whole casing's."""
    grid = grid.copy()
    block = grid[0]
    patch = ember.patch.RotatingPatch(i=(0, 20), j=-1)
    block.patches.append(patch)
    patch.set_Omega(100.0)

    _, casing = surfaces.cut_hub_casing(grid)
    casing = casing[0]

    assert [float(cut.Omega) for cut in casing] == [100.0, float(block.Omega)]
    whole = block[:, -1, :].dA_quad
    area = sum(np.linalg.norm(cut.dA_quad, axis=-1).sum() for cut in casing)
    np.testing.assert_allclose(area, np.linalg.norm(whole, axis=-1).sum(), rtol=1e-6)


def test_cuts_carry_the_speed_of_their_own_wall(grid):
    """Hub and blade turn with the block; the casing over a gap does not."""
    hubs, casings = surfaces.cut_hub_casing(grid)
    for i_row, block in enumerate(grid):
        (hub,), (casing,) = hubs[i_row], casings[i_row]
        assert float(hub.Omega) == float(block.Omega)
        assert float(surfaces.cut_blade_surfs(grid)[i_row][0].Omega) == float(block.Omega)

        expected = 0.0 if block.patches.rotating else float(block.Omega)
        assert float(casing.Omega) == expected


def test_a_stationary_casing_is_measured_in_the_absolute_frame(grid):
    """`ho_rel` on a cut is the stagnation enthalpy its own boundary layer sees.

    The mechanism rather than the label: a cut carrying zero angular velocity
    must report the absolute stagnation enthalpy, which is what lets a caller
    read `ho_rel` without asking which wall it has.
    """
    _, casings = surfaces.cut_hub_casing(grid)
    (casing,) = casings[1]

    assert float(casing.Omega) == 0.0
    # ho_rel and ho are separate float32 sums of h and a half velocity squared,
    # so they agree to a rounding step of those terms. ho itself crosses zero
    # with the datum, so the tolerance is absolute, sized by the terms.
    terms = max(np.abs(casing.h).max(), 0.5 * (casing.V**2).max())
    atol = 4.0 * np.spacing(np.float32(terms))
    np.testing.assert_allclose(casing.ho_rel, casing.ho, rtol=0.0, atol=atol)


def test_setting_a_cut_speed_does_not_re_time_the_grid(grid):
    """The cuts are copies, so writing to one cannot reach the solution.

    A slice would share its block's angular velocity, and setting the wall speed
    on one would silently turn the row it was cut from.
    """
    before = [float(block.Omega) for block in grid]

    hub, casing = surfaces.cut_hub_casing(grid)
    for cuts in hub + casing + surfaces.cut_blade_surfs(grid):
        for cut in cuts:
            cut.set_Omega(-999.0)

    assert [float(block.Omega) for block in grid] == before


#
# THE STAGNATION POINT
#
# Arithmetic on a planted pressure peak, so that what is asserted is the search
# and the refinement rather than a solution someone has to trust.
#


def stagnation_block(ni=41, nj=5, i_peak=20.0, flat=False):
    """A 2D cut carrying a Gaussian pressure peak at `i_peak`.

    Straight and uniformly spaced, so that arc length is a linear map of index
    and a fractional index can be read back out of a `zeta` unambiguously.
    """
    shape = (ni, nj, 1)
    block = ember.block.Block(shape=shape)
    block.set_xrt(ember.util.linmesh3([0.0, 1.0], [1.0, 1.5], [0.0, 0.0], shape))
    block.set_fluid(ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72))
    block.set_Omega(0.0)

    i = np.arange(ni)[:, None, None]
    if flat:
        # Rising all the way across, so there is no interior maximum to find.
        P = 1e5 + 1e3 * i * np.ones(shape)
    else:
        P = 1e5 + 1e5 * np.exp(-((i - i_peak) ** 2) / 20.0) * np.ones(shape)

    block.set_P_rho(P, np.full(shape, 1.2))
    block.set_Vx(np.full(shape, 50.0))
    block.set_Vr(np.zeros(shape))
    block.set_Vt(np.zeros(shape))

    return block.squeeze()


def test_the_stagnation_point_is_the_pressure_peak():
    """A peak planted on a node is found on that node, and reported as found."""
    i_stag, found = surfaces.get_i_stag(stagnation_block(i_peak=20.0))
    assert (i_stag == 20).all()
    assert found.all()


def test_a_stagnation_point_between_nodes_is_refined_onto_it():
    """The parabola recovers a peak that no node sits on.

    The integer index alone is a step function of the flow, so a leading edge
    that moves by less than a cell would show no change in incidence at all.
    """
    block = stagnation_block(i_peak=20.4)
    i_stag, found = surfaces.get_i_stag(block)
    assert found.all()

    zeta = surfaces.get_zeta(block)
    zeta_stag = surfaces.get_zeta_stag(block, i_stag)

    # Back to a fractional index, which the uniform spacing makes linear.
    lower, upper = zeta[20, :], zeta[21, :]
    i_recovered = 20.0 + (zeta_stag - lower) / (upper - lower)

    assert (lower < zeta_stag).all() and (zeta_stag < upper).all()
    np.testing.assert_allclose(i_recovered, 20.4, atol=1e-2)


def stretched_stagnation_block(ni=11, nj=5, ratio=1.2, i_peak=5, offset=0.4):
    """A cut whose spacing grows geometrically, carrying an exact parabola.

    The pressure is a parabola *in arc length*, so the three-point fit is exact
    and its vertex is recoverable to round-off however the nodes are spaced ---
    which is what tells a refinement that respects the spacing from one that
    assumes it uniform.

    Returns the block, the index the peak sits in, and the arc length it was
    planted at.
    """
    shape = (ni, nj, 1)
    block = ember.block.Block(shape=shape)

    # Geometric spacing at the expansion ratio a mesh actually carries, so no
    # two cells about the peak are the same size.
    ds = ratio ** np.arange(ni - 1)
    x = np.concatenate(([0.0], np.cumsum(ds)))
    x = x / x[-1]

    xrt = np.zeros(shape + (3,))
    xrt[..., 0] = x[:, None, None]
    xrt[..., 1] = 1.0
    block.set_xrt(xrt)
    block.set_fluid(ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72))
    block.set_Omega(0.0)

    # Between `i_peak` and its neighbour, in the units of that cell.
    x_peak = x[i_peak] + offset * (x[i_peak + 1] - x[i_peak])

    # At constant radius and zero angle, arc length is the axial coordinate, so
    # a parabola in one is a parabola in the other. Shallow enough to stay
    # positive across a domain of unit length.
    P = 2e5 - 1e5 * (xrt[..., 0] - x_peak) ** 2

    block.set_P_rho(P, np.full(shape, 1.2))
    block.set_Vx(np.full(shape, 50.0))
    block.set_Vr(np.zeros(shape))
    block.set_Vt(np.zeros(shape))

    return block.squeeze(), i_peak, x_peak


def test_the_refinement_uses_the_spacing_it_is_given():
    """A peak on a stretched mesh is found where it is, not a fraction of a
    cell off.

    The vertex of a parabola through three unevenly spaced points is not the
    midpoint slope over twice the curvature: that form is out by
    ``(d01 - d12) / 4``, which vanishes only on a uniform mesh. What it leaves
    is a bias that moves as the stagnation point crosses cells, on the one
    quantity that exists to slide smoothly between them.
    """
    block, i_peak, x_peak = stretched_stagnation_block()
    nj = block.shape[1]

    zeta = surfaces.get_zeta(block)
    zeta_stag = surfaces.get_zeta_stag(block, np.full((nj,), i_peak))

    # Arc length is the axial coordinate here, zeroed at i = 0.
    zeta_peak = x_peak - float(block.x[0, 0])

    # Measured as a fraction of the cell the peak sits in, so the tolerance
    # means the same thing wherever on the stretched mesh it landed.
    cell = zeta[i_peak + 1, 0] - zeta[i_peak, 0]
    np.testing.assert_allclose(zeta_stag, zeta_peak, atol=1e-3 * cell)

    # Asserted as absent rather than merely small: on this mesh the bias the
    # uniform form carries is a measurable fraction of a cell.
    bias = 0.25 * (
        (zeta[i_peak, 0] - zeta[i_peak - 1, 0])
        - (zeta[i_peak + 1, 0] - zeta[i_peak, 0])
    )
    assert abs(bias) > 1e-2 * cell


def test_the_refinement_stands_on_the_node_it_is_given():
    """With no maximum, `get_zeta_stag` falls back rather than extrapolating."""
    block = stagnation_block(flat=True)
    i_stag, _ = surfaces.get_i_stag(block)
    zeta = surfaces.get_zeta(block)
    np.testing.assert_allclose(
        surfaces.get_zeta_stag(block, i_stag), zeta[i_stag, np.arange(block.shape[1])]
    )


def test_a_stagnation_point_swept_round_the_nose_is_still_found():
    """The window holds the sweep, not just the nose it is centred on.

    The stagnation point moves round the leading edge with incidence, and a
    window narrow enough to cut into that sweep reports not-found on a section
    whose stagnation point is perfectly well defined --- or worse, keeps a
    flank of the flat pressure plateau around it and reads the ripples there
    as the peak.
    """
    block = stagnation_block(i_peak=22.0)

    # The geometric nose is the midpoint, so the peak is two nodes away, which
    # on this uniform mesh is 0.10 in normalised arc length.
    xrt_LE = np.asarray(block.xrt)[20, 0, :]
    i_stag, found = surfaces.get_i_stag(block, xrt_LE=xrt_LE)

    assert found.all()
    assert (i_stag == 22).all()


def test_a_stagnation_point_that_was_not_found_says_so():
    """A monotonic surface still returns an index, flagged as a guess.

    The incidence iterator drops a section it could not measure, and would
    otherwise step on whichever end of the blade happened to be at the higher
    pressure.
    """
    i_stag, found = surfaces.get_i_stag(stagnation_block(flat=True))
    assert not found.any()
    assert (i_stag >= 0).all()


#
# THE SURFACE NORMAL
#
# A circular arc standing for a leading edge, because the answer is then known
# in closed form: the normal at a point swept an angle from the nose is that
# angle away from the camber direction, which is what an incidence is.
#


def nose_arc(a_deg, R=0.05, r_hub=1.0, nj=3, reverse=False):
    """An arc of radius `R` about the origin, as a cut of a leading edge.

    At constant radius, so that `(m, r * theta)` is `(x, r * theta)` and the
    geometry can be written down. `a = 180 deg` is the nose, with the blade
    interior towards positive x.
    """
    a = np.radians(np.asarray(a_deg, dtype=float))
    if reverse:
        a = a[::-1]

    shape = (len(a), nj, 1)
    x = (R * np.cos(a))[:, None, None] * np.ones(shape)
    r = np.full(shape, r_hub)
    t = (R * np.sin(a) / r_hub)[:, None, None] * np.ones(shape)

    block = ember.block.Block(shape=shape)
    block.set_xrt(np.stack((x, r, t), axis=-1))

    return block.squeeze()


ARC = np.linspace(90.0, 270.0, 361)
"""Half a turn about the nose, at half a degree a node."""

MERIDIONAL = np.array([1.0, 0.0])
"""Downstream, for an arc drawn at constant radius."""


@pytest.mark.parametrize("swept", [-40.0, 0.0, 40.0])
def test_the_normal_yaw_is_the_angle_swept_from_the_nose(swept):
    """What the reference subtends at the centre of the leading edge circle.

    Recovered without the circle's radius anywhere in the arithmetic, which is
    what lets this work for a thickness distribution that does not define one.
    """
    cut = nose_arc(ARC)
    node = int(np.argmin(np.abs(ARC - (180.0 + swept))))

    yaw = surfaces.surface_normal_yaw(cut, surfaces.get_zeta(cut)[node, :], MERIDIONAL, 0.0)

    # Differenced centrally on a finely drawn arc, so it is recovered to a
    # hundred-thousandth of a degree. Nothing here needs it that tight.
    np.testing.assert_allclose(yaw, swept, atol=1e-3)


def test_the_normal_yaw_does_not_depend_on_which_way_the_cut_runs():
    """`cut_blade_sides` joins the two k faces in an order the H-mesh and
    O-mesh branches do not share, so the direction of travel round a nose is a
    property of the mesh. The answer must not be."""
    node = int(np.argmin(np.abs(ARC - 220.0)))

    forward = nose_arc(ARC)
    backward = nose_arc(ARC, reverse=True)

    yaw_forward = surfaces.surface_normal_yaw(
        forward, surfaces.get_zeta(forward)[node, :], MERIDIONAL, 0.0
    )
    # The same point of the arc, which the reversal moved to the other end.
    yaw_backward = surfaces.surface_normal_yaw(
        backward, surfaces.get_zeta(backward)[len(ARC) - 1 - node, :], MERIDIONAL, 0.0
    )

    np.testing.assert_allclose(yaw_forward, yaw_backward, atol=1e-3)


def test_the_metal_angle_only_chooses_between_the_two_normals():
    """A surface has two normals and `chi` says which is inward. It must not
    otherwise enter the answer, which is measured, not assumed."""
    cut = nose_arc(ARC)
    zeta = surfaces.get_zeta(cut)[int(np.argmin(np.abs(ARC - 200.0))), :]

    yaw = [surfaces.surface_normal_yaw(cut, zeta, MERIDIONAL, chi) for chi in (-30.0, 30.0)]

    np.testing.assert_allclose(yaw[0], yaw[1], atol=1e-9)


def test_the_normal_yaw_moves_smoothly_between_nodes():
    """Read at a sub-cell arc length, as `get_zeta_stag` returns one.

    The components are interpolated rather than the angle they make, so a
    stagnation point crossing a cell boundary moves the answer by a cell's
    worth of angle and not by a step.
    """
    cut = nose_arc(ARC)
    zeta_line = surfaces.get_zeta(cut)[:, 0]

    node = int(np.argmin(np.abs(ARC - 200.0)))
    fractions = np.linspace(0.0, 1.0, 11)
    zeta = zeta_line[node] + fractions * (zeta_line[node + 1] - zeta_line[node])

    yaw = np.array(
        [surfaces.surface_normal_yaw(cut, np.full(3, z), MERIDIONAL, 0.0)[0] for z in zeta]
    )

    # A cell is one node spacing of sweep, and it is traversed evenly.
    step = ARC[1] - ARC[0]
    np.testing.assert_allclose(yaw, yaw[0] + fractions * step, atol=1e-3)


def test_shape_factor_line_starts_where_the_flow_falls_subsonic():
    """Behind the peak, at the first point back below one, to zeta_TE."""
    zeta = np.linspace(0.0, 1.0, 1001)
    mas = np.where(zeta < 0.4, 0.8 + zeta, 1.2 - 2.0 * (zeta - 0.4))
    h = 1.5 + zeta

    (z0, h0), (z1, h1) = surfaces.shape_factor_line(zeta, mas, h)

    assert z0 == pytest.approx(0.5, abs=2e-3)
    assert h0 == pytest.approx(1.5 + z0)
    assert (z1, h1) == pytest.approx((0.97, 2.47))


def test_shape_factor_line_starts_behind_the_spike_the_shock_raises():
    """At the least shape factor behind the sonic point, not at it."""
    zeta = np.linspace(0.0, 1.0, 1001)
    mas = np.where(zeta < 0.4, 0.8 + zeta, 1.2 - 2.0 * (zeta - 0.4))
    h = 1.6 + 0.5 * np.exp(-(((zeta - 0.45) / 0.05) ** 2)) + (zeta - 0.65) ** 2

    (z0, h0), _ = surfaces.shape_factor_line(zeta, mas, h)

    assert z0 == pytest.approx(0.65, abs=0.01)


def test_shape_factor_line_without_a_shock_starts_at_least_shape_factor():
    zeta = np.linspace(0.0, 1.0, 1001)
    mas = np.full_like(zeta, 0.7)
    h = 1.6 + (zeta - 0.3) ** 2

    (z0, h0), _ = surfaces.shape_factor_line(zeta, mas, h)

    assert (z0, h0) == pytest.approx((0.3, 1.6), abs=2e-3)


def test_mach_smoothness_is_zero_for_a_cubic_and_sees_a_bump():
    """Fitted from the first subsonic point behind the peak to zeta_TE."""
    zeta = np.linspace(0.0, 1.0, 1001)
    behind = 0.99 - 0.3 * (zeta - 0.5) + 0.2 * (zeta - 0.5) ** 3
    mas = np.where(zeta < 0.4, 0.8 + zeta, np.where(zeta < 0.5, 1.2, behind))
    bump = 0.01 * np.exp(-(((zeta - 0.75) / 0.03) ** 2))

    area, z, _ = surfaces.mach_smoothness(zeta, mas)
    bumpy, _, _ = surfaces.mach_smoothness(zeta, mas + bump)

    assert z[0] == pytest.approx(0.5, abs=2e-3)
    assert z[-1] <= 0.97
    assert area == pytest.approx(0.0, abs=1e-8)
    assert bumpy > 1e-4


def test_isentropic_mach_holds_rothalpy_where_the_radius_changes():
    """Without loss, a rotor's isentropic Mach number is its relative one, at
    every radius and not only where the blade speed is the inlet's."""
    shape = (41, 5, 1)
    block = ember.block.Block(shape=shape)
    block.set_xrt(ember.util.linmesh3([0.0, 1.0], [0.1, 0.3], [0.0, 0.0], shape))
    block.set_fluid(ember.fluid.PerfectFluid(cp=1005.0, gamma=1.4, mu=1e-5, Pr=0.72))
    Omega = 1000.0
    block.set_Omega(Omega)

    # Fluid of one rothalpy and entropy, at speeds that stop nowhere
    inlet = block[0, 0, 0].copy()
    inlet.set_P_T(1e5, 300.0)
    s = float(inlet.s)
    ho, r, Vt = float(inlet.h) + 0.5 * 100.0**2, 0.15, 40.0
    I = ho - Omega * r * Vt
    W = np.broadcast_to(np.linspace(80.0, 250.0, 41)[:, None, None], shape)
    block.set_h_s(I + 0.5 * (Omega * block.r) ** 2 - 0.5 * W**2, np.full(shape, s))
    row = types.SimpleNamespace(ho=[ho], Omega=[Omega], r=[r], Vt=[Vt], s=[s])

    mas = surfaces.isentropic_mach(block, row)

    np.testing.assert_allclose(mas, W / block.a, rtol=2e-3)


def test_an_h_periodic_surface_stops_at_the_blade(grid):
    """The blade takes over the same k face between its edges, so the surface
    comes back either side of it, and over a clearance as a strip of its own."""
    shrouded, gapped = surfaces.cut_periodic(grid)
    block = grid.rows[0][0]

    upstream, downstream = shrouded
    for surface in shrouded:
        assert surface.shape[1] == block.shape[1]
    np.testing.assert_allclose(upstream.xrt[0], block[0, :, 0].xrt)
    np.testing.assert_allclose(downstream.xrt[-1], block[-1, :, 0].xrt)
    assert upstream.x[-1].mean() < downstream.x[0].mean()

    # Over the gap the k faces are periodic too, from the tip to the casing
    over_tip = [surface for surface in gapped if surface.shape[1] < block.shape[1]]
    assert len(gapped) == 3 and len(over_tip) == 1


def test_an_h_periodic_surface_takes_in_the_cusp():
    """The cusp behind a square trailing edge is no blade, so the surface
    behind it starts at the trailing edge and not where the cusp closes."""
    grid = build(mesh=CUSP).mesh.mesh(build(mesh=CUSP).design())

    for row, periodic in zip(grid.rows, surfaces.cut_periodic(grid)):
        (block,) = row
        cusp = next(p for p in block.patches if isinstance(p, ember.patch.CuspPatch))
        _, downstream = periodic
        np.testing.assert_allclose(downstream.xrt[0], block[cusp.ist, :, 0].xrt)
        np.testing.assert_allclose(downstream.xrt[-1], block[-1, :, 0].xrt)
