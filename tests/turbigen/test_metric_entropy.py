"""Tests for the cell-wise entropy generation and the metric splitting it.

The same two cases as the lost efficiency budget, whose fixtures these borrow.
The two-row stage has a rotor, so a work to refer lost efficiency to, and a
tip gap; the cascade does not rotate, but has been marched, so it has a real
field for the cells to resolve.

Test cases:
- test_nothing_to_measure_returns_nothing: the Metric contract
- test_a_diverged_march_is_not_measured: a field of NaN is not summed
- test_keys_and_shape: eight values per row
- test_a_cascade_has_no_efficiency_to_lose: NaN without work, but resolved
- test_delta_is_positive: an endwall region with thickness
- test_the_regions_add_up_to_the_row: rescaled to the row's bands
- test_a_thick_endwall_takes_the_whole_row: nothing left for the others
- test_blade_layers_are_only_on_the_blade: not in a tip gap or a wake
- test_blade_layers_grow_with_delta: nested regions
- test_the_strips_and_the_blade_make_the_block: no cell twice or missed
- test_the_strips_do_not_depend_on_delta: whole strips, at the blade's edges
- test_only_an_h_mesh_is_measured: regions by grid index need one
- test_the_rescale_does_not_depend_on_delta: one factor per row
- test_the_cells_resolve_a_share_of_the_rise: a marched field, not noise
- test_conduction_is_reported_unscaled: a share of the generation
- test_the_entropy_datum_does_not_enter: the form the cells take
- test_uniform_entropy_convects_nothing: no gradient, no generation
- test_a_2d_block_is_refused: cells need three dimensions
- test_values_survive_the_case_file: floats, through the config by type name
- test_no_key_is_shared: configured together with the other loss metrics
"""

import dataclasses
import types

import numpy as np
import pytest
from test_metric_loss import gapped, solved  # noqa: F401

from turbigen import case, entropy, metric
from turbigen.metric import EntropyGeneration, LossBudget

KEYS = {
    "Deta_upstream",
    "Deta_downstream",
    "Deta_endwall",
    "Deta_blade",
    "Deta_free",
    "Deta_q_endwall",
    "Deta_q_blade",
    "rec_cells",
}
REGIONS = (
    "Deta_upstream",
    "Deta_endwall",
    "Deta_blade",
    "Deta_free",
    "Deta_downstream",
)
BANDS = ("Deta_hub", "Deta_main", "Deta_tip")


class _Shifted:
    """A block whose entropy is moved by a constant, all else delegated."""

    def __init__(self, block, s):
        self._block = block
        self.s = s

    def __getattr__(self, name):
        return getattr(self._block, name)


#
# THE CONTRACT
#


@pytest.mark.parametrize("missing", ["grid", "machine", "actual"])
def test_nothing_to_measure_returns_nothing(solved, missing):  # noqa: F811
    """An observation of a field that is not there is not an error."""
    config, result = solved
    result = dataclasses.replace(result, **{missing: None})

    assert EntropyGeneration().evaluate(config, result) == {}


def test_a_diverged_march_is_not_measured(solved):  # noqa: F811
    """A blown-up field has no generation to sum."""
    config, result = solved
    history = result.history.copy()
    history.diverged = True

    values = EntropyGeneration().evaluate(
        config, dataclasses.replace(result, history=history)
    )

    assert values == {}


def test_keys_and_shape(gapped):  # noqa: F811
    """A value per row for each region, for conduction from each wall region
    and for the rescale."""
    config, result = gapped
    n_row = result.grid.n_row

    values = EntropyGeneration().evaluate(config, result)

    assert set(values) == KEYS
    for name, value in values.items():
        assert np.shape(value) == (n_row,), name
        assert np.all(np.isfinite(value)), name


def test_a_cascade_has_no_efficiency_to_lose(solved):  # noqa: F811
    """No row rotates, so no lost efficiency; what the cells resolve of the
    entropy rise needs no work to refer to, and is still measured."""
    config, result = solved

    values = EntropyGeneration().evaluate(config, result)

    for name in (*REGIONS, "Deta_q_endwall", "Deta_q_blade"):
        assert np.all(np.isnan(values[name])), name
    assert np.all(np.isfinite(values["rec_cells"]))


@pytest.mark.parametrize("delta", [0.0, -0.01])
def test_delta_is_positive(delta):
    """An endwall region of no thickness would hold no cells."""
    with pytest.raises(ValueError, match="delta"):
        EntropyGeneration(delta=delta)


#
# WHAT THE NUMBERS OBEY
#


@pytest.mark.parametrize("delta", [0.01, 0.025, 0.05])
def test_the_regions_add_up_to_the_row(gapped, delta):  # noqa: F811
    """Endwall, blade and freestream are the row's rise in mass-averaged
    entropy, which is the row's three bands in the budget, whatever the cells
    resolve."""
    config, result = gapped

    values = EntropyGeneration(delta=delta).evaluate(config, result)
    budget = LossBudget().evaluate(config, result)

    rows = sum(np.asarray(budget[name]) for name in BANDS)
    np.testing.assert_allclose(sum(values[name] for name in REGIONS), rows, rtol=1e-4)


def test_a_thick_endwall_takes_the_whole_row(gapped):  # noqa: F811
    """An endwall region thicker than the span holds every cell alongside the
    blade, and the blade layers and freestream are left none."""
    config, result = gapped

    values = EntropyGeneration(delta=100.0).evaluate(config, result)

    for name in ("Deta_blade", "Deta_free"):
        np.testing.assert_allclose(values[name], 0.0, atol=1e-12)


def test_blade_layers_are_only_on_the_blade(gapped):  # noqa: F811
    """Layers are counted only off a face that is a wall: none upstream or
    downstream of the blade, where the pitchwise faces are
    periodic, and none over the rotor's tip, where the gap is."""
    _, result = gapped
    block = result.grid.rows[1][0]
    blade = metric._blade_faces(block)

    mask = metric._blade_layers(block, 0.05 * 0.1)

    assert mask.any()
    assert not mask[~blade.any(axis=-1)].any()


def test_blade_layers_grow_with_delta(gapped):  # noqa: F811
    """A thicker region holds every cell of a thinner one, and more."""
    _, result = gapped
    block = result.grid.rows[0][0]

    thin, thick = (metric._blade_layers(block, d) for d in (0.002, 0.005))

    assert not (thin & ~thick).any()
    assert thick.sum() > thin.sum()


def test_the_strips_and_the_blade_make_the_block(gapped):  # noqa: F811
    """Upstream, alongside and downstream partition the cells, in streamwise
    order."""
    _, result = gapped
    block = result.grid.rows[0][0]

    up, down = metric._beyond_the_blade(block)

    along = ~up & ~down
    assert not (up & down).any()
    assert up.any() and down.any() and along.any()
    i = np.arange(up.shape[0])
    assert i[up[:, 0, 0]].max() < i[along[:, 0, 0]].min()
    assert i[along[:, 0, 0]].max() < i[down[:, 0, 0]].min()


def test_the_strips_do_not_depend_on_delta(gapped):  # noqa: F811
    """The strips are whole streamwise ranges at the blade's edges, endwalls
    and all, so their thickness parameter does not touch them."""
    config, result = gapped

    values = [
        EntropyGeneration(delta=delta).evaluate(config, result) for delta in (0.01, 0.05)
    ]

    for name in ("Deta_upstream", "Deta_downstream"):
        np.testing.assert_allclose(values[0][name], values[1][name], rtol=1e-12)


def test_only_an_h_mesh_is_measured(gapped):  # noqa: F811
    """A row of two blocks has no single grid index to find its regions by,
    and is refused rather than measured as something else."""
    config, result = gapped
    block = result.grid.rows[0][0]
    grid = types.SimpleNamespace(rows=[[block, block]])

    with pytest.raises(ValueError, match="H-mesh"):
        EntropyGeneration().evaluate(config, dataclasses.replace(result, grid=grid))


def test_the_rescale_does_not_depend_on_delta(gapped):  # noqa: F811
    """One factor per row, from all of the row's cells, wherever the regions
    are drawn."""
    config, result = gapped

    rec = [
        EntropyGeneration(delta=delta).evaluate(config, result)["rec_cells"]
        for delta in (0.01, 0.05)
    ]

    np.testing.assert_allclose(rec[0], rec[1], rtol=1e-12)


def test_the_cells_resolve_a_share_of_the_rise(solved):  # noqa: F811
    """On a marched field the cells account for a positive share of the entropy
    rise across the row, and not more than all of it; the rest is the nodal
    filter's, which no face carries. Only a share: this coarse cascade is
    marched briefly and resolves about half, where a converged sweep run
    resolves nine tenths."""
    config, result = solved

    values = EntropyGeneration().evaluate(config, result)

    assert 0.2 < values["rec_cells"][0] < 1.2


def test_conduction_is_reported_unscaled(gapped):  # noqa: F811
    """What conduction carries out of each wall region is a diagnostic of the
    cells, not a share of the rescaled split, and smaller than the region's
    generation."""
    config, result = gapped

    values = EntropyGeneration().evaluate(config, result)

    for wall in ("endwall", "blade"):
        assert np.all(
            np.abs(values[f"Deta_q_{wall}"]) < np.abs(values[f"Deta_{wall}"])
        ), wall


def test_the_entropy_datum_does_not_enter(gapped):  # noqa: F811
    """Cells that do not conserve mass would charge a shift of entropy datum
    to their imbalance; the form taken against each cell's own entropy does
    not."""
    _, result = gapped
    block = result.grid.rows[1][0]

    Sdot, _ = entropy.cell_generation(block)
    Sdot_shift, _ = entropy.cell_generation(
        _Shifted(block, np.asarray(block.s, np.float64) + 1000.0)
    )

    np.testing.assert_allclose(Sdot_shift, Sdot, rtol=1e-6, atol=1e-9 * np.abs(Sdot).max())


def test_uniform_entropy_convects_nothing(gapped):  # noqa: F811
    """With no entropy gradient the flow carries none out of any cell, so all
    a cell generates is what it conducts."""
    _, result = gapped
    block = result.grid.rows[0][0]
    uniform = _Shifted(block, np.full(block.shape, 7.0))

    Sdot, Sdot_q = entropy.cell_generation(uniform)

    np.testing.assert_allclose(Sdot, Sdot_q, rtol=0.0, atol=1e-12)


def test_a_2d_block_is_refused(gapped):  # noqa: F811
    """A cell is between eight nodes."""
    _, result = gapped
    block = result.grid.rows[0][0][:, :, 0]

    with pytest.raises(ValueError, match="3D"):
        entropy.cell_generation(block)


#
# WHAT IS KEPT
#


def test_values_survive_the_case_file(gapped, tmp_path):  # noqa: F811
    """Written as plain numbers and read back as the same, with the metric
    itself found again by its type name."""
    config, result = gapped
    config = dataclasses.replace(config, metrics=(EntropyGeneration(delta=0.03),))
    result = dataclasses.replace(result, metrics=metric.measure(config, result))

    assert set(result.metrics) == KEYS

    path = tmp_path / "case.yaml"
    case.write(path, config, result)
    config_back, read_back = case.read(path)

    assert config_back.metrics == (EntropyGeneration(delta=0.03),)
    for name, value in result.metrics.items():
        np.testing.assert_allclose(read_back.metrics[name], value)


def test_no_key_is_shared(gapped):  # noqa: F811
    """A sweep measures them all, and `measure` keeps only the last of two
    values written under one name."""
    config, result = gapped

    mine = set(EntropyGeneration().evaluate(config, result))
    for other in (
        LossBudget(),
        metric.LossBreakdown(),
        metric.SurfaceDissipation(),
        metric.DiffusionFactor(),
    ):
        assert not mine & set(other.evaluate(config, result)), type(other).__name__
