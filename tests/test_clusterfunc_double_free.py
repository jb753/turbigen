"""Tests of double-sided clustering with a free number of points."""

import numpy as np
import pytest

import turbigen.mesh._clusterfunc.double as double
from turbigen.mesh._clusterfunc.exceptions import ClusteringException
from turbigen.mesh._ohp.plane import _double


@pytest.fixture
def counts(monkeypatch):
    """The numbers of points tried, as they are."""
    tried = []
    fixed = double._unit_fixed

    def record(dx0, dx1, N, rtol=1e-2):
        tried.append(N)
        return fixed(dx0, dx1, N, rtol)

    monkeypatch.setattr(double, "_unit_fixed", record)
    return tried


def test_stops_once_there_are_too_many_cells_for_the_interval(counts):
    """Eight cells from 0.2 at both ends, shrinking by 1.2, fill more than one."""
    with pytest.raises(ClusteringException, match="Could not double cluster"):
        double.free(0.2, 0.2, 0.25, 1.2, mult=8)
    assert len(counts) <= 1


def test_the_same_interval_is_filled_by_a_count_that_is_no_multiple():
    x = double.free(0.2, 0.2, 0.25, 1.2, mult=1)
    assert len(x) < 9
    np.testing.assert_allclose(np.diff(x)[[0, -1]], 0.2, rtol=1e-2)


@pytest.mark.parametrize("ends", [(0.2, 0.2), (0.1, 0.01), (0.001, 0.3)])
def test_least_length_is_that_of_the_shortest_cells_and_grows_with_them(ends):
    ER = 1.2
    length = [double._least_length(*ends, ER, n) for n in range(2, 60)]
    assert (np.diff(length) > 0.0).all()
    # Cells made by hand: as short as each neighbour, and the far end, allow
    n = 12
    cells = np.zeros(n)
    cells[[0, -1]] = ends
    for _ in range(n):
        cells[1:] = np.maximum(cells[1:], cells[:-1] / ER)
        cells[:-1] = np.maximum(cells[:-1], cells[1:] / ER)
    np.testing.assert_allclose(double._least_length(*ends, ER, n), cells.sum())


@pytest.mark.parametrize("ends, N", [((0.45, 0.6), 17), ((0.3, 0.9), 5), ((0.1, 0.2), 3)])
def test_fixed_refuses_end_spacings_it_cannot_meet(ends, N):
    """Rather than return points at other spacings: end cells that overfill the
    interval, or two cells that would have to fill it alone."""
    with pytest.raises(ClusteringException, match="end spacings"):
        double.fixed(*ends, N)


def test_a_failure_to_cluster_is_an_ordinary_exception():
    """So that a handler for any failure of a run catches it."""
    assert issubclass(ClusteringException, Exception)


@pytest.mark.parametrize("ends", [(0.3, 0.8), (0.058, 0.987)])
def test_a_passage_too_short_for_its_end_cells_is_two_in_proportion(ends):
    """The O-H mesher's last resort, where no count meets both spacings."""
    x = _double(*ends, 1.0, 1.2)
    assert len(x) == 3
    np.testing.assert_allclose(np.diff(x), np.array(ends) / sum(ends))
