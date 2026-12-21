"""Tests of double-sided clustering with a free number of points."""

import numpy as np
import pytest

import turbigen.mesh._clusterfunc.double as double
from turbigen.mesh._clusterfunc.exceptions import ClusteringException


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
