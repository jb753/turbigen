"""Fixtures shared by the turbigen tests."""

import os
from pathlib import Path

import numpy as np
import pytest

SNAPSHOTS = Path(__file__).parents[1] / "data" / "snapshots"
"""Where stored outputs are kept, one ``.npz`` file per snapshot."""

UPDATE_SNAPSHOTS = os.environ.get("TURBIGEN_UPDATE_SNAPSHOTS") == "1"
"""Set ``TURBIGEN_UPDATE_SNAPSHOTS=1`` to overwrite the stored outputs with the
current ones, after a deliberate change in behaviour."""


@pytest.fixture
def snapshot():
    """Return a function that loads the stored arrays of a named snapshot.

    Called as ``snapshot(name, **arrays)`` with the arrays as computed now, and
    returns the stored ones under the same keys. With
    :data:`UPDATE_SNAPSHOTS` set, the computed arrays are written first, so
    the comparison that follows passes trivially.
    """

    def load(name, **arrays):
        path = SNAPSHOTS / f"{name}.npz"
        if UPDATE_SNAPSHOTS:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **arrays)
        with np.load(path) as stored:
            assert set(stored.files) == set(arrays), f"keys differ from {path}"
            return {key: stored[key] for key in stored.files}

    return load


@pytest.fixture(scope="session")
def build_once(tmp_path_factory):
    """Return a function that builds a grid once per run, for every worker.

    Called as ``build_once(name, make)``. A session fixture alone is once per
    process, and each pytest-xdist worker is its own process, so a mesh that
    tests in several workers share would be built in each of them. Instead the
    first worker to want it builds it, under a lock in the directory every
    worker shares, and writes it there; the rest read the file. Each worker
    then holds its one copy, so a test that changes the grid takes a copy.
    """
    from ember.grid import Grid
    from filelock import FileLock

    root = tmp_path_factory.getbasetemp()
    if os.environ.get("PYTEST_XDIST_WORKER"):
        root = root.parent
    held = {}

    def get(name, make):
        if name not in held:
            path = root / f"{name}.emb"
            with FileLock(f"{path}.lock"):
                if path.is_file():
                    held[name] = Grid.read_emb(path)
                else:
                    held[name] = make()
                    held[name].write_emb(str(path))
        return held[name]

    return get


@pytest.fixture(scope="session")
def ohp_case(build_once):
    """The shared OHP case, :func:`ohp_cases.config`: its config, its
    machine, and its grid, built once per run."""
    import ohp_cases

    config = ohp_cases.config()
    machine = config.design()
    grid = build_once("ohp_case", lambda: config.mesh.mesh(machine))
    return config, machine, grid


@pytest.fixture(scope="session")
def ohp_guessed(ohp_case):
    """The shared OHP case with a flow in it: a copy of its grid given its
    boundary conditions and the meridional guess, as a run prepares one."""
    from turbigen import bconds, guess

    config, machine, grid = ohp_case
    grid = grid.copy()
    bconds.apply(grid, machine)
    guess.apply(grid, machine)
    return config, machine, grid
