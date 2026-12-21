"""Settings every test process needs before anything is imported, and the order the
tests are dealt to the workers in.

One thread per worker. The suite runs one pytest-xdist worker per core, and
OpenBLAS and OpenMP each default to a thread per core as well, so left alone a
32-core machine runs a thousand threads on 32 cores: the OHP meshes, whose
sparse solves go through BLAS, took seven times longer in the suite than run
alone. Set here, at the root, because the libraries read these when they load,
and this is loaded before any test module imports them. A value already in the
environment is kept, so a run can still ask for more.
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")


def pytest_collection_modifyitems(config, items):
    """Start each test marked ``slow`` on a worker of its own.

    With ``--dist worksteal`` each worker is first dealt a run of the tests in
    collection order, as many as the tests over the workers, and steals from
    others only once its own run is done. The slow tests sit together, as the
    hard cases of one module do, so they fell to one worker's run, began half
    a minute in and queued behind one another: the run ended when the last of
    them did. Moved each to the head of a different worker's run, they start at
    once, side by side; every other test keeps its place, so tests that share a
    module-scoped fixture stay on one worker. Only a test that shares no such
    fixture should be marked. Workers set ``PYTEST_XDIST_WORKER_COUNT``, and
    every worker must order its collection alike, which this does.
    """
    n_worker = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "0"))
    if n_worker < 2:
        return
    slow = [item for item in items if item.get_closest_marker("slow")]
    if not slow:
        return
    rest = [item for item in items if not item.get_closest_marker("slow")]
    run = len(items) // n_worker
    for i, item in enumerate(slow):
        rest.insert(min((i % n_worker) * run + i // n_worker, len(rest)), item)
    items[:] = rest
