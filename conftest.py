"""Settings every test process needs before anything is imported.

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
