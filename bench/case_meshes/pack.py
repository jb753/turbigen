"""Pack the mesh of a grid into a file :func:`ember.cases._read_mesh` reads."""

import json

import numpy as np

STEP = 2.0**-24
"""Steps coordinates are rounded to, in metres and radians: the spacing of single
precision numbers just under one."""


def pack(grid, path, plane=False):
    """Write the nodes and patches of `grid` to `path`.

    Coordinates are whole numbers of :data:`STEP`, differenced twice along each axis
    and split into bytes, which compress to a third of the single precision numbers.
    With `plane`, only `x` and `r theta` at mid-span are kept.
    """
    arrays, blocks = {}, []
    for n, b in enumerate(grid):
        xrt = np.asarray(b.xrt, dtype=float)
        if plane:
            j = b.shape[1] // 2
            xrt = np.stack((xrt[:, j, :, 0], (xrt[..., 1] * xrt[..., 2])[:, j]), -1)
        q = np.round(xrt / STEP).astype(np.int64)
        for axis in range(q.ndim - 1):
            for _ in range(2):
                q = np.diff(q, axis=axis, prepend=0)
        q = q.astype("<i4")
        arrays[f"block{n}"] = np.moveaxis(q[..., None].view(np.uint8), -1, 0)
        patches = [
            (type(p).__name__, p.label, np.asarray(p._ijk_lim).tolist())
            for p in b.patches
        ]
        blocks.append({"label": b.label, "Nb": int(b.Nb), "patches": patches})
    meta = json.dumps({"step": STEP, "blocks": blocks})
    np.savez_compressed(path, meta=np.array(meta), **arrays)
