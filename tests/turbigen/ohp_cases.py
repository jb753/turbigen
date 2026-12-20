"""A small OHP case: two rows, the second with a gridded tip gap.

Cheap to design, and meshed only by tests that need a mesh with settings of
their own; what every OHP grid must be is checked of the regression cases in
``test_ohpmesh_quality.py``.
"""

from test_blade import ROUND, blade, build

MESH = {
    "type": "ohp",
    "dspf_mid": 0.1,
    "resolution_factor": 1.0,
    "tune": {"n_span_smooth": 9},
}
"""A coarse mesh, swept on few planes, made as the mesher makes it: at a
resolution factor of one, which every other factor is resampled from."""

TIP = 0.02
"""Clearance of the second row, as a fraction of span."""


def config():
    """Return two rows, the second with a gridded tip gap, meshed by OHP."""
    return build(
        blades=[
            blade(section={"thickness": ROUND}),
            blade(dchi_LE=2.0, section={"thickness": ROUND}, tip=TIP),
        ],
        mesh=MESH,
    )
