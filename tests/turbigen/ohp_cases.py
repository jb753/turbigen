"""The OHP mesh case several test modules share.

Meshing it is the slowest thing many of them do, so it is built once per run,
by the ``ohp_case`` fixture in ``conftest.py``, and read by every worker that
wants it.
"""

from test_blade import ROUND, blade, build

MESH = {
    "type": "ohp",
    "dspf_mid": 0.1,
    "resolution_factor": 1.0,
    "tune": {"n_span_smooth": 4},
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
