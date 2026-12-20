"""Mean-line designs shipped with turbigen.

Importing this package registers them. Registration happens by defining the
class, so this file exists to make that explicit rather than leaving it to
whichever module happens to be imported first.
"""

from turbigen.designs.axial_compressor import AxialCompressor
from turbigen.designs.axial_turbine import AxialTurbine
from turbigen.designs.radial_compressor import RadialCompressor
from turbigen.designs.radial_turbine import RadialTurbine
from turbigen.designs.axial_row import AxialRow

__all__ = [
    "AxialCompressor",
    "AxialTurbine",
    "RadialCompressor",
    "RadialTurbine",
    "AxialRow",
]
