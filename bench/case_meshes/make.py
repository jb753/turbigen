"""Mesh the LISA turbine, for the stage example of ember's documentation.

Run with the file of blade coordinates, in pairs of columns of `r theta` and `x` in
millimetres for each section, and the folder to write to::

    uv run python bench/case_meshes/make.py lisa.csv ../ember-cfd-cases

Then put the hashes of the new files in ``ember.cases``.
"""

import sys
from pathlib import Path

import numpy as np
from points import Blade, Machine, read_loops
from turbigen.mesh import WallSpacing
from turbigen.mesh._ohp.passage import OHPassage


def plate(chord, Re, yplus):
    """First cell off a flat plate by a one-seventh power law of friction. It comes
    out higher on the solution, by about three on a mesh not yet halved."""
    return yplus * chord / (Re * np.sqrt(0.013 * Re ** (-1.0 / 7.0)))


def stage(path):
    """The three rows of the LISA turbine, with a tip gap of 0.7 mm."""
    loops = read_loops(path)
    radii = np.array([[330.0, 366.67, 400.0], [330.0, 365.0, 400.0]])[[0, 1, 1]] * 1e-3
    blades = [Blade(loops[3 * i : 3 * i + 3], radii[i], 5e-6) for i in range(3)]
    machine = Machine(blades, [36, 54, 36], [0.0, 0.7e-3, 0.0], 0.33, 0.40, 1.5, 0.75)
    chord_Re = ((0.0717, 7.1e5), (0.0597, 3.8e5), (0.0850, 5.1e5))
    # For about 30 on the solution, from what it was at 40 all round, 101, 145 and 123 on
    # the blades and 110 on the hub; the casing, which the tip gap sets, was 35 then
    d = np.array([plate(c, Re, y) for (c, Re), y in zip(chord_Re, (12.0, 8.3, 9.8))])
    d_wall = float(np.mean([plate(c, Re, 40.0) for c, Re in chord_Re]))
    mesher = OHPassage(resolution_factor=0.5, njtip_min=17)
    return mesher.forward(machine, WallSpacing(d, 0.27 * d_wall, d_wall))


if __name__ == "__main__":
    out = Path(sys.argv[2])
    stage(sys.argv[1]).write_plot3d(out / "lisa.p3d", out / "lisa.fvbnd", binary=True)
