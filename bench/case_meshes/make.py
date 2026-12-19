"""Mesh the cascade and the stage of :mod:`ember.cases`, and pack them for ember.

Run with the files of blade coordinates, in pairs of columns of `r theta` and `x` in
millimetres for each section, and the folder to write to::

    uv run python bench/case_meshes/make.py ls89.csv lisa.csv ../ember/src/ember/_cases
"""

import sys
from pathlib import Path

import numpy as np
from pack import pack
from points import Blade, Machine, read_loops
from turbigen.mesh import WallSpacing
from turbigen.ohpmesh import OHPassage


def plate(chord, Re, yplus):
    """First cell off a flat plate by a one-seventh power law of friction. It comes
    out at a quarter to a half of `yplus` on these blades."""
    return yplus * chord / (Re * np.sqrt(0.013 * Re ** (-1.0 / 7.0)))


def cascade(path):
    """The LS-89 vane as a thin sector at large radius."""
    chord = 0.067647
    pitch = 0.85 * chord
    n_blade = int(np.ceil(2.0 * np.pi * 11.5 / pitch))
    r = n_blade * pitch / (2.0 * np.pi)
    blade = Blade(read_loops(path), [0.0], 2e-6)
    machine = Machine([blade], [n_blade], [0.0], r, r + 0.15 * chord, 1.0, 1.5)
    mesher = OHPassage(inviscid_endwalls=True, dspf_mid=0.125, resolution_factor=0.5)
    d = plate(chord, 1e6, 60.0)
    return mesher.forward(machine, WallSpacing(np.array([d]), 0.01, 0.01))


def stage(path):
    """The three rows of the LISA turbine, with a tip gap of 0.7 mm."""
    loops = read_loops(path)
    radii = np.array([[330.0, 366.67, 400.0], [330.0, 365.0, 400.0]])[[0, 1, 1]] * 1e-3
    blades = [Blade(loops[3 * i : 3 * i + 3], radii[i], 5e-6) for i in range(3)]
    machine = Machine(blades, [36, 54, 36], [0.0, 0.7e-3, 0.0], 0.33, 0.40, 1.5, 0.75)
    chord_Re = ((0.0717, 7.1e5), (0.0597, 3.8e5), (0.0850, 5.1e5))
    d = np.array([plate(chord, Re, 40.0) for chord, Re in chord_Re])
    mesher = OHPassage(resolution_factor=0.5, njtip_min=17)
    return mesher.forward(machine, WallSpacing(d, d.mean(), d.mean()))


if __name__ == "__main__":
    out = Path(sys.argv[3])
    pack(cascade(sys.argv[1]), out / "cascade.npz", plane=True)
    pack(stage(sys.argv[2]), out / "stage.npz")
