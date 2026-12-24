"""An annulus with a spinner: the hub rises from a thin sting at the inlet.

The hub and casing pass through the mean line's radii at every blade edge, on
one smooth curve each. Ahead of the rotor the hub falls away to a small radius,
as a spinner does, and stops short of the axis on a cylindrical sting, where a
structured mesh of the passage would collapse to a point.
"""

from typing import ClassVar

import numpy as np
from scipy.interpolate import CubicSpline

from turbigen.annulus import Annulus, AnnulusDesign


class SpinnerAnnulus(AnnulusDesign):
    """Smooth hub and casing lines through every blade edge, from a spinner."""

    type: ClassVar[str] = "spinner"

    x_row: tuple[float, ...]
    """Axial length of each row, over the first row's inlet tip radius [--]."""

    x_gap: tuple[float, ...]
    """Axial length of each gap, the inlet and outlet ducts included, over the
    same [--]."""

    r_spinner: float = 0.1
    """Hub radius at the inlet, over the same [--]."""

    def __post_init__(self):
        if len(self.x_gap) != len(self.x_row) + 1:
            raise ValueError(
                f"x_gap needs one more value than x_row, got {len(self.x_gap)} "
                f"and {len(self.x_row)}."
            )
        if min(*self.x_row, *self.x_gap, self.r_spinner) <= 0.0:
            raise ValueError("x_row, x_gap and r_spinner must be positive.")

    def design(self, mean_line):
        flat = mean_line.flat
        n_row = len(self.x_row)
        if flat.r.size != 2 * n_row:
            raise ValueError(
                f"x_row has {n_row} rows, but the mean line has {flat.r.size // 2}."
            )
        r_hub = np.asarray(flat.r_hub, dtype=float)
        r_cas = np.asarray(flat.r_cas, dtype=float)
        r_tip = r_cas[0]

        # Lengths alternate gap and row; the origin is the first leading edge
        L = np.empty(2 * n_row + 1)
        L[::2], L[1::2] = self.x_gap, self.x_row
        x = np.concatenate(([0.0], np.cumsum(L))) * r_tip
        x -= x[1]

        # The ducts end parallel to the axis: at the spinner's radius ahead,
        # and at the last row's behind
        r_hub = np.concatenate(([self.r_spinner * r_tip], r_hub, r_hub[-1:]))
        r_cas = np.concatenate((r_cas[:1], r_cas, r_cas[-1:]))

        # Stations are normal to the axis, so x is common to hub and casing
        # and serves as the curves' parameter
        curves = CubicSpline(
            x, np.stack((x, r_hub, x, r_cas)), axis=1, bc_type=self._ends()
        )
        return Annulus(x, np.arange(x.size, dtype=float), curves, curves, 0.0, n_row)

    @staticmethod
    def _ends():
        """End slopes of ``(x_hub, r_hub, x_cas, r_cas)``: along the axis."""
        slope = np.array([1.0, 0.0, 1.0, 0.0])
        return ((1, slope), (1, slope))
