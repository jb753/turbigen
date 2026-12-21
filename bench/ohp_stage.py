"""A repeating axial stage, both its rows, for the mesh benches.

The rows of :class:`~turbigen.designs.axial_row.AxialRow` one after the other, by
the same coefficients: rotor then stator for a compressor, `psi` above zero, and
stator then rotor for a turbine. Importing this makes the type `axial_stage` known.
"""

from typing import ClassVar

import numpy as np

from turbigen.design import DesignError
from turbigen.designs.axial_row import AxialRow


class AxialStage(AxialRow):
    """Both rows of a repeating axial stage."""

    type: ClassVar[str] = "axial_stage"
    n_row: ClassVar[int] = 2

    rotor: bool = True
    """Not used: which row turns follows from the sign of `psi`."""

    def forward(self, fluid):
        if not self.phi > 0.0 or not 0.0 < self.htr < 1.0 or self.psi == 0.0:
            raise DesignError("A stage needs phi > 0, 0 < htr < 1 and psi not 0.")
        ml = self.allocate(fluid)
        flat = ml.flat
        rhoo1, uo1 = fluid.set_P_T(self.Po1, self.To1)
        ao1 = fluid.get_a(rhoo1, uo1)
        ho1 = fluid.get_h(rhoo1, uo1)
        U = self.Ma_blade * ao1
        Vt_a, Vt_b = self.swirl_ratios(self.psi, self.Lam) * U
        work = self.psi * U**2
        if self.psi > 0.0:
            Vt, done, Omega = [Vt_a, Vt_b, Vt_b, Vt_a], [0, 1, 1, 1], [1.0, 0.0]
        else:
            Vt, done, Omega = [Vt_b, Vt_a, Vt_a, Vt_b], [0, 0, 0, 1], [0.0, 1.0]
        Vt, Vx = np.array(Vt), np.full(4, self.phi * U)
        s = np.full(4, fluid.get_s(rhoo1, uo1))
        self._set_static(flat, ho1 + work * np.array(done), s, Vx, Vt)
        flat.set_Vx(Vx)
        flat.set_Vr(0.0)
        flat.set_Vt(Vt)
        ml.set_r(self.r_rms)
        A1 = 2.0 * np.pi * self.r_rms**2 * (1.0 - self.htr**2) / (1.0 + self.htr**2)
        rhoVx = flat.rho * Vx
        flat.set_Am(A1 * rhoVx[0] / rhoVx)
        ml.set_Omega(np.array(Omega) * U / self.r_rms)
        return ml

    def backward(self, ml):
        Vt, U = ml.flat.Vt, float(np.max(ml.flat.U))
        turbine = ml.flat.U[0] == 0.0
        Vt_a, Vt_b = (Vt[1], Vt[0]) if turbine else (Vt[0], Vt[1])
        return {
            "phi": float(ml.inlet.Vx) / U,
            "psi": (Vt_b - Vt_a) / U,
            "Lam": 1.0 - 0.5 * (Vt_a + Vt_b) / U,
            "Ma_blade": U / float(ml.inlet.ao),
            "htr": ml.inlet.htr,
            "rotor": self.rotor,
            "r_rms": ml.inlet.r,
            "Ys": 0.0,
            "Po1": ml.inlet.Po,
            "To1": ml.inlet.To,
            "AVDR": None,
        }
