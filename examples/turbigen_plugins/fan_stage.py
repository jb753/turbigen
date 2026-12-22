r"""A low-speed fan stage: a rotor and an outlet guide vane in a shaped duct.

A fan has a low hub-to-tip ratio, so its hub radius grows by a large fraction
through the stage and no radius is common to every station. The duct is given
instead, as the hub and casing radii at each blade edge, and the axial velocity
follows from continuity.

The duty is stated at the rotor tip, where the blade speed is highest. With no
swirl at inlet, the tip relative Mach number and flow coefficient fix the inlet
velocity and shaft speed; the loading then gives the work and, by the Euler
work equation, the swirl behind the rotor. The angular momentum is carried to
the guide vane unchanged, and the guide vane removes it.
"""

from typing import ClassVar

import ember.set_iterative
import numpy as np

from turbigen.design import DesignError, MeanLineDesign

MAX_ITER = 200
"""Fixed-point iterations allowed to find the axial velocities."""


class FanStage(MeanLineDesign):
    """A fan rotor and outlet guide vane, axial at inlet and outlet."""

    type: ClassVar[str] = "fan_stage"
    n_row: ClassVar[int] = 2

    Ma1_rel_tip: float
    """Relative Mach number at the rotor inlet tip [--]."""

    phi1_tip: float
    """Rotor inlet axial velocity over tip speed [--]."""

    psi_tip: float
    """Stagnation enthalpy rise over tip speed squared [--]."""

    r_tip: float
    """Casing radius at rotor inlet [m]."""

    r_hub: tuple[float, ...]
    """Hub radius at rotor inlet and outlet and vane inlet and outlet, over
    `r_tip` [--]."""

    r_cas: tuple[float, ...]
    """Casing radius at the same four stations, over `r_tip` [--]."""

    Ys: tuple[float, ...]
    """Pseudo entropy loss coefficient at each row exit [--]."""

    Po1: float = 101325.0
    """Inlet stagnation pressure [Pa]."""

    To1: float = 288.15
    """Inlet stagnation temperature [K]."""

    def _check(self):
        for name, n in dict(r_hub=4, r_cas=4, Ys=2).items():
            if len(getattr(self, name)) != n:
                raise DesignError(f"{self.type}: {name} needs {n} values.")
        if not np.all(np.less(self.r_hub, self.r_cas)):
            raise DesignError(f"{self.type}: r_hub must be less than r_cas.")

    def forward(self, fluid):
        self._check()
        ml = self.allocate(fluid)
        inlet, flat = ml.inlet, ml.flat

        # Duct geometry, every station taken as axial
        r_hub = np.array(self.r_hub) * self.r_tip
        r_cas = np.array(self.r_cas) * self.r_tip
        r_rms = np.sqrt(0.5 * (r_hub**2 + r_cas**2))
        A = np.pi * (r_cas**2 - r_hub**2)
        flat.set_r(r_rms)
        flat.set_Am(A)

        # Inlet stagnation state, on a scratch station
        stag = inlet.empty()
        stag.set_P_T(self.Po1, self.To1)
        ho1, s1, ao1 = stag.h, stag.s, stag.a

        # The tip triangle gives the absolute Mach number, so the inlet state
        Ma1 = self.Ma1_rel_tip * self.phi1_tip / np.hypot(self.phi1_tip, 1.0)
        ember.set_iterative.set_ho_s_Ma_Alpha_Beta(inlet, ho1, s1, Ma1, 0.0, 0.0)
        Vx1 = float(np.squeeze(inlet.V))
        mdot = float(np.squeeze(inlet.rho)) * Vx1 * A[0]
        U_tip = Vx1 / self.phi1_tip
        Omega = U_tip / r_cas[0]

        # Euler work, then angular momentum conserved to the vane
        Dho = self.psi_tip * U_tip**2
        rVt = np.array([0.0, 1.0, 1.0, 0.0]) * Dho / Omega
        Vt = rVt / r_rms
        ho = ho1 + np.array([0.0, 1.0, 1.0, 1.0]) * Dho
        ds = np.array(self.Ys) * 0.5 * ao1**2 / self.To1
        s = s1 + np.array([0.0, ds[0], ds[0], ds[1]])

        # The density depends on the axial velocity that continuity sets from
        # it: iterate to a fixed point, which exists while the flow is subsonic
        Vx = np.full(4, Vx1)
        for _ in range(MAX_ITER):
            h = ho - 0.5 * (Vx**2 + Vt**2)
            if np.any(h <= 0.0):
                raise DesignError(f"{self.type}: the duct is choked.")
            flat.set_h_s(h, s)
            Vx_new = mdot / flat.rho / A
            if np.max(np.abs(Vx_new - Vx)) < 1e-6 * Vx1:
                break
            Vx = Vx_new
        else:
            raise DesignError(f"{self.type}: the duct is choked.")

        flat.set_Vx(Vx)
        flat.set_Vr(0.0)
        flat.set_Vt(Vt)
        ml.set_Omega([Omega, 0.0])
        return ml

    def backward(self, ml):
        flat, inlet = ml.flat, ml.inlet
        r_tip = float(inlet.r_cas)
        U_tip = float(inlet.Omega) * r_tip
        r_hub, r_cas = np.asarray(flat.r_hub), np.asarray(flat.r_cas)
        Vx, V_rel, a = flat.Vx, flat.V_rel, float(inlet.a)
        return {
            # Design variables
            "Ma1_rel_tip": np.hypot(Vx[0], U_tip - flat.Vt[0] * flat.r[0] / r_tip) / a,
            "phi1_tip": Vx[0] / U_tip,
            "psi_tip": (ml.outlet.ho - inlet.ho) / U_tip**2,
            "r_tip": r_tip,
            "r_hub": r_hub / r_tip,
            "r_cas": r_cas / r_tip,
            "Ys": (ml[1].s - inlet.s) * inlet.To / (0.5 * inlet.ao**2),
            "Po1": inlet.Po,
            "To1": inlet.To,
            # Diagnostics
            "mdot": inlet.mdot,
            "rpm": float(inlet.Omega) * 30.0 / np.pi,
            "PR_tt": ml.outlet.Po / inlet.Po,
            "eta_tt": ml.eta_tt,
            "DH_rotor": V_rel[1] / V_rel[0],
            "DH_vane": V_rel[3] / V_rel[2],
            "Alpha2": flat.Alpha[1],
            "Alpha4": flat.Alpha[3],
        }
