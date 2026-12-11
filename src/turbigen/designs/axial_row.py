"""One blade row of a repeating axial stage, compressor or turbine.

The row is set by the stage it belongs to, through the usual stage
coefficients at constant axial velocity and mean radius,

    phi = Vx / U,    psi = Delta ho / U^2,    Lam = Delta h_rotor / Delta h_stage,

with `psi` positive for a compressor and negative for a turbine. Euler's work
equation and the definition of reaction then fix the absolute swirl at rotor
inlet and exit,

    Vt_a / U = 1 - Lam - psi / 2,    Vt_b / U = 1 - Lam + psi / 2,

for either kind of machine. A repeating stage leaves as it entered, so the
rotor turns the flow from `Vt_a` to `Vt_b` and the stator from `Vt_b` back to
`Vt_a`, whichever of the two comes first in the stage.

Only the row asked for is built. A rotor rotates, so the spanwise design twists
its blades in the relative frame as a real rotor's are. A stator does not, but
its blade speed is still fixed by the blade Mach number, which is how the stage
coefficients are recovered from a stator alone.

The mean radius is held constant across the row. By default the axial velocity
is too, so at finite Mach number the span changes with density to conserve
mass. Setting :attr:`AxialRow.AVDR` instead fixes the axial velocity density
ratio, and with it the ratio of annulus areas: 1 gives the parallel endwalls of
a linear cascade, where the axial velocity changes with density. The swirl
velocities, and so `psi` and `Lam` as they are written above, are the same
either way; only the exit axial velocity, and so the exit flow angle, moves.
"""

from typing import ClassVar

import numpy as np

from turbigen.design import DesignError, MeanLineDesign


class AxialRow(MeanLineDesign):
    """One rotor or stator row of a repeating axial stage."""

    type: ClassVar[str] = "axial_row"
    n_row: ClassVar[int] = 1

    phi: float
    """Flow coefficient, axial velocity over blade speed [--]."""

    psi: float
    """Stage loading coefficient, stagnation enthalpy rise over blade speed
    squared [--]. Positive for a compressor, negative for a turbine."""

    Lam: float
    """Stage reaction, the rotor's share of the static enthalpy change [--]."""

    Ma_blade: float
    """Blade Mach number, mean blade speed over inlet stagnation sound speed
    [--]."""

    htr: float
    """Hub-to-tip ratio at the row inlet [--]."""

    rotor: bool
    """True for the rotor of the stage, False for the stator."""

    r_rms: float = 0.5
    """Mean radius, constant through the row [m]."""

    Ys: float = 0.0
    """Pseudo entropy loss coefficient at the row exit [--]."""

    Po1: float = 1e5
    """Inlet stagnation pressure, absolute frame [Pa]."""

    To1: float = 300.0
    """Inlet stagnation temperature, absolute frame [K]."""

    AVDR: float | None = None
    """Axial velocity density ratio, ``rho2 Vx2 / (rho1 Vx1)``, which is the
    inlet over exit annulus area [--]. None to hold the axial velocity
    constant instead; 1 for parallel endwalls."""

    MAX_ITER_AVDR: ClassVar[int] = 100
    """Fixed-point iterations allowed to find the exit density at a set AVDR."""

    #
    # SHARED DEFINITIONS
    #

    @staticmethod
    def entropy_rise(Ys, ao1, To1):
        """Entropy rise implied by a pseudo loss coefficient."""
        return Ys * (0.5 * ao1**2) / To1

    @staticmethod
    def swirl_ratios(psi, Lam):
        """Absolute swirl over blade speed at rotor inlet and exit."""
        return np.array([1.0 - Lam - 0.5 * psi, 1.0 - Lam + 0.5 * psi])

    def blade_speed(self, ml):
        """Mean blade speed of the stage this row belongs to [m/s].

        A rotor carries it. A stator does not, so it is taken from the blade
        Mach number, the one design variable a stator cannot report.
        """
        if self.rotor:
            return float(ml.inlet.Omega * ml.inlet.r)
        return self.Ma_blade * float(ml.inlet.ao)

    #
    # DESIGN
    #

    def forward(self, fluid):
        if not self.phi > 0.0:
            raise DesignError(f"Mean-line type {self.type!r}: phi={self.phi} <= 0.")
        if not 0.0 < self.htr < 1.0:
            raise DesignError(
                f"Mean-line type {self.type!r}: htr={self.htr} not in (0, 1)."
            )

        ml = self.allocate(fluid)
        flat = ml.flat

        rhoo1, uo1 = fluid.set_P_T(self.Po1, self.To1)
        ao1 = fluid.get_a(rhoo1, uo1)
        s1 = fluid.get_s(rhoo1, uo1)
        ho1 = fluid.get_h(rhoo1, uo1)

        U = self.Ma_blade * ao1
        Vx1 = self.phi * U
        Vt_a, Vt_b = self.swirl_ratios(self.psi, self.Lam) * U
        if self.rotor:
            Vt = np.array([Vt_a, Vt_b])
            ho = np.array([ho1, ho1 + self.psi * U**2])
        else:
            Vt = np.array([Vt_b, Vt_a])
            ho = np.array([ho1, ho1])
        s = s1 + np.array([0.0, self.entropy_rise(self.Ys, ao1, self.To1)])
        Vx = np.array([Vx1, Vx1])
        self._set_static(flat, ho, s, Vx, Vt)

        if self.AVDR is not None:
            # The exit density depends on the exit axial velocity, which the
            # AVDR sets from that density: iterate to a fixed point. Subsonic
            # it converges quickly; one that does not is a row choking.
            for _ in range(self.MAX_ITER_AVDR):
                rho = flat.rho
                Vx2 = self.AVDR * rho[0] * Vx1 / rho[1]
                if abs(Vx2 - Vx[1]) <= 1e-9 * Vx1:
                    break
                Vx = np.array([Vx1, Vx2])
                self._set_static(flat, ho, s, Vx, Vt)
            else:
                raise DesignError(
                    f"Mean-line type {self.type!r}: no exit state at "
                    f"AVDR={self.AVDR} and Ma_blade={self.Ma_blade}; the row is choked."
                )

        flat.set_Vx(Vx)
        flat.set_Vr(0.0)
        flat.set_Vt(Vt)
        ml.set_r(self.r_rms)

        # Inlet area from the hub-to-tip ratio, outlet area from mass
        A1 = 2.0 * np.pi * self.r_rms**2 * (1.0 - self.htr**2) / (1.0 + self.htr**2)
        rhoVx = flat.rho * Vx
        flat.set_Am(A1 * rhoVx[0] / rhoVx)

        ml.set_Omega(U / self.r_rms if self.rotor else 0.0)
        return ml

    def _set_static(self, flat, ho, s, Vx, Vt):
        """Set the static state from stagnation enthalpy and velocities."""
        h = ho - 0.5 * (Vx**2 + Vt**2)
        if np.any(h <= 0.0):
            raise DesignError(
                f"Mean-line type {self.type!r}: no static enthalpy left at "
                f"Ma_blade={self.Ma_blade}; reduce the blade Mach number."
            )
        flat.set_h_s(h, s)

    def backward(self, ml):
        inlet, outlet = ml.inlet, ml.outlet
        U = self.blade_speed(ml)
        Vt = ml.flat.Vt
        Vt_a, Vt_b = (Vt[0], Vt[1]) if self.rotor else (Vt[1], Vt[0])
        V_rel = ml.flat.V_rel
        return {
            # Design variables
            "phi": float(inlet.Vx) / U,
            # Euler's work equation, which a stator's swirl change mirrors
            "psi": (Vt_b - Vt_a) / U,
            "Lam": 1.0 - 0.5 * (Vt_a + Vt_b) / U,
            "Ma_blade": U / float(inlet.ao),
            "htr": inlet.htr,
            "rotor": bool(np.any(ml.flat.Omega != 0.0)),
            "r_rms": inlet.r,
            "Ys": (outlet.s - inlet.s) * inlet.To / (0.5 * inlet.ao**2),
            "Po1": inlet.Po,
            "To1": inlet.To,
            # Not a variable of a design that holds the axial velocity instead
            "AVDR": None
            if self.AVDR is None
            else float(outlet.rho * outlet.Vx / (inlet.rho * inlet.Vx)),
            # Diagnostics, in the frame of the row
            "Alpha_rel": ml.flat.Alpha_rel,
            "Ma_rel": ml.flat.Ma_rel,
            "DH": V_rel[1] / V_rel[0],
            "htr2": outlet.htr,
        }
