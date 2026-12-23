"""An axial turbine stage: a stator row followed by a rotor row."""

from typing import ClassVar

import numpy as np

from turbigen.design import DesignError, MeanLineDesign

N_GUESS = 30
"""Passes closing the blade-speed guess against the loading it has to deliver.

Cheap arithmetic on four numbers, and the map is relaxed rather than tight, so
this is set by what converges across the whole design space rather than by
what any one case needs.
"""

VT1_FRACTION = 0.05
"""Fraction of the guessed blade speed to start the inlet swirl at.

Any value off zero conditions the Jacobian equally well --- 1%, 5% and 10%
all give a condition number near 6.7, against 2.5e+06 at exactly zero --- so
this is a guess rather than a tuned constant. Five percent is small enough to
be a fair guess at an axial inlet and large enough to be nowhere near zero.
"""


class AxialTurbine(MeanLineDesign):
    """An axial turbine stage."""

    type: ClassVar[str] = "axial_turbine"
    n_row: ClassVar[int] = 2

    psi: float
    """Stage loading coefficient [--]."""

    phi2: float
    """Flow coefficient at rotor inlet [--]."""

    Ma2: float
    """Stator exit Mach number [--]."""

    fac_Ma3_rel: float
    """Rotor exit relative Mach number, as a multiple of ``Ma2:`` [--]."""

    mdot: float
    """Mass flow rate [kg/s]."""

    Ys: tuple[float, ...]
    """Pseudo entropy loss coefficient at each row exit [--]."""

    r_rms: float
    """Mean radius, constant through the stage [m]."""

    dzeta: float = 0.0
    """Axial velocity change through the stage, relative to rotor inlet [--].

    Applied symmetrically about the rotor inlet: ``Vx1 = (1 - dzeta) Vx2`` and
    ``Vx3 = (1 + dzeta) Vx2``, so positive accelerates the flow. One knob
    rather than an inlet and an outlet ratio, because a box over two
    independent ratios is mostly lopsided stages. Relative to `Vx2` rather
    than the blade speed so that the same `dzeta` is the same shape of stage
    at any `phi2`.
    """

    Po1: float = 1e5
    """Inlet stagnation pressure [Pa]."""

    To1: float = 300.0
    """Inlet stagnation temperature [K]."""

    Ma1_max: float = 1.0
    """Largest acceptable stage inlet Mach number [--].

    The inlet Mach number is an outcome of the design rather than something
    asked for, so this is the limit it is checked against once the stage has
    converged, not a target solved for.
    """

    Ma3_rel_max: float = 1.0
    """Largest acceptable rotor exit relative Mach number [--].

    Read the same way :attr:`Ma1_max` is: `fac_Ma3_rel` sets the *ratio*
    ``Ma3_rel / Ma2`` as a target the solve hits, but nothing declares what the
    resulting absolute `Ma3_rel` is allowed to reach, so this checks the
    outcome once the stage has converged rather than asking for it directly.
    """

    #
    # SHARED DEFINITIONS
    #

    @staticmethod
    def entropy_rise(Ys, ao1, To1):
        """Entropy rise at each row exit from the pseudo loss coefficients.

        The inverse of :meth:`loss_coefficient`.
        """
        return np.asarray(Ys, dtype=float) * (0.5 * ao1**2) / To1

    def loss_coefficient(self, ml):
        """Pseudo entropy loss coefficient at each row exit.

        Non-dimensionalised on inlet stagnation conditions. The inverse of
        :meth:`entropy_rise`.
        """
        inlet = ml.inlet
        # ml[1] is the outlet station of every row
        return (ml[1].s - inlet.s) * inlet.To / (0.5 * inlet.ao**2)

    def blade_speed(self, ml):
        """Rotor blade speed at the mean radius [m/s]."""
        return ml.flat.U[2]

    def loading(self, ml):
        """Stage loading coefficient, work done per unit blade speed squared."""
        return (ml.inlet.ho - ml.outlet.ho) / self.blade_speed(ml) ** 2

    def flow_coefficient(self, ml):
        """Flow coefficient at rotor inlet."""
        return ml.flat.Vx[2] / self.blade_speed(ml)

    def velocity_change(self, ml):
        """Half the axial velocity rise through the stage, over rotor inlet's.

        The inverse of :attr:`dzeta` for a symmetric stage. One that is not
        returns the mean of its two halves, and fails the round trip.
        """
        Vx = ml.flat.Vx
        return 0.5 * (Vx[3] - Vx[0]) / Vx[2]

    #
    # DESIGN
    #

    def forward(self, fluid):
        # Refused here rather than left to the solve, which would divide by a
        # zero axial velocity and report it as a failure to converge.
        if not abs(self.dzeta) < 1.0:
            raise DesignError(
                f"Mean-line type {self.type!r}: dzeta={self.dzeta} leaves no "
                "axial velocity at the stage inlet or outlet; it must lie "
                "strictly between -1 and 1."
            )

        if len(self.Ys) != self.n_row:
            raise DesignError(
                f"Mean-line type {self.type!r}: Ys={self.Ys} must have one value "
                "for each row."
            )

        ml = self.allocate(fluid)

        Ys = np.asarray(self.Ys, dtype=float)
        zeta = np.array([1.0 - self.dzeta, 1.0 + self.dzeta])
        phi2, mdot, r_rms = self.phi2, self.mdot, self.r_rms

        # Reference state from the inlet stagnation conditions. This is the
        # Fluid interface, which returns the state rather than storing it --
        # not to be confused with Block.set_P_T, which mutates and returns None.
        rhoo1, uo1 = ml.fluid.set_P_T(self.Po1, self.To1)
        ao1 = ml.fluid.get_a(rhoo1, uo1)
        s1 = ml.fluid.get_s(rhoo1, uo1)
        ho1 = ml.fluid.get_h(rhoo1, uo1)

        # Entropy is fixed by the loss coefficients and does not iterate.
        # Streamwise: inlet, stator exit, rotor inlet, rotor exit.
        ds = self.entropy_rise(Ys, ao1, self.To1)
        s = s1 + np.array([0.0, ds[0], ds[0], ds[1]])

        flat = ml.flat
        ml.set_r(r_rms)

        def build(U, Vt1, Vt2, Vt3_rel):
            """Construct the stage for one trial set of unknowns.

            Every unknown is a velocity. Parametrising by tangential velocity
            rather than by velocity magnitude means no combination of the
            unknowns can ask for the square root of a negative number, and
            using Vt1 rather than the inlet angle keeps the residual smooth:
            an angle unknown wraps at +-90 degrees, which puts a discontinuity
            in the middle of the search.
            """
            Vx = np.array([zeta[0], 1.0, 1.0, zeta[1]]) * U * phi2
            Vt3 = Vt3_rel + U
            Vt = np.array([Vt1, Vt2, Vt2, Vt3])

            # Euler work equation across the rotor
            ho3 = ho1 + U * (Vt3 - Vt2)
            ho = np.array([ho1, ho1, ho1, ho3])
            h = ho - 0.5 * (Vx**2 + Vt**2)

            flat.set_h_s(h, s)
            flat.set_Vx(Vx)
            flat.set_Vr(0.0)
            flat.set_Vt(Vt)

            # Conservation of mass sets the annulus areas
            flat.set_Am(mdot / flat.rho / Vx)

            # Stator is stationary, rotor turns
            ml.set_Omega([0.0, U / r_rms])

        # Guesses. The rotor exit swirl is negative for a turbine.
        #
        # The blade speed guess must depend on `psi`, or the solver can land
        # in a nearby local minimum. A repeating stage satisfies
        # `U (1 + psi) = Vt2 - Vt3_rel`, with the swirls depending on `U`
        # through the axial velocity, so iterate that relation a few times.
        U0 = ao1 * self.Ma2 * 0.5
        for _ in range(N_GUESS):
            Vx_g = U0 * phi2
            Vt2_g = np.sqrt(max((self.Ma2 * ao1) ** 2 - Vx_g**2, (0.5 * Vx_g) ** 2))
            Vt3_rel_g = -np.sqrt(
                max(
                    (self.fac_Ma3_rel * self.Ma2 * ao1) ** 2 - Vx_g**2,
                    (0.5 * Vx_g) ** 2,
                )
            )
            # Relaxed, the map being a contraction only for part of the range
            # this has to cover.
            U0 = 0.5 * U0 + 0.5 * (Vt2_g - Vt3_rel_g) / (1.0 + self.psi)
        # Guess the inlet swirl slightly off zero, though an axial inlet is the
        # answer. The finite-difference step is relative to the value, so a
        # zero guess gets a tiny step and makes the Jacobian ill-conditioned.
        Vx0 = U0 * phi2
        Vt2_0 = np.sqrt(max((self.Ma2 * ao1) ** 2 - Vx0**2, (0.5 * Vx0) ** 2))
        Vt3_rel_0 = -np.sqrt(
            max((self.fac_Ma3_rel * self.Ma2 * ao1) ** 2 - Vx0**2, (0.5 * Vx0) ** 2)
        )

        self.solve_for(
            ml,
            build,
            unknowns={
                "U": U0,
                "Vt1": VT1_FRACTION * U0,
                "Vt2": Vt2_0,
                "Vt3_rel": Vt3_rel_0,
            },
            targets={
                "psi": self.psi,
                "Ma2": self.Ma2,
                "fac_Ma3_rel": self.fac_Ma3_rel,
                # Repeating stage: the flow leaves as it entered
                "Alpha1": "Alpha3",
            },
            name="stage",
        )

        # The inlet Mach number falls out of the converged stage, so this is
        # the first point it can be tested.
        Ma1 = float(ml.flat.Ma[0])
        if Ma1 > self.Ma1_max:
            raise DesignError(
                f"Mean-line type {self.type!r}: stage inlet Mach number "
                f"Ma1={Ma1} exceeds Ma1_max={self.Ma1_max}."
            )

        # Likewise the rotor exit relative Mach number: `fac_Ma3_rel` targets
        # its ratio to `Ma2`, not its absolute size, so this is checked here
        # rather than asked for above.
        Ma3_rel = float(ml.flat.Ma_rel[3])
        if Ma3_rel > self.Ma3_rel_max:
            raise DesignError(
                f"Mean-line type {self.type!r}: rotor exit relative Mach "
                f"number Ma3_rel={Ma3_rel} exceeds Ma3_rel_max={self.Ma3_rel_max}."
            )

        return ml

    def backward(self, ml):
        flat = ml.flat
        h = flat.h

        return {
            # Design variables
            "psi": self.loading(ml),
            "phi2": self.flow_coefficient(ml),
            "Ma2": flat.Ma[1],
            "fac_Ma3_rel": flat.Ma_rel[3] / flat.Ma[1],
            "mdot": ml.inlet.mdot,
            "Ys": self.loss_coefficient(ml),
            "r_rms": ml.inlet.r,
            "dzeta": self.velocity_change(ml),
            "Po1": ml.inlet.Po,
            "To1": ml.inlet.To,
            # A limit on the design, not a variable of it: nothing about a
            # finished mean line says what its inlet Mach number was allowed
            # to reach, so declare it deliberately not invertible.
            "Ma1_max": None,
            "Ma3_rel_max": None,
            # Diagnostics
            "Alpha1": ml.inlet.Alpha,
            "Ma1": flat.Ma[0],
            "Alpha3": ml.outlet.Alpha,
            "Ma3_rel": flat.Ma_rel[3],
            # Reaction, the rotor's share of the static enthalpy drop
            "Lam": (h[2] - h[3]) / (h[0] - h[3]),
            "PR_ts": ml.PR_ts,
            "PR_tt": ml.PR_tt,
            "eta_tt": ml.eta_tt,
            "eta_ts": ml.eta_ts,
            "Omega": ml.outlet.Omega,
        }
