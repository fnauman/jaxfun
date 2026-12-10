"""Plane-Poiseuille (channel) MHD fluctuations with a magnetic vector potential.

This is the channel counterpart of ``examples/pcf_mhd_jax.py``.  Velocity
fluctuations are evolved with the KMM wall-normal velocity / vorticity
formulation about the laminar Poiseuille profile

    U_b(x) = U_c (1 - x^2) e_y,   x in [-1, 1],

driven by the constant mean pressure gradient ``dP/dy = -2 nu U_c = -2 U_c^2 / Re`` that
balances viscosity (constant-pressure-gradient formulation: the fluctuation
equations carry no extra forcing).  The magnetic unknown is the fluctuation
vector potential ``A`` with ``B = B0 + curl(A)``, so ``div B = 0`` is an
identity of the representation.  Walls are perfectly conducting (``A = 0``).

Axes follow the KMM convention: ``x`` wall-normal, ``y`` streamwise, ``z``
spanwise.  ``Re = U_c h / nu`` and ``Rm = U_c h / eta`` with ``h = 1``.

Only imposed fields tangential to the walls (``B0 = (0, B0y, B0z)``) are
supported: ``U_b x B0`` is then a pure gauge gradient and the Poiseuille
profile stays an exact laminar solution.  A wall-normal field (Hartmann flow)
changes the laminar profile itself and is intentionally rejected.
"""

from __future__ import annotations

import argparse
import os

import jax
import jax.numpy as jnp
import sympy as sp
from jax import Array

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

try:
    from examples.channelflow_kmm import KMMState, Velocity
    from examples.pcf_mhd_jax import MHDState, PlaneCouetteMHDJax
except ModuleNotFoundError:  # direct script execution from examples/
    from channelflow_kmm import KMMState, Velocity
    from pcf_mhd_jax import MHDState, PlaneCouetteMHDJax

from jaxfun.galerkin.inner import integrate
from jaxfun.integrators.nonlinear import physical_cross


class ChannelMHDJax(PlaneCouetteMHDJax):
    """Channel (plane Poiseuille) MHD fluctuations with ``B = B0 + curl(A)``."""

    def __init__(
        self,
        N: tuple[int, int, int] = (17, 16, 16),
        domain: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
            (-1.0, 1.0),
            (0.0, 2.0 * float(sp.pi)),
            (0.0, float(sp.pi)),
        ),
        Re: float = 2000.0,
        Rm: float | None = None,
        U_center: float = 1.0,
        background_b: tuple[float, float, float] = (0.0, 0.0, 0.0),
        dt: float = 0.01,
        family: str = "C",
        padding_factor: tuple[float, float, float] = (1.0, 1.5, 1.5),
        perturbation_amplitude: float = 0.05,
        magnetic_amplitude: float = 0.01,
        time_integrator: str | None = None,
        nonlinear_form: str = "gradient",
        coefficient_path: str = "transform",
        solve_batching: str = "batched",
    ) -> None:
        if tuple(float(v) for v in domain[0]) != (-1.0, 1.0):
            raise ValueError("ChannelMHDJax requires the wall-normal domain (-1, 1)")
        background_b = tuple(float(v) for v in background_b)
        if len(background_b) != 3:
            raise ValueError("background_b must have three components")
        if background_b[0] != 0.0:
            raise ValueError(
                "wall-normal imposed field (Hartmann flow) is not supported: it "
                "modifies the laminar Poiseuille profile"
            )
        self.U_center = float(U_center)
        self.background_b = background_b
        super().__init__(
            N=N,
            domain=domain,
            Re=Re,
            Rm=Rm,
            U_wall=U_center,
            dt=dt,
            family=family,
            padding_factor=padding_factor,
            perturbation_amplitude=perturbation_amplitude,
            magnetic_amplitude=magnetic_amplitude,
            time_integrator=time_integrator,
            nonlinear_form=nonlinear_form,
            coefficient_path=coefficient_path,
            solve_batching=solve_batching,
        )
        # Replace the plane-Couette base flow with the Poiseuille profile.
        self.Ub = self.U_center * (1.0 - self.X[0] ** 2)
        self.Ubp = self.U_center * (1.0 - self.Xp[0] ** 2)
        self.dUb_dx = -2.0 * self.U_center * self.X[0]
        self.dUb_dx_p = -2.0 * self.U_center * self.Xp[0]
        # nu U_b'' with nu = U_c / Re (h = 1).
        self.mean_pressure_gradient = -2.0 * self.U_center**2 / self.Re

    # ------------------------------------------------------------------ base flow
    def _add_base_convection(
        self, n: Velocity, up: Velocity, grads: dict[str, Array]
    ) -> Velocity:
        n0, n1, n2 = n
        n0 = n0 + self.Ubp * grads["dudy"]
        n1 = n1 + self.Ubp * grads["dvdy"] + up[0] * self.dUb_dx_p
        n2 = n2 + self.Ubp * grads["dwdy"]
        return n0, n1, n2

    def _add_base_rotational_fields(self, up: Velocity, omega: Velocity):
        return (
            (up[0], up[1] + self.Ubp, up[2]),
            (omega[0], omega[1], omega[2] + self.dUb_dx_p),
        )

    def initial_state(self) -> MHDState:
        """Plane-Couette seed made solenoidal before the first step.

        The inherited seed samples all three velocity components independently,
        so it is not divergence-free.  The KMM unknowns are the wall-normal
        velocity, the wall-normal vorticity and the mean modes; rebuild the
        transverse velocity from them so the very first nonlinear evaluation
        already sees a solenoidal field.
        """
        state = super().initial_state()
        flow = state.flow
        u = self._reconstruct_velocity(
            flow.u[0], flow.g, flow.u[1][:, 0, 0], flow.u[2][:, 0, 0]
        )
        flow = self._ensure_flow_history(KMMState(u=u, g=flow.g))
        return self._new_mhd_state(flow, state.A)

    # ------------------------------------------------------------------ MHD terms
    def _total_B_physical(self, B: Velocity, padded: bool = False) -> Velocity:
        bp = self._backward_B(B, padded=padded)
        return tuple(bp[i] + self.background_b[i] for i in range(3))

    def _mhd_convection(self, state: MHDState) -> tuple[Velocity, Velocity]:
        n, up = self._flow_convection_physical(state.flow)
        B = self.update_B_from_A(state.A)
        J = self.update_J_from_B(B)
        bp_total = self._total_B_physical(B, padded=True)
        jp = self._backward_J(J, padded=True)
        lorentz = physical_cross(jp, bp_total)
        n = tuple(ni - li for ni, li in zip(n, lorentz, strict=True))
        transformed = jax.vmap(
            lambda values: self.TD.mask_nyquist(self.TDp.forward(values))
        )(jnp.stack(n))
        H = (transformed[0], transformed[1], transformed[2])
        utotal = (up[0], up[1] + self.Ubp, up[2])
        emf = physical_cross(utotal, bp_total)
        return H, self._A_forward_emf(emf)

    # ---------------------------------------------------------------- diagnostics
    def laminar_bulk_velocity(self) -> float:
        return 2.0 * self.U_center / 3.0

    def flow_diagnostics(self, flow: KMMState) -> dict[str, Array]:
        up = self._backward_velocity(flow.u)
        ut = self.total_velocity_physical(flow)
        spaces = (self.TB, self.TD, self.TD)
        epert = jnp.asarray(0.0, dtype=up[0].real.dtype)
        etot = jnp.asarray(0.0, dtype=up[0].real.dtype)
        for ui, uti, space in zip(up, ut, spaces, strict=True):
            epert = epert + jnp.real(integrate(jnp.conj(ui) * ui, space))
            etot = etot + jnp.real(integrate(jnp.conj(uti) * uti, space))
        volume = (
            (self.domain[0][1] - self.domain[0][0])
            * (self.domain[1][1] - self.domain[1][0])
            * (self.domain[2][1] - self.domain[2][0])
        )
        bulk = jnp.real(integrate(ut[1], self.TD)) / volume
        base_shear = jnp.asarray([2.0 * self.U_center, -2.0 * self.U_center])
        shear = self._wall_trace(flow.u[1], self.TD, derivative=1)
        return {
            "Epert": epert,
            "Etot": etot,
            "divL2": self.divergence_l2(flow),
            "U_bulk": bulk,
            "wall_shear_bot": jnp.real(jnp.mean(shear[0])) + base_shear[0],
            "wall_shear_top": jnp.real(jnp.mean(shear[1])) + base_shear[1],
        }

    def diagnostics(self, state: MHDState) -> dict[str, Array]:
        B = self.update_B_from_A(state.A)
        bp = self._backward_B(B)
        magnetic_energy = jnp.asarray(0.0, dtype=bp[0].real.dtype)
        for bi, space in zip(bp, self.b_coeff_spaces, strict=True):
            magnetic_energy = magnetic_energy + jnp.real(
                integrate(jnp.conj(bi) * bi, space)
            )
        return {
            **self.flow_diagnostics(state.flow),
            "divB_L2": self.magnetic_divergence_l2(state),
            "Emag": magnetic_energy,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--N", type=int, nargs=3, default=(17, 16, 16))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--Re", type=float, default=2000.0)
    parser.add_argument("--Rm", type=float, default=None)
    parser.add_argument(
        "--B0",
        type=float,
        nargs=2,
        default=(0.0, 0.0),
        metavar=("B0Y", "B0Z"),
        help="imposed streamwise / spanwise field",
    )
    parser.add_argument("--family", choices=("L", "C"), default="C")
    parser.add_argument("--amp", type=float, default=0.05)
    parser.add_argument("--mag-amp", type=float, default=0.01)
    args = parser.parse_args()

    solver = ChannelMHDJax(
        N=tuple(args.N),
        Re=args.Re,
        Rm=args.Rm,
        background_b=(0.0, *args.B0),
        dt=args.dt,
        family=args.family,
        perturbation_amplitude=args.amp,
        magnetic_amplitude=args.mag_amp,
    )
    state = solver.solve(solver.initial_state(), args.steps)
    diag = solver.diagnostics(state)
    print(" ".join(f"{key}={float(value):.6e}" for key, value in diag.items()))


if __name__ == "__main__":
    main()
