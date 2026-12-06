"""Validation of channel (plane Poiseuille) MHD (examples/channel_mhd_jax.py)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.polynomial import chebyshev as cheb_poly

from examples.channel_mhd_jax import ChannelMHDJax

# Rollout tests build full KMM + vector-potential solvers (1.3-2 GB peak RSS
# each, ~4 GB per module); they run in the local slow tier, not hosted CI.
heavy = pytest.mark.slow


def _cheb(N):
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.r_[2.0, np.ones(N - 1), 2.0] * (-1.0) ** np.arange(N + 1)
    dX = x[:, None] - x[None, :]
    D = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
    return D - np.diag(D.sum(axis=1)), x


def _orr_sommerfeld_ts_mode(alpha: float, Re: float, N: int = 96):
    """Least-stable Orr-Sommerfeld mode of U = 1 - x^2 (Trefethen, program 40)."""
    D, x = _cheb(N)
    D2 = (D @ D)[1:N, 1:N]
    S = np.diag(np.r_[0.0, 1.0 / (1.0 - x[1:N] ** 2), 0.0])
    D4 = (
        np.diag(1.0 - x**2) @ np.linalg.matrix_power(D, 4)
        - 8.0 * np.diag(x) @ np.linalg.matrix_power(D, 3)
        - 12.0 * np.linalg.matrix_power(D, 2)
    ) @ S
    D4 = D4[1:N, 1:N]
    eye = np.eye(N - 1)
    U = np.diag(1.0 - x[1:N] ** 2)
    A = (
        (D4 - 2 * alpha**2 * D2 + alpha**4 * eye) / (1j * alpha * Re)
        - U @ (D2 - alpha**2 * eye)
        - 2.0 * eye
    )
    B = -(D2 - alpha**2 * eye)
    c, V = np.linalg.eig(np.linalg.solve(B, A))
    k = int(np.argmax(c.imag))
    v = np.r_[0.0, V[:, k], 0.0]
    return c[k], cheb_poly.chebfit(x, v, N)


@heavy
def test_tollmien_schlichting_growth_rate_matches_orszag() -> None:
    """Re=1e4, alpha=1: omega_i = alpha c_i = 0.00373967 (Orszag 1971).

    Validates the Poiseuille base flow (U_b and U_b') in the nonlinear
    convection path of the KMM fluctuation solver.
    """
    c, coef = _orr_sommerfeld_ts_mode(1.0, 1.0e4)
    assert abs(c - (0.23752649 + 0.00373967j)) < 1e-7
    solver = ChannelMHDJax(
        N=(65, 8, 4),
        Re=1.0e4,
        dt=0.02,
        perturbation_amplitude=0.0,
        magnetic_amplitude=0.0,
    )
    X, Y, _ = (np.asarray(a) for a in solver.X)
    shape = tuple(solver.TD.num_quad_points)
    v = cheb_poly.chebval(X, coef)
    dv = cheb_poly.chebval(X, cheb_poly.chebder(coef))
    eps = 1e-6 / np.max(np.abs(cheb_poly.chebval(np.linspace(-1, 1, 201), coef)))
    phase = np.exp(1j * Y)
    fields = (
        np.broadcast_to(eps * np.real(v * phase), shape),
        np.broadcast_to(eps * np.real(1j * dv * phase), shape),
        np.zeros(shape),
    )
    zero = solver.initial_state()
    flow = solver.state_from_physical(tuple(jnp.asarray(f) for f in fields))
    state = solver._new_mhd_state(flow, zero.A)
    horizon = 5.0
    e0 = float(solver.diagnostics(state)["Epert"])
    out = solver.solve(state, int(round(horizon / solver.dt)))
    e1 = float(solver.diagnostics(out)["Epert"])
    rate = np.log(e1 / e0) / (2.0 * horizon)
    np.testing.assert_allclose(rate, 0.00373967, rtol=2e-4)


@heavy
@pytest.mark.parametrize("background_b", [(0.0, 0.1, 0.0), (0.0, 0.0, 0.1)])
def test_laminar_poiseuille_is_exact_with_tangential_field(background_b) -> None:
    solver = ChannelMHDJax(
        N=(13, 8, 8),
        Re=2000.0,
        background_b=background_b,
        dt=0.01,
        perturbation_amplitude=0.0,
        magnetic_amplitude=0.0,
    )
    out = solver.solve(solver.initial_state(), 3)
    diag = solver.diagnostics(out)
    assert float(diag["Epert"]) == 0.0
    assert float(diag["Emag"]) == 0.0
    np.testing.assert_allclose(float(diag["U_bulk"]), 2.0 / 3.0, rtol=1e-12)
    np.testing.assert_allclose(float(diag["wall_shear_bot"]), 2.0, rtol=1e-12)
    np.testing.assert_allclose(float(diag["wall_shear_top"]), -2.0, rtol=1e-12)


@heavy
@pytest.mark.parametrize("time_integrator", ["CNAB2", "IMEXRK3"])
def test_finite_amplitude_mhd_stays_solenoidal(time_integrator) -> None:
    solver = ChannelMHDJax(
        N=(13, 8, 8),
        Re=1000.0,
        Rm=1000.0,
        background_b=(0.0, 0.05, 0.05),
        dt=5.0e-3,
        time_integrator=time_integrator,
        perturbation_amplitude=0.05,
        magnetic_amplitude=0.02,
    )
    out = solver.solve(solver.initial_state(), 10)
    assert all(bool(jnp.isfinite(leaf).all()) for leaf in jax.tree.leaves(out))
    diag = solver.diagnostics(out)
    assert float(diag["divB_L2"]) < 1e-12
    assert float(diag["divL2"]) < 1e-12
    assert float(diag["Emag"]) > 0.0


@heavy
def test_default_seed_is_solenoidal_before_first_step() -> None:
    solver = ChannelMHDJax(
        N=(17, 16, 16), Re=2000.0, perturbation_amplitude=0.05, magnetic_amplitude=0.01
    )
    state = solver.initial_state()
    diag = solver.diagnostics(state)
    assert float(diag["Epert"]) > 0.0
    assert float(diag["divL2"]) < 1e-13
    assert float(diag["divB_L2"]) < 1e-13


def test_mean_pressure_gradient_balances_viscous_term() -> None:
    """dP/dy = nu U_b'' = -2 nu U_c with nu = U_c / Re (also for U_c != 1)."""
    solver = ChannelMHDJax(
        N=(9, 4, 4),
        Re=1000.0,
        U_center=2.0,
        perturbation_amplitude=0.0,
        magnetic_amplitude=0.0,
    )
    assert solver.nu == pytest.approx(2.0e-3)
    assert solver.mean_pressure_gradient == pytest.approx(-2.0 * solver.nu * 2.0)


def test_wall_normal_field_is_rejected() -> None:
    with pytest.raises(ValueError, match="Hartmann"):
        ChannelMHDJax(N=(9, 4, 4), background_b=(0.1, 0.0, 0.0))
