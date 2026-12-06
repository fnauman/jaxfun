"""Validation of the full 3D pipe DNS (examples/pipe_flow_3d_jax.py)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import jn_zeros

from examples.pipe_flow_3d_jax import PipeFlow3DJax


@pytest.mark.parametrize("m", [0, 1, 2, 3])
def test_stokes_spectrum_matches_bessel_zeros(m: int) -> None:
    """k=0 Stokes modes decay at nu*mu^2, mu zeros of J_{m+1} (planar) / J_m (axial).

    Exercises the parity-folded radial operators, the 1/r, 1/r^2 couplings
    and the axis treatment for axisymmetric, m=1 and higher azimuthal modes.
    """
    solver = PipeFlow3DJax(Nr=24, Ntheta=8, Nz=4, Re=1.0, base_flow="none")
    lam = solver.linear_eigenvalues(m, 0.0)
    expected = np.sort(np.r_[jn_zeros(m + 1, 4), jn_zeros(m, 4)] ** 2)[:6]
    got = np.sort(-lam.real)[:6]
    np.testing.assert_allclose(got, expected, rtol=1e-10)
    assert np.max(np.abs(lam.imag)) < 1e-8


@pytest.mark.parametrize(
    ("m", "k", "expected"),
    [
        # Schmid & Henningson (2001) / Meseguer & Trefethen (2003):
        # Re=3000, (n, alpha)=(1, 1): c = 0.91146556 - 0.04127564 i.
        # Also matches the independent Shen-Galerkin wallflow pipe solver.
        (1, 1.0, -0.0412756447 - 0.9114655676j),
        (0, 1.0, -0.0519731113 - 0.9483602221j),
        (1, 0.0, -0.0048939902 + 0.0j),
    ],
)
def test_hagen_poiseuille_least_stable_eigenvalue(m, k, expected) -> None:
    solver = PipeFlow3DJax(Nr=32, Ntheta=4, Nz=4, Re=3000.0)
    lam = solver.linear_eigenvalues(m, k)[0]
    assert abs(lam - expected) < 1e-9


def test_initial_state_is_solenoidal_and_satisfies_no_slip() -> None:
    solver = PipeFlow3DJax(Nr=16, Ntheta=12, Nz=12, Re=1000.0)
    state = solver.initial_state(0.05)
    assert float(solver.divergence_linf(state)) < 1e-12
    assert float(jnp.max(jnp.abs(state.u[..., -1]))) < 1e-15
    physical = solver.to_physical(state.u)
    np.testing.assert_allclose(float(jnp.max(jnp.abs(physical))), 0.05, rtol=0.2)


def test_nonlinear_term_is_energy_neutral() -> None:
    solver = PipeFlow3DJax(Nr=20, Ntheta=12, Nz=12, Re=2000.0)
    state = solver.initial_state(0.1)
    N = solver.nonlinear(state.u)
    transfer = float(solver.energy_transfer(state.u, N))
    norm_n = solver.energy_transfer(N, N)
    norm_u = solver.energy_transfer(state.u, state.u)
    scale = float(jnp.sqrt(norm_n * norm_u))
    assert scale > 0.0
    assert abs(transfer) < 1e-12 * scale


def test_dns_reproduces_hagen_poiseuille_eigenmode_decay() -> None:
    """Small-amplitude eigenmode decays at the linear rate, second order in dt."""
    horizon = 3.0
    errors = []
    for dt in (0.01, 0.005):
        solver = PipeFlow3DJax(Nr=24, Ntheta=4, Nz=4, Re=3000.0, dt=dt)
        lam, modes = solver.linear_eigenmodes(1, 1.0)
        state = solver.state_from_mode(1, 1, modes[0], 1e-6)
        e0 = float(solver.kinetic_energy(state))
        out = solver.solve(state, int(round(horizon / dt)))
        e1 = float(solver.kinetic_energy(out))
        rate = np.log(e1 / e0) / (2.0 * horizon)
        errors.append(abs(rate - lam[0].real))
    assert errors[1] < 1e-5 * abs(lam[0].real)
    assert 3.0 < errors[0] / errors[1] < 5.0  # CNAB2: second order


def test_laminar_state_is_steady_and_diagnostics_are_exact() -> None:
    solver = PipeFlow3DJax(Nr=16, Ntheta=8, Nz=8, Re=2000.0)
    zero = solver.state_from_spectral(
        jnp.zeros((3, solver.Ntheta, solver.Nz, solver.Nr), dtype=complex)
    )
    out = solver.solve(zero, 3)
    diag = solver.diagnostics(out)
    assert float(diag["Epert"]) == 0.0
    np.testing.assert_allclose(float(diag["U_bulk"]), 0.5, rtol=1e-14)
    np.testing.assert_allclose(float(diag["wall_shear"]), 2.0, rtol=1e-14)


def test_finite_amplitude_rollout_stays_solenoidal_and_real() -> None:
    solver = PipeFlow3DJax(Nr=16, Ntheta=12, Nz=12, Re=1000.0, dt=0.01)
    state = solver.initial_state(0.2)
    out = solver.solve(state, 40)
    assert all(bool(jnp.isfinite(leaf).all()) for leaf in jax.tree.leaves(out))
    assert float(solver.divergence_linf(out)) < 1e-12
    assert float(jnp.max(jnp.abs(out.u - solver.hermitian_project(out.u)))) < 1e-15
    # Subcritical, decaying: energy must not grow over this short horizon.
    assert float(solver.kinetic_energy(out)) < float(solver.kinetic_energy(state))


def test_rollout_is_differentiable() -> None:
    solver = PipeFlow3DJax(Nr=12, Ntheta=6, Nz=6, Re=500.0, dt=0.01)
    state = solver.initial_state(0.05)

    def loss(scale):
        seeded = solver.state_from_spectral(state.u * scale)
        return solver.kinetic_energy(solver.solve(seeded, 3))

    grad = float(jax.grad(loss)(1.0))
    eps = 1e-6
    fd = (float(loss(1.0 + eps)) - float(loss(1.0 - eps))) / (2 * eps)
    np.testing.assert_allclose(grad, fd, rtol=1e-6)
