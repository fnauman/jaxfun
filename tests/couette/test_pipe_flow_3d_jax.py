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


def test_mean_radial_pressure_balances_swirl() -> None:
    """Mean (0, 0) pressure is recovered from radial momentum, not zeroed.

    For a pure no-slip swirl u_theta = a r (1 - r^2) the first CNAB2 step uses
    N_r = u_theta^2 / r, so dp00/dr = a^2 r (1 - r^2)^2 and, with the gauge
    p00(0) = 0, p00 = a^2 (1 - (1 - r^2)^3) / 6 exactly.
    """
    solver = PipeFlow3DJax(Nr=16, Ntheta=8, Nz=8, Re=1000.0, dt=0.01)
    a = 0.3
    r = solver.r
    uhat = np.zeros((3, solver.Ntheta, solver.Nz, solver.Nr), dtype=complex)
    uhat[1, 0, 0] = a * r * (1.0 - r**2)
    out = solver.step(solver.state_from_spectral(jnp.asarray(uhat)))
    ri = r[:-1]
    expected = a**2 * (1.0 - (1.0 - ri**2) ** 3) / 6.0
    np.testing.assert_allclose(np.asarray(out.p[0, 0]).real, expected, atol=1e-14)
    assert float(np.max(np.abs(np.asarray(out.p[0, 0]).imag))) < 1e-15


def test_state_from_mode_rejects_modes_outside_dealiasing_cutoff() -> None:
    solver = PipeFlow3DJax(Nr=12, Ntheta=16, Nz=8, Re=1000.0)
    _, modes = solver.linear_eigenmodes(6, 1.0)
    with pytest.raises(ValueError, match="cutoff"):
        solver.state_from_mode(6, 1, modes[0], 1e-6)
    with pytest.raises(ValueError, match="not on the"):
        solver.state_from_mode(40, 1, modes[0], 1e-6)
    # Retained modes are still accepted.
    _, modes = solver.linear_eigenmodes(5, 1.0)
    state = solver.state_from_mode(5, 1, modes[0], 1e-6)
    assert float(solver.kinetic_energy(state)) > 0.0


def test_content_outside_cutoff_is_rejected_and_masked_pressure_is_zero() -> None:
    solver = PipeFlow3DJax(Nr=12, Ntheta=16, Nz=8, Re=1000.0)
    uhat = np.zeros((3, solver.Ntheta, solver.Nz, solver.Nr), dtype=complex)
    i = int(np.flatnonzero(solver.m == 6)[0])
    uhat[2, i, 1] = 1e-3
    with pytest.raises(ValueError, match="outside the dealiasing cutoff"):
        solver.state_from_spectral(jnp.asarray(uhat))
    out = solver.step(solver.initial_state(0.1))
    masked = ~np.asarray(solver.mask)
    assert float(np.max(np.abs(np.asarray(out.p)[masked]))) == 0.0
    assert float(np.max(np.abs(np.asarray(out.u)[:, masked]))) == 0.0


def test_variable_time_step_stays_second_order() -> None:
    """Alternating dt = h, h/2 (two solvers sharing state) keeps CNAB2 order."""
    kw = dict(Nr=10, Ntheta=6, Nz=6, Re=300.0)
    horizon = 0.6
    ref_solver = PipeFlow3DJax(dt=horizon / 960, **kw)
    state0 = ref_solver.initial_state(0.5)
    reference = ref_solver.solve(state0, 960).u

    def alternating(h):
        big = PipeFlow3DJax(dt=h, **kw)
        small = PipeFlow3DJax(dt=0.5 * h, **kw)
        state = state0
        for _ in range(int(round(horizon / (2.0 * h)))):
            state = small.step(small.step(big.step(state)))
        return float(jnp.max(jnp.abs(state.u - reference)))

    errors = [alternating(h) for h in (0.06, 0.03, 0.015)]
    ratios = [errors[0] / errors[1], errors[1] / errors[2]]
    assert all(3.2 < r < 4.8 for r in ratios), (errors, ratios)


def test_self_conjugate_mode_seed_is_phase_independent() -> None:
    solver = PipeFlow3DJax(Nr=16, Ntheta=8, Nz=8, Re=1000.0)
    _, modes = solver.linear_eigenmodes(0, 0.0)
    amps = []
    for phase in (1.0, 1j, np.exp(0.7j)):
        state = solver.state_from_mode(0, 0, phase * modes[0], 1e-3)
        amps.append(float(jnp.max(jnp.abs(solver.to_physical(state.u)))))
    np.testing.assert_allclose(amps, 2e-3, rtol=1e-12)


def test_chunked_solve_reuses_compiled_rollout_and_set_dt_invalidates() -> None:
    solver = PipeFlow3DJax(Nr=10, Ntheta=6, Nz=6, Re=500.0, dt=0.01)
    state = solver.initial_state(0.05)
    a = solver.solve(solver.solve(state, 3), 3)
    info = solver._rollout_cache.info()
    assert (info.misses, info.hits) == (1, 1)
    np.testing.assert_array_equal(np.asarray(a.u), np.asarray(solver.solve(state, 6).u))

    reference = PipeFlow3DJax(Nr=10, Ntheta=6, Nz=6, Re=500.0, dt=0.005)
    solver.set_dt(0.005)
    assert solver._rollout_cache.info().live_entries == 0
    np.testing.assert_allclose(
        np.asarray(solver.solve(state, 3).u),
        np.asarray(reference.solve(state, 3).u),
        rtol=0,
        atol=1e-15,
    )
