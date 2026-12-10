"""Full 3D pipe-flow DNS (perturbations about Hagen-Poiseuille) in JAX.

Geometry and units
------------------
Cylindrical coordinates ``(r, theta, z)`` with pipe radius ``R = 1``, periodic
axial length ``Lz`` and laminar profile ``W(r) = 1 - r^2`` (centreline velocity
``U_c = 1``).  ``Re = U_c R / nu``, which equals the bulk/diameter Reynolds
number ``U_b D / nu`` because ``U_b = U_c / 2``.  The flow is driven by the
constant mean pressure gradient ``dP/dz = -4 / Re`` that balances the laminar
profile, so the perturbation equations carry no extra forcing:

    du/dt + W du/dz + u_r W' e_z + (u . grad) u = -grad p + nu lap(u),
    div u = 0,   u(r=1) = 0.

Discretisation
--------------
* Fourier in ``theta`` and ``z`` (complex FFTs, 2/3-rule dealiasing).
* Chebyshev collocation in ``r`` using the parity trick of Trefethen,
  *Spectral Methods in MATLAB*, ch. 11, and Meseguer & Trefethen, J. Comput.
  Phys. 186 (2003): fields are extended to ``r in [-1, 1]`` through
  ``f_m(-r) = (-1)^m f_m(r)`` for scalars / ``u_z`` and ``(-1)^(m+1)`` for
  ``u_r, u_theta``; with an even number of Gauss-Lobatto points on
  ``[-1, 1]`` no node lies on the axis, so no pole conditions are required.
  Only the ``Nr`` nodes with ``r > 0`` are stored (the last is the wall).
* ``P_N - P_{N-2}`` velocity/pressure pairing: pressure lives on the interior
  nodes only, which removes spurious pressure modes.
* One coupled ``(u_r, u_theta, u_z, p)`` block per Fourier mode ``(m, k)``
  (size ``4 Nr - 1``) solved with a batched LU, Crank-Nicolson for the linear
  terms (viscous + base-flow advection) and Adams-Bashforth-2 for the
  nonlinear term (explicit Euler on the very first step).

This is deliberately a collocation solver rather than a jaxfun Galerkin one:
jaxfun has no axis-regular radial basis, and the parity collocation is the
standard spectrally-accurate way to treat the pipe axis.  The axisymmetric
Bessel/Womersley oracles in ``examples/pipe_flow_dns_jax.py`` remain the
production-golden path.
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
import numpy as np
from jax import Array

import jaxfun  # noqa: F401  (applies the package float64 default)
from jaxfun.integrators.cnab2 import ScanRolloutCache, variable_ab2_extrapolate

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


# --------------------------------------------------------------------------- #
# Radial (parity-folded Chebyshev) operators
# --------------------------------------------------------------------------- #
def _cheb_full(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Lobatto nodes ``cos(pi j / (n-1))`` and the differentiation matrix."""
    N = n_points - 1
    j = np.arange(n_points)
    x = np.cos(np.pi * j / N)
    c = np.ones(n_points)
    c[0] = c[-1] = 2.0
    c *= (-1.0) ** j
    dX = x[:, None] - x[None, :]
    D = np.outer(c, 1.0 / c) / (dX + np.eye(n_points))
    D -= np.diag(D.sum(axis=1))
    return x, D


def _barycentric_weights(x: np.ndarray) -> np.ndarray:
    diff = x[:, None] - x[None, :]
    np.fill_diagonal(diff, 1.0)
    # Scale by 2 per factor to avoid under/overflow for O(100) nodes.
    return 1.0 / np.prod(2.0 * diff, axis=1)


def _lagrange_derivative(x: np.ndarray) -> np.ndarray:
    w = _barycentric_weights(x)
    diff = x[:, None] - x[None, :]
    np.fill_diagonal(diff, 1.0)
    D = (w[None, :] / w[:, None]) / diff
    np.fill_diagonal(D, 0.0)
    D -= np.diag(D.sum(axis=1))
    return D


def _lagrange_interpolation(x: np.ndarray, targets: np.ndarray) -> np.ndarray:
    w = _barycentric_weights(x)
    diff = targets[:, None] - x[None, :]
    exact = np.isclose(diff, 0.0, atol=1e-15)
    diff[exact] = 1.0
    terms = w[None, :] / diff
    out = terms / terms.sum(axis=1, keepdims=True)
    rows = exact.any(axis=1)
    out[rows] = exact[rows].astype(float)
    return out


@dataclass(frozen=True)
class RadialOperators:
    """Parity-folded radial operators on the ``r > 0`` half of the grid.

    Node ordering is ascending in ``r``; ``r[-1] == 1`` is the wall and the
    pressure lives on ``r[:-1]``.  ``D1[s]``/``D2[s]`` act on fields with parity
    ``s`` (``+1`` even, ``-1`` odd); ``Dp[s]`` is the derivative of the interior
    (pressure) interpolant; ``Iq[s]`` interpolates to Gauss-Legendre points on
    ``(0, 1)`` with weights ``wq`` such that ``sum(wq * f(rq))`` is
    ``int_0^1 f(r) r dr``.  ``Pint`` maps an odd field at the ``Nr`` velocity
    nodes to its antiderivative ``int_0^r f ds`` at the ``Nr - 1`` pressure
    nodes (exact for the interpolant).
    """

    r: np.ndarray
    D1: dict[int, np.ndarray]
    D2: dict[int, np.ndarray]
    Dp: dict[int, np.ndarray]
    Iq: dict[int, np.ndarray]
    rq: np.ndarray
    wq: np.ndarray
    Pint: np.ndarray

    @classmethod
    def build(cls, nr: int) -> RadialOperators:
        if nr < 4:
            raise ValueError("Nr must be at least 4")
        n_full = 2 * nr
        x, D = _cheb_full(n_full)
        D2 = D @ D
        pos = np.arange(nr)  # x descending from 1 towards 0+
        mirror = n_full - 1 - pos
        order = pos[::-1]  # ascending r

        def fold(M_full, s, rows=pos, cols=pos, cols_mirror=mirror):
            return M_full[np.ix_(rows, cols)] + s * M_full[np.ix_(rows, cols_mirror)]

        D1 = {s: fold(D, s)[np.ix_(order, order)] for s in (1, -1)}
        D2f = {s: fold(D2, s)[np.ix_(order, order)] for s in (1, -1)}

        # Pressure: polynomial through the 2 nr - 2 interior full-grid nodes.
        xi = x[1:-1]
        Di = _lagrange_derivative(xi)
        ppos = np.arange(nr - 1)  # interior nodes with x > 0 (j = 1..nr-1)
        pmirror = (n_full - 2) - 1 - ppos
        porder = ppos[::-1]
        Dp = {
            s: (Di[np.ix_(ppos, ppos)] + s * Di[np.ix_(ppos, pmirror)])[
                np.ix_(porder, porder)
            ]
            for s in (1, -1)
        }

        # Quadrature on (0, 1) with measure r dr (exact for the interpolants).
        nq = n_full + 4
        gx, gw = np.polynomial.legendre.leggauss(nq)
        rq = 0.5 * (gx + 1.0)
        wq = 0.5 * gw * rq
        If = _lagrange_interpolation(x, rq)
        Iq = {s: (If[:, pos] + s * If[:, mirror])[:, order] for s in (1, -1)}

        # Antiderivative from the axis of an odd interpolant, at pressure nodes.
        r = x[pos][order]
        Pint = np.zeros((nr - 1, nr))
        for i, ri in enumerate(r[:-1]):
            Ii = _lagrange_interpolation(x, 0.5 * ri * (gx + 1.0))
            Pint[i] = 0.5 * ri * gw @ (Ii[:, pos] - Ii[:, mirror])[:, order]
        return cls(r=r, D1=D1, D2=D2f, Dp=Dp, Iq=Iq, rq=rq, wq=wq, Pint=Pint)


def scalar_parity(m: int) -> int:
    return 1 if m % 2 == 0 else -1


def vector_parity(m: int) -> int:
    return -scalar_parity(m)


def _host_lu_factor(blocks: np.ndarray) -> tuple[Array, Array]:
    """Batched LU of constant mode blocks, factored once on the host.

    Same ``(lu, piv)`` convention as ``jax.scipy.linalg.lu_factor``.  Factoring
    with ``jax.vmap(lu_factor)`` on CPU runs every block as a parallel XLA task
    that each calls multithreaded OpenBLAS; above OpenBLAS's threading cutoff
    (~100) the oversubscription is pathological (16 blocks of 127: ~5 s wall,
    >100 CPU-seconds, threads spinning afterwards).  The blocks depend only on
    constants, so nothing is lost for autodiff of the rollout.
    """
    import scipy.linalg

    factors = [scipy.linalg.lu_factor(block, check_finite=False) for block in blocks]
    lu = np.stack([f[0] for f in factors])
    piv = np.stack([f[1] for f in factors]).astype(np.int32)
    return jnp.asarray(lu), jnp.asarray(piv)


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class PipeState:
    """Spectral pipe state.

    ``u`` has shape ``(3, Ntheta, Nz, Nr)`` holding ``(u_r, u_theta, u_z)``
    Fourier coefficients (``norm="forward"``) at the radial nodes; ``p`` has
    shape ``(Ntheta, Nz, Nr - 1)``; ``N_prev`` is the previous nonlinear term,
    ``step`` the step counter (``0`` selects the Euler bootstrap) and
    ``dt_prev`` the size of the previous step (variable-step AB2 weights).
    """

    u: Array
    p: Array
    N_prev: Array
    step: Array
    dt_prev: Array

    def tree_flatten(self):
        return (self.u, self.p, self.N_prev, self.step, self.dt_prev), None

    @classmethod
    def tree_unflatten(cls, _aux, children):
        return cls(*children)


# --------------------------------------------------------------------------- #
# Solver
# --------------------------------------------------------------------------- #
class PipeFlow3DJax:
    """Full 3D pipe DNS about Hagen-Poiseuille flow (see module docstring)."""

    def __init__(
        self,
        Nr: int = 24,
        Ntheta: int = 16,
        Nz: int = 16,
        Lz: float = 2.0 * math.pi,
        Re: float = 2000.0,
        dt: float = 0.01,
        base_flow: str = "hagen_poiseuille",
        dealias: bool = True,
    ) -> None:
        if base_flow not in {"hagen_poiseuille", "none"}:
            raise ValueError("base_flow must be 'hagen_poiseuille' or 'none'")
        self.Nr, self.Ntheta, self.Nz = int(Nr), int(Ntheta), int(Nz)
        self.Lz, self.Re, self.dt = float(Lz), float(Re), float(dt)
        self.nu = 1.0 / self.Re
        self.base_flow = base_flow
        self.dealias = bool(dealias)

        self.rad = RadialOperators.build(self.Nr)
        self.r = self.rad.r
        self.theta = 2.0 * np.pi * np.arange(self.Ntheta) / self.Ntheta
        self.z = self.Lz * np.arange(self.Nz) / self.Nz
        self.m = np.rint(np.fft.fftfreq(self.Ntheta) * self.Ntheta).astype(int)
        self.k_index = np.rint(np.fft.fftfreq(self.Nz) * self.Nz).astype(int)
        self.k = self.k_index * (2.0 * np.pi / self.Lz)
        if base_flow == "hagen_poiseuille":
            self.W = 1.0 - self.r**2
            self.dW = -2.0 * self.r
        else:
            self.W = np.zeros_like(self.r)
            self.dW = np.zeros_like(self.r)
        self.mean_pressure_gradient = -4.0 / self.Re if base_flow != "none" else 0.0

        cutoff = 3.0 if self.dealias else 2.0
        keep_m = np.abs(self.m) < self.Ntheta / cutoff
        keep_k = np.abs(self.k_index) < self.Nz / cutoff
        self.mask = jnp.asarray(keep_m[:, None] & keep_k[None, :])
        self._neg_m = (-np.arange(self.Ntheta)) % self.Ntheta
        self._neg_k = (-np.arange(self.Nz)) % self.Nz

        # Parity selectors per azimuthal mode, broadcast over (Ntheta, 1, 1).
        even = np.array([m % 2 == 0 for m in self.m])
        self._even = jnp.asarray(even)[:, None, None]
        self._D1 = {s: jnp.asarray(self.rad.D1[s]) for s in (1, -1)}
        self._D2 = {s: jnp.asarray(self.rad.D2[s]) for s in (1, -1)}
        self._Iq = {s: jnp.asarray(self.rad.Iq[s]) for s in (1, -1)}
        self._wq = jnp.asarray(self.rad.wq)
        self._Pint = jnp.asarray(self.rad.Pint)
        self._r = jnp.asarray(self.r)
        self._im = jnp.asarray(1j * self.m)[:, None, None]
        self._ik = jnp.asarray(1j * self.k)[None, :, None]

        self._build_time_operators()
        self._step_jit = jax.jit(self._step)
        # Compiled scan rollouts keyed by step count; reused across chunked
        # solve() calls and dropped when set_dt() rebuilds the operators.
        self._rollout_cache = ScanRolloutCache(self._step)

    # ------------------------------------------------------------- operators
    def _mode_linear_operator(self, m: int, k: float) -> np.ndarray:
        """``L`` (3Nr x 3Nr) acting on ``(u_r, u_theta, u_z)`` at all nodes."""
        n = self.Nr
        r = self.r
        nu = self.nu
        sv, ss = vector_parity(m), scalar_parity(m)
        inv_r = np.diag(1.0 / r)
        inv_r2 = np.diag(1.0 / r**2)
        adv = -1j * k * np.diag(self.W)

        def lap(s, mm):
            return (
                self.rad.D2[s] + inv_r @ self.rad.D1[s] - np.diag(mm**2 / r**2 + k**2)
            )

        L = np.zeros((3 * n, 3 * n), dtype=complex)
        R, T, Z = slice(0, n), slice(n, 2 * n), slice(2 * n, 3 * n)
        L[R, R] = nu * (lap(sv, m) - inv_r2) + adv
        L[R, T] = -nu * 2j * m * inv_r2
        L[T, T] = nu * (lap(sv, m) - inv_r2) + adv
        L[T, R] = nu * 2j * m * inv_r2
        L[Z, Z] = nu * lap(ss, m) + adv
        L[Z, R] = -np.diag(self.dW)
        return L

    def _mode_constraint_rows(self, m: int, k: float):
        """Pressure-gradient columns and divergence rows for one mode."""
        n = self.Nr
        r = self.r
        sv, ss = vector_parity(m), scalar_parity(m)
        ri = r[:-1]
        G = np.zeros((3 * n, n - 1), dtype=complex)
        G[0 : n - 1] = self.rad.Dp[ss]
        G[n : 2 * n - 1] = np.diag(1j * m / ri)
        G[2 * n : 3 * n - 1] = 1j * k * np.eye(n - 1)
        Dv = np.zeros((n - 1, 3 * n), dtype=complex)
        Dv[:, 0:n] = self.rad.D1[sv][:-1] + np.diag(1.0 / r)[:-1]
        Dv[:, n : 2 * n] = np.diag(1j * m / r)[:-1]
        Dv[:, 2 * n : 3 * n] = 1j * k * np.eye(n)[:-1]
        return G, Dv

    def _mode_block(self, m: int, k: float, mass: float, lin: float) -> np.ndarray:
        """Implicit block ``[mass I - lin L, G; BC; Div]`` for one mode."""
        n = self.Nr
        size = 4 * n - 1
        L = self._mode_linear_operator(m, k)
        G, Dv = self._mode_constraint_rows(m, k)
        A = np.zeros((size, size), dtype=complex)
        A[: 3 * n, : 3 * n] = mass * np.eye(3 * n) - lin * L
        A[: 3 * n, 3 * n :] = G
        for c in range(3):
            wall = c * n + n - 1
            A[wall, :] = 0.0
            A[wall, wall] = 1.0
        A[3 * n :, : 3 * n] = Dv
        if m == 0 and k == 0.0:
            # u_r == 0 by continuity + wall condition; pressure is a gauge.
            A[0:n, :] = 0.0
            A[0:n, 0:n] = np.eye(n)
            A[3 * n :, :] = 0.0
            A[3 * n :, 3 * n :] = np.eye(n - 1)
        return A

    def _build_time_operators(self) -> None:
        nt, nz, n = self.Ntheta, self.Nz, self.Nr
        L = np.zeros((nt, nz, 3 * n, 3 * n), dtype=complex)
        A_cn = np.zeros((nt, nz, 4 * n - 1, 4 * n - 1), dtype=complex)
        A_proj = np.zeros_like(A_cn)
        for i, m in enumerate(self.m):
            for j, k in enumerate(self.k):
                L[i, j] = self._mode_linear_operator(int(m), float(k))
                A_cn[i, j] = self._mode_block(int(m), float(k), 1.0 / self.dt, 0.5)
                A_proj[i, j] = self._mode_block(int(m), float(k), 1.0, 0.0)
        self.L_modes = jnp.asarray(L)
        flat = (nt * nz, 4 * n - 1, 4 * n - 1)
        self.cn_lu = _host_lu_factor(A_cn.reshape(flat))
        self.proj_lu = _host_lu_factor(A_proj.reshape(flat))
        rhs_mask = np.ones((nt, nz, 3, n))
        rhs_mask[..., -1] = 0.0  # wall rows
        zero_mode = (self.m == 0)[:, None] & (self.k == 0.0)[None, :]
        rhs_mask[zero_mode, 0, :] = 0.0  # u_r rows of the (0, 0) mode
        self._rhs_mask = jnp.asarray(rhs_mask.reshape(nt, nz, 3 * n))

    def set_dt(self, dt: float) -> None:
        self.dt = float(dt)
        self._build_time_operators()
        self._step_jit = jax.jit(self._step)
        self._rollout_cache.rebind(self._step)

    # ------------------------------------------------------- spectral tools
    def _dr(self, fhat: Array, vector: bool) -> Array:
        """Radial derivative of mode-stacked values ``(..., Ntheta, Nz, Nr)``."""
        even_out = jnp.einsum("ij,...j->...i", self._D1[-1 if vector else 1], fhat)
        odd_out = jnp.einsum("ij,...j->...i", self._D1[1 if vector else -1], fhat)
        return jnp.where(self._even, even_out, odd_out)

    def to_physical(self, fhat: Array) -> Array:
        return jnp.fft.ifft2(fhat, axes=(-3, -2), norm="forward").real

    def to_spectral(self, f: Array) -> Array:
        return jnp.fft.fft2(f, axes=(-3, -2), norm="forward")

    def hermitian_project(self, fhat: Array) -> Array:
        """Enforce ``f(-m,-k) = conj f(m,k)`` (real physical fields)."""
        mirror = jnp.conj(fhat[..., self._neg_m, :, :][..., :, self._neg_k, :])
        return 0.5 * (fhat + mirror)

    def _to_flat(self, uhat: Array) -> Array:
        return jnp.moveaxis(uhat, 0, -2).reshape(self.Ntheta, self.Nz, 3 * self.Nr)

    def _from_flat(self, flat: Array) -> Array:
        return jnp.moveaxis(flat.reshape(self.Ntheta, self.Nz, 3, self.Nr), -2, 0)

    def _solve_modes(self, lu, rhs_vel: Array) -> tuple[Array, Array]:
        nt, nz, n = self.Ntheta, self.Nz, self.Nr
        rhs = jnp.concatenate(
            [rhs_vel, jnp.zeros((nt, nz, n - 1), dtype=rhs_vel.dtype)], axis=-1
        ).reshape(nt * nz, 4 * n - 1)
        sol = jax.vmap(jsp_linalg.lu_solve)(lu, rhs).reshape(nt, nz, 4 * n - 1)
        return sol[..., : 3 * n], sol[..., 3 * n :]

    # ------------------------------------------------------- nonlinear term
    def nonlinear(self, uhat: Array) -> Array:
        """Dealiased ``-(u . grad) u`` in cylindrical components."""
        uhat = uhat * self.mask[None, :, :, None]
        r = self._r
        ur, ut, uz = (self.to_physical(uhat[c]) for c in range(3))
        grads = []
        for c in range(3):
            vector = c < 2
            grads.append(
                (
                    self.to_physical(self._dr(uhat[c], vector)),
                    self.to_physical(self._im * uhat[c]) / r,
                    self.to_physical(self._ik * uhat[c]),
                )
            )

        def adv(g):
            return ur * g[0] + ut * g[1] + uz * g[2]

        Nr_ = -(adv(grads[0]) - ut * ut / r)
        Nt_ = -(adv(grads[1]) + ur * ut / r)
        Nz_ = -adv(grads[2])
        out = self.to_spectral(jnp.stack([Nr_, Nt_, Nz_]))
        return out * self.mask[None, :, :, None]

    # ------------------------------------------------------------ stepping
    def _step(self, state: PipeState) -> PipeState:
        Nn = self.nonlinear(state.u)
        # AB2 with variable-step weights (1 + r/2, -r/2), r = dt / dt_prev, so
        # set_dt() keeps second order; Euler on the bootstrap step.
        Nab = variable_ab2_extrapolate(
            Nn, state.N_prev, state.step > 0, self.dt, state.dt_prev
        )
        uflat = self._to_flat(state.u)
        Lu = jnp.einsum("abij,abj->abi", self.L_modes, uflat)
        rhs = (uflat / self.dt + 0.5 * Lu + self._to_flat(Nab)) * self._rhs_mask
        vel, p = self._solve_modes(self.cn_lu, rhs)
        # The (0, 0) block pins u_r = 0 and drops pressure; recover the mean
        # radial pressure from radial momentum, dp00/dr = N_r00 (u_r00 == 0 and
        # the m = 0 viscous r-row only acts on u_r), with gauge p00(r=0) = 0.
        p = p.at[0, 0].set(self._Pint @ Nab[0, 0, 0])
        p = p * self.mask[:, :, None]
        u_new = self._from_flat(vel) * self.mask[None, :, :, None]
        u_new = self.hermitian_project(u_new)
        return PipeState(
            u=u_new,
            p=p,
            N_prev=Nn,
            step=state.step + 1,
            dt_prev=jnp.asarray(self.dt, dtype=state.dt_prev.dtype),
        )

    def step(self, state: PipeState) -> PipeState:
        return self._step_jit(state)

    def solve(self, state: PipeState, steps: int) -> PipeState:
        """Advance ``steps`` CNAB2 steps (remat'd ``lax.scan``, cached per length)."""
        return self._rollout_cache(state, int(steps))

    # ---------------------------------------------------------- initialise
    def project(self, uhat: Array) -> PipeState:
        """Project a velocity onto discretely solenoidal fields with ``u(1)=0``.

        Content outside the dealiasing cutoff is removed (it is not evolved).
        The projection's Lagrange multiplier is not a dynamical pressure, so the
        returned state carries ``p = 0`` until the first step.
        """
        rhs = self._to_flat(uhat * self.mask[None, :, :, None]) * self._rhs_mask
        vel, p = self._solve_modes(self.proj_lu, rhs)
        u = self.hermitian_project(self._from_flat(vel) * self.mask[None, :, :, None])
        return self.state_from_spectral(u)

    def state_from_spectral(self, uhat: Array) -> PipeState:
        """Wrap spectral velocity in a fresh state (no history).

        Raises ``ValueError`` if ``uhat`` holds content outside the dealiasing
        cutoff, which the first step would otherwise delete silently.  Use
        :meth:`project` to truncate and project an arbitrary field instead.
        """
        if not isinstance(uhat, jax.core.Tracer):
            outside = np.asarray(uhat) * ~np.asarray(self.mask)[None, :, :, None]
            if np.any(outside != 0):
                raise ValueError(
                    "velocity has content outside the dealiasing cutoff that the "
                    "DNS does not evolve; increase Ntheta/Nz, use dealias=False, "
                    "or pass it through project()"
                )
        return PipeState(
            u=uhat,
            p=jnp.zeros((self.Ntheta, self.Nz, self.Nr - 1), dtype=uhat.dtype),
            N_prev=jnp.zeros_like(uhat),
            step=jnp.asarray(0, dtype=jnp.int32),
            dt_prev=jnp.asarray(self.dt),
        )

    def mesh(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Physical ``(theta, z, r)`` mesh with shape ``(Ntheta, Nz, Nr)``."""
        return np.meshgrid(self.theta, self.z, self.r, indexing="ij")

    def initial_state(self, amplitude: float = 0.05) -> PipeState:
        """Smooth solenoidal seed: toroidal + poloidal potentials, then projected.

        ``psi`` (toroidal) and ``chi`` (poloidal) are Cartesian-smooth
        (``r^m e^{i m theta}`` times polynomials in ``r^2``) and vanish at the
        wall to the order needed for no-slip, so ``u = curl(psi e_z) +
        curl curl(chi e_z)`` is regular, solenoidal and zero at ``r = 1``.
        """
        TH, Z, R = self.mesh()
        k0 = 2.0 * np.pi / self.Lz
        psi = (1 - R**2) ** 2 * (
            R * np.cos(TH) * np.cos(k0 * Z)
            + 0.5 * R**2 * np.sin(2 * TH) * np.cos(2 * k0 * Z)
        )
        chi = (1 - R**2) ** 3 * (
            np.sin(k0 * Z) + 0.5 * R * np.cos(TH) * np.sin(k0 * Z + 0.3)
        )
        psih = self.to_spectral(jnp.asarray(psi))
        chih = self.to_spectral(jnp.asarray(chi))
        r = self._r
        ur = self._im * psih / r + self._dr(self._ik * chih, vector=False)
        ut = -self._dr(psih, vector=False) + self._im * self._ik * chih / r
        lap_perp = (
            jnp.where(
                self._even,
                jnp.einsum("ij,...j->...i", self._D2[1], chih),
                jnp.einsum("ij,...j->...i", self._D2[-1], chih),
            )
            + self._dr(chih, vector=False) / r
            + (self._im**2) * chih / r**2
        )
        uz = -lap_perp
        uhat = jnp.stack([ur, ut, uz])
        u_phys = self.to_physical(uhat)
        scale = amplitude / jnp.max(jnp.abs(u_phys))
        return self.project(uhat * scale)

    # ---------------------------------------------------------- diagnostics
    def _radial_integral(self, fhat: Array, vector: bool) -> Array:
        """``sum_{m,k} int_0^1 |f_mk(r)|^2 r dr`` for mode-stacked values."""
        even = jnp.einsum("qj,...j->...q", self._Iq[-1 if vector else 1], fhat)
        odd = jnp.einsum("qj,...j->...q", self._Iq[1 if vector else -1], fhat)
        vals = jnp.where(self._even, even, odd)
        return jnp.sum(self._wq * jnp.abs(vals) ** 2)

    def kinetic_energy(self, state: PipeState) -> Array:
        """Perturbation energy ``1/2 int |u|^2 dV``."""
        total = sum(self._radial_integral(state.u[c], c < 2) for c in range(3))
        return 0.5 * (2.0 * np.pi * self.Lz) * total

    def divergence(self, uhat: Array) -> Array:
        r = self._r
        return (
            self._dr(uhat[0], True)
            + uhat[0] / r
            + self._im * uhat[1] / r
            + self._ik * uhat[2]
        )

    def divergence_linf(self, state: PipeState) -> Array:
        """Max |div u| over interior nodes (discretely enforced there)."""
        return jnp.max(jnp.abs(self.divergence(state.u)[..., :-1]))

    def mean_axial_profile(self, state: PipeState) -> Array:
        return jnp.asarray(self.W) + jnp.real(state.u[2, 0, 0])

    def diagnostics(self, state: PipeState) -> dict[str, Array]:
        uz00 = jnp.real(state.u[2, 0, 0])
        base_bulk = 0.5 if self.base_flow != "none" else 0.0
        bulk = base_bulk + 2.0 * jnp.sum(self._wq * (self._Iq[1] @ uz00))
        wall_shear = -(jnp.asarray(self.dW[-1]) + self._D1[1][-1] @ uz00)
        nonaxi = state.u.at[:, 0, :, :].set(0.0)
        return {
            "Epert": self.kinetic_energy(state),
            "E_nonaxisymmetric": self.kinetic_energy(
                PipeState(nonaxi, state.p, state.N_prev, state.step, state.dt_prev)
            ),
            "U_bulk": bulk,
            "wall_shear": wall_shear,
            "divergence_linf": self.divergence_linf(state),
        }

    # ------------------------------------------------------- linear analysis
    def _linear_pencil(self, m: int, k: float) -> tuple[np.ndarray, np.ndarray]:
        """``(A, M)`` with ``A = [L, -G; BC; Div]`` and ``M`` the interior identity."""
        n = self.Nr
        size = 4 * n - 1
        L = self._mode_linear_operator(int(m), float(k))
        G, Dv = self._mode_constraint_rows(int(m), float(k))
        A = np.zeros((size, size), dtype=complex)
        M = np.zeros((size, size))
        A[: 3 * n, : 3 * n] = L
        A[: 3 * n, 3 * n :] = -G
        M[: 3 * n, : 3 * n] = np.eye(3 * n)
        for c in range(3):
            wall = c * n + n - 1
            A[wall, :] = 0.0
            A[wall, wall] = 1.0
            M[wall, wall] = 0.0
        A[3 * n :, : 3 * n] = Dv
        if int(m) == 0 and float(k) == 0.0:
            A[0:n, :] = 0.0
            A[0:n, 0:n] = np.eye(n)
            M[0:n, :] = 0.0
            A[3 * n :, :] = 0.0
            A[3 * n :, 3 * n :] = np.eye(n - 1)
        return A, M

    def linear_eigenvalues(self, m: int, k: float) -> np.ndarray:
        """Finite eigenvalues of the semi-discrete linear operator for ``(m, k)``.

        These are the temporal eigenvalues ``lam`` of perturbations
        ``u(r) exp(lam t + i m theta + i k z)``, sorted by decreasing real part.
        """
        lam, _ = self.linear_eigenmodes(m, k)
        return lam

    def linear_eigenmodes(self, m: int, k: float) -> tuple[np.ndarray, np.ndarray]:
        """Eigenvalues and velocity eigenvectors ``(n_modes, 3, Nr)`` for ``(m, k)``."""
        import scipy.linalg

        A, M = self._linear_pencil(m, k)
        lam, vec = scipy.linalg.eig(A, M)
        keep = np.isfinite(lam) & (np.abs(lam) < 1e8)
        lam, vec = lam[keep], vec[:, keep]
        order = np.argsort(-lam.real)
        n = self.Nr
        modes = vec[: 3 * n, order].T.reshape(-1, 3, n)
        return lam[order], modes

    def state_from_mode(
        self, m_index: int, k_index: int, mode: np.ndarray, amplitude: float
    ) -> PipeState:
        """Real-field state: ``mode`` at Fourier indices ``(m, k)`` plus conjugate.

        The mode must be one the dealiased DNS evolves; eigenvalues of other
        modes remain available through :meth:`linear_eigenmodes`.
        """
        i_match = np.flatnonzero(self.m == m_index)
        j_match = np.flatnonzero(self.k_index == k_index)
        if i_match.size == 0 or j_match.size == 0:
            raise ValueError(
                f"mode (m={m_index}, k_index={k_index}) is not on the "
                f"Ntheta={self.Ntheta}, Nz={self.Nz} Fourier grid"
            )
        i, j = int(i_match[0]), int(j_match[0])
        if not bool(self.mask[i, j]):
            rule = "2/3-rule" if self.dealias else "Nyquist"
            raise ValueError(
                f"mode (m={m_index}, k_index={k_index}) lies outside the {rule} "
                "cutoff and would be removed by the first step; increase "
                "Ntheta/Nz or construct the solver with dealias=False"
            )
        uhat = np.zeros((3, self.Ntheta, self.Nz, self.Nr), dtype=complex)
        mode = np.asarray(mode, dtype=complex)
        if self._neg_m[i] == i and self._neg_k[j] == j:
            # Self-conjugate (e.g. (0, 0)): the real field keeps only 2 Re(mode),
            # so fix the eigenvector's arbitrary phase to make it real.
            peak = mode.flat[np.argmax(np.abs(mode))]
            mode = mode * (np.abs(peak) / peak)
        scale = amplitude / np.max(np.abs(mode))
        uhat[:, i, j] += scale * mode
        uhat[:, self._neg_m[i], self._neg_k[j]] += np.conj(scale * mode)
        return self.state_from_spectral(jnp.asarray(uhat))

    def energy_transfer(self, uhat: Array, Nhat: Array) -> Array:
        """``int u . N dV`` (zero for an energy-conserving nonlinear term)."""

        def cross(f, g, vector):
            ev = jnp.einsum("qj,...j->...q", self._Iq[-1 if vector else 1], f)
            od = jnp.einsum("qj,...j->...q", self._Iq[1 if vector else -1], f)
            gv = jnp.einsum("qj,...j->...q", self._Iq[-1 if vector else 1], g)
            go = jnp.einsum("qj,...j->...q", self._Iq[1 if vector else -1], g)
            fv = jnp.where(self._even, ev, od)
            gg = jnp.where(self._even, gv, go)
            return jnp.sum(self._wq * jnp.real(jnp.conj(fv) * gg))

        total = sum(cross(uhat[c], Nhat[c], c < 2) for c in range(3))
        return (2.0 * np.pi * self.Lz) * total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--Nr", type=int, default=24)
    parser.add_argument("--Ntheta", type=int, default=16)
    parser.add_argument("--Nz", type=int, default=16)
    parser.add_argument("--Lz", type=float, default=2.0 * math.pi)
    parser.add_argument("--Re", type=float, default=2000.0)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--amp", type=float, default=0.05)
    parser.add_argument("--print-every", type=int, default=20)
    args = parser.parse_args()

    solver = PipeFlow3DJax(
        Nr=args.Nr, Ntheta=args.Ntheta, Nz=args.Nz, Lz=args.Lz, Re=args.Re, dt=args.dt
    )
    state = solver.initial_state(args.amp)
    done = 0
    while True:
        diag = solver.diagnostics(state)
        values = " ".join(f"{key}={float(val):.6e}" for key, val in diag.items())
        print(f"step={done} t={done * args.dt:.4f} {values}")
        if done >= args.steps:
            break
        chunk = min(args.print_every, args.steps - done)
        state = solver.solve(state, chunk)
        done += chunk


if __name__ == "__main__":
    main()
