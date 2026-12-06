# jaxfun — canonical wall-bounded flows fork

This is **[fnauman/jaxfun](https://github.com/fnauman/jaxfun)**, a fork of
[spectralDNS/jaxfun](https://github.com/spectralDNS/jaxfun) (Mikael Mortensen,
August Femtehjell). Upstream is a JAX spectral-Galerkin / PINN toolkit for
differentiable PDE prototyping. This fork adds differentiable JAX solvers for the
canonical wall-bounded flows, in hydrodynamic and MHD form, together with the
shenfun reference solvers and the parity/validation layer used to check them.

It is maintained as a **secondary implementation**: a compact, differentiable
cross-check for a primary solver, not a full-featured DNS code.

[![Tests](https://github.com/fnauman/jaxfun/actions/workflows/pytest.yml/badge.svg)](https://github.com/fnauman/jaxfun/actions/workflows/pytest.yml)
[![License](https://img.shields.io/badge/License-BSD_2--Clause-orange.svg)](https://opensource.org/licenses/BSD-2-Clause)
[![Python 3.12](https://img.shields.io/badge/python-3.12+-brightgreen.svg)](pyproject.toml)

## Canonical flows

All solvers are pure JAX (`jit`-compiled, `scan` rollouts with
`jax.checkpoint`, differentiable end to end) and run in float64 by default.
Axes: plane flows use `x` wall-normal, `y` streamwise, `z` spanwise; cylindrical
flows use `(r, theta, z)`.

| Flow | Physics | Entry point | Formulation | Validation anchor |
|---|---|---|---|---|
| Plane Couette | hydro, 3D | `examples/pcf_fluctuations_jax.py` | KMM (wall-normal velocity/vorticity), Chebyshev/Legendre Galerkin × Fourier² | live shenfun parity + committed goldens |
| Plane Couette | MHD/MRI, 3D | `examples/pcf_mhd_mri_shearpy_jax.py`, `examples/pcf_mhd_jax.py` | KMM + vector potential `B = B0 + curl(A)`; conducting or insulating walls; optional rotation/shear | div B at round-off; linear eigenvalue anchors |
| Channel (plane Poiseuille) | hydro, 3D | `examples/channelflow_kmm.py` (`KMM(dpdy=...)`) | KMM, pressure-gradient driven | Poiseuille steady-state golden |
| Channel (plane Poiseuille) | MHD, 3D | `examples/channel_mhd_jax.py` **(new)** | KMM fluctuations about `U = 1 - x²` + vector potential; conducting walls; imposed streamwise/spanwise `B0` | Tollmien–Schlichting growth rate at Re=10⁴, α=1 matches Orszag (1971) to ~1e-5; div u, div B at round-off |
| Taylor–Couette | hydro, 3D | `examples/taylor_couette_dns_jax.py` (`--Ntheta > 0`) | Fourier(θ, z) × Galerkin(r), per-mode coupled blocks | live shenfun parity + goldens |
| Taylor–Couette | MHD/MRI, 3D | `examples/taylor_couette_vp_jax.py` | vector potential, conducting or insulating (Bessel matching) walls | eigenvalue anchors, whole-horizon solenoidal gates |
| Pipe | hydro, axisymmetric | `examples/pipe_flow_dns_jax.py` | Hagen–Poiseuille / Womersley Bessel oracles | committed pipe goldens |
| Pipe | hydro, 3D | `examples/pipe_flow_3d_jax.py` **(new)** | perturbations about Hagen–Poiseuille; Fourier(θ, z) × parity-folded Chebyshev collocation in r (no axis node), `P_N–P_{N-2}` pressure, CNAB2 | Stokes spectrum = Bessel zeros (m=0..3); least-stable HPF eigenvalue at Re=3000 matches the tabulated value (Schmid & Henningson 2001) and an independent Shen-Galerkin pipe solver to 10 digits; energy-neutral nonlinear term; 2nd-order DNS decay |

**Not implemented:** pipe MHD; Hartmann (wall-normal field) channel flow;
insulating walls for channel MHD. Stress-free walls are not available anywhere.
The status of each production campaign and its goldens (qualified, quarantined,
finite-divergence-only, ...) is tracked in
[`production/README.md`](production/README.md) and
[`production/KNOWN_ISSUES.md`](production/KNOWN_ISSUES.md).

### Running

Install the locked environment (Python 3.12) with `uv sync`. Run all commands
from the repository root.

```bash
# Plane Couette hydro / rotating MHD (vector potential)
uv run python examples/pcf_fluctuations_jax.py --steps 100
uv run python examples/pcf_mhd_mri_shearpy_jax.py --steps 100 --omega 0.6667 --shear 1.0

# Channel hydro (production spec, compared against its golden) and channel MHD
uv run python -m production.run_problem --config production/examples/channel_poiseuille_hydro_v1.json --out runs/channel --compare-golden
uv run python examples/channel_mhd_jax.py --Re 2000 --B0 0.0 0.1 --steps 200

# Taylor-Couette 3D hydro / 3D vector-potential MHD
uv run python examples/taylor_couette_dns_jax.py --Ntheta 8 --steps 100
uv run python examples/taylor_couette_vp_jax.py --Ntheta 8 --steps 100

# Pipe: 3D DNS about Hagen-Poiseuille
uv run python examples/pipe_flow_3d_jax.py --Re 2000 --Nr 24 --Ntheta 16 --Nz 16 --steps 500
```

Each solver also has a Python API: build the class, take `initial_state()`, then
call `solve(state, steps)` and `diagnostics(state)`. The tests in
[`tests/couette/`](tests/couette/) are the most compact usage examples.

### Conventions worth knowing

- **Reynolds numbers.** PCF: wall speed and half-gap. Channel: centreline
  velocity and half-height (`U = 1 - x²`, laminar bulk velocity `2/3`). Pipe:
  `Re = U_c R / nu`, which equals `U_b D / nu`.
- **Driving.** Channel MHD and the 3D pipe evolve perturbations at constant mean
  pressure gradient, so the laminar profile is an exact steady state. They are
  not constant-flux.
- **Magnetic divergence.** Only the vector-potential paths keep `div B = 0` to
  round-off. The primitive-`b` solvers (`pcf_mri_primitive_jax.py` and the
  `--mhd` path of `taylor_couette_dns_jax.py`) are kept for parity only.
- **Pipe radial resolution.** Collocation in `r` is not dealiased, and the
  smallest radius is about `pi/(4 Nr)`, which limits explicit time steps near the
  axis.

## Relationship to upstream

This fork branched from upstream at `2b337b5` (spectralDNS/jaxfun#50, June 2026)
and has not been synced since. Upstream has moved on substantially: function
spaces were renamed, the ultraspherical polynomials were rescaled, Petrov-Galerkin
and tau spaces were simplified, new integrators were added, and it gained a very
fast turbulent channel solver (`examples/navierstokes/3D/TurbulentChannel3D.py`).
A trial merge conflicts in 23 core files (`la/tpmatrix.py`,
`galerkin/tensorproductspace.py`, `galerkin/composite.py`, the polynomial
families, the integrators). Merging would also mean re-validating every golden
and parity anchor in this fork, so it has been deliberately deferred.

- For a fast production **channel** DNS, use upstream's `TurbulentChannel3D`.
- The flows above are this fork's scope. Upstream does not have pipe,
  Taylor–Couette or MHD solvers.
- Fork-specific work is proposed through pull requests against this fork's
  `main`, not upstream.

## The underlying library

The Galerkin/PINN toolkit itself is upstream jaxfun as of the fork point, plus
fork extensions (`la/eig.py`, `integrators/cnab2.py`, `integrators/sbdf3.py`,
`integrators/imex_rk.py`, `io/`, `diagnostics.py`, a Hermitian Fourier path and
dense tensor-product mode solvers):

- Orthogonal polynomial and Fourier bases (Chebyshev, Legendre, Jacobi, ...)
- Tensor-product, direct-sum and coupled spaces with boundary conditions
- SymPy form language and assembly of bilinear/linear forms; curvilinear coordinates
- JAX forward/backward transforms; PINNs via Flax

```python
from jaxfun.galerkin import Chebyshev, TensorProduct, TestFunction, TrialFunction
from jaxfun.galerkin.inner import inner
from jaxfun.operators import Div, Grad

C = Chebyshev.Chebyshev(16)
T = TensorProduct((C, C))
A = inner(Div(Grad(TrialFunction(T))) * TestFunction(T))
```

`integration_weights()` is the unweighted physical-volume measure;
`quadrature_weights()` is the basis orthogonality measure used by Galerkin
transforms and weak forms. Use the former (or `integrate()`) for physical
diagnostics.

## Repository layout

| Path | Contents |
|---|---|
| `examples/*_jax.py`, `examples/channelflow_kmm.py` | JAX flow solvers listed above |
| `couette/` | shenfun reference solvers (parity ground truth); see [`couette/README_Couette.md`](couette/README_Couette.md) |
| `production/` | problem specs, goldens, parity/oracle runners, campaign tooling |
| `tests/couette/` | solver validation; `tests/production/` parity and contract tests |
| `src/jaxfun/` | library |

## Development

```bash
uv run pytest                      # fast default tier
uv run pytest -m smoke             # smoke tier
uv run pytest -m "not gpu"         # everything except GPU-only tests
uv run pre-commit run --all-files  # lint and format
```

See [`docs/testing.md`](docs/testing.md) for the marker guide and CI tiers.

## License

BSD 2-Clause; see [LICENSE](LICENSE). Upstream authors: Mikael Mortensen
(mikaem@math.uio.no) and August Femtehjell (august.femtehjell@uio.no).
