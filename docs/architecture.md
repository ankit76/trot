# Architecture Overview

## AFQMC background

Auxiliary Field Quantum Monte Carlo (AFQMC) computes low-lying electronic states
by stochastically propagating a population of **walkers** (Slater
determinants) in imaginary time. At each time step a **propagator** applies a
Trotter-decomposed exponential of the Hamiltonian, using random **auxiliary
fields** sampled via the Hubbard-Stratonovich transformation. A trial wave
function, called the **guide**, supplies the quantities needed for importance
sampling and the phaseless constraint that controls the sign problem.
**Measurements** (energy, density matrices, etc.) are taken as mixed estimators
at the end of each block of propagation steps. The guide can also supply the
energy measurement, or a separate **estimator** can measure the energy on the
same walkers. See [Motta and Zhang, 2017](https://arxiv.org/pdf/1711.02242) for a comprehensive review
of _ab initio_ AFQMC. The code in this package is based on JAX, enabling end-to-end
automatic differentiation, JIT compilation, vectorization, and GPU acceleration.

---

## Code layout

```
trot/
|-- __init__.py
|-- afqmc.py                 High-level AFQMC driver class
|-- config.py                JAX configuration (GPU, precision, logging)
|-- staging.py               Convert PySCF objects to StagedInputs
|-- setup.py                 Assemble a runnable Job from staged inputs
|-- driver.py                QMC execution loop (equilibration + sampling)
|-- runtime_layout.py        Prepare the Hamiltonian and contexts for execution
|-- walkers.py               Walker init, orthogonalization, stochastic reconfiguration
|-- sharding.py              JAX multidevice sharding utilities
|-- stat_utils.py            Gamma and blocking analysis, outlier rejection
|-- sample_io.py             Save raw production-block measurements
|-- testing.py               Testing helpers
|-- lattices.py              Lattices for models
|-- vap.py                   Symmetry projected GHF (variation after projection)
|
|-- core/
|   |-- __init__.py
|   |-- system.py            System dataclass, WalkerKind type
|   |-- typing.py            Shared type aliases (ham_data, trial_data, etc.)
|   |-- ops.py               TrialOps, MeasOps, EstimatorOps and HamOps
|   +-- levels.py            MLMC level specifications (LevelSpec, LevelPack)
|
|-- ham/
|   |-- __init__.py
|   |-- chol.py              HamChol (Cholesky-decomposed Hamiltonian)
|   +-- hubbard.py           Hubbard model Hamiltonian
|
|-- trial/
|   Trial wave function data and operations
|   +-- builders.py          Construct reusable guides and estimators
|
|-- meas/
|   Contains measurement operations for various trial types
|
|-- prop/
|   |-- __init__.py
|   |-- types.py             PropState, QmcParams, PropOps
|   |-- afqmc.py             AFQMC propagation (init + step)
|   |-- blocks.py            Block execution
|   |-- chol_afqmc_ops.py    Low level Cholesky AFQMC operations
|   |-- cpmc.py              CPMC propagation with fast updates
|   |-- cpmc_slow.py         CPMC propagation without fast updates
|   |-- hubbard_cpmc_ops.py  Low level Hubbard model CPMC operations
|   +-- utils.py             Propagation utilities
```

---

## Calculation flow

A simulation passes through **staging**, **job assembly**, and
**QMC execution**.

```
PySCF object (RHF / UHF / GHF / CCSD / UCCSD)
  |
  |  staging.stage()
  v
StagedInputs  (HamInput + TrialInput + metadata)
  |                    \--- optionally cached as HDF5
  |  setup.setup()
  v
Job  (System + QmcParams + HamChol + guide + optional estimator + ops)
  |
  |  Job.kernel()  -->  run_qmc() or run_mixed_estimator_qmc()
  v
+---------------------------------------------------------------+
| QMC loop                                                      |
|                                                               |
|  1. Build prop_ctx (Trotter operators, MF shifts)             |
|  2. Build measurement contexts (e.g. half-rotated integrals)  |
|  3. Initialise walkers from trial RDM1                        |
|                                                               |
|  4. Equilibration  (n_eql_blocks)                             |
|     for each block:                                           |
|       - n_prop_steps AFQMC steps (sample fields, propagate,   |
|         update weights, population control)                   |
|       - orthogonalise walkers (QR)                            |
|       - measure energy or projected-estimator components      |
|       - stochastic reconfiguration                            |
|                                                               |
|  5. Sampling  (n_blocks)                                      |
|       record raw block measurements and weights               |
|                                                               |
|  6. Estimate the energy and its Gamma or blocking error       |
+---------------------------------------------------------------+
  |
  v
QmcResult or MixedEstimatorQmcResult
```

**Staging** (`staging.py`) takes a PySCF mean field or coupled cluster object
and produces `StagedInputs`, which holds the Cholesky-decomposed Hamiltonian
(`HamInput`), trial wave function data (`TrialInput`), and metadata. An HDF5
archive lets several jobs reuse the same staged inputs.

**Job assembly** (`setup.py`) converts `StagedInputs` into JAX arrays,
selects the guide, measurement and propagation operations, and bundles them
into a `Job`. When a separate energy estimator is requested, the job also
holds its data and operations.

**QMC execution** (`driver.py`) runs the equilibration and sampling loops,
calling JIT-compiled block functions with `jax.lax.scan`. For standard
phaseless AFQMC, `Job.kernel()` calls `run_qmc()` for guide-energy measurements
and `run_mixed_estimator_qmc()` for a separate projected estimator. Both
drivers retain the production-block history. The default reported standard
error uses the Gamma method.

---

## Key objects

| Type | Module | Role |
| --- | --- | --- |
| `System` | `core/system.py` | Static system config: `norb`, `nelec`, `walker_kind` |
| `HamChol` | `ham/chol.py` | Cholesky decomposed Hamiltonian (`h0`, `h1`, `chol`). |
| `QmcParams` | `prop/types.py` | QMC parameters: `dt`, `n_walkers`, `n_blocks`, `seed`, etc. |
| `PropState` | `prop/types.py` | Immutable simulation state (`NamedTuple`): walkers, weights, overlaps, RNG key, energy shift. Each step returns a new instance |
| `trial_data` | `trial/*.py` | Trial wave function data (e.g. MO and CI coefficients). |
| `TrialOps` | `core/ops.py` | Trial wave function operations: `overlap`, `get_rdm1`, optional CPMC functions |
| `MeasOps` | `core/ops.py` | Guide measurement operations, including force bias, local energy, and optional observables. |
| `EstimatorOps` | `core/ops.py` | Reference overlap, per-walker components, and the rule for combining component means into the projected energy. |
| `PropOps` | `prop/types.py` | Propagation operations: `init_prop_state`, `build_prop_ctx`, `step` |
| `meas_ctx` | `meas/*.py` | Measurement intermediates such as half-rotated integrals, prepared for reuse across blocks. |
| `prop_ctx` | `prop/chol_afqmc_ops.py` | Propagation intermediates such as Trotter operators, mean-field shifts, and Cholesky factors, reused at each step. |
| `Job` | `setup.py` | Runnable bundle assembled by `setup()`. Its `kernel()` prepares the runtime inputs and dispatches to the driver. |
| `StagedInputs` | `staging.py` | Intermediate representation: `HamInput` + `TrialInput` + metadata, can be serialized to disk |

### When to use which container

Objects that flow through JAX transformations (`jit`, `lax.scan`, `vmap`) as
dynamic values must be **JAX pytrees** so their array leaves can be traced.

- **`NamedTuple` (as pytree)** — automatically a pytree with all fields as
  children. Good when every field is a JAX array and no validation or
  defaults are needed. Used for `PropState` (threaded through `lax.scan`
  each step).
- **`NamedTuple` (as record)** — also useful as a lightweight immutable
  record even when pytree behaviour is not needed, as long as you don't
  need methods or `default_factory`. Used for `TrialOps` (a simple bag of
  callables with `None` defaults, captured in JIT closures).
- **Frozen dataclass registered as a pytree** — useful when an object carries
  both arrays and static metadata. For example, `HamChol` exposes its integral
  arrays to JAX and keeps the basis label as metadata. Many measurement and
  propagation contexts follow this pattern.
- **Plain `@dataclass(frozen=True)` (not a pytree)** — for objects that are
  never traced: static configuration captured in JIT closures or passed via
  `static_argnames`. Preferred over `NamedTuple` when you need methods or
  `field(default_factory=...)`. Used for `QmcParams`, `System`, `MeasOps`
  (which has helper methods like `require_kernel()`), and `PropOps`.

Note that large objects like the Hamiltonian should not be closed over in JIT
closures as they can lead to excessive compilation time and memory usage.

---

## Walker and Hamiltonian representations

The `WalkerKind` literal (`"restricted"`, `"unrestricted"`, `"generalized"`)
determines how walker Slater determinants are stored. All walker arrays are complex
in _ab initio_ AFQMC. The Hamiltonian basis and walker kind together determine
which measurement kernel applies. For example, the suffix `_uw_rh` denotes
unrestricted walkers and a restricted Hamiltonian.

### Restricted

A single spatial coefficient matrix represents both spins. For the usual
ordering $n_\uparrow \ge n_\downarrow$, the shape is

```
walkers: (n_walkers, norb, n_occ)
```

where `n_occ = nup`. Both spins use the leading columns for their occupied orbitals.

### Unrestricted

Each spin has its own spatial coefficient matrix.

```
walkers: (w_alpha, w_beta)
  w_alpha: (n_walkers, norb, nup)
  w_beta:  (n_walkers, norb, ndn)
```

### Generalized

A single matrix spans both spins and can mix them within a column.

```
walkers: (n_walkers, 2*norb, ne)      where ne = nup + ndn
```

Trial type and walker kind are separate choices. For example, an unrestricted
CCSD input can supply a UCISD guide for restricted walkers. Each factory
selects the combinations its kernels support. The restricted CISD mode
implementation requires restricted walkers with equal spin populations.

---

## Module summaries

### `ham/` -- Hamiltonian

Stores the molecular Hamiltonian in Cholesky decomposed form. `HamChol` holds
the scalar energy `h0`, one body integrals `h1`, and Cholesky vectors `chol`.
`HamChol` is a JAX pytree so it flows through `jit` and `lax.scan` without special handling.
The module also provides `hubbard.py` for lattice model Hamiltonians.

### `trial/` -- Trial Wave functions

Each module defines a frozen dataclass for trial data (e.g. `RhfTrial`,
`CisdTrial`, `UcisdTrial`), trial related functions like overlap, and a
factory `make_<kind>_trial_ops(sys)` that returns a `TrialOps` bundle with
the correct overlap function for the current walker type. Supported trial
types include RHF, UHF, GHF, CISD, UCISD, GCISD, CIS, EOM-CISD, and multi-GHF.

For prototyping, the automatic measurement kernels obtain the force bias and
local energy by differentiating the trial overlap. See [trial/auto.py](../trot/trial/auto.py)
and [meas/auto.py](../trot/meas/auto.py).

[trial/builders.py](../trot/trial/builders.py) packages trial data and
operations into a `Guide` or `Estimator`. The public factories `make_guide()`
and `make_estimator()` let several jobs reuse those objects.

### `meas/` -- Measurements

The measurement modules are organized by trial type. A typical
`make_<kind>_meas_ops(sys)` factory returns a `MeasOps` with energy and force
bias kernels and optional observables such as `rdm1`. Measurement contexts
(`meas_ctx`) hold intermediates such as half-rotated integrals for reuse
across walkers and blocks.

A projected estimator can measure several components. For PT-CCSD, the
driver accumulates the components and their weights over production blocks.
The estimator then combines their weighted means to obtain the final energy.

### `prop/` -- Propagation

Drives the imaginary time evolution. `types.py` defines `QmcParams`,
`PropState`, and `PropOps`. `afqmc.py` implements the standard phaseless
AFQMC step (auxiliary field sampling, Trotter propagation, importance sampling and constraint,
population control). `chol_afqmc_ops.py` contains low-level
Cholesky specific operations (Trotter exponentials, mean field shifts).
`blocks.py` packages a full block of propagation steps plus walker
orthogonalisation, measurement, and stochastic reconfiguration.

`cpmc.py` implements constrained path Monte Carlo as an alternative
propagation method for Hubbard models.

### `core/` -- Core Types

Defines the basic types: `System` and `WalkerKind` (`system.py`),
operation interfaces `TrialOps`, `MeasOps`, `EstimatorOps`, and `HamOps`
(`ops.py`), type aliases
(`typing.py`), and MLMC level specifications `LevelSpec` / `LevelPack`
(`levels.py`).

---

## Entry points

The package offers three levels of API, from highest to lowest:

### 1. `AFQMC` class (high-level)

Defined in `afqmc.py`. Accepts a PySCF mean field or coupled cluster object
and handles staging, job assembly, and execution internally:

```python
from trot import AFQMC

afqmc = AFQMC(mf, norb_frozen_core=1, n_walkers=200, n_blocks=200)
mean, err = afqmc.kernel()
```

Here `mf` is a converged PySCF mean-field calculation. Key attributes include
`walker_kind`, `mixed_precision`, `staged`, `job`, `e_tot`, and `e_err`.
The full result is available as `afqmc.qmc_result`.

With a fresh CCSD or UCCSD input and restricted walkers, `AFQMC(mycc)` uses a
CISD guide and measures the Thouless PT-CCSD energy deterministically.
Measuring the CISD guide energy alongside PT-CCSD is opt-in
(`measure_guide_energy=True`).

### 2. `setup()` function (mid-level)

Defined in `setup.py`. Builds a `Job` from a PySCF object, `StagedInputs`, or
an HDF5 cache path, with full control over walker kind, precision, QMC
parameters, and custom operation overrides:

```python
from trot.setup import setup

job = setup(mf, walker_kind="restricted", mixed_precision=False)
result = job.kernel()
mean, err = result.mean_energy, result.stderr_energy
block_e, block_w = result.block_energies, result.block_weights
```

### 3. `run_qmc()` / `run_qmc_energy()` (low-level)

Defined in `driver.py`. Operates directly on prebuilt components. Useful
when you need to supply a custom `PropState`, swap out individual operation
bundles, request specific observables, or resume a run:

```python
from trot.driver import run_qmc

result = run_qmc(
    sys=sys,
    params=params,
    ham_data=ham_data,
    trial_data=trial_data,
    trial_ops=trial_ops,
    meas_ops=meas_ops,
    prop_ops=prop_ops,
    block_fn=block_fn,
    observable_names=("rdm1",),
)
```

`run_qmc` returns a `QmcResult` namedtuple with `mean_energy`,
`stderr_energy`, `block_energies`, `block_weights`, `block_observables`, and
`observable_means`. The convenience wrapper `run_qmc_energy` returns only
`(mean, stderr, block_energies, block_weights)`.

## Further reading

- [Coupled-cluster guides and estimators](cc_trials.md) covers selecting the two roles, caching modes, compression, and pair sampling.
- [AFQMC runtime](afqmc_runtime.md) covers initialization, sharding, walker chunking, and production samples.
- [Coupled-cluster measurement kernels](cc_measurements.md) describes the dense and mode contractions and their memory requirements.
