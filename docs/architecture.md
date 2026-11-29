# Architecture Overview

## AFQMC background

Auxiliary Field Quantum Monte Carlo (AFQMC) computes low-lying electronic states
by stochastically propagating a population of **walkers** (Slater
determinants) in imaginary time. At each time step a **propagator** applies a
Trotter-decomposed exponential of the Hamiltonian, using random **auxiliary
fields** sampled via the Hubbard-Stratonovich transformation. A **trial
wave function** supplies the quantities needed for importance
sampling and the phaseless constraint that controls the sign problem.
**Measurements** (energy, density matrices, etc.) are taken as mixed estimators
between the walkers and the trial at the end of each block of propagation
steps. See [Motta and Zhang, 2017](https://arxiv.org/pdf/1711.02242) for a comprehensive review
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
|-- walkers.py               Walker init, orthogonalization, stochastic reconfiguration
|-- sharding.py              JAX multidevice sharding utilities
|-- pair_sampling_runtime.py Install frozen local Cholesky sampling in QMC drivers
|-- stat_utils.py            Blocking analysis and outlier rejection
|-- testing.py               Testing helpers
|-- lattices.py              Lattices for models
|-- vap.py                   Symmetry projected GHF (variation after projection)
|
|-- core/
|   |-- __init__.py
|   |-- system.py            System dataclass, WalkerKind type
|   |-- typing.py            Shared type aliases (ham_data, trial_data, etc.)
|   |-- ops.py               TrialOps, MeasOps, HamOps protocols
|   +-- levels.py            MLMC level specifications (LevelSpec, LevelPack)
|
|-- ham/
|   |-- __init__.py
|   |-- chol.py              HamChol (Cholesky-decomposed Hamiltonian)
|   +-- hubbard.py           Hubbard model Hamiltonian
|
|-- trial/
|   Includes trial wave function data and operations for various trial types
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

Matrix products use JAX's faster `"default"` precision policy. To request
`"highest"` precision globally, call
`trot.config.configure_once(matmul_precision="highest")` before importing
`trot.afqmc`, or set `JAX_DEFAULT_MATMUL_PRECISION=highest` before starting
Python. An explicit argument overrides the environment setting. This policy
controls matrix-product arithmetic independently of mixed-precision array
storage; selecting `"highest"` does not promote float32 arrays to float64.

GPU configuration adds two defaults to `XLA_FLAGS` before JAX initializes:
`--xla_gpu_nccl_termination_timeout_seconds=1800` and
`--xla_gpu_nccl_terminate_on_error=true`. The first aborts the process when
GPU ranks cannot complete an NCCL communicator rendezvous, including the case
where an out-of-memory error prevents one rank from joining `Acquire clique`.
XLA emits its initial warning after 10 seconds and allows another 30 minutes
before terminating. A warning alone is not fatal: slow communicator
initialization can recover within the grace period. The second setting makes
detected asynchronous collective errors
fatal. These controls bound native synchronization failures; they do not impose
a time limit on compilation, calibration, or a sampling block. They also do not
cover every possible GPU hang or prevent allocation failures.

Call `config.configure_once(...)` before importing JAX. Explicit settings already
present in `XLA_FLAGS` take precedence, and unrelated flags are preserved.
The fatal exit is handled by the existing batch script's `set -e`, allowing the
allocation to end instead of remaining alive with idle GPUs. Configure these
settings when launching a new process; they cannot change an already running job.
The behavior follows XLA's [GPU clique handling](https://github.com/openxla/xla/blob/main/xla/backends/gpu/collectives/gpu_cliques.cc)
and [rendezvous timeout](https://github.com/openxla/xla/blob/main/xla/service/rendezvous.cc).

With mixed precision, the FP32 VHS Cholesky copy stores only the upper triangle
for real factors, assuming the symmetric matrices produced by molecular staging.
This decision uses the input dtype only; no numerical symmetry scan is performed.
Complex factors remain unpacked. Full-precision propagation retains its unpacked
default, and matrix-product precision is unchanged.

Use `setup(..., prop_kwargs={"packed_cholesky": False})` or
`Afqmc(...).build_job(prop_kwargs={"packed_cholesky": False})` to opt out. Callers
supplying nonsymmetric real factors must use this override. Low-level
`make_prop_ops(..., packed_cholesky=None)` uses the automatic policy; explicit
`True` also packs real factors in full precision. The resolved layout is printed
at setup. Device setup and HF/dense-CISD host setup use the same policy.
Measurement storage and the staging archive format are unchanged.

Dense restricted PT2-CCSD energy measurement honors `mixed_precision=True`
for its expensive two-body doubles contractions. It retains the input precision
for Green functions, Green/Cholesky products, HF exchange, the overlap component,
one-body terms, Coulomb dots, scalar reductions, and the final connected-energy
subtraction. For double-precision inputs these retained operations use
FP64/complex128; the large T2 products use FP32/complex64 with the matrix-product
policy. Both precision paths factor the transition Green function as
`G = C @ R`, where `R` has shape `(nocc, norb)`, and precompute
`rot_chol[g] = C.T @ chol[g]` once in the measurement context. Exchange uses
occupied-space matrices; the other per-Cholesky products have shape
`(nocc, norb)`. This removes the full orbital-space cubic matrix products from
the Cholesky loop, as in the Thouless modes implementation. Full-space Green
and doubles-correction matrices are still formed once per walker, and the
dense doubles tensor is unchanged. As in dense CISD, the default
`memory_mode="high"` contracts all Cholesky vectors together, including the
large T2 applications. `memory_mode="low"` uses groups of `chol_batch_size`
vectors (default 64) with the same batched contractions. Only the final partial
group is zero-padded; the entire Hamiltonian is never padded. Real and imaginary
Green parts are contracted separately with real Cholesky tensors, avoiding a
full complex Cholesky copy. Both settings work with walker chunking.
`mixed_precision=False` uses the same half-rotated algebra in input precision.
The dense kernel retains its existing transpose convention. This does not
change the estimator, trial representation, sampling, or precision defaults.

Unrestricted measurement setup uses a shared 64-vector Cholesky contraction
helper (`meas/chol_setup.py`). It builds the full beta-basis rotation, singles
intermediates, and occupied/Thouless half rotations in bounded batches for UHF,
UCISD, UCISDT, and PT2-UCCSD. Dense, K-mode, and Thouless-mode paths inherit
this through their shared context builders. This setup policy applies in both
production memory modes and is independent of the energy batch-size setting.
The final context arrays retain their existing shapes and precision; no full
Hamiltonian padding or prefix/tail concatenation is used. Setup compilations
alone disable GPU autotuning to avoid profiling copies of the full inputs.
Cholesky model shards are processed locally without gathering the full tensor.
The full beta-basis Cholesky output is still stored; batching reduces temporary
workspace, not that persistent storage or production-energy memory.

Restricted PT-CCSD Thouless-mode setup uses the same helper with 256-vector
batches for `rot_chol[g] = mo_t.conj().T @ chol[g]`. This bounds half-rotation
workspace and disables autotuning only for that setup compilation, avoiding
profiling copies of the full Cholesky tensor. The output shape, precision,
model-axis sharding, mode chunks, and production contractions are unchanged.

Restricted CISD-mode force bias builds its density correction with only
`nocc_full + nvir_fno` rows and contracts it against the matching Cholesky
slice. Its other orbital axis remains full-sized. Frozen trial occupied
orbitals are included in the row count; excluded virtual rows are never
constructed. Mode projections retain the compact FNO pair dimension.

Restricted PT-CCSD Thouless-mode energy kernels represent the virtual
complement and doubles correction in the span of the reference orbitals and
retained virtual unit vectors. With $H$ the half Green function, $C$ the
Thouless reference, and $S_v$ the retained virtual selector, define
$$
B=[C^*,S_v],\qquad P=B\begin{pmatrix}H_v\\-I\end{pmatrix}.
$$
`greenp_coeff` and `t2_left_coeff` have shapes
`(nocc + nvir_fno, nvir_fno)` and `(nocc + nvir_fno, nocc)`, respectively.
The physical doubles correction is `B @ t2_left_coeff @ half_green`;
neither `B` nor that full orbital-square product is constructed. This remains
valid for complex occupied gauges and reference orbitals with nonzero
components outside the FNO space.

The Cholesky loop already computes $R_\gamma=(C^{*T}L_\gamma)H^T$ for the
reference energy. It reuses this via
$$
H L_\gamma^T B=[R_\gamma^T,\;H L_\gamma[v,:]^T].
$$
Only the retained virtual output columns need a new Green--Cholesky product.
Deterministic energy, calibration, and global/local pair sampling share this
kernel. The Hamiltonian and walkers retain their full orbital space. These
changes alter contraction order and storage, with no new truncation; precision
settings and the exponential-guide force-bias algorithm are unchanged.

The combined-K UCISD guide (dense K or K modes) uses compact
`nocc_spin + nvir_fno_spin` correction rows separately in the alpha and beta
bases. Force bias contracts these rectangular corrections against the matching
slices of `ham.chol` and the already stored `chol_b`. It no longer rotates a
full beta correction into the alpha basis for each walker.

PT-UCCSD mode energy uses the same coefficient representation as restricted
PT-CCSD, independently for each spin. `greenp_coeff_a/b` have shapes
`(nocc_spin + nvir_fno_spin, nvir_fno_spin)`; `combo2_coeff_a/b` have shapes
`(nocc_spin + nvir_fno_spin, nocc_spin)` and include the factor of two in the
doubles correction. The physical correction is
`B_spin @ combo2_coeff_spin @ half_green_spin`. Full orbital-square Green
matrices and doubles corrections are not constructed by this energy path.
Both high- and low-memory kernels reuse the occupied reference contractions,
compute only retained virtual Green--Cholesky outputs, and share those products
between the connected energy terms. The combined-mode application still
couples alpha and beta amplitudes. Deterministic evaluation, calibration, and
global/local pair sampling all use these kernels. This does not remove the
full beta-basis Hamiltonian stored in the context.

The mixed-estimator driver reuses the guide's full beta-basis Cholesky tensor
when building a dense or mode PT2-UCCSD estimator with exactly the same beta
orbital matrix. This removes one full tensor allocation without changing the
separate guide and Thouless half rotations. An optional
`EstimatorOps.build_estimator_ctx_from_guide` hook supplies this reuse; custom
estimators retain their ordinary builder, and an explicitly supplied estimator
context is used as-is. Different beta bases fall back to separate construction.
The compiled block scanner also preserves known context-buffer sharing so
automatic chunk selection counts each shared input only once.

Dense and compressed UCISD guides and the factorized exponential PT-UCCSD guide
cast Cholesky vectors for the force bias inside batches of
`chol_batch_size` (default 64). Real and imaginary matrix parts are contracted
separately, avoiding full FP32/complex Cholesky temporaries and full-sized
matmul autotuning operands. This batching also applies to their shared residual
energy contraction helper, independently of the doubles-energy memory mode.
Model-sharded inputs use local Cholesky batches. Production autotuning and
matrix-product precision settings are unchanged.

Low-memory dense UCISD/PT2-UCCSD doubles loops and the shared force-bias
helper use one flat Cholesky view for both complete and partial batches.
Optimization boundaries keep casts and layout changes on the extracted
batches. Using the original three-dimensional tensor for the tail can make
GPU layout assignment transpose the entire shared tensor across nested loops,
including full-sized autotuner profiling buffers. Stored tensors, arithmetic,
batch-size defaults, and production autotuning are unchanged.

Projected-estimator block-zero reporting has an optional
`EstimatorOps.initial_components` kernel. PT2-UCCSD modes use it to sum all
Cholesky contributions deterministically in vectorized groups of 64, including
local model shards. It does not invoke the production pair sampler. The driver
compiles this one-time calculation together with setup-only GPU autotuning
disabled, as for propagation initialization.

Real UCISD doubles are applied to real and imaginary Green-function parts
separately in the full-precision overlap and dense measurements, avoiding a
full complex doubles copy. Dense PT2-UCCSD energy uses the same helper. In
`memory_mode="low"`, measurement dtype conversions are performed inside
1024-pair slices of the summed occupied-virtual dimension; the configured
64-vector Cholesky batches remain unchanged. This also avoids keeping full
FP32 doubles copies live across the Cholesky loop. Half-rotated traces and
PT2 exchange likewise split real/imaginary products in full precision, avoiding
complex copies of those Cholesky factors. Stored amplitudes and
arithmetic dtypes are unchanged; the sliced sums can differ by floating-point
reduction order. High-memory measurements keep unsliced tensor applications.

Dense UCISD and PT2-UCCSD measurements likewise accept
`memory_mode="low", chol_batch_size=64` for restricted/unrestricted walkers.
This batches the large doubles contractions in groups of Cholesky vectors,
using the same arithmetic and precision policy as their high-memory path;
only the final partial group is zero-padded. The factories still default to
`memory_mode="high"` (all vectors together). `chol_batch_size=1` selects a
single-vector batch. Other two-body intermediates and stored Hamiltonian
tensors retain their existing layouts. This is compatible with walker
chunking. UCISD's generalized-walker kernel is unchanged. Configure this via
`make_ucisd_meas_ops` or `make_ptuccsd_estimator_ops`.

A simulation has three stages: **staging**, **job assembly**, and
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
Job  (System + QmcParams + HamChol + trial_data + ops bundles)
  |
  |  Job.kernel()  -->  driver.run_qmc_energy()
  v
+---------------------------------------------------------------+
| QMC loop                                                      |
|                                                               |
|  1. Build prop_ctx (Trotter operators, MF shifts)             |
|  2. Build meas_ctx (intermediates for estimators,             |
|     like half-rotated integrals)                              |
|  3. Initialise walkers from trial RDM1                        |
|                                                               |
|  4. Equilibration  (n_eql_blocks)                             |
|     for each block:                                           |
|       - n_prop_steps AFQMC steps (sample fields, propagate,   |
|         update weights, population control)                   |
|       - orthogonalise walkers (QR)                            |
|       - measure block energy                                  |
|       - stochastic reconfiguration                            |
|                                                               |
|  5. Sampling  (n_blocks)                                      |
|       same as equilibration, but block energies are recorded  |
|                                                               |
|  6. Outlier rejection + statistical analysis                  |
|       - automatic-window Gamma error (reported by default)    |
|       - blocking/jackknife error and plateau diagnostic       |
+---------------------------------------------------------------+
  |
  v
(mean_energy, stderr, block_energies, block_weights)
```

**Staging** (`staging.py`) takes a PySCF mean field or coupled cluster object
and produces `StagedInputs`: the Cholesky decomposed Hamiltonian (`HamInput`)
and trial wave function data (`TrialInput`), with optional HDF5 caching.

**Job assembly** (`setup.py`) converts `StagedInputs` into JAX arrays,
selects the appropriate `trial_ops` / `meas_ops` /
`prop_ops`, and bundles everything into a `Job`.

**QMC execution** (`driver.py`) runs the equilibration and sampling loops,
calling the JIT compiled `block` function with `jax.lax.scan`.

The phaseless drivers (`run_qmc`, `run_mixed_estimator_qmc`, and legacy
`run_mixed_qmc`) support opt-in saving of cumulative **raw production-block
samples after every progress report**, including the last partial reporting
interval. Saving is disabled by default (`sample_dir=None`), so ordinary calls
do not create sample files in the working directory. Set the driver keyword
`sample_dir=OUTPUT / "samples"` to enable saving in a chosen output directory;
`job.kernel` and the high-level `Afqmc.kernel` forward this keyword.
`run_qmc_energy` also accepts it. When enabled, each invocation creates a
unique `samples_<driver>_seed<seed>_<id>.npz` in that directory and prints its
path. Repeats with the same seed use separate files.

Each snapshot replaces the previous one atomically, after flushing the new
archive to disk. An interrupted write leaves the previous snapshot readable;
an I/O error stops the run instead of silently continuing without saved data.
This does not depend on receiving a scheduler termination signal. A timeout
between reports loses at most the in-progress reporting interval (the current
cadence is `max(1, n_blocks // 10)` production blocks). Equilibration and
post-tuning settling are excluded. These files are analysis samples, **not
walker restart checkpoints**. Free-projection drivers are unchanged.

Archives load with `np.load(path, allow_pickle=False)` and include the seed,
system dimensions, timestep, block length, walker count, requested/completed
production counts, and `sampling_complete`. The arrays are never filtered:

- Standard AFQMC: `energies`, `weights`, optional `observable_<name>` arrays,
  and `diagnostic_<name>` arrays. Offline cleanup can use `reject_outliers`.
- Component estimators (including PT-CCSD/PT-UCCSD): `components`,
  `component_names`, `weights`, `h0`, `guide_energies`, `guide_weights`,
  `proxy_energies`, `keep_mask`, and `diagnostic_<name>` arrays. Complex values
  and rejected/nonfinite samples are preserved. `estimator_outlier_zeta` is
  the reporting threshold (`NaN` when robust cleanup is disabled), and
  `guide_energy_label` distinguishes guide energy from population-control
  shift energy. The saved mask belongs to that snapshot and may change as
  more blocks arrive. Recompute it with `component_estimator_outlier_mask`
  when choosing a different cleanup threshold; combine **weighted component
  means** using the same estimator's `combine_energy`, rather than averaging
  the per-block proxy energies. The mixed-estimator progress `tail_rms` uses
  the same retained-block mask as `Estimator_E_avg`; the diagnostic arrays
  saved in the archive remain raw.
- Legacy PT2-CCSD: raw `weights`, `t2`, `e0`, `e1`, `guide_energies`, and
  `guide_weights`; these can be passed through the existing cleanup and
  `pt2ccsd_blocking` analysis.

The runtime and direct drivers pass the already built measurement context
to `PropOps.init_prop_state` through its optional `meas_ctx` keyword. State
initialization reuses this context for the initial energy instead of building
a second copy. Standalone initialization can omit `meas_ctx` and build it as
needed. Custom initializers should accept this keyword as part of the
`InitPropState` protocol.

The standard AFQMC initializer uses an optional `MeasOps.kernels["energy_init"]`
implementation when provided, falling back to `"energy"`. This must compute
the same deterministic local energy; it can trade speed for lower workspace
in this one-time calculation. CISD modes use Cholesky batching here, while
their regular `"energy"` kernel retains the full-Cholesky contractions.

For a Hamiltonian sharded along the first Cholesky axis (`P("model")`),
the setup builders detect the concrete input mesh before JIT tracing. The
Cholesky-square sum and CISD-mode setup use `jax.shard_map` so their batches
index each device's local vectors. The square sum reduces an orbital matrix;
`lci1` and reference scores remain distributed; the initial energy reduces
residual scalar contributions and adds the global base once. The CISD-mode
context stores this setup mesh as static metadata. Direct calls to compiled
`_sum_chol_squares` and `_build_lci1` must supply `mesh` explicitly to select
this path. Single-device setup retains the original 256-vector batching.

---

## Key objects

| Type           | Module                   | Role                                                                                                                                                                                      |
| -------------- | ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `System`       | `core/system.py`         | Static system config: `norb`, `nelec`, `walker_kind`                                                                                                                                      |
| `HamChol`      | `ham/chol.py`            | Cholesky decomposed Hamiltonian (`h0`, `h1`, `chol`).                                                                                                                                     |
| `QmcParams`    | `prop/types.py`          | QMC parameters: `dt`, `n_walkers`, `n_blocks`, `seed`, etc.                                                                                                                               |
| `PropState`    | `prop/types.py`          | Immutable simulation state (`NamedTuple`): walkers, weights, overlaps, RNG key, energy shift. Each step returns a new instance                                                            |
| `trial_data`   | `trial/*.py`             | Trial wave function data (e.g. MO and CI coefficients).                                                                                                                                   |
| `TrialOps`     | `core/ops.py`            | Trial wave function operations: `overlap`, `get_rdm1`, optional CPMC functions                                                                                                            |
| `MeasOps`      | `core/ops.py`            | Measurement operations: standard per-walker kernels, optional observables (`"rdm1"`, `"density_corr"`, ...), and an optional population-level block-energy estimator                       |
| `PropOps`      | `prop/types.py`          | Propagation operations: `init_prop_state`, `build_prop_ctx`, `step`                                                                                                                       |
| `meas_ctx`     | `meas/*.py`              | Precomputed measurement intermediates (e.g. half-rotated integrals), built once by `MeasOps.build_meas_ctx` and reused every block                                                        |
| `prop_ctx`     | `prop/chol_afqmc_ops.py` | Precomputed propagation intermediates (`CholAfqmcCtx`: Trotter exponentials, mean-field shifts, flattened Cholesky vectors), built once by `PropOps.build_prop_ctx` and reused every step |
| `Job`          | `setup.py`               | Fully assembled run bundle, built once by `PropOps.build_prop_ctx` and reused every step                                                                                                  |
| `StagedInputs` | `staging.py`             | Intermediate representation: `HamInput` + `TrialInput` + metadata, can be serialized to disk                                                                                              |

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
- **`@dataclass(frozen=True)` + manual pytree registration** — needed when
  some fields are static metadata (strings, ints) that belong in `aux_data`
  rather than traced children, or when you want `__post_init__` validation
  or non-trailing defaults. Used for `HamChol`, `meas_ctx`, and `prop_ctx`.
- **Plain `@dataclass(frozen=True)` (not a pytree)** — for objects that are
  never traced: static configuration captured in JIT closures or passed via
  `static_argnames`. Preferred over `NamedTuple` when you need methods or
  `field(default_factory=...)`. Used for `QmcParams`, `System`, `MeasOps`
  (which has helper methods like `require_kernel()`), and `PropOps`.

Note that large objects like the Hamiltonian should not be closed over in JIT
closures as they can lead to excessive compilation time and memory usage.

---

## Walker and Hamiltonian representations

`walkers.vmap_chunked` interprets `n_chunks` per data shard. With 400 walkers
on a `(data, model)=(4,1)` mesh, four chunks process 25 walkers at a time on
each device. For `n_chunks > 1`, a `shard_map` makes only the data axis
manual, placing the chunk loop inside the local walker population while
leaving model-axis contractions to automatic partitioning. The unchunked
`vmap` path is unchanged. The automatic memory selector caps its search at
the local population size and reports `walkers_per_data_shard`.

`QmcParams` enables automatic walker chunking by default (`auto_n_chunks=True`).
The driver starts from `n_chunks` and increases it as needed to satisfy the
compiler-estimated device memory budget. Set `auto_n_chunks=False` to keep
the requested chunk count fixed. If device memory statistics are unavailable,
the driver keeps the requested count.

The helper reads the mesh from the mapped argument's abstract type, which
retains Auto mesh axes inside JIT tracing even when the concrete partition
spec is unavailable. Walker mappings use axis zero for data. Calls that map
shared Cholesky indices or sampled pair indices explicitly set
`shard_walkers=False` to retain their original generic chunking. A surrounding
manual data map already supplies local walkers and does not need another
data map; small reference populations not divisible by the data mesh also
retain generic chunking.

RHF local energy with `memory_mode="low"` sums Cholesky vectors in batches
of `chol_batch_size` (default 256), configured through `RhfMeasCfg` or
`make_rhf_meas_ops`. It uses the same deterministic contractions as the
`"high"` path, accumulating each batch immediately. Only the final partial
batch is zero-padded to the batch size; it does not pad/copy the whole
Hamiltonian. Setting the batch size to one retains one-vector processing.
The host RHF setup honors this measurement configuration without an extra
setup option. The default measurement memory mode remains `"high"`.

With model sharding, the low-memory energy sums each device's local vectors
and reduces only the resulting two-body energy over the model axis. This
can nest inside device-local walker chunking. Green functions are explicit
arguments of the inner model map so their mesh types reflect both manual
axes; using captured outer tracers can give a mesh mismatch in JAX.

The `WalkerKind` literal (`"restricted"`, `"unrestricted"`, `"generalized"`)
determines how walker Slater determinants are stored. All walker arrays are complex
in _ab_initio_ AFQMC.
Cholesky Hamiltonian also follows the same basis conventions. Measurement function names
like force bias and energy indicate the walker and Hamiltonian kinds with suffixes, e.g., `_uw_rh` for
unrestricted walkers and restricted Hamiltonians.

### Restricted

Used for R(O)HF like walkers. A single coefficient matrix represents
both spins:

```
walkers: (n_walkers, norb, n_occ)
```

where n_occ = max(nup, ndn). Most commonly used.

### Unrestricted

Separate matrices for each spin:

```
walkers: (w_alpha, w_beta)
  w_alpha: (n_walkers, norb, nup)
  w_beta:  (n_walkers, norb, ndn)
```

### Generalized

Used with GHF basis Hamiltonians. A single matrix over spin-orbitals:

```
walkers: (n_walkers, 2*norb, ne)      where ne = nup + ndn
```

Every trial type (RHF, UHF, CISD, ...) implements overlap functions for all
three walker kinds, so walker kind and trial kind can be mixed freely. Currently
the code supports `"restricted"` Hamiltonians in most cases and we are adding support for
other kinds.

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
types: RHF, UHF, GHF, CISD, UCISD, GCISD, CIS, EOM-CISD, and multi-GHF.

`auto.py` is useful for prototyping and testing: it only requires the definition
of the overlap and other quantities like force bias and energy are calculated by
taking derivatives.

### `meas/` -- Measurements

Mirrors `trial/` one to one, and defines measurement operations for each trial type.
Each module provides `make_<kind>_meas_ops(sys)` factory returning a `MeasOps` with required
algorithm kernels (`"energy"`, `"force_bias"`) and optional observable kernels (`"rdm1"`,
`"density_corr"`, etc.). Measurement contexts (`meas_ctx`) contain intermediates
evaluated once at the beginning of the calculations, like half-rotated integrals,
that allow for efficient estimator evaluation.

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
operation protocols `TrialOps` / `MeasOps` / `HamOps` (`ops.py`), type aliases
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

afqmc = AFQMC(mf, norb_frozen=1, n_walkers=200, n_blocks=200)
mean, err = afqmc.kernel()
```

Key attributes: `walker_kind`, `mixed_precision`, `staged`, `job`, `e_tot`,
`e_err`.

#### Choosing the guide and energy estimator

For a PySCF CCSD or UCCSD input, standard AFQMC with restricted walkers uses
a CISD guide and a Thouless PT-CCSD energy estimator by default. The guide
supplies the overlap and force bias. Each block measures only PT-CCSD and
uses its block energy for the population shift. The reported PT energy
combines the ensemble-averaged components relative to the Thouless determinant. HF inputs use their usual HF guide and energy.

```python
from trot import Afqmc, make_guide, make_estimator
from trot.setup import setup
from trot.staging import stage

af = Afqmc(mycc)
energy, error = af.kernel(sample_dir="pt_samples")

# Paired measurements on the same walkers, with CISD controlling the shift.
paired = Afqmc(mycc, measure_guide_energy=True)
pt_energy, error = paired.kernel(sample_dir="paired_samples")
cisd_energy = paired.qmc_result.guide_mean_energy

# Change either role independently.
af = Afqmc(mycc, guide="hf", estimator="cisd")
af = Afqmc(mycc, estimator="guide")  # ordinary local energy of the selected guide

# Reuse the same staged orbitals and amplitudes in several jobs.
staged = stage(mycc, cache="cc.h5")
hf = make_guide(staged, "hf")
pt = make_estimator(staged, "ptccsd")
job = setup(staged, guide=hf, estimator=pt)
```

In a PT-only run, `qmc_result.guide_energy_label` is `"Shift"` and
`guide_mean_energy` summarizes the block energies used for population
control. A paired run labels the independently measured CISD energy `"Guide"`.
Initialization evaluates the guide on one walker to seed the shift.

For PT-CCSD, `af.qmc_result.block_energies` and `block_weights` give the real
projected energy and complex estimator weight of each raw production block.
`estimator_block_keep_mask` identifies the blocks used in the final analysis.
`mean_energy` combines their weighted component means, so averaging the
individual block energies can give a different value.

Both factories also accept a PySCF object or an archive path. They construct
the selected role using only orbital information and trial amplitudes. A
custom guide can be supplied as `Guide(data, trial_ops, meas_ops)` and a
projected estimator as `Estimator(data, estimator_ops)`. For a conventional
scalar local energy, `guide.as_estimator()` also supplies the reference
overlap used in reweighting. Independently built roles must use the same
orbital basis, electron counts and walker representation as the job.

**CC compression and pair sampling.** With real amplitudes and restricted walkers,
a fresh CC input builds the exact dense $K$ for the CISD guide or CISD estimator.
RCCSD uses the spin-adapted matrix and UCCSD uses the combined alpha/beta pair
matrix. Both are built directly from the CISD coefficients without diagonalization.
The default PT-CCSD estimator measures connected $T_2$ deterministically. UCISD with unrestricted or generalized walkers,
complex inputs, and low-level overrides that expect raw tensors can still use
the spin-block kernels. The molecular production workflow uses
a relative discarded Frobenius norm of 0.01 for each doubles tensor and tunes
walker–Cholesky pair sampling after equilibration.

With real CC amplitudes and restricted walkers, the default dense CISD and
UCISD trials store the full K matrix. Their trial and measurement kernels live
in `trot.trial.cisd`, `trot.trial.ucisd`, `trot.meas.cisd`, and
`trot.meas.ucisd`. Existing `cisd_k` and `ucisd_k` imports still work.
UCISD uses spin-block contractions for independent-spin and generalized
walkers and for its low-memory local energy.

The compressed trial and measurement modules are `cisd_modes` for restricted CC
and `ucisd_modes` for unrestricted CC. The latter factorizes one matrix over
the combined alpha and beta occupied–virtual pairs. Its original
`ucisd_k_modes` imports still work for existing drivers. The dense projected
Thouless PT estimators live in `ptccsd` and `ptuccsd`. Existing imports through
`pt2ccsd`, `pt2uccsd`, and `ptuccsd_thouless` still work. Calculations using
the exponential PT-UCCSD propagation guide use `ptuccsd_modes`. The
historical fixed-HF PT-CCSD estimator and the two dense exponential-guide
experiments are available at `archive/pt-estimators-before-cleanup`.

```python
af = Afqmc(mycc, compression=0.01)

# Alternatively, prepare the modes on a CPU for a later run.
stage(mycc, cache="cc.h5", compression=0.01)
af = Afqmc.from_staged("cc.h5")
energy, error = af.kernel(sample_dir="pt_samples")

# Measure deterministically with precisely the same retained modes.
af = Afqmc.from_staged("cc.h5", pair_sampling=False)
```

`setup`, `make_guide`, and `make_estimator` accept the same shortcuts.
`pair_sampling=True` alone prepares full-rank modes on a fresh CC input.
Use `compression=0, pair_sampling=False` for a dense deterministic reference.
A new common tolerance replaces archived mode selections. Explicit sampling
choices are independent, and per-role mode configurations override the common tolerance.
Existing archives without these defaults retain their original dense behavior.
Runtime overrides on `from_staged` apply to the current run.

For a CISD guide and a PT-CCSD estimator, the default tunes only the PT sampler.
With `measure_guide_energy=True`, both energies have their own calibrated sampler,
and the CISD energy controls the population shift.
HF energies and a CISD estimator reweighted against a different guide use
deterministic measurements. Prepared role objects retain their own operations.
The run log reports which measurements use pair sampling.

**Independent mode selections.** For deterministic measurements with different
guide and estimator tolerances, the detailed mode options are also available.

```python
from trot import CcModeConfig

modes = dict(
    guide_modes=CcModeConfig(discarded_norm_target=0.10),
    estimator_modes=CcModeConfig(discarded_norm_target=0.03),
)
stage(mycc, cache="cc.h5", **modes)
af = Afqmc.from_staged("cc.h5", **modes)
energy, error = af.kernel(sample_dir="mode_samples")
```

New PySCF CC archives store one set of connected amplitudes in
`trial/data`, with doubles in occupied–virtual pair order. CISD uses its
own doubles coefficients including disconnected singles. PT-CCSD uses
connected doubles. Untruncated CC-derived CISD archives from the previous
format support both choices. Each family and selection has its own group
under `trial/derived`. Preparing an additional selection from a file reads
only trial datasets. A job with both selections cached reads the Hamiltonian
and those two representations. Selecting `estimator="cisd"` applies
`estimator_modes` to the CISD coefficients. Selecting `estimator="guide"`
shares the guide and its measurement policy.

Generalized-walker runs and free projection retain their established
estimators. The existing `cisd_workflow=` argument by itself continues to
select the CISD guide-energy workflow, including its pair sampler. It can
also be combined with an explicit projected estimator.

#### Spin-specific trial FNO spaces

UCISD and PT2-UCCSD support compact, separately retained alpha and beta
virtual spaces, including unequal retained counts. This is **trial-only FNO**:
the full spatial Hamiltonian and walker dimension remain unchanged apart from
physical frozen-core removal. A full orbital rotation puts the Hamiltonian in
the alpha FNO basis; the full beta-to-alpha rotation is kept with the trial.
Restricted walkers remain supported.

PySCF input preparation can use its existing UMP2 FNO routine:

```python
from pyscf import mp, cc
from trot.staging import stage

ncore = 2  # Physical core frozen in both CC and AFQMC.
fno_threshold = 1.0e-3
ump2 = mp.UMP2(mf, frozen=ncore).run()  # mf is an already converged UHF object.
frozen, mo_fno = ump2.make_fno(thresh=fno_threshold)
mycc = cc.UCCSD(mf, frozen=frozen, mo_coeff=mo_fno)
mycc.verbose = 5
mycc.kernel()
staged = stage(mycc, norb_frozen_core=ncore, cache="trial_fno.h5")
```

The full MO coefficient matrices must retain the discarded columns, ordered
`[core | occupied | retained virtual | discarded virtual]` separately for each
spin, as returned by `make_fno`. Staging accepts PySCF's two frozen-index lists
and preserves them in the archive. The occupied frozen prefixes must match the
explicit common AFQMC frozen-core count; trial-only occupied freezing is not
implemented for unrestricted trials.

Dense UCISD, combined-K modes, and dense/mode PT2-UCCSD use
compact excitation dimensions. For retained counts $v_\alpha$ and $v_\beta$,
the combined mode pair dimension is $o_\alpha v_\alpha + o_\beta v_\beta$;
amplitudes are not padded to the full virtual space. Hamiltonians and walker
orbitals remain full-sized. Combined-K UCISD force bias uses compact correction
rows; PT-UCCSD mode energy keeps its doubles corrections factorized and reuses
occupied contractions, as described above. Dense Cholesky batching and mode
pair sampling use the same compact excitation spaces.

For low-level PT2-UCCSD construction, supply the compact raw `t1a`, `t1b`,
`t2aa`, `t2ab`, `t2bb` amplitudes and the **full** `mo_coeff_b` from the staged
UCISD trial to `make_ptuccsd_trial_data` or
`make_ptuccsd_thouless_mode_trial_data` (`t2_layout="pyscf"` for PySCF arrays).
These factories infer retained dimensions and build full-row Thouless
reference matrices. Serialized precomputed PT modes without amplitudes must
also retain `nvir_t_outer=(discarded_alpha, discarded_beta)`; legacy mode data
defaults to `(0, 0)`. UCISD mode caches infer the retained dimensions from the
stored singles arrays. FNO selection is independent of eigenmode compression;
neither precision defaults nor sampling policies are changed by using FNO.

Restricted PT-CCSD Thouless modes likewise support compact FNO virtuals:

```python
trial = make_ptccsd_thouless_mode_trial_data({
    "t1": t1_fno,
    "eigenvalues": eigenvalues,
    "modes": modes_fno,             # (rank, nocc, nvir_fno)
    "nvir_t_outer": norb - nocc - nvir_fno,
})
```

The small Thouless reference gets full orbital rows; the doubles modes do not
get zero-padded. The energy kernel represents the virtual complement with
`(nocc + nvir_fno, nvir_fno)` coefficients, while the Hamiltonian and walkers
remain full-space. Supplying a full `mo_t` or full-width `t1` instead lets the
loader infer the outer count from the mode dimensions.
Legacy padded inputs remain valid. To obtain compact storage from an existing
zero-padded archive, slice `modes[:, :, :nvir_fno]` using the known retained FNO
count and retain the full `t1`; the loader then infers the excluded virtuals.
No new CC calculation or mode decomposition is needed. This support is in
`PtccsdThoulessModeTrial`, the restricted projected-estimator mode path.

#### Retained-mode CISD/UCISD trials

The existing `CisdWorkflowConfig` configures the CISD guide-energy workflow
and its detailed sampler settings. Mode compression is a host-side trial
preparation step; walker--Cholesky pair sampling is a runtime measurement
policy tuned after equilibration:

```python
from trot.afqmc import Afqmc
from trot.cisd_workflow import CisdWorkflowConfig

workflow = CisdWorkflowConfig.pair_sampled(
    discarded_norm_target=0.1,
    solver="auto",
)
afqmc = Afqmc(
    mycc,
    cache="afqmc.h5",
    cisd_workflow=workflow,
    n_walkers=200,
    n_eql_blocks=50,
    n_blocks=1000,
)

# Prefer doing this directly after the PySCF CC calculation on its CPU node.
# The raw amplitudes remain in trial/data; the smaller derived modes are cached
# alongside them below trial/derived.
afqmc.prepare_cisd_trial_cache()
```

With `solver="auto"`, host preparation uses dense diagonalization only when
both its estimated peak memory and the LAPACK workspace-index range are safe.
For an inexact mode selection, a dense `MemoryError` is retried with the
matrix-free Lanczos solver.

The GPU job can then load only the selected derived representation:

```python
afqmc = Afqmc.from_staged("afqmc.h5", cisd_workflow=workflow)
afqmc.walker_kind = "restricted"
energy, error = afqmc.kernel(target_error=2.0e-4)
```

Automatic pair-sampling tuning uses the standard deviation of the deterministic
population energies already evaluated during calibration. Its default tail-noise
limit is `target_tail_std_fraction=0.35` times that spread, independent of
`n_blocks` and `target_error`. The existing pair-work estimate selects the
deterministic head size and tail sample count; no extra calibration populations
or timing sweep are added. `target_error` controls production stopping only.
Low-level tuning configs retain the absolute override `target_tail_std_ha`.
The legacy `final_error_target_ha` and `final_error_sampling_fraction` tuning
fields remain accepted but no longer affect sampling. With only one calibration
population, CISD/UCISD use the deterministic independent-walker estimate;
PT estimators require at least two populations or an absolute override.

Keeping the raw amplitudes makes a later change in compression policy
reproducible without rerunning CC. Derived representations are keyed by the
complete `CisdModeConfig`, so several cutoffs can coexist in one staged file.
If no matching cached representation exists, `setup()` can still construct it
from the raw amplitudes, but doing so during the GPU job is usually less
convenient.

For the experimental low-level option that samples pairs within each GPU's
walker population, see [local pair sampling](local_pair_sampling.md). It
requires frozen sampling settings and a replicated Hamiltonian.

For **pair-sampled** compressed CISD/UCISD energies and PT-CCSD/PT-UCCSD
components with a Hamiltonian sharded across a single node's GPUs, normal Jobs
enable local Cholesky sampling by default, including combined data/model meshes
(`QmcParams.local_cholesky_sampling=True`). They distribute the exact head
and balance the tail proposal across GPUs after any sampling-guide tuning,
then sample only locally stored Cholesky vectors and walkers. On a combined
mesh, both proposals are conditioned on each GPU's local arrays, with importance
weights preserving the global estimator. Hamiltonian, propagation,
guide, and estimator arrays receive the same physical permutation. In mixed
PT runs the layout follows the PT proposal while retaining the guide's own
head and probabilities.

Set `QmcParams(local_cholesky_sampling=False)` to retain the global sampler.
This option does not enable Hamiltonian sharding or pair sampling; deterministic
calculations, single-GPU runs, and walker-only sharded runs keep their existing
paths. For low-level PT runs, `state, runtime = job.prepare_runtime()` supplies
an owned `QmcRuntime` to `run_mixed_estimator_qmc(runtime=runtime, ...)`.
This lets the driver update the Job caches and release each original device
array as its replacement becomes ready, instead of keeping both complete
layouts resident. Shared guide/estimator arrays are reordered once; flattened
views and separate propagation buffers are also retired, with shared device
buffers kept until all runtime aliases have replacements. This changes only
the one-time transition, not production kernels or sampling settings. It still
needs space for the current tensor's replacement. On allocation failure, the
runtime owner is restored in the original ordering using temporary CPU copies;
callers must use that owner, not references to consumed arrays. If restoration
also fails, the runtime must be rebuilt. Separate borrowed Hamiltonian/context
arguments retain the global sampler. See [Cholesky pair sampling](cholesky_pair_sampling.md) for
eligibility, temporary memory requirements, and low-level installation.

### 2. `setup()` function (mid-level)

Defined in `setup.py`. Builds a `Job` from a PySCF object, `StagedInputs`, or
an HDF5 cache path, with full control over walker kind, precision, QMC
parameters, and custom operation overrides:

```python
from trot.setup import setup

job = setup(mf, walker_kind="restricted", mixed_precision=False)
mean, err, block_e, block_w = job.kernel()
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
