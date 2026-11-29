# AFQMC runtime

A staged archive contains host arrays. `setup()` builds a `Job` from them.
When `Job.kernel()` starts, the runtime prepares arrays for the requested
devices and builds the intermediates for propagation and measurement. The
driver reuses those intermediates across blocks. Start with the
[architecture overview](architecture.md) for the path from a PySCF object
to a result.

## Walker and Hamiltonian representations

`System` holds the number of spatial orbitals, electron counts, and walker
kind. For $W$ walkers, $N$ spatial orbitals, and $n_\alpha$ and $n_\beta$
electrons, the complex orbital coefficient arrays have these shapes.

| Walker kind | Population representation |
| --- | --- |
| Restricted | One array of shape $(W,N,\max(n_\alpha,n_\beta))$ with shared spatial orbitals |
| Unrestricted | A pair of arrays with shapes $(W,N,n_\alpha)$ and $(W,N,n_\beta)$ |
| Generalized | One spin-orbital array of shape $(W,2N,n_\alpha+n_\beta)$ |

`HamChol` holds the scalar energy `h0`, one-body integrals `h1`, and Cholesky
vectors `chol`. Its basis and the walker kind jointly determine the kernel.
For example, the suffix `_uw_rh` means unrestricted walkers and a restricted
Hamiltonian. Each trial and measurement factory selects the implementations
it supports. See [walker initialization](../trot/walkers.py) and the
[molecular Hamiltonian](../trot/ham/chol.py).

## State, operations, and initialization

- `PropState` is a named tuple of dynamic values, including walker arrays,
  weights, overlaps, random key, and energy shift. A step returns a new state
  which JAX carries through `lax.scan`.
- Hamiltonian and context objects are registered JAX pytrees. Registration
  distinguishes array leaves passed to compiled functions from static metadata
  such as basis or mesh. Passing large arrays as arguments avoids capturing
  them as compilation constants.
- Operation bundles contain the selected Python functions. `TrialOps` is a
  named tuple of callables. `MeasOps`, `EstimatorOps`, and `PropOps` are
  dataclasses. The driver captures these functions and static settings such
  as `QmcParams` when it builds the compiled block.
- The propagation context holds quantities such as Trotter operators and
  mean-field shifts. A measurement context can hold half-rotated integrals.
  The driver passes its prepared `meas_ctx` to `PropOps.init_prop_state` to
  avoid a second construction. A standalone initializer can build its own
  context. Custom initializers should accept the optional `meas_ctx` keyword.

Low-level drivers accept the initial state, contexts, and operation bundles
directly. For a prototype trial, derivatives of its overlap can supply a
reference force bias and local energy. See the [trial interface](../trot/trial/auto.py)
and [automatic measurement kernels](../trot/meas/auto.py).

`MeasOps.kernels["energy_init"]` can supply a lower-workspace implementation of
the same deterministic local energy for initialization. The fallback is
`"energy"`. For example, CISD modes batch Cholesky vectors at initialization.
Projected estimators can supply `EstimatorOps.initial_components` for the
block-zero report. PT-UCCSD modes use this hook to sum all Cholesky contributions,
including local model shards, in vectorized batches (64 vectors by default).
These one-time compilations disable GPU autotuning. The runtime layout and
block interfaces are in [runtime_layout.py](../trot/runtime_layout.py) and
[blocks.py](../trot/prop/blocks.py).

## Precision and Cholesky storage

The JAX matrix-product precision policy defaults to `"default"`. To override
it, call `trot.config.configure_once(matmul_precision="highest")` before
importing the driver, or set `JAX_DEFAULT_MATMUL_PRECISION=highest` before
starting Python. An explicit argument takes precedence. Arithmetic policy and
array storage dtype are independent. A float32 array retains its dtype with
either policy. See [config.py](../trot/config.py).

Mixed-precision propagation packs the upper triangle of the float32
auxiliary-field (VHS) Cholesky factors. Molecular staging supplies symmetric
real factors. Setup checks the dtype and assumes that symmetry. For custom
nonsymmetric real factors, pass `prop_kwargs={"packed_cholesky": False}` to
`setup()` or `af.build_job()`. Complex factors use full storage. Full-precision
propagation defaults to full storage and accepts explicit packing for real
factors. `make_prop_ops(..., packed_cholesky=None)` selects the automatic
policy. Both host and device setup print the resolved propagation layout.
The staged archive and the measurement context have their own storage layouts.

## Walker chunks and model sharding

The `data` mesh axis distributes walkers. The `model` axis can distribute
Cholesky vectors. `n_chunks` subdivides the walker population **on each data
shard**. For example, 400 walkers on a `(data, model)=(4, 1)` mesh give 100
walkers per device, and four chunks process 25 local walkers at a time.

With `auto_n_chunks=True` (the default), the driver starts at the requested
count and increases it if the compiler estimate exceeds the device memory
budget. Its search is bounded by the local walker count. If the backend
doesn't expose a device memory limit, the driver uses the requested count.
Set `auto_n_chunks=False` for a fixed count.

For more than one chunk, `walkers.vmap_chunked` reads the mesh from the mapped
argument's abstract type and runs the chunk loop inside a data-axis
`shard_map`. Model contractions can still be partitioned automatically. An
existing manual data map already supplies local walkers. Small reference
populations that do not divide evenly across data shards use generic chunking.
For a map over shared Cholesky or sampled pair indices, pass
`shard_walkers=False`.

Setup detects the concrete Cholesky mesh before JIT tracing. With
`P("model")`, the Cholesky-square sum and CISD-mode setup operate on local
vector batches. The square sum reduces an orbital matrix across devices.
The singles intermediate `lci1` and reference scores stay distributed.
Initial-energy evaluation reduces scalar residuals and adds the common base
energy once. The CISD-mode context retains the setup mesh as static metadata.
Pass the mesh explicitly when calling compiled helpers such as
`_sum_chol_squares` or `_build_lci1` directly. Single-device setup for these
helpers uses batches of 256 vectors.

RHF low-memory measurements also sum local Cholesky batches, reducing the
two-body energy over the model axis. This can nest inside local walker chunks.
The inner model map takes the Green functions as arguments so JAX sees both
manual axes. `RhfMeasCfg` and `make_rhf_meas_ops` accept `memory_mode="low"`
and `chol_batch_size` (default 256). Only the final partial batch needs padding.
The same setting applies to RHF host setup. The default energy path is
`memory_mode="high"`. See [sharding.py](../trot/sharding.py) and the
[RHF measurement kernels](../trot/meas/rhf.py).

## Local pair sampling

For a pair-sampled CISD guide energy or PT estimator on a single node with a
model-sharded Hamiltonian, `QmcParams.local_cholesky_sampling=True` installs
the local sampling layout after tuning. This is also the default on combined
data/model meshes. The sampling decision and the mesh are chosen separately.
For the underlying head/tail selection, see [pair-sampler tuning](cc_trials.md#how-the-sampler-is-tuned).

The runtime distributes the exact head and balances tail probabilities across
devices. Each device samples its locally stored vectors and, on a combined
mesh, its local walkers. Importance weights account for those conditional
proposals. Hamiltonian, propagation, guide, and estimator arrays must receive
the same physical permutation. A mixed PT run uses the PT proposal to choose
the layout and remaps the guide's own head and probabilities into that order.
Set `local_cholesky_sampling=False` for global sampling. There is also a
low-level walker-shard sampler for replicated Hamiltonians with frozen sampling
settings. See the [sampling kernels](../trot/meas/pair_sampling.py) and
[walker-shard examples in the tests](../tests/test_local_pair_sampling.py).

`Job.kernel()` manages runtime ownership. Low-level PT drivers can use
`state, runtime = job.prepare_runtime()` and pass that runtime to
`run_mixed_estimator_qmc()`. The owner can replace device arrays as each
permutation finishes and update the job caches. Shared buffers are reordered
once and released after all their aliases have replacements. The current
tensor and its replacement must both fit during the transition. On allocation
failure, the runtime uses temporary CPU copies to restore the original order.
Continue through the restored owner, or rebuild the runtime if restoration
fails. A driver passed separate, borrowed Hamiltonian and context arrays
leaves their layout with the caller. See the [layout installation code](../trot/pair_sampling_runtime.py)
and [distributed Cholesky tests](../tests/test_cholesky_pair_sampling.py).

### GPU collective timeouts

GPU setup supplies two XLA flags before JAX initializes.
`--xla_gpu_nccl_termination_timeout_seconds=1800` bounds the wait for a
communicator rendezvous, for example when an out-of-memory failure prevents
one rank from joining. XLA can issue an initial warning after 10 seconds and
allow a further 30 minutes for recovery. `--xla_gpu_nccl_terminate_on_error=true`
makes detected asynchronous collective errors fatal. These timeouts apply to
collective communication. Existing explicit `XLA_FLAGS` take precedence when
starting the process. See XLA's [GPU clique handling](https://github.com/openxla/xla/blob/main/xla/backends/gpu/collectives/gpu_cliques.cc)
and [rendezvous implementation](https://github.com/openxla/xla/blob/main/xla/service/rendezvous.cc).

## Production samples and results

`Job.kernel()` returns a result object. The standard phaseless driver
`run_qmc()` returns `QmcResult`, including energy, standard error, block
histories, observables, and uncertainty diagnostics. Its convenience wrapper
`run_qmc_energy()` returns the mean, standard error, block energies, and block
weights. A job with a separate estimator calls `run_mixed_estimator_qmc()`
and retains the component history and cleanup mask. The high-level
`AFQMC.kernel()` returns the energy and standard error and saves the full
result on `af.qmc_result`. Standard phaseless runs report the Gamma-method
error by default, with blocking analysis also available.

Pass `sample_dir` to the phaseless driver, `job.kernel()`, or `af.kernel()`
to save raw production samples. The default is `None`. Each run prints
the path of a unique `samples_<driver>_seed<seed>_<id>.npz` in the chosen
directory. At each production progress report, including the last partial
interval, the writer flushes a cumulative snapshot and atomically replaces
the previous one. The reporting interval is at most `max(1, n_blocks // 10)`
blocks. A timeout between reports leaves the preceding snapshot readable.
An I/O failure propagates to the caller.

Load a snapshot with `np.load(path, allow_pickle=False)`. It includes the
seed, dimensions, timestep, block length, walker count, number of requested
and completed production blocks, and `sampling_complete`.

| Driver | Principal raw arrays |
| --- | --- |
| Standard | `energies`, `weights`, requested `observable_<name>` and `diagnostic_<name>` arrays |
| Component estimator | `components`, `component_names`, `weights`, `h0`, `proxy_energies`, `keep_mask`, `guide_energies`, `guide_weights`, observables and diagnostics |
| Legacy `run_mixed_qmc()` | `weights`, `t2`, `e0`, `e1`, `guide_energies`, `guide_weights` for `pt2ccsd_blocking` analysis |

Snapshots contain raw production histories, including rejected samples.
Equilibration and post-tuning settling precede the first saved block. To see
the initial estimate, equilibration, settling, and retained production together,
use `af.qmc_result.block_energies` and `af.qmc_result.block_weights`.
For ordinary scalar energies, offline analysis can apply `reject_outliers`. For
PT, apply the estimator's `combine_energy` to **weighted component means**.
The per-block proxy energies alone do not reconstruct this nonlinear estimate.
`guide_energy_label` identifies an independently measured guide energy or
the population-control shift. The mask belongs to the snapshot and can evolve
as new blocks arrive. To change the cleanup, use
`component_estimator_outlier_mask` with the desired threshold.
`estimator_outlier_zeta` is stored as NaN when robust cleanup is disabled.
The reported `tail_rms` uses the projected energy's retained-block mask.
Diagnostics in the file are raw. Restarting walker propagation requires a
separate walker state. See [sample storage](../trot/sample_io.py) and
[driver analysis](../trot/driver.py).
