# Coupled-cluster guides and energy estimators

For a fresh PySCF CCSD or UCCSD input, standard phaseless AFQMC with restricted
walkers uses a CISD guide and a Thouless PT-CCSD estimator. The guide supplies
the overlap and force bias. Only PT-CCSD is measured on the population each
block, and its energy controls the population shift. Initialization evaluates
the guide on one walker to seed that shift. Hartree–Fock inputs, generalized
walkers, and free projection have their own defaults.

## Choose the guide and estimator

Given a converged CC calculation `mycc`, choose the measurement with the
`estimator` argument. The `guide` argument controls importance sampling.

```python
from trot import AFQMC

af = AFQMC(mycc)                          # CISD guide, PT-CCSD estimator
ci = AFQMC(mycc, estimator="guide")       # Measure the guide's own local energy
mixed = AFQMC(mycc, guide="hf", estimator="cisd")

paired = AFQMC(mycc, measure_guide_energy=True)
pt_energy, error = paired.kernel(sample_dir="paired_samples")
cisd_energy = paired.qmc_result.guide_mean_energy
```

In the paired calculation, both energies use the same walkers and the CISD
energy controls the shift. The result labels it `"Guide"`. In a PT-only run,
`guide_energy_label` is `"Shift"` and `guide_mean_energy` summarizes the shift
energies. As with an HF or CISD energy measurement, `af.qmc_result.block_energies`
and `block_weights` start with the initial value, followed by equilibration,
any post-tuning settling, and the production blocks retained for analysis.
For PT these are real per-block estimates and complex estimator weights.
The reported PT energy combines the weighted component means over retained
production blocks. To reanalyze all production blocks, use
`estimator_block_components`, `estimator_block_weights`, and
`estimator_block_keep_mask`. For the on-disk arrays, see
[production samples](afqmc_runtime.md#production-samples-and-results).

Roles can also be built once and passed to `setup()` or `AFQMC`. The factories
accept a PySCF object, staged inputs, or an archive path. A standalone role
needs only the orbitals and trial amplitudes.

```python
from trot import make_estimator, make_guide
from trot.setup import setup
from trot.staging import stage

staged = stage(mycc, cache="cc.h5")
hf = make_guide(staged, "hf")
pt = make_estimator(staged, "ptccsd")
job = setup(staged, guide=hf, estimator=pt)
```

For custom roles, construct `Guide(data, trial_ops, meas_ops)` or
`Estimator(data, estimator_ops)`. `guide.as_estimator()` pairs the guide's
scalar local energy with the reference overlap needed for reweighting. Use
the same orbital basis, electron counts, and walker representation for both
roles and the job. See [the role factories](../trot/trial/builders.py).

## Compression, pair sampling, and the archive

Compression selects a representation of the doubles **before propagation**.
Pair sampling controls the cost of **measuring** that representation on a
walker population. On a fresh CC input their behavior is

| Options | Doubles representation | Eligible block measurements |
| --- | --- | --- |
| Defaults | Dense | Deterministic |
| `compression=0.01` | Modes selected with a 1% relative discarded Frobenius norm tolerance | Pair sampler tuned after equilibration |
| `compression=0.01, pair_sampling=False` | Same retained modes | Deterministic |
| `pair_sampling=True` alone | Full-rank modes | Pair sampler tuned after equilibration |

A dense deterministic reference can be requested with
`compression=0, pair_sampling=False`. For real amplitudes and restricted
walkers, dense CISD uses the full spin-adapted $K$ matrix for RCCSD or the
combined alpha/beta $K$ matrix for UCCSD. Both can be built directly without
diagonalization. The dense PT estimator uses connected $T_2$. HF measurements
and a CISD estimator reweighted against a different guide are deterministic.
In the default CISD-guide/PT-estimator combination, a positive tolerance
enables sampling for PT. With paired energies both samplers are calibrated.
The run log reports the choice for each role.

To prepare compressed modes on a CPU and reuse them later, write the archive
during staging. This example uses a fresh cache name.

```python
from trot import AFQMC
from trot.staging import stage

stage(mycc, cache="cc_modes.h5", compression=0.01)
af = AFQMC.from_staged("cc_modes.h5")
energy, error = af.kernel(sample_dir="pt_samples")

deterministic = AFQMC.from_staged("cc_modes.h5", pair_sampling=False)
```

New CC archives store a canonical set of connected amplitudes in `trial/data`,
with doubles in occupied–virtual pair order. The CISD guide uses CI doubles
that include the disconnected singles product. PT-CCSD uses connected doubles,
so even the same tolerance can produce different guide and estimator modes.
Older CC-derived archives with untruncated CI coefficients can recover both.

During staging, requested modes are calculated on the host and stored under
`trial/derived`, keyed by the representation family and complete mode
configuration. Preparing a new selection from a file reads trial datasets.
A subsequent job loads its Hamiltonian and requested representations.
`setup()` can build missing modes from amplitudes. Keeping the raw amplitudes
allows new cutoffs without repeating CC. With `solver="auto"`, the host solver
checks the dense memory estimate and LAPACK workspace-index range. An inexact
selection can retry a failed dense allocation with Lanczos.

The common tolerance and sampling choice are recorded in the archive.
`from_staged()` accepts run-specific overrides. A new common tolerance
replaces saved mode selections, and explicit per-role settings take precedence.
The following example stages distinct tolerances for the guide and estimator
with pair sampling disabled.

```python
from trot import CcModeConfig

modes = dict(
    guide_modes=CcModeConfig(discarded_norm_target=0.10),
    estimator_modes=CcModeConfig(discarded_norm_target=0.03),
)
stage(mycc, cache="separate_modes.h5", pair_sampling=False, **modes)
```

`estimator="cisd"` applies `estimator_modes` to the CI coefficients.
`estimator="guide"` uses the guide's representation and measurement policy.
Prepared role objects carry their own operations. The older `cisd_workflow=`
entry point remains useful for configuring the CISD guide-energy sampler in
detail. Supplying it alone selects guide-energy measurement. It can also be
combined with an explicit projected estimator.

```python
from trot.cisd_workflow import CisdWorkflowConfig

workflow = CisdWorkflowConfig.pair_sampled(discarded_norm_target=0.01, solver="auto")
af = AFQMC(mycc, cache="guide_modes.h5", cisd_workflow=workflow)
af.prepare_cisd_trial_cache()
af = AFQMC.from_staged("guide_modes.h5", cisd_workflow=workflow)
energy, error = af.kernel(target_error=2.0e-4, sample_dir="guide_samples")
```

### How the sampler is tuned

The pair sampler sums a selected set of Cholesky contributions exactly (the
head) and samples walker–Cholesky pairs for the remainder (the tail).
Calibration evaluates deterministic population energies. By default the
allowed tail standard deviation is `target_tail_std_fraction=0.35` times the
spread of those energies. The tuner uses its pair-work estimate to choose
the head size and tail sample count. For a single calibration population,
CISD/UCISD can estimate the spread from independent walkers. PT needs at least
two populations or an explicit `target_tail_std_ha`.

`target_error` controls production stopping. The calibration limit is
independent of `target_error` and `n_blocks`. The legacy
`final_error_target_ha` and `final_error_sampling_fraction` fields are accepted
for input compatibility. See [local sampling on multiple devices](afqmc_runtime.md#local-pair-sampling)
for how the proposal is distributed after tuning.

## Frozen natural orbitals

Trial-only frozen natural orbitals (FNOs) restrict the virtual space used for the
amplitudes. The Hamiltonian and walkers still span all spatial orbitals after
physical frozen-core removal. For UCCSD, alpha and beta can have different
retained counts. Keep both full MO rotation matrices, including the discarded
columns. PySCF orders the columns within each spin as core, occupied, retained
virtual, discarded virtual.

```python
from pyscf import cc, mp
from trot.staging import stage

ncore = 2
ump2 = mp.UMP2(mf, frozen=ncore).run()  # mf is a converged UHF object
frozen, mo_fno = ump2.make_fno(thresh=1.0e-3)
mycc = cc.UCCSD(mf, frozen=frozen, mo_coeff=mo_fno)
mycc.verbose = 5
mycc.kernel()
staged = stage(mycc, norb_frozen_core=ncore, cache="trial_fno.h5")
```

Staging preserves the two frozen-index lists. Their occupied prefixes must
match the common AFQMC frozen core for unrestricted trials. The Hamiltonian
uses the full alpha FNO basis, and the trial retains the full beta-to-alpha
rotation. The combined pair dimension is $o_\alpha v_\alpha + o_\beta v_\beta$,
with $o$ and $v$ counting active occupied and retained virtual orbitals. FNO
selection and subsequent compression of the pair matrix are independent.

For low-level PT-UCCSD construction, pass compact `t1a`, `t1b`, `t2aa`,
`t2ab`, `t2bb` and full `mo_coeff_b` to `make_ptuccsd_trial_data` or
`make_ptuccsd_thouless_mode_trial_data`. Use `t2_layout="pyscf"` for PySCF
arrays. Precomputed PT modes without amplitudes need
`nvir_t_outer=(discarded_alpha, discarded_beta)`. The legacy default is
`(0, 0)`. UCISD mode caches infer the retained space from the singles.

For restricted PT-CCSD, pass compact `t1`, `eigenvalues`, and `modes` to
`make_ptccsd_thouless_mode_trial_data` with
`nvir_t_outer=norb - nocc - nvir_fno`. A full `mo_t` or full-width `t1`
allows the factory to infer the outer count. For an older zero-padded mode
archive, keep the full singles and slice `modes[:, :, :nvir_fno]` using the
known retained count. This reuses the original decomposition.

## Implementation names

| Representation | Modules under `trot.trial` and `trot.meas` |
| --- | --- |
| Dense CISD | `cisd`, `ucisd` |
| CISD doubles modes | `cisd_modes`, `ucisd_modes` (combined spin pair matrix) |
| Dense Thouless PT estimator | `ptccsd`, `ptuccsd` |
| Thouless PT modes | `ptccsd_modes`, `ptuccsd_modes` |

UCISD retains spin-block contractions for cases such as unrestricted or
generalized walkers, complex inputs, and low-memory local energy. The factorized
exponential PT-UCCSD propagation guide also lives in `ptuccsd_modes`.
Historical imports through `cisd_k`, `ucisd_k`, `ucisd_k_modes`, `pt2ccsd`,
`pt2uccsd`, and `ptuccsd_thouless` resolve through the [module aliases](../trot/_module_aliases.py).
The tag `archive/pt-estimators-before-cleanup` contains the historical fixed-HF
PT estimator and dense exponential-guide experiments. For contraction details,
see [CC measurement kernels](cc_measurements.md).
