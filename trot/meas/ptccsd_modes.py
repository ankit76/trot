from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import partial
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import tree_util
from jax.sharding import PartitionSpec as P
from jax.typing import DTypeLike

from .. import walkers as wk
from ..core.ops import (
    BlockComponentEstimate,
    BlockComponentRetuneResult,
    BlockComponentsAdvanceFn,
    EstimatorOps,
    MeasOps,
    k_energy,
    k_force_bias,
    o_pt_components,
)
from ..core.system import System
from ..ham.chol import HamChol
from ..trial.cisd_modes import mode_apply, mode_quadratic
from ..trial.ptccsd_modes import (
    PtccsdThoulessModeTrial,
    det_overlap_thouless_r,
    half_green_thouless_r,
    overlap_ptccsd_thouless_r,
)
from . import _pt_pair_sampling as pt_sampling
from .cisd_modes import (
    CisdModePairTuningCfg,
    mode_quadratic_matrices,
)
from .ptccsd import combine_first_order_energy, project_first_order_energy_terms
from .pair_sampling import InitialSampling, ModelPairSamplingData, sampling_for_hamiltonian
from .chol_setup import transform_cholesky

_PTCCSD_SETUP_CHOL_BATCH_SIZE = 256


@dataclass(frozen=True)
class PtccsdModeMeasCfg:
    """Precision and memory policy for mode-native PT-CCSD contractions."""

    memory_mode: Literal["low", "high"] = "high"
    mixed_real_dtype: DTypeLike = jnp.float64
    mixed_complex_dtype: DTypeLike = jnp.complex128
    mixed_real_dtype_testing: DTypeLike = jnp.float32
    mixed_complex_dtype_testing: DTypeLike = jnp.complex64


@dataclass(frozen=True)
class PtccsdModePairSamplingCfg(pt_sampling.PairSamplingCfg):
    """Fixed walker–Cholesky sampling policy for the restricted PT estimator."""


@dataclass(frozen=True)
class PtccsdModePairTuningCfg:
    """Post-equilibration tuning using real projected PT residual moments.

    The relative tail target uses deterministic calibration-population energies,
    independently of production length and the stopping target. It requires at
    least two populations unless ``target_tail_std_ha`` is supplied.
    ``final_error_target_ha`` and ``final_error_sampling_fraction`` are retained
    for input compatibility but no longer set the sampling budget.
    """

    guide_policy: Literal["population_rms", "reference"] = "population_rms"
    final_error_target_ha: float | None = None
    final_error_sampling_fraction: float = 0.2
    target_tail_std_fraction: float = 0.35
    target_tail_std_ha: float | None = None
    safety_factor: float = 1.0
    cross_validation_quantile: float = 1.0
    candidate_sample_sizes: tuple[int, ...] = (
        256,
        512,
        1024,
        2048,
        4096,
        8192,
        16384,
        32768,
    )
    minimum_head_fraction: float = 0.0
    maximum_head_fraction: float = 1.0
    head_size_stride: int = 1
    tuning_n_chunks: int = 10
    tuning_chol_batch_size: int = 16
    tuning_population_count: int = 5
    tuning_population_spacing_blocks: int = 2
    production_initial_n_chunks: int = 1
    production_head_chol_batch_size: int = 0
    tail_probability_uniform_mix: float = 0.01
    track_half_sample_diagnostic: bool = True
    walker_guide_policy: Literal["abs_weight", "head_rms"] = "abs_weight"
    walker_guide_weight_mix: float = 0.1
    settling_blocks: int = 5

    def __post_init__(self) -> None:
        if self.guide_policy not in ("population_rms", "reference"):
            raise ValueError("guide_policy must be 'population_rms' or 'reference'.")
        if self.walker_guide_policy not in ("abs_weight", "head_rms"):
            raise ValueError("walker_guide_policy must be 'abs_weight' or 'head_rms'.")
        if not 0.0 < self.walker_guide_weight_mix <= 1.0:
            raise ValueError("walker_guide_weight_mix must lie in (0, 1].")
        # Reuse the mature scalar-tuner validation for the common controls.
        _ = self.as_cisd_cfg()

    def as_cisd_cfg(self) -> CisdModePairTuningCfg:
        return CisdModePairTuningCfg(
            guide_policy="population_rms" if self.guide_policy == "population_rms" else "hf",
            final_error_target_ha=self.final_error_target_ha,
            final_error_sampling_fraction=self.final_error_sampling_fraction,
            target_tail_std_fraction=self.target_tail_std_fraction,
            target_tail_std_ha=self.target_tail_std_ha,
            safety_factor=self.safety_factor,
            cross_validation_quantile=self.cross_validation_quantile,
            candidate_sample_sizes=self.candidate_sample_sizes,
            minimum_head_fraction=self.minimum_head_fraction,
            maximum_head_fraction=self.maximum_head_fraction,
            head_size_stride=self.head_size_stride,
            tuning_n_chunks=self.tuning_n_chunks,
            tuning_chol_batch_size=self.tuning_chol_batch_size,
            tuning_population_count=self.tuning_population_count,
            tuning_population_spacing_blocks=self.tuning_population_spacing_blocks,
            production_initial_n_chunks=self.production_initial_n_chunks,
            production_head_chol_batch_size=self.production_head_chol_batch_size,
            tail_probability_uniform_mix=self.tail_probability_uniform_mix,
            track_half_sample_diagnostic=self.track_half_sample_diagnostic,
            walker_guide_policy="weight",
            walker_guide_weight_mix=self.walker_guide_weight_mix,
            settling_blocks=self.settling_blocks,
        )


@dataclass(frozen=True)
class PtccsdModePopulationStats:
    """Real projected residual moments for one or more walker populations."""

    term_means: np.ndarray
    term_second_moments: np.ndarray
    rms_scores: np.ndarray
    exact_block_energy_ha: float
    phase_coherence: float
    wall_seconds: float
    population_term_means: np.ndarray | None = None
    population_term_second_moments: np.ndarray | None = None
    population_exact_energies_ha: np.ndarray | None = None


@dataclass(frozen=True)
class PtccsdModePairTuningResult:
    sampling: PtccsdModePairSamplingCfg
    chol_head_fraction: float
    estimated_tail_std_ha: float
    guarded_tail_std_ha: float
    target_tail_std_ha: float
    target_tail_std_source: str
    estimated_pair_evaluations: int


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class PtccsdThoulessModeMeasCtx:
    rot_chol: jax.Array
    reference_chol_scores: jax.Array
    chol_head_indices: jax.Array
    chol_tail_indices: jax.Array
    chol_tail_prob: jax.Array
    n_mode_chunks: int
    cfg: PtccsdModeMeasCfg
    component_sampling: PtccsdModePairSamplingCfg | None
    model_sampling: ModelPairSamplingData | None = None

    @property
    def memory_mode(self) -> Literal["low", "high"]:
        return self.cfg.memory_mode

    def tree_flatten(self):
        children = (
            self.rot_chol,
            self.reference_chol_scores,
            self.chol_head_indices,
            self.chol_tail_indices,
            self.chol_tail_prob,
            self.model_sampling,
        )
        return children, (self.n_mode_chunks, self.cfg, self.component_sampling)

    @classmethod
    def tree_unflatten(cls, aux, children):
        n_mode_chunks, cfg, component_sampling = aux
        (
            rot_chol,
            reference_chol_scores,
            chol_head_indices,
            chol_tail_indices,
            chol_tail_prob,
            model_sampling,
        ) = children
        return cls(
            rot_chol=rot_chol,
            reference_chol_scores=reference_chol_scores,
            chol_head_indices=chol_head_indices,
            chol_tail_indices=chol_tail_indices,
            chol_tail_prob=chol_tail_prob,
            n_mode_chunks=n_mode_chunks,
            cfg=cfg,
            component_sampling=component_sampling,
            model_sampling=model_sampling,
        )


class PtccsdThoulessModeEnergyCommon(NamedTuple):
    """Per-walker PT sufficient-statistic data shared by Cholesky terms.

    The two base components contain only one-body contributions. The
    determinant-reference two-body energy and connected T2 correction are both
    represented by Cholesky-resolved component terms.

    Let B = [C.conj(), S_v], where S_v selects the retained virtual orbitals.
    The virtual complement is B @ greenp_coeff and the doubles correction is
    B @ t2_left_coeff @ half_green. Both coefficient arrays have only
    nocc + nvir_fno rows, even for a reference with nonzero outer rows.
    """

    half_green: jax.Array
    greenp_coeff: jax.Array
    t2_left_coeff: jax.Array
    theta: jax.Array
    electronic_0_base: jax.Array
    h_t_base: jax.Array


def build_ptccsd_thouless_mode_meas_ctx(
    ham_data: HamChol,
    trial_data: PtccsdThoulessModeTrial,
    *,
    n_mode_chunks: int = 1,
    memory_mode: Literal["low", "high"] = "high",
    cfg: PtccsdModeMeasCfg | None = None,
    component_sampling: PtccsdModePairSamplingCfg | None = None,
) -> PtccsdThoulessModeMeasCtx:
    if ham_data.basis != "restricted":
        raise ValueError("PT-CCSD Thouless mode kernels require a restricted Hamiltonian.")
    if n_mode_chunks <= 0:
        raise ValueError("n_mode_chunks must be positive.")
    if memory_mode not in {"low", "high"}:
        raise ValueError("memory_mode must be 'low' or 'high'.")
    if cfg is None:
        cfg = PtccsdModeMeasCfg(memory_mode=memory_mode)
    elif cfg.memory_mode != memory_mode:
        raise ValueError("cfg.memory_mode and memory_mode must agree.")
    n_chol = int(ham_data.chol.shape[0])
    if component_sampling is not None and component_sampling.chol_head_size > n_chol:
        raise ValueError(
            f"chol_head_size must not exceed the number of Cholesky vectors ({n_chol})."
        )
    meas_ctx = PtccsdThoulessModeMeasCtx(
        rot_chol=transform_cholesky(
            ham_data.chol,
            left=trial_data.mo_t.conj().T,
            batch_size=_PTCCSD_SETUP_CHOL_BATCH_SIZE,
        ),
        reference_chol_scores=jnp.empty((0,), dtype=jnp.float64),
        chol_head_indices=jnp.empty((0,), dtype=jnp.int32),
        chol_tail_indices=jnp.empty((0,), dtype=jnp.int32),
        chol_tail_prob=jnp.empty((0,), dtype=jnp.float64),
        n_mode_chunks=min(int(n_mode_chunks), trial_data.mode_rank),
        cfg=cfg,
        component_sampling=None,
    )
    if component_sampling is None:
        return meas_ctx
    reference_scores = _build_ptccsd_thouless_reference_chol_scores(
        ham_data,
        meas_ctx,
        trial_data,
        chol_batch_size=component_sampling.guide_chol_batch_size,
    )
    return configure_ptccsd_mode_pair_sampling(
        meas_ctx,
        component_sampling,
        reference_scores,
    )


def _chol_contract(
    chol: jax.Array,
    matrix: jax.Array,
    cfg: PtccsdModeMeasCfg,
) -> jax.Array:
    """Contract real Cholesky vectors with a complex matrix in mixed precision."""

    chol_r = chol.astype(cfg.mixed_real_dtype)
    matrix_r = jnp.real(matrix).astype(cfg.mixed_real_dtype)
    matrix_i = jnp.imag(matrix).astype(cfg.mixed_real_dtype)
    real_part = jnp.einsum("gij,ij->g", chol_r, matrix_r, optimize="optimal")
    imag_part = jnp.einsum("gij,ij->g", chol_r, matrix_i, optimize="optimal")
    imag_unit = jnp.asarray(1.0j, dtype=cfg.mixed_complex_dtype)
    return real_part.astype(cfg.mixed_complex_dtype) + imag_unit * imag_part.astype(
        cfg.mixed_complex_dtype
    )


def _energy_gl_batched(
    green: jax.Array,
    chol: jax.Array,
    cfg: PtccsdModeMeasCfg,
) -> jax.Array:
    green_r = jnp.real(green).astype(cfg.mixed_real_dtype)
    green_i = jnp.imag(green).astype(cfg.mixed_real_dtype)
    chol_r = chol.astype(cfg.mixed_real_dtype)
    real_part = jnp.einsum("pr,gqr->gpq", green_r, chol_r, optimize="optimal")
    imag_part = jnp.einsum("pr,gqr->gpq", green_i, chol_r, optimize="optimal")
    imag_unit = jnp.asarray(1.0j, dtype=cfg.mixed_complex_dtype)
    return real_part.astype(cfg.mixed_complex_dtype) + imag_unit * imag_part.astype(
        cfg.mixed_complex_dtype
    )


def _energy_gl_scalar(
    green: jax.Array,
    chol_i: jax.Array,
    cfg: PtccsdModeMeasCfg,
) -> jax.Array:
    green_r = jnp.real(green).astype(cfg.mixed_real_dtype)
    green_i = jnp.imag(green).astype(cfg.mixed_real_dtype)
    chol_i_r = chol_i.astype(cfg.mixed_real_dtype)
    real_part = jnp.einsum("ir,qr->iq", green_r, chol_i_r, optimize="optimal")
    imag_part = jnp.einsum("ir,qr->iq", green_i, chol_i_r, optimize="optimal")
    imag_unit = jnp.asarray(1.0j, dtype=cfg.mixed_complex_dtype)
    return real_part.astype(cfg.mixed_complex_dtype) + imag_unit * imag_part.astype(
        cfg.mixed_complex_dtype
    )


def _thouless_green_blocks(
    walker: jax.Array,
    trial_data: PtccsdThoulessModeTrial,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    _, green, _, green_occ, greenp = _thouless_half_green_blocks(walker, trial_data)
    return green, green_occ, greenp


def _thouless_half_green_force_bias_blocks(
    walker: jax.Array,
    trial_data: PtccsdThoulessModeTrial,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build the half-Green blocks needed by the exponential-guide force bias."""

    half_green = half_green_thouless_r(walker, trial_data)
    nocc = trial_data.nocc
    stop = nocc + trial_data.nvir
    green_rows = trial_data.mo_t.conj()[:nocc, :] @ half_green
    green_occ = green_rows[:, nocc:stop]
    greenp = trial_data.mo_t.conj() @ half_green[:, nocc:stop]
    greenp = greenp.at[nocc:stop, :].add(-jnp.eye(trial_data.nvir, dtype=greenp.dtype))
    return half_green, green_rows, green_occ, greenp


def _thouless_half_green_blocks(
    walker: jax.Array,
    trial_data: PtccsdThoulessModeTrial,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return half- and full-Green blocks for a Thouless reference.

    If ``C`` is ``trial_data.mo_t`` and ``R`` is the half Green function, the
    full transition Green function factors as ``G = C.conj() @ R``.  Keeping
    ``R`` makes it possible for the energy kernel to avoid intermediates with
    shape ``(n_chol, norb, norb)``.
    """

    half_green, green_rows, green_occ, greenp = _thouless_half_green_force_bias_blocks(
        walker, trial_data
    )
    green = trial_data.mo_t.conj() @ half_green
    return half_green, green, green_rows, green_occ, greenp


def _mode_t2_green(
    trial_data,
    green: jax.Array,
    green_occ: jax.Array,
    greenp: jax.Array,
    *,
    green_rows: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    del green
    _, t2_green, theta2 = _mode_t2_green_factors(
        trial_data,
        green_occ,
        greenp,
        green_rows=green_rows,
    )
    return t2_green, theta2


def _mode_t2_green_factors(
    trial_data,
    green_occ: jax.Array,
    greenp: jax.Array,
    *,
    green_rows: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the left factor, full correction, and scalar T2 contraction."""

    t2_left, theta2 = _mode_t2_left(trial_data, green_occ, greenp)
    t2_green = t2_left @ green_rows
    return t2_left, t2_green, theta2


def _mode_t2_left(
    trial_data,
    green_occ: jax.Array,
    greenp: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Form the occupied-rank doubles factor without its full matrix product."""

    projections, kg = mode_apply(trial_data, green_occ)
    theta2 = mode_quadratic(trial_data, green_occ, projections)
    t2_left = greenp @ kg.T
    return t2_left, theta2


def _force_bias_pt_thouless_rw_rh_full(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtccsdThoulessModeMeasCtx,
    trial_data: PtccsdThoulessModeTrial,
) -> jax.Array:
    """Reference full-Green implementation retained as a test oracle."""

    green, green_occ, greenp = _thouless_green_blocks(walker, trial_data)
    f0 = 2.0 * jnp.einsum("gpq,pq->g", ham_data.chol, green, optimize="optimal")
    t2_green, _ = _mode_t2_green(
        trial_data,
        green,
        green_occ,
        greenp,
        green_rows=green[: trial_data.nocc, :],
    )
    return f0 + _chol_contract(ham_data.chol, -2.0 * t2_green, meas_ctx.cfg)


def force_bias_pt_thouless_rw_rh(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtccsdThoulessModeMeasCtx,
    trial_data: PtccsdThoulessModeTrial,
) -> jax.Array:
    """Restricted exponential-guide force bias using a half Green function."""

    half_green, green_rows, green_occ, greenp = _thouless_half_green_force_bias_blocks(
        walker, trial_data
    )
    f0 = 2.0 * jnp.einsum(
        "giq,iq->g",
        meas_ctx.rot_chol,
        half_green,
        optimize="optimal",
    )
    _, t2_green, _ = _mode_t2_green_factors(
        trial_data,
        green_occ,
        greenp,
        green_rows=green_rows,
    )
    return f0 + _chol_contract(ham_data.chol, -2.0 * t2_green, meas_ctx.cfg)


def _components_pt_thouless_rw_rh_full(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtccsdThoulessModeMeasCtx,
    trial_data: PtccsdThoulessModeTrial,
) -> jax.Array:
    """Reference full-Green components retained as a test oracle."""

    green, green_occ, greenp = _thouless_green_blocks(walker, trial_data)
    h1 = ham_data.h1
    chol = ham_data.chol
    nocc = trial_data.nocc

    hg = jnp.einsum("pq,pq->", h1, green, optimize="optimal")
    e1_0 = 2.0 * hg
    t2_green, theta2 = _mode_t2_green(
        trial_data,
        green,
        green_occ,
        greenp,
        green_rows=green[:nocc, :],
    )
    e1_2 = 2.0 * hg * theta2 - 2.0 * jnp.einsum("pq,pq->", h1, t2_green, optimize="optimal")

    lg = jnp.einsum("gpq,pq->g", chol, green, optimize="optimal")
    gl = _energy_gl_batched(green, chol, meas_ctx.cfg)
    e2_0 = 2.0 * (lg @ lg) - jnp.sum(gl * jnp.swapaxes(gl, -1, -2))

    lt2g = _chol_contract(chol, t2_green, meas_ctx.cfg)
    lt2_green = jnp.einsum(
        "gpr,qr->gpq",
        chol.astype(meas_ctx.cfg.mixed_real_dtype),
        t2_green.astype(meas_ctx.cfg.mixed_complex_dtype),
        optimize="optimal",
    )
    e2_2_2_2 = 0.5 * jnp.einsum("gpq,gpq->", gl, lt2_green, optimize="optimal")
    glgp = jnp.einsum(
        "gpi,it->gpt",
        gl[:, :nocc, :],
        greenp.astype(meas_ctx.cfg.mixed_complex_dtype),
        optimize="optimal",
    )
    e2_2_3 = jnp.sum(
        mode_quadratic_matrices(
            trial_data,
            glgp,
            n_mode_chunks=meas_ctx.n_mode_chunks,
        )
    )
    e2_2 = e2_0 * theta2 + 4.0 * (-(lt2g @ lg) + e2_2_2_2) + e2_2_3

    electronic_0 = e1_0 + e2_0
    h_t = e1_2 + e2_2
    return jnp.stack([theta2, electronic_0, h_t])


def _ptccsd_thouless_mode_energy_common(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtccsdThoulessModeMeasCtx,
    trial_data: PtccsdThoulessModeTrial,
) -> PtccsdThoulessModeEnergyCommon:
    """Build per-walker data outside the Cholesky component sum."""

    half_green = half_green_thouless_r(walker, trial_data)
    nocc = trial_data.nocc
    vir = slice(nocc, nocc + trial_data.nvir)
    h1 = ham_data.h1
    reference = trial_data.mo_t.conj()
    green_occ = reference[:nocc, :] @ half_green[:, vir]
    # P = C^* H_v - S_v = [C^*, S_v] [H_v; -I]. Work in this small
    # coefficient space instead of constructing P with norb rows.
    greenp_coeff = jnp.vstack(
        [half_green[:, vir], -jnp.eye(trial_data.nvir, dtype=half_green.dtype)]
    )
    h1_trial = jnp.vstack([reference.T @ h1, h1[vir, :]])
    hg = jnp.einsum("iq,iq->", h1_trial[:nocc, :], half_green, optimize="optimal")
    e1_0 = 2.0 * hg
    t2_left_coeff, theta2 = _mode_t2_left(trial_data, green_occ, greenp_coeff)
    # G[:nocc] = C[:nocc].conj() @ half_green. Fold the occupied reference
    # block into the left factor; do not assume that block is the identity.
    t2_left_coeff = t2_left_coeff @ reference[:nocc, :]
    e1_2 = 2.0 * hg * theta2 - 2.0 * jnp.einsum(
        "pi,ip->", t2_left_coeff, half_green @ h1_trial.T, optimize="optimal"
    )

    return PtccsdThoulessModeEnergyCommon(
        half_green=half_green,
        greenp_coeff=greenp_coeff,
        t2_left_coeff=t2_left_coeff,
        theta=theta2,
        electronic_0_base=e1_0,
        h_t_base=e1_2,
    )


def _ptccsd_thouless_mode_chol_terms(
    common: PtccsdThoulessModeEnergyCommon,
    chol: jax.Array,
    rot_chol: jax.Array,
    meas_ctx: PtccsdThoulessModeMeasCtx,
    trial_data: PtccsdThoulessModeTrial,
) -> jax.Array:
    """Return ``[e2_0, theta * e2_0 + connected]`` by Cholesky vector."""

    reference_occ = trial_data.mo_t.conj()[: trial_data.nocc, :].astype(
        meas_ctx.cfg.mixed_complex_dtype
    )
    greenp_mixed = common.greenp_coeff.astype(meas_ctx.cfg.mixed_complex_dtype)
    t2_left_mixed = common.t2_left_coeff.astype(meas_ctx.cfg.mixed_complex_dtype)
    vir = slice(trial_data.nocc, trial_data.nocc + trial_data.nvir)

    def scalar_term(chol_i: jax.Array, rot_chol_i: jax.Array) -> jax.Array:
        lg_i = jnp.einsum(
            "iq,iq->",
            rot_chol_i,
            common.half_green,
            optimize="optimal",
        )
        lg1_i = jnp.einsum(
            "ip,jp->ij",
            rot_chol_i,
            common.half_green,
            optimize="optimal",
        )
        e20_i = 2.0 * lg_i * lg_i
        e20_i -= jnp.sum(lg1_i * jnp.swapaxes(lg1_i, -1, -2))
        # H L^T [C^*, S_v] = [lg1^T, H L[v, :]^T]. Reuse the occupied
        # block and compute only the retained virtual block.
        gl_trial_i = jnp.concatenate(
            [
                lg1_i.T.astype(meas_ctx.cfg.mixed_complex_dtype),
                _energy_gl_scalar(common.half_green, chol_i[vir, :], meas_ctx.cfg),
            ],
            axis=-1,
        )
        gl_t2_i = gl_trial_i @ t2_left_mixed
        lt2g_i = jnp.trace(gl_t2_i)
        e222_i = 0.5 * jnp.einsum(
            "ij,ij->",
            lg1_i.astype(meas_ctx.cfg.mixed_complex_dtype),
            gl_t2_i,
            optimize="optimal",
        )
        gl_occ_i = reference_occ @ gl_trial_i
        glgp_i = jnp.einsum("pi,it->pt", gl_occ_i, greenp_mixed, optimize="optimal")
        e223_i = mode_quadratic_matrices(
            trial_data,
            glgp_i[None, ...],
            n_mode_chunks=meas_ctx.n_mode_chunks,
        )[0]
        connected_i = 4.0 * (-lt2g_i * lg_i + e222_i) + e223_i
        return jnp.stack((e20_i, common.theta * e20_i + connected_i))

    if meas_ctx.memory_mode == "low":
        zero = jnp.zeros((), dtype=jnp.result_type(common.half_green, chol))

        def scan_term(carry, xs):
            chol_i, rot_chol_i = xs
            return carry, scalar_term(chol_i, rot_chol_i)

        _, terms = jax.lax.scan(scan_term, zero, (chol, rot_chol))
        return terms

    lg = jnp.einsum(
        "giq,iq->g",
        rot_chol,
        common.half_green,
        optimize="optimal",
    )
    lg1 = jnp.einsum(
        "gip,jp->gij",
        rot_chol,
        common.half_green,
        optimize="optimal",
    )
    e20 = 2.0 * lg * lg
    e20 -= jnp.sum(
        lg1 * jnp.swapaxes(lg1, -1, -2),
        axis=(-1, -2),
    )
    gl_trial = jnp.concatenate(
        [
            jnp.swapaxes(lg1, -1, -2).astype(meas_ctx.cfg.mixed_complex_dtype),
            _energy_gl_batched(common.half_green, chol[:, vir, :], meas_ctx.cfg),
        ],
        axis=-1,
    )
    gl_t2 = jnp.einsum("giq,qj->gij", gl_trial, t2_left_mixed, optimize="optimal")
    lt2g = jnp.trace(gl_t2, axis1=-2, axis2=-1)
    e222 = 0.5 * jnp.einsum(
        "gij,gij->g",
        lg1.astype(meas_ctx.cfg.mixed_complex_dtype),
        gl_t2,
        optimize="optimal",
    )
    gl_occ = jnp.einsum(
        "ji,gip->gjp",
        reference_occ,
        gl_trial,
        optimize="optimal",
    )
    glgp = jnp.einsum("gpi,it->gpt", gl_occ, greenp_mixed, optimize="optimal")
    e223 = mode_quadratic_matrices(
        trial_data,
        glgp,
        n_mode_chunks=meas_ctx.n_mode_chunks,
    )
    connected = 4.0 * (-lt2g * lg + e222) + e223
    return jnp.stack((e20, common.theta * e20 + connected), axis=-1)


def _ptccsd_thouless_mode_chol_terms_for_walkers(
    common: PtccsdThoulessModeEnergyCommon,
    chol: jax.Array,
    rot_chol: jax.Array,
    meas_ctx: PtccsdThoulessModeMeasCtx,
    trial_data: PtccsdThoulessModeTrial,
    *,
    n_chunks: int = 1,
) -> jax.Array:
    """Return bounded walker-by-Cholesky PT component terms."""

    return wk.vmap_chunked(
        lambda common_i: _ptccsd_thouless_mode_chol_terms(
            common_i,
            chol,
            rot_chol,
            meas_ctx,
            trial_data,
        ),
        n_chunks=n_chunks,
    )(common)


def _ptccsd_thouless_mode_chol_index_terms(
    common: PtccsdThoulessModeEnergyCommon,
    chol_indices: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtccsdThoulessModeMeasCtx,
    trial_data: PtccsdThoulessModeTrial,
    *,
    n_chunks: int,
) -> jax.Array:
    """Return one walker's component terms at arbitrary Cholesky indices."""

    return wk.vmap_chunked(
        lambda chol_i: _ptccsd_thouless_mode_chol_terms(
            common,
            ham_data.chol[chol_i][None, ...],
            meas_ctx.rot_chol[chol_i][None, ...],
            meas_ctx,
            trial_data,
        )[0],
        n_chunks=n_chunks,
        shard_walkers=False,
    )(chol_indices)


def _ptccsd_thouless_mode_chol_index_moments_for_walkers(
    common: PtccsdThoulessModeEnergyCommon,
    chol_indices: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtccsdThoulessModeMeasCtx,
    trial_data: PtccsdThoulessModeTrial,
    *,
    n_walker_chunks: int,
    chol_batch_size: int,
    theta_reference: jax.Array | float = 0.0,
    compute_projection_moments: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    return pt_sampling.head_moments(
        common,
        chol_indices,
        ham_data,
        meas_ctx,
        trial_data,
        terms_fn=_local_cholesky_head_terms,
        n_walker_chunks=n_walker_chunks,
        chol_batch_size=chol_batch_size,
        theta_reference=theta_reference,
        compute_projection_moments=compute_projection_moments,
    )


def _ptccsd_thouless_mode_chol_index_sum_for_walkers(
    common: PtccsdThoulessModeEnergyCommon,
    chol_indices: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtccsdThoulessModeMeasCtx,
    trial_data: PtccsdThoulessModeTrial,
    *,
    n_walker_chunks: int,
    chol_batch_size: int,
) -> jax.Array:
    """Stream an exact component head without materializing every pair."""

    total, _, _, _ = _ptccsd_thouless_mode_chol_index_moments_for_walkers(
        common,
        chol_indices,
        ham_data,
        meas_ctx,
        trial_data,
        n_walker_chunks=n_walker_chunks,
        chol_batch_size=chol_batch_size,
        compute_projection_moments=False,
    )
    return total


def _ptccsd_thouless_mode_chol_pair_terms(
    common: PtccsdThoulessModeEnergyCommon,
    sample_walker: jax.Array,
    sample_chol: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtccsdThoulessModeMeasCtx,
    trial_data: PtccsdThoulessModeTrial,
    *,
    n_chunks: int = 1,
) -> jax.Array:
    """Evaluate gathered walker--Cholesky component pairs in microbatches."""

    return wk.vmap_chunked(
        lambda walker_i, chol_i: _ptccsd_thouless_mode_chol_terms(
            tree_util.tree_map(lambda value: value[walker_i], common),
            ham_data.chol[chol_i][None, ...],
            meas_ctx.rot_chol[chol_i][None, ...],
            meas_ctx,
            trial_data,
        )[0],
        n_chunks=n_chunks,
        in_axes=(0, 0),
        shard_walkers=False,
    )(sample_walker, sample_chol)


def _build_ptccsd_thouless_reference_chol_scores(
    ham_data: HamChol,
    meas_ctx: PtccsdThoulessModeMeasCtx,
    trial_data: PtccsdThoulessModeTrial,
    *,
    chol_batch_size: int,
) -> jax.Array:
    """Build bounded reference scores for the combined PT energy residual."""

    n_chol = int(ham_data.chol.shape[0])
    common = _ptccsd_thouless_mode_energy_common(
        trial_data.mo_t,
        ham_data,
        meas_ctx,
        trial_data,
    )
    indices = jnp.arange(n_chol, dtype=jnp.int32)
    n_chunks = max(1, math.ceil(n_chol / chol_batch_size))
    terms = _ptccsd_thouless_mode_chol_index_terms(
        common,
        indices,
        ham_data,
        meas_ctx,
        trial_data,
        n_chunks=n_chunks,
    )
    effective = project_first_order_energy_terms(common.theta, terms)
    return jnp.maximum(jnp.abs(jnp.real(effective)).astype(jnp.float64), 1.0e-300)


def configure_ptccsd_mode_pair_sampling(
    meas_ctx: PtccsdThoulessModeMeasCtx,
    sampling: PtccsdModePairSamplingCfg,
    guide_scores: jax.Array,
) -> PtccsdThoulessModeMeasCtx:
    """Attach the exact Cholesky head and tail proposal to this measurement context."""
    return pt_sampling.configure_pair_sampling(
        meas_ctx,
        sampling,
        guide_scores,
        n_chol=meas_ctx.rot_chol.shape[0],
    )


def _local_cholesky_context_specs(ctx):
    return replace(jax.tree.map(lambda _: P(), ctx), rot_chol=P("model"))


def _local_cholesky_head_terms(common, indices, h, ctx, trial, *, n_chunks):
    return _ptccsd_thouless_mode_chol_terms_for_walkers(
        common,
        h.chol[indices],
        ctx.rot_chol[indices],
        ctx,
        trial,
        n_chunks=n_chunks,
    )


def pair_sampled_ptccsd_block_components(
    walkers: jax.Array,
    candidate_weights: jax.Array,
    rng_key: jax.Array,
    n_chunks: int,
    ham_data: HamChol,
    meas_ctx: PtccsdThoulessModeMeasCtx,
    trial_data: PtccsdThoulessModeTrial,
) -> BlockComponentEstimate:
    """Return the exact complex block weight and sampled PT component numerator."""
    return pt_sampling.sample_block_components(
        walkers,
        candidate_weights,
        rng_key,
        n_chunks,
        ham_data,
        meas_ctx,
        trial_data,
        common_fn=_ptccsd_thouless_mode_energy_common,
        terms_fn=_local_cholesky_head_terms,
        pair_fn=_ptccsd_thouless_mode_chol_pair_terms,
        context_specs_fn=_local_cholesky_context_specs,
    )


@jax.jit
def _ptccsd_mode_population_common_batch(walkers, ham_data, meas_ctx, trial_data):
    return jax.vmap(
        _ptccsd_thouless_mode_energy_common,
        in_axes=(0, None, None, None),
    )(walkers, ham_data, meas_ctx, trial_data)


@jax.jit
def _ptccsd_mode_population_term_batch(
    common,
    chol_indices,
    ham_data,
    meas_ctx,
    trial_data,
):
    return _local_cholesky_head_terms(
        common, chol_indices, ham_data, meas_ctx, trial_data, n_chunks=1
    )


def stream_ptccsd_mode_population_statistics(
    walkers: jax.Array,
    candidate_weights: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtccsdThoulessModeMeasCtx,
    trial_data: PtccsdThoulessModeTrial,
    *,
    n_walker_chunks: int = 10,
    chol_batch_size: int = 16,
) -> PtccsdModePopulationStats:
    """Stream projected residual moments in walker and Cholesky batches."""
    return pt_sampling.stream_population_statistics(
        walkers,
        candidate_weights,
        ham_data,
        meas_ctx,
        trial_data,
        n_walker_chunks=n_walker_chunks,
        chol_batch_size=chol_batch_size,
        common_batch=_ptccsd_mode_population_common_batch,
        term_batch=_ptccsd_mode_population_term_batch,
        stats_type=PtccsdModePopulationStats,
        label="PT",
    )


def average_ptccsd_mode_population_statistics(
    population_stats: list[PtccsdModePopulationStats],
) -> PtccsdModePopulationStats:
    return pt_sampling.average_population_statistics(
        population_stats, stats_type=PtccsdModePopulationStats
    )


def select_ptccsd_mode_pair_sampling(
    stats: PtccsdModePopulationStats,
    cfg: PtccsdModePairTuningCfg,
    *,
    n_walkers: int,
    reference_guide_scores: np.ndarray,
    calibration_std_ha: float,
    calibration_source: str,
    final_error_target_ha: float | None,
    n_blocks: int,
) -> PtccsdModePairTuningResult:
    return pt_sampling.select_pair_sampling(
        stats,
        cfg,
        n_walkers=n_walkers,
        reference_guide_scores=reference_guide_scores,
        calibration_std_ha=calibration_std_ha,
        calibration_source=calibration_source,
        final_error_target_ha=final_error_target_ha,
        n_blocks=n_blocks,
        sampling_type=PtccsdModePairSamplingCfg,
        result_type=PtccsdModePairTuningResult,
    )


def retune_ptccsd_mode_pair_sampling(
    state,
    equilibration_components: jax.Array,
    equilibration_weights: jax.Array,
    params,
    ham_data: HamChol,
    estimator_ctx: PtccsdThoulessModeMeasCtx,
    trial_data: PtccsdThoulessModeTrial,
    *,
    guide_data,
    guide_meas_ops: MeasOps,
    guide_meas_ctx,
    advance_blocks: BlockComponentsAdvanceFn,
    tuning_cfg: PtccsdModePairTuningCfg,
    target_error: float | None = None,
) -> BlockComponentRetuneResult:
    """Calibrate the production sampler on exact projected population statistics."""
    return pt_sampling.retune_pair_sampling(
        state,
        params,
        ham_data,
        estimator_ctx,
        trial_data,
        guide_data=guide_data,
        guide_meas_ops=guide_meas_ops,
        reference_overlap=det_overlap_thouless_r,
        advance_blocks=advance_blocks,
        tuning_cfg=tuning_cfg,
        target_error=target_error,
        stream_statistics=stream_ptccsd_mode_population_statistics,
        average_statistics=average_ptccsd_mode_population_statistics,
        select_sampling=select_ptccsd_mode_pair_sampling,
        configure_sampling=configure_ptccsd_mode_pair_sampling,
        label="PT",
    )


def components_pt_thouless_rw_rh(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtccsdThoulessModeMeasCtx,
    trial_data: PtccsdThoulessModeTrial,
) -> jax.Array:
    """Return PT2/Thouless components using half-Green Cholesky contractions.

    With ``G = C.conj() @ R``, the full-Green implementation forms Cholesky
    intermediates of shape ``(n_chol, norb, norb)``.  This implementation
    factors those contractions through ``R`` and keeps their largest shape at
    ``(n_chol, nocc, norb)`` without changing the estimator algebra.
    """

    common = _ptccsd_thouless_mode_energy_common(
        walker,
        ham_data,
        meas_ctx,
        trial_data,
    )
    chol_components = _ptccsd_thouless_mode_chol_terms(
        common,
        ham_data.chol,
        meas_ctx.rot_chol,
        meas_ctx,
        trial_data,
    )
    chol_sum = jnp.sum(chol_components, axis=0)
    electronic_0 = common.electronic_0_base + chol_sum[0]
    h_t = common.h_t_base + chol_sum[1]
    return jnp.stack([common.theta, electronic_0, h_t])


def energy_pt_thouless_rw_rh(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtccsdThoulessModeMeasCtx,
    trial_data: PtccsdThoulessModeTrial,
) -> jax.Array:
    theta2, electronic_0, h_t = components_pt_thouless_rw_rh(walker, ham_data, meas_ctx, trial_data)
    return ham_data.h0 + electronic_0 + h_t - theta2 * electronic_0


def inverse_guide_components_pt_thouless_rw_rh(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtccsdThoulessModeMeasCtx,
    trial_data: PtccsdThoulessModeTrial,
) -> jax.Array:
    components = components_pt_thouless_rw_rh(walker, ham_data, meas_ctx, trial_data)
    reweight = jnp.exp(-components[0])
    return jnp.concatenate([reweight[None], reweight * components])


def make_ptccsd_thouless_mode_meas_ops(
    sys: System,
    *,
    n_mode_chunks: int = 1,
    exponentiate_t2: bool = True,
    memory_mode: Literal["low", "high"] = "high",
    mixed_precision: bool = True,
    testing: bool = False,
) -> MeasOps:
    if sys.nup != sys.ndn or sys.walker_kind.lower() != "restricted":
        raise ValueError(
            "PT-CCSD Thouless mode measurements require a closed-shell restricted walker."
        )
    overlap = overlap_ptccsd_thouless_r if exponentiate_t2 else det_overlap_thouless_r
    observables = (
        {o_pt_components: inverse_guide_components_pt_thouless_rw_rh} if exponentiate_t2 else {}
    )
    cfg = PtccsdModeMeasCfg(
        memory_mode=memory_mode,
        mixed_real_dtype=jnp.float32 if mixed_precision else jnp.float64,
        mixed_complex_dtype=jnp.complex64 if mixed_precision else jnp.complex128,
        mixed_real_dtype_testing=jnp.float64 if testing else jnp.float32,
        mixed_complex_dtype_testing=jnp.complex128 if testing else jnp.complex64,
    )
    return MeasOps(
        overlap=overlap,
        build_meas_ctx=lambda ham_data, trial_data: build_ptccsd_thouless_mode_meas_ctx(
            ham_data,
            trial_data,
            n_mode_chunks=n_mode_chunks,
            memory_mode=memory_mode,
            cfg=cfg,
        ),
        kernels={
            k_force_bias: force_bias_pt_thouless_rw_rh,
            k_energy: energy_pt_thouless_rw_rh,
        },
        observables=observables,
    )


def make_ptccsd_thouless_mode_estimator_ops(
    sys: System,
    *,
    n_mode_chunks: int = 1,
    memory_mode: Literal["low", "high"] = "high",
    mixed_precision: bool = True,
    testing: bool = False,
    component_sampling: InitialSampling[PtccsdModePairSamplingCfg] | None = None,
    component_tuning: PtccsdModePairTuningCfg | None = None,
) -> EstimatorOps:
    """Build the common mode-native PT2/Thouless projected estimator.

    A fixed ``component_sampling`` policy samples the Cholesky tails of the
    ``electronic_0`` and ``h_t`` numerators. Supplying
    ``component_tuning`` additionally gathers bounded post-equilibration
    population moments and installs an automatically selected production
    policy. Proposal construction and tuning use the real part of the
    normalized residual, while the sampled estimator remains fully complex.
    """

    if sys.nup != sys.ndn or sys.walker_kind.lower() != "restricted":
        raise ValueError(
            "PT-CCSD Thouless mode estimators require a closed-shell restricted walker."
        )
    if component_tuning is not None and component_sampling is None:
        raise ValueError("component_tuning requires an equilibration component_sampling config.")
    cfg = PtccsdModeMeasCfg(
        memory_mode=memory_mode,
        mixed_real_dtype=jnp.float32 if mixed_precision else jnp.float64,
        mixed_complex_dtype=jnp.complex64 if mixed_precision else jnp.complex128,
        mixed_real_dtype_testing=jnp.float64 if testing else jnp.float32,
        mixed_complex_dtype_testing=jnp.complex128 if testing else jnp.complex64,
    )
    return EstimatorOps(
        reference_overlap=det_overlap_thouless_r,
        components=components_pt_thouless_rw_rh,
        combine_energy=combine_first_order_energy,
        component_names=("theta", "electronic_0", "h_t"),
        build_estimator_ctx=lambda ham_data, trial_data: build_ptccsd_thouless_mode_meas_ctx(
            ham_data,
            trial_data,
            n_mode_chunks=n_mode_chunks,
            memory_mode=memory_mode,
            cfg=cfg,
            component_sampling=sampling_for_hamiltonian(component_sampling, ham_data),
        ),
        block_components=(
            pair_sampled_ptccsd_block_components if component_sampling is not None else None
        ),
        retune_block_components=(
            partial(retune_ptccsd_mode_pair_sampling, tuning_cfg=component_tuning)
            if component_tuning is not None
            else None
        ),
        use_for_population_control=component_sampling is not None,
    )
