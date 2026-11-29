from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import partial
from typing import Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, tree_util
from jax.sharding import PartitionSpec as P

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
from ..trial.ptuccsd_modes import (
    PtuccsdThoulessModeTrial,
    overlap_r,
    overlap_u,
    reference_overlap_r,
)
from ..trial.ptuccsd import PtuccsdTrial, greenp_from_green
from . import _pt_pair_sampling as pt_sampling
from .ptuccsd import (
    PtuccsdMeasCfg,
    PtuccsdMeasCtx,
    _chol_contract,
    _energy_gl_batched,
    _energy_gl_scalar,
    build_meas_ctx,
)
from .ptccsd_modes import (
    PtccsdModePairTuningCfg as _PtccsdModePairTuningCfg,
    PtccsdModePopulationStats as _PtccsdModePopulationStats,
)
from .ptccsd import combine_first_order_energy, project_first_order_energy_terms
from .pair_sampling import InitialSampling, ModelPairSamplingData, sampling_for_hamiltonian
from .ucisd import _spin_sum_chol_contract

PtuccsdModeMeasCfg = PtuccsdMeasCfg


@dataclass(frozen=True)
class PtuccsdModePairSamplingCfg(pt_sampling.PairSamplingCfg):
    """Fixed walker–Cholesky sampling policy for the unrestricted PT estimator."""


@dataclass(frozen=True)
class PtuccsdModePairTuningCfg(_PtccsdModePairTuningCfg):
    """Automatic UCC PT sampler tuning with the shared PT/CISD policy."""


@dataclass(frozen=True)
class PtuccsdModePopulationStats(_PtccsdModePopulationStats):
    """Real projected UCC residual moments for walker populations."""


@dataclass(frozen=True)
class PtuccsdModePairTuningResult:
    sampling: PtuccsdModePairSamplingCfg
    chol_head_fraction: float
    estimated_tail_std_ha: float
    guarded_tail_std_ha: float
    target_tail_std_ha: float
    target_tail_std_source: str
    estimated_pair_evaluations: int


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class PtuccsdModeMeasCtx:
    """Spin-rotated Hamiltonian intermediates and mode batching policy."""

    base: PtuccsdMeasCtx
    reference_chol_scores: jax.Array
    chol_head_indices: jax.Array
    chol_tail_indices: jax.Array
    chol_tail_prob: jax.Array
    n_mode_chunks: int
    component_sampling: PtuccsdModePairSamplingCfg | None
    model_sampling: ModelPairSamplingData | None = None

    @property
    def h1_b(self) -> jax.Array:
        return self.base.h1_b

    @property
    def chol_b(self) -> jax.Array:
        return self.base.chol_b

    @property
    def rot_chol_a(self) -> jax.Array:
        return self.base.rot_chol_a

    @property
    def rot_chol_b(self) -> jax.Array:
        return self.base.rot_chol_b

    @property
    def cfg(self) -> PtuccsdModeMeasCfg:
        return self.base.cfg

    def tree_flatten(self):
        children = (
            self.base,
            self.reference_chol_scores,
            self.chol_head_indices,
            self.chol_tail_indices,
            self.chol_tail_prob,
            self.model_sampling,
        )
        return children, (self.n_mode_chunks, self.component_sampling)

    @classmethod
    def tree_unflatten(cls, aux, children):
        n_mode_chunks, component_sampling = aux
        (
            base,
            reference_chol_scores,
            chol_head_indices,
            chol_tail_indices,
            chol_tail_prob,
            model_sampling,
        ) = children
        return cls(
            base=base,
            reference_chol_scores=reference_chol_scores,
            chol_head_indices=chol_head_indices,
            chol_tail_indices=chol_tail_indices,
            chol_tail_prob=chol_tail_prob,
            n_mode_chunks=n_mode_chunks,
            component_sampling=component_sampling,
            model_sampling=model_sampling,
        )


class PtuccsdModeEnergyCommon(NamedTuple):
    """Per-walker data with corrections in each spin's ``[C^*, S_v]`` basis.

    ``combo2_coeff`` includes the factor of two in the doubles correction;
    its physical matrix would be ``[C^*, S_v] @ combo2_coeff @ half_green``.
    """

    half_green_a: jax.Array
    half_green_b: jax.Array
    greenp_coeff_a: jax.Array
    greenp_coeff_b: jax.Array
    combo2_coeff_a: jax.Array
    combo2_coeff_b: jax.Array
    theta: jax.Array
    electronic_0_base: jax.Array
    h_t_base: jax.Array


_PTUCCSD_MODE_MEAS_CFG_ATTR = "_ptuccsd_mode_meas_cfg"


def get_ptuccsd_mode_meas_cfg(meas_ops: MeasOps) -> PtuccsdModeMeasCfg | None:
    cfg = getattr(meas_ops, _PTUCCSD_MODE_MEAS_CFG_ATTR, None)
    return cfg if isinstance(cfg, PtuccsdModeMeasCfg) else None


def build_ptuccsd_mode_meas_ctx(
    ham_data: HamChol,
    trial_data: PtuccsdThoulessModeTrial,
    cfg: PtuccsdModeMeasCfg = PtuccsdModeMeasCfg(),
    *,
    n_mode_chunks: int = 1,
    component_sampling: PtuccsdModePairSamplingCfg | None = None,
    guide_data=None,
    guide_ctx=None,
) -> PtuccsdModeMeasCtx:
    """Build the spin-rotated Hamiltonian intermediates used by the mode guide."""

    if n_mode_chunks <= 0:
        raise ValueError("n_mode_chunks must be positive.")
    # Context construction accesses only the two Thouless references and the
    # beta orbital rotation, which the dense and mode trials share exactly.
    base = build_meas_ctx(
        ham_data,
        cast(PtuccsdTrial, trial_data),
        cfg,
        guide_data=guide_data,
        guide_ctx=guide_ctx,
    )
    n_chol = int(ham_data.chol.shape[0])
    if component_sampling is not None and component_sampling.chol_head_size > n_chol:
        raise ValueError(
            f"chol_head_size must not exceed the number of Cholesky vectors ({n_chol})."
        )
    chunks = min(int(n_mode_chunks), trial_data.mode_rank) if trial_data.mode_rank else 1
    meas_ctx = PtuccsdModeMeasCtx(
        base=base,
        reference_chol_scores=jnp.empty((0,), dtype=jnp.float64),
        chol_head_indices=jnp.empty((0,), dtype=jnp.int32),
        chol_tail_indices=jnp.empty((0,), dtype=jnp.int32),
        chol_tail_prob=jnp.empty((0,), dtype=jnp.float64),
        n_mode_chunks=chunks,
        component_sampling=None,
    )
    if component_sampling is None:
        return meas_ctx
    reference_scores = _build_ptuccsd_reference_chol_scores(
        ham_data,
        meas_ctx,
        trial_data,
        chol_batch_size=component_sampling.guide_chol_batch_size,
    )
    return configure_ptuccsd_mode_pair_sampling(
        meas_ctx,
        component_sampling,
        reference_scores,
    )


def _mode_apply_realimag(
    trial_data: PtuccsdThoulessModeTrial,
    matrix_a: jax.Array,
    matrix_b: jax.Array,
    cfg: PtuccsdModeMeasCfg,
) -> tuple[jax.Array, jax.Array]:
    """Apply the retained combined modes using the configured precision."""

    expected_a = (trial_data.nocc[0], trial_data.nvir[0])
    expected_b = (trial_data.nocc[1], trial_data.nvir[1])
    if matrix_a.shape != expected_a or matrix_b.shape != expected_b:
        raise ValueError(
            f"matrix pair must have shapes {expected_a} and {expected_b}, got "
            f"{matrix_a.shape} and {matrix_b.shape}."
        )

    da, _ = trial_data.pair_dim
    modes = trial_data.modes.astype(cfg.mixed_real_dtype)
    modes_a = modes[:, :da]
    modes_b = modes[:, da:]
    values = trial_data.eigenvalues.astype(cfg.mixed_real_dtype)

    vector_a_r = jnp.real(matrix_a).reshape(-1).astype(cfg.mixed_real_dtype)
    vector_b_r = jnp.real(matrix_b).reshape(-1).astype(cfg.mixed_real_dtype)
    projection_a_r = jnp.einsum("rp,p->r", modes_a, vector_a_r, optimize="optimal")
    projection_b_r = jnp.einsum("rp,p->r", modes_b, vector_b_r, optimize="optimal")
    projection_r = (projection_a_r.astype(jnp.float64) + projection_b_r.astype(jnp.float64)).astype(
        cfg.mixed_real_dtype
    )

    vector_a_i = jnp.imag(matrix_a).reshape(-1).astype(cfg.mixed_real_dtype)
    vector_b_i = jnp.imag(matrix_b).reshape(-1).astype(cfg.mixed_real_dtype)
    projection_a_i = jnp.einsum("rp,p->r", modes_a, vector_a_i, optimize="optimal")
    projection_b_i = jnp.einsum("rp,p->r", modes_b, vector_b_i, optimize="optimal")
    projection_i = (projection_a_i.astype(jnp.float64) + projection_b_i.astype(jnp.float64)).astype(
        cfg.mixed_real_dtype
    )

    applied_r = jnp.einsum("r,rp->p", values * projection_r, modes, optimize="optimal")
    applied_i = jnp.einsum("r,rp->p", values * projection_i, modes, optimize="optimal")
    imag_unit = jnp.asarray(1.0j, dtype=cfg.mixed_complex_dtype)
    applied = applied_r.astype(cfg.mixed_complex_dtype)
    applied += imag_unit * applied_i.astype(cfg.mixed_complex_dtype)

    return applied[:da].reshape(expected_a), applied[da:].reshape(expected_b)


def _mode_quadratic_batched_realimag(
    trial_data: PtuccsdThoulessModeTrial,
    matrices_a: jax.Array,
    matrices_b: jax.Array,
    cfg: PtuccsdModeMeasCfg,
    n_mode_chunks: int = 1,
) -> jax.Array:
    """Evaluate ``0.5 * z.T @ K_modes @ z`` for a batch of matrix pairs."""

    if matrices_a.shape[:-2] != matrices_b.shape[:-2]:
        raise ValueError("alpha and beta matrices must have identical leading shapes.")
    expected_a = (trial_data.nocc[0], trial_data.nvir[0])
    expected_b = (trial_data.nocc[1], trial_data.nvir[1])
    if matrices_a.shape[-2:] != expected_a or matrices_b.shape[-2:] != expected_b:
        raise ValueError(
            f"matrix pair must end in shapes {expected_a} and {expected_b}, got "
            f"{matrices_a.shape} and {matrices_b.shape}."
        )

    leading_shape = matrices_a.shape[:-2]
    batch_size = math.prod(leading_shape)
    vectors_a = matrices_a.reshape((batch_size, trial_data.pair_dim[0]))
    vectors_b = matrices_b.reshape((batch_size, trial_data.pair_dim[1]))
    rank = trial_data.mode_rank
    result_dtype = (
        jnp.complex128
        if jnp.issubdtype(vectors_a.dtype, jnp.complexfloating)
        or jnp.issubdtype(vectors_b.dtype, jnp.complexfloating)
        else jnp.float64
    )
    if rank == 0:
        return jnp.zeros(leading_shape, dtype=result_dtype)

    da, _ = trial_data.pair_dim
    vectors_a_r = jnp.real(vectors_a).astype(cfg.mixed_real_dtype_testing)
    vectors_b_r = jnp.real(vectors_b).astype(cfg.mixed_real_dtype_testing)
    vectors_a_i = jnp.imag(vectors_a).astype(cfg.mixed_real_dtype_testing)
    vectors_b_i = jnp.imag(vectors_b).astype(cfg.mixed_real_dtype_testing)

    def evaluate_chunk(values_i: jax.Array, modes_i: jax.Array) -> jax.Array:
        modes_i = modes_i.astype(cfg.mixed_real_dtype_testing)
        modes_a_i = modes_i[:, :da]
        modes_b_i = modes_i[:, da:]
        projection_a_r = jnp.einsum("sp,rp->sr", vectors_a_r, modes_a_i, optimize="optimal")
        projection_b_r = jnp.einsum("sp,rp->sr", vectors_b_r, modes_b_i, optimize="optimal")
        values_t = values_i.astype(jnp.float64)[None, :]
        if result_dtype == jnp.complex128:
            projection_a_i = jnp.einsum("sp,rp->sr", vectors_a_i, modes_a_i, optimize="optimal")
            projection_b_i = jnp.einsum("sp,rp->sr", vectors_b_i, modes_b_i, optimize="optimal")
            projection_a = projection_a_r.astype(jnp.complex128)
            projection_a += 1.0j * projection_a_i.astype(jnp.complex128)
            projection_b = projection_b_r.astype(jnp.complex128)
            projection_b += 1.0j * projection_b_i.astype(jnp.complex128)
            contribution = 0.5 * values_t * (projection_a + projection_b) ** 2
            return jnp.sum(contribution, axis=1, dtype=jnp.complex128)

        projection = projection_a_r.astype(jnp.float64)
        projection += projection_b_r.astype(jnp.float64)
        contribution = 0.5 * values_t * projection**2
        return jnp.sum(contribution, axis=1, dtype=jnp.float64)

    chunks = min(int(n_mode_chunks), rank)
    if chunks == 1:
        result = evaluate_chunk(trial_data.eigenvalues, trial_data.modes)
        return result.reshape(leading_shape)

    base_chunk_size = rank // chunks
    n_larger_chunks = rank % chunks
    chunk_size = base_chunk_size + int(n_larger_chunks > 0)
    chunk_offsets = jnp.arange(chunk_size, dtype=jnp.int32)
    # Local Cholesky tiles vary over the manual model axis; preserve that
    # variation in the mode-scan carry even though its initial value is zero.
    zero = jnp.zeros_like(vectors_a, shape=(vectors_a.shape[0],), dtype=result_dtype)

    def scan_body(total, chunk_index):
        is_larger = chunk_index < n_larger_chunks
        chunk_length = base_chunk_size + is_larger.astype(jnp.int32)
        start = chunk_index * base_chunk_size + jnp.minimum(chunk_index, n_larger_chunks)
        indices = start + chunk_offsets
        valid = chunk_offsets < chunk_length
        indices = jnp.minimum(indices, rank - 1)
        values_i = jnp.where(valid, trial_data.eigenvalues[indices], 0.0)
        contribution = evaluate_chunk(values_i, trial_data.modes[indices])
        return total + contribution, None

    result, _ = lax.scan(scan_body, zero, jnp.arange(chunks, dtype=jnp.int32))
    return result.reshape(leading_shape)


def _green_blocks(
    walker: tuple[jax.Array, jax.Array],
    trial_data: PtuccsdThoulessModeTrial,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    _, _, green_a, green_b, green_occ_a, green_occ_b, greenp_a, greenp_b = _half_green_blocks(
        walker, trial_data
    )
    return green_a, green_b, green_occ_a, green_occ_b, greenp_a, greenp_b


def _half_green_blocks(
    walker: tuple[jax.Array, jax.Array],
    trial_data: PtuccsdThoulessModeTrial,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Return spin-resolved half- and full-Green-function blocks."""

    walker_a, walker_b = walker
    walker_b_beta = trial_data.mo_coeff_b.conj().T @ walker_b
    overlap_a = trial_data.mo_t_a.conj().T @ walker_a
    overlap_b = trial_data.mo_t_b.conj().T @ walker_b_beta
    half_green_a = jnp.linalg.solve(overlap_a.T, walker_a.T)
    half_green_b = jnp.linalg.solve(overlap_b.T, walker_b_beta.T)
    green_a = trial_data.mo_t_a.conj() @ half_green_a
    green_b = trial_data.mo_t_b.conj() @ half_green_b
    noa, nob = trial_data.nocc
    green_occ_a = green_a[:noa, noa : noa + trial_data.nvir[0]]
    green_occ_b = green_b[:nob, nob : nob + trial_data.nvir[1]]
    greenp_a = greenp_from_green(green_a, noa, trial_data.nvir[0])
    greenp_b = greenp_from_green(green_b, nob, trial_data.nvir[1])
    return (
        half_green_a,
        half_green_b,
        green_a,
        green_b,
        green_occ_a,
        green_occ_b,
        greenp_a,
        greenp_b,
    )


def _force_bias_half_green_blocks(
    walker: tuple[jax.Array, jax.Array],
    trial_data: PtuccsdThoulessModeTrial,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Build only the half-Green blocks needed by the guide force bias."""

    walker_a, walker_b = walker
    walker_b_beta = trial_data.mo_coeff_b.conj().T @ walker_b
    overlap_a = trial_data.mo_t_a.conj().T @ walker_a
    overlap_b = trial_data.mo_t_b.conj().T @ walker_b_beta
    half_green_a = jnp.linalg.solve(overlap_a.T, walker_a.T)
    half_green_b = jnp.linalg.solve(overlap_b.T, walker_b_beta.T)
    noa, nob = trial_data.nocc

    green_rows_a = trial_data.mo_t_a.conj()[:noa, :] @ half_green_a
    green_rows_b = trial_data.mo_t_b.conj()[:nob, :] @ half_green_b
    green_occ_a = green_rows_a[:, noa : noa + trial_data.nvir[0]]
    green_occ_b = green_rows_b[:, nob : nob + trial_data.nvir[1]]

    greenp_a = trial_data.mo_t_a.conj() @ half_green_a[:, noa : noa + trial_data.nvir[0]]
    greenp_b = trial_data.mo_t_b.conj() @ half_green_b[:, nob : nob + trial_data.nvir[1]]
    greenp_a = greenp_a.at[noa : noa + trial_data.nvir[0], :].add(
        -jnp.eye(trial_data.nvir[0], dtype=greenp_a.dtype)
    )
    greenp_b = greenp_b.at[nob : nob + trial_data.nvir[1], :].add(
        -jnp.eye(trial_data.nvir[1], dtype=greenp_b.dtype)
    )
    return (
        half_green_a,
        half_green_b,
        green_rows_a,
        green_rows_b,
        green_occ_a,
        green_occ_b,
        greenp_a,
        greenp_b,
    )


def _force_bias_kernel_uw_rh_full(
    walker: tuple[jax.Array, jax.Array],
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
) -> jax.Array:
    """Full-Green force bias retained as a correctness oracle."""

    green_a, green_b, green_occ_a, green_occ_b, greenp_a, greenp_b = _green_blocks(
        walker,
        trial_data,
    )
    noa, nob = trial_data.nocc

    # As in dense PT-UCCSD and UCISD, keep the determinant-reference force
    # bias in full precision and evaluate only the correlation correction in
    # the configured mixed precision.
    f0_a = jnp.einsum("gij,ij->g", ham_data.chol, green_a, optimize="optimal")
    f0_b = jnp.einsum("gij,ij->g", meas_ctx.chol_b, green_b, optimize="optimal")
    applied_a, applied_b = _mode_apply_realimag(
        trial_data,
        green_occ_a,
        green_occ_b,
        meas_ctx.cfg,
    )
    t2_green_a = (greenp_a @ applied_a.T) @ green_a[:noa, :]
    t2_green_b = (greenp_b @ applied_b.T) @ green_b[:nob, :]
    correction = -_chol_contract(ham_data.chol, t2_green_a, meas_ctx.cfg)
    correction -= _chol_contract(meas_ctx.chol_b, t2_green_b, meas_ctx.cfg)
    return f0_a + f0_b + correction


def force_bias_kernel_uw_rh(
    walker: tuple[jax.Array, jax.Array],
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
) -> jax.Array:
    """Half-Green PT-UCCSD exponential-guide force bias."""

    (
        half_green_a,
        half_green_b,
        green_rows_a,
        green_rows_b,
        green_occ_a,
        green_occ_b,
        greenp_a,
        greenp_b,
    ) = _force_bias_half_green_blocks(walker, trial_data)

    f0_a = jnp.einsum("giq,iq->g", meas_ctx.rot_chol_a, half_green_a, optimize="optimal")
    f0_b = jnp.einsum("giq,iq->g", meas_ctx.rot_chol_b, half_green_b, optimize="optimal")
    applied_a, applied_b = _mode_apply_realimag(
        trial_data,
        green_occ_a,
        green_occ_b,
        meas_ctx.cfg,
    )
    t2_green_a = (greenp_a @ applied_a.T) @ green_rows_a
    t2_green_b = (greenp_b @ applied_b.T) @ green_rows_b
    correction = _spin_sum_chol_contract(
        ham_data.chol,
        t2_green_a,
        t2_green_b,
        trial_data.mo_coeff_b,
        meas_ctx.cfg,
    )
    return f0_a + f0_b - correction


def _force_bias_kernel_rw_rh_full(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
) -> jax.Array:
    """Restricted-walker wrapper for the full-Green force-bias oracle."""

    noa, nob = trial_data.nocc
    return _force_bias_kernel_uw_rh_full(
        (walker[:, :noa], walker[:, :nob]),
        ham_data,
        meas_ctx,
        trial_data,
    )


def force_bias_kernel_rw_rh(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
) -> jax.Array:
    """Mode-native force bias for a restricted open-shell walker."""

    noa, nob = trial_data.nocc
    return force_bias_kernel_uw_rh(
        (walker[:, :noa], walker[:, :nob]),
        ham_data,
        meas_ctx,
        trial_data,
    )


def _energy_components_uw_rh_reference(
    walker: tuple[jax.Array, jax.Array],
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return mode-native ``(theta2, electronic_0, h_t)`` components."""

    (
        half_green_a,
        half_green_b,
        green_a,
        green_b,
        green_occ_a,
        green_occ_b,
        greenp_a,
        greenp_b,
    ) = _half_green_blocks(walker, trial_data)
    noa, nob = trial_data.nocc
    cfg = meas_ctx.cfg
    h1_a = 0.5 * (ham_data.h1 + ham_data.h1.T.conj())
    h1_b = meas_ctx.h1_b
    chol_a = ham_data.chol
    chol_b = meas_ctx.chol_b
    rot_chol_a = meas_ctx.rot_chol_a
    rot_chol_b = meas_ctx.rot_chol_b

    e1_0 = jnp.einsum("ij,ij->", h1_a, green_a, optimize="optimal")
    e1_0 += jnp.einsum("ij,ij->", h1_b, green_b, optimize="optimal")

    applied_a, applied_b = _mode_apply_realimag(
        trial_data,
        green_occ_a,
        green_occ_b,
        cfg,
    )
    theta2 = 0.5 * jnp.einsum("pt,pt->", green_occ_a, applied_a, optimize="optimal")
    theta2 += 0.5 * jnp.einsum("pt,pt->", green_occ_b, applied_b, optimize="optimal")
    combo_a = (greenp_a @ applied_a.T) @ green_a[:noa, :]
    combo_b = (greenp_b @ applied_b.T) @ green_b[:nob, :]
    e1_2 = e1_0 * theta2
    e1_2 -= jnp.einsum("ij,ij->", h1_a, combo_a, optimize="optimal")
    e1_2 -= jnp.einsum("ij,ij->", h1_b, combo_b, optimize="optimal")

    lg_a = jnp.einsum("giq,iq->g", rot_chol_a, half_green_a, optimize="optimal")
    lg_b = jnp.einsum("giq,iq->g", rot_chol_b, half_green_b, optimize="optimal")
    lg = lg_a + lg_b
    lg1_a = jnp.einsum("gip,jp->gij", rot_chol_a, half_green_a, optimize="optimal")
    lg1_b = jnp.einsum("gip,jp->gij", rot_chol_b, half_green_b, optimize="optimal")
    e2_0 = 0.5 * (lg @ lg)
    e2_0 -= 0.5 * (
        jnp.sum(lg1_a * jnp.swapaxes(lg1_a, -1, -2)) + jnp.sum(lg1_b * jnp.swapaxes(lg1_b, -1, -2))
    )
    electronic_0 = e1_0 + e2_0

    combo2_a = 2.0 * combo_a
    combo2_b = 2.0 * combo_b
    lt2g_a = _chol_contract(chol_a, combo2_a, cfg)
    lt2g_b = _chol_contract(chol_b, combo2_b, cfg)
    e2_2_2_1 = -0.5 * ((lt2g_a + lt2g_b) @ lg)

    # Cast before constructing walker--Cholesky batches so the selected mixed
    # precision controls their memory footprint, as in dense PT-UCCSD.
    reference_occ_a = trial_data.mo_t_a.conj()[:noa, :].astype(cfg.mixed_complex_dtype)
    reference_occ_b = trial_data.mo_t_b.conj()[:nob, :].astype(cfg.mixed_complex_dtype)
    greenp_a_mixed = greenp_a.astype(cfg.mixed_complex_dtype)
    greenp_b_mixed = greenp_b.astype(cfg.mixed_complex_dtype)
    combo2_a_mixed = combo2_a.astype(cfg.mixed_complex_dtype)
    combo2_b_mixed = combo2_b.astype(cfg.mixed_complex_dtype)

    if cfg.memory_mode == "low":
        zero_e222 = jnp.zeros_like(e2_2_2_1)
        zero_e23 = jnp.asarray(0.0, dtype=jnp.complex128)

        def scan_doubles(carry, xs):
            e222_acc, e23_acc = carry
            chol_a_i, rot_chol_a_i, chol_b_i, rot_chol_b_i = xs
            gl_half_a_i = _energy_gl_scalar(half_green_a, chol_a_i, cfg)
            gl_half_b_i = _energy_gl_scalar(half_green_b, chol_b_i, cfg)
            lcombo_a_i = jnp.einsum(
                "pi,ji->pj",
                rot_chol_a_i.astype(cfg.mixed_complex_dtype),
                combo2_a_mixed,
                optimize="optimal",
            )
            lcombo_b_i = jnp.einsum(
                "pi,ji->pj",
                rot_chol_b_i.astype(cfg.mixed_complex_dtype),
                combo2_b_mixed,
                optimize="optimal",
            )
            e222_acc += 0.5 * (
                jnp.einsum("pi,pi->", gl_half_a_i, lcombo_a_i, optimize="optimal")
                + jnp.einsum("pi,pi->", gl_half_b_i, lcombo_b_i, optimize="optimal")
            )

            gl_occ_a_i = reference_occ_a @ gl_half_a_i
            gl_occ_b_i = reference_occ_b @ gl_half_b_i
            glgp_a_i = jnp.einsum(
                "pi,it->pt", gl_occ_a_i, greenp_a_mixed, optimize="optimal"
            ).astype(cfg.mixed_complex_dtype_testing)
            glgp_b_i = jnp.einsum(
                "pi,it->pt", gl_occ_b_i, greenp_b_mixed, optimize="optimal"
            ).astype(cfg.mixed_complex_dtype_testing)
            e23_i = _mode_quadratic_batched_realimag(
                trial_data,
                glgp_a_i[None, ...],
                glgp_b_i[None, ...],
                cfg,
                meas_ctx.n_mode_chunks,
            )[0]
            return (e222_acc, e23_acc + e23_i), None

        (e2_2_2_2, e2_2_3), _ = lax.scan(
            scan_doubles,
            (zero_e222, zero_e23),
            (chol_a, rot_chol_a, chol_b, rot_chol_b),
        )
    else:
        gl_half_a = _energy_gl_batched(half_green_a, chol_a, cfg)
        gl_half_b = _energy_gl_batched(half_green_b, chol_b, cfg)
        lcombo_a = jnp.einsum(
            "gpi,ji->gpj",
            rot_chol_a.astype(cfg.mixed_complex_dtype),
            combo2_a_mixed,
            optimize="optimal",
        )
        lcombo_b = jnp.einsum(
            "gpi,ji->gpj",
            rot_chol_b.astype(cfg.mixed_complex_dtype),
            combo2_b_mixed,
            optimize="optimal",
        )
        e2_2_2_2 = 0.5 * (
            jnp.einsum("gpi,gpi->", gl_half_a, lcombo_a, optimize="optimal")
            + jnp.einsum("gpi,gpi->", gl_half_b, lcombo_b, optimize="optimal")
        )

        gl_occ_a = jnp.einsum("ij,gjq->giq", reference_occ_a, gl_half_a, optimize="optimal")
        gl_occ_b = jnp.einsum("ij,gjq->giq", reference_occ_b, gl_half_b, optimize="optimal")
        glgp_a = jnp.einsum("gpi,it->gpt", gl_occ_a, greenp_a_mixed, optimize="optimal").astype(
            cfg.mixed_complex_dtype_testing
        )
        glgp_b = jnp.einsum("gpi,it->gpt", gl_occ_b, greenp_b_mixed, optimize="optimal").astype(
            cfg.mixed_complex_dtype_testing
        )
        e2_2_3 = jnp.sum(
            _mode_quadratic_batched_realimag(
                trial_data,
                glgp_a,
                glgp_b,
                cfg,
                meas_ctx.n_mode_chunks,
            ),
            dtype=jnp.complex128,
        )

    e2_2 = e2_0 * theta2 + e2_2_2_1 + e2_2_2_2 + e2_2_3
    h_t = e1_2 + e2_2
    return theta2, electronic_0, h_t


def _ptuccsd_mode_energy_common_uw_rh(
    walker: tuple[jax.Array, jax.Array],
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
) -> PtuccsdModeEnergyCommon:
    """Build per-walker data outside the Cholesky component sum."""

    noa, nob = trial_data.nocc
    cfg = meas_ctx.cfg
    h1_a = 0.5 * (ham_data.h1 + ham_data.h1.T.conj())
    h1_b = meas_ctx.h1_b

    def spin_common(walker_s, mo_t, nvir, h1):
        reference = mo_t.conj()
        nocc = mo_t.shape[1]
        vir = slice(nocc, nocc + nvir)
        half_green = jnp.linalg.solve((reference.T @ walker_s).T, walker_s.T)
        green_occ = reference[:nocc, :] @ half_green[:, vir]
        # P = C^* H_v - S_v = B [H_v; -I], B = [C^*, S_v].
        # Store coefficients in this small basis, never full G or P.
        greenp_coeff = jnp.vstack([half_green[:, vir], -jnp.eye(nvir, dtype=half_green.dtype)])
        h1_trial = jnp.vstack([reference.T @ h1, h1[vir, :]])
        e1 = jnp.einsum("iq,iq->", h1_trial[:nocc, :], half_green, optimize="optimal")
        return half_green, green_occ, greenp_coeff, h1_trial, e1

    half_green_a, green_occ_a, greenp_a, h1_trial_a, e1_a = spin_common(
        walker[0], trial_data.mo_t_a, trial_data.nvir[0], h1_a
    )
    half_green_b, green_occ_b, greenp_b, h1_trial_b, e1_b = spin_common(
        trial_data.mo_coeff_b.conj().T @ walker[1],
        trial_data.mo_t_b,
        trial_data.nvir[1],
        h1_b,
    )
    e1_0 = e1_a + e1_b

    applied_a, applied_b = _mode_apply_realimag(
        trial_data,
        green_occ_a,
        green_occ_b,
        cfg,
    )
    theta = 0.5 * jnp.einsum("pt,pt->", green_occ_a, applied_a, optimize="optimal")
    theta += 0.5 * jnp.einsum("pt,pt->", green_occ_b, applied_b, optimize="optimal")
    # The physical correction is B @ combo2_coeff @ H. Fold the occupied
    # reference block into its coefficients, allowing nonidentity occupied
    # gauges and reference components outside the retained FNO space.
    combo2_a = 2.0 * (greenp_a @ applied_a.T) @ trial_data.mo_t_a.conj()[:noa, :]
    combo2_b = 2.0 * (greenp_b @ applied_b.T) @ trial_data.mo_t_b.conj()[:nob, :]
    e1_2 = e1_0 * theta
    e1_2 -= 0.5 * jnp.einsum("pi,ip->", combo2_a, half_green_a @ h1_trial_a.T, optimize="optimal")
    e1_2 -= 0.5 * jnp.einsum("pi,ip->", combo2_b, half_green_b @ h1_trial_b.T, optimize="optimal")

    return PtuccsdModeEnergyCommon(
        half_green_a=half_green_a,
        half_green_b=half_green_b,
        greenp_coeff_a=greenp_a,
        greenp_coeff_b=greenp_b,
        combo2_coeff_a=combo2_a,
        combo2_coeff_b=combo2_b,
        theta=theta,
        electronic_0_base=e1_0,
        h_t_base=e1_2,
    )


def _ptuccsd_mode_energy_common_rw_rh(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
) -> PtuccsdModeEnergyCommon:
    """Restricted-open-shell wrapper for the spin-resolved common data."""

    noa, nob = trial_data.nocc
    return _ptuccsd_mode_energy_common_uw_rh(
        (walker[:, :noa], walker[:, :nob]),
        ham_data,
        meas_ctx,
        trial_data,
    )


def _ptuccsd_mode_chol_terms(
    common: PtuccsdModeEnergyCommon,
    chol_a: jax.Array,
    rot_chol_a: jax.Array,
    chol_b: jax.Array,
    rot_chol_b: jax.Array,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
) -> jax.Array:
    """Return ``[e2_0, theta * e2_0 + connected]`` by Cholesky vector."""

    noa, nob = trial_data.nocc
    cfg = meas_ctx.cfg
    reference_occ_a = trial_data.mo_t_a.conj()[:noa, :].astype(cfg.mixed_complex_dtype)
    reference_occ_b = trial_data.mo_t_b.conj()[:nob, :].astype(cfg.mixed_complex_dtype)
    greenp_a = common.greenp_coeff_a.astype(cfg.mixed_complex_dtype)
    greenp_b = common.greenp_coeff_b.astype(cfg.mixed_complex_dtype)
    combo2_a = common.combo2_coeff_a.astype(cfg.mixed_complex_dtype)
    combo2_b = common.combo2_coeff_b.astype(cfg.mixed_complex_dtype)
    vir_a = slice(noa, noa + trial_data.nvir[0])
    vir_b = slice(nob, nob + trial_data.nvir[1])

    def scalar_term(
        chol_a_i: jax.Array,
        rot_chol_a_i: jax.Array,
        chol_b_i: jax.Array,
        rot_chol_b_i: jax.Array,
    ) -> jax.Array:
        lg_i = jnp.einsum("iq,iq->", rot_chol_a_i, common.half_green_a, optimize="optimal")
        lg_i += jnp.einsum("iq,iq->", rot_chol_b_i, common.half_green_b, optimize="optimal")
        lg1_a_i = jnp.einsum(
            "ip,jp->ij",
            rot_chol_a_i,
            common.half_green_a,
            optimize="optimal",
        )
        lg1_b_i = jnp.einsum(
            "ip,jp->ij",
            rot_chol_b_i,
            common.half_green_b,
            optimize="optimal",
        )
        e20_i = 0.5 * lg_i * lg_i
        e20_i -= 0.5 * jnp.sum(lg1_a_i * jnp.swapaxes(lg1_a_i, -1, -2))
        e20_i -= 0.5 * jnp.sum(lg1_b_i * jnp.swapaxes(lg1_b_i, -1, -2))
        # H L^T B = [lg1^T, H L[v, :]^T]. Reuse the occupied block
        # and compute only retained virtual outputs. The UCC GL helpers
        # right-multiply their inputs, hence the explicit slice transpose.
        gl_trial_a_i = jnp.concatenate(
            [
                lg1_a_i.T.astype(cfg.mixed_complex_dtype),
                _energy_gl_scalar(common.half_green_a, chol_a_i[vir_a, :].T, cfg),
            ],
            axis=-1,
        )
        gl_trial_b_i = jnp.concatenate(
            [
                lg1_b_i.T.astype(cfg.mixed_complex_dtype),
                _energy_gl_scalar(common.half_green_b, chol_b_i[vir_b, :].T, cfg),
            ],
            axis=-1,
        )
        gl_combo_a_i = gl_trial_a_i @ combo2_a
        gl_combo_b_i = gl_trial_b_i @ combo2_b
        lt2g_i = jnp.trace(gl_combo_a_i) + jnp.trace(gl_combo_b_i)
        e221_i = -0.5 * lt2g_i * lg_i
        e222_i = 0.5 * (
            jnp.einsum(
                "ij,ij->",
                lg1_a_i.astype(cfg.mixed_complex_dtype),
                gl_combo_a_i,
                optimize="optimal",
            )
            + jnp.einsum(
                "ij,ij->",
                lg1_b_i.astype(cfg.mixed_complex_dtype),
                gl_combo_b_i,
                optimize="optimal",
            )
        )

        gl_occ_a_i = reference_occ_a @ gl_trial_a_i
        gl_occ_b_i = reference_occ_b @ gl_trial_b_i
        glgp_a_i = jnp.einsum("pi,it->pt", gl_occ_a_i, greenp_a, optimize="optimal").astype(
            cfg.mixed_complex_dtype_testing
        )
        glgp_b_i = jnp.einsum("pi,it->pt", gl_occ_b_i, greenp_b, optimize="optimal").astype(
            cfg.mixed_complex_dtype_testing
        )
        e223_i = _mode_quadratic_batched_realimag(
            trial_data,
            glgp_a_i[None, ...],
            glgp_b_i[None, ...],
            cfg,
            meas_ctx.n_mode_chunks,
        )[0]
        connected_i = e221_i + e222_i + e223_i
        return jnp.stack((e20_i, common.theta * e20_i + connected_i))

    if cfg.memory_mode == "low":
        zero = jnp.zeros((), dtype=jnp.result_type(common.half_green_a, chol_a))

        def scan_term(carry, xs):
            chol_a_i, rot_chol_a_i, chol_b_i, rot_chol_b_i = xs
            return carry, scalar_term(
                chol_a_i,
                rot_chol_a_i,
                chol_b_i,
                rot_chol_b_i,
            )

        _, terms = lax.scan(
            scan_term,
            zero,
            (chol_a, rot_chol_a, chol_b, rot_chol_b),
        )
        return terms

    lg_a = jnp.einsum("giq,iq->g", rot_chol_a, common.half_green_a, optimize="optimal")
    lg_b = jnp.einsum("giq,iq->g", rot_chol_b, common.half_green_b, optimize="optimal")
    lg = lg_a + lg_b
    lg1_a = jnp.einsum("gip,jp->gij", rot_chol_a, common.half_green_a, optimize="optimal")
    lg1_b = jnp.einsum("gip,jp->gij", rot_chol_b, common.half_green_b, optimize="optimal")
    e20 = 0.5 * lg * lg
    e20 -= 0.5 * jnp.sum(lg1_a * jnp.swapaxes(lg1_a, -1, -2), axis=(-1, -2))
    e20 -= 0.5 * jnp.sum(lg1_b * jnp.swapaxes(lg1_b, -1, -2), axis=(-1, -2))
    gl_trial_a = jnp.concatenate(
        [
            jnp.swapaxes(lg1_a, -1, -2).astype(cfg.mixed_complex_dtype),
            _energy_gl_batched(common.half_green_a, jnp.swapaxes(chol_a[:, vir_a, :], -1, -2), cfg),
        ],
        axis=-1,
    )
    gl_trial_b = jnp.concatenate(
        [
            jnp.swapaxes(lg1_b, -1, -2).astype(cfg.mixed_complex_dtype),
            _energy_gl_batched(common.half_green_b, jnp.swapaxes(chol_b[:, vir_b, :], -1, -2), cfg),
        ],
        axis=-1,
    )
    gl_combo_a = jnp.einsum("giq,qj->gij", gl_trial_a, combo2_a, optimize="optimal")
    gl_combo_b = jnp.einsum("giq,qj->gij", gl_trial_b, combo2_b, optimize="optimal")
    lt2g = jnp.trace(gl_combo_a, axis1=-2, axis2=-1)
    lt2g += jnp.trace(gl_combo_b, axis1=-2, axis2=-1)
    e221 = -0.5 * lt2g * lg
    e222 = 0.5 * (
        jnp.einsum(
            "gij,gij->g",
            lg1_a.astype(cfg.mixed_complex_dtype),
            gl_combo_a,
            optimize="optimal",
        )
        + jnp.einsum(
            "gij,gij->g",
            lg1_b.astype(cfg.mixed_complex_dtype),
            gl_combo_b,
            optimize="optimal",
        )
    )

    gl_occ_a = jnp.einsum("ij,gjq->giq", reference_occ_a, gl_trial_a, optimize="optimal")
    gl_occ_b = jnp.einsum("ij,gjq->giq", reference_occ_b, gl_trial_b, optimize="optimal")
    glgp_a = jnp.einsum("gpi,it->gpt", gl_occ_a, greenp_a, optimize="optimal").astype(
        cfg.mixed_complex_dtype_testing
    )
    glgp_b = jnp.einsum("gpi,it->gpt", gl_occ_b, greenp_b, optimize="optimal").astype(
        cfg.mixed_complex_dtype_testing
    )
    e223 = _mode_quadratic_batched_realimag(
        trial_data,
        glgp_a,
        glgp_b,
        cfg,
        meas_ctx.n_mode_chunks,
    )
    connected = e221 + e222 + e223
    return jnp.stack((e20, common.theta * e20 + connected), axis=-1)


def _ptuccsd_mode_chol_terms_for_walkers(
    common: PtuccsdModeEnergyCommon,
    chol_a: jax.Array,
    rot_chol_a: jax.Array,
    chol_b: jax.Array,
    rot_chol_b: jax.Array,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
    *,
    n_chunks: int = 1,
) -> jax.Array:
    """Return bounded walker-by-Cholesky PT component terms."""

    return wk.vmap_chunked(
        lambda common_i: _ptuccsd_mode_chol_terms(
            common_i,
            chol_a,
            rot_chol_a,
            chol_b,
            rot_chol_b,
            meas_ctx,
            trial_data,
        ),
        n_chunks=n_chunks,
    )(common)


def _ptuccsd_mode_chol_index_terms(
    common: PtuccsdModeEnergyCommon,
    chol_indices: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
    *,
    n_chunks: int,
) -> jax.Array:
    """Return one walker's component terms at arbitrary Cholesky indices."""

    return wk.vmap_chunked(
        lambda chol_i: _ptuccsd_mode_chol_terms(
            common,
            ham_data.chol[chol_i][None, ...],
            meas_ctx.rot_chol_a[chol_i][None, ...],
            meas_ctx.chol_b[chol_i][None, ...],
            meas_ctx.rot_chol_b[chol_i][None, ...],
            meas_ctx,
            trial_data,
        )[0],
        n_chunks=n_chunks,
        shard_walkers=False,
    )(chol_indices)


def _ptuccsd_mode_chol_index_moments_for_walkers(
    common: PtuccsdModeEnergyCommon,
    chol_indices: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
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


def _ptuccsd_mode_chol_index_sum_for_walkers(
    common: PtuccsdModeEnergyCommon,
    chol_indices: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
    *,
    n_walker_chunks: int,
    chol_batch_size: int,
) -> jax.Array:
    """Stream an exact UCC component head without storing every pair."""

    total, _, _, _ = _ptuccsd_mode_chol_index_moments_for_walkers(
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


def _ptuccsd_mode_chol_pair_terms(
    common: PtuccsdModeEnergyCommon,
    sample_walker: jax.Array,
    sample_chol: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
    *,
    n_chunks: int = 1,
) -> jax.Array:
    """Evaluate gathered UCC walker--Cholesky component pairs in microbatches."""

    return wk.vmap_chunked(
        lambda walker_i, chol_i: _ptuccsd_mode_chol_terms(
            tree_util.tree_map(lambda value: value[walker_i], common),
            ham_data.chol[chol_i][None, ...],
            meas_ctx.rot_chol_a[chol_i][None, ...],
            meas_ctx.chol_b[chol_i][None, ...],
            meas_ctx.rot_chol_b[chol_i][None, ...],
            meas_ctx,
            trial_data,
        )[0],
        n_chunks=n_chunks,
        in_axes=(0, 0),
        shard_walkers=False,
    )(sample_walker, sample_chol)


def _build_ptuccsd_reference_chol_scores(
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
    *,
    chol_batch_size: int,
) -> jax.Array:
    """Build bounded reference scores for the combined PT energy residual."""

    n_chol = int(ham_data.chol.shape[0])
    reference_walker = (
        trial_data.mo_t_a,
        trial_data.mo_coeff_b @ trial_data.mo_t_b,
    )
    common = _ptuccsd_mode_energy_common_uw_rh(
        reference_walker,
        ham_data,
        meas_ctx,
        trial_data,
    )
    indices = jnp.arange(n_chol, dtype=jnp.int32)
    n_chunks = max(1, math.ceil(n_chol / chol_batch_size))
    terms = _ptuccsd_mode_chol_index_terms(
        common,
        indices,
        ham_data,
        meas_ctx,
        trial_data,
        n_chunks=n_chunks,
    )
    effective = project_first_order_energy_terms(common.theta, terms)
    return jnp.maximum(jnp.abs(jnp.real(effective)).astype(jnp.float64), 1.0e-300)


def configure_ptuccsd_mode_pair_sampling(
    meas_ctx: PtuccsdModeMeasCtx,
    sampling: PtuccsdModePairSamplingCfg,
    guide_scores: jax.Array,
) -> PtuccsdModeMeasCtx:
    """Attach the exact Cholesky head and tail proposal to this measurement context."""
    return pt_sampling.configure_pair_sampling(
        meas_ctx,
        sampling,
        guide_scores,
        n_chol=meas_ctx.rot_chol_a.shape[0],
    )


def _local_cholesky_context_specs(ctx):
    specs = jax.tree.map(lambda _: P(), ctx)
    return replace(
        specs,
        base=replace(specs.base, chol_b=P("model"), rot_chol_a=P("model"), rot_chol_b=P("model")),
    )


def _local_cholesky_head_terms(common, indices, h, ctx, trial, *, n_chunks):
    return _ptuccsd_mode_chol_terms_for_walkers(
        common,
        h.chol[indices],
        ctx.rot_chol_a[indices],
        ctx.chol_b[indices],
        ctx.rot_chol_b[indices],
        ctx,
        trial,
        n_chunks=n_chunks,
    )


def pair_sampled_ptuccsd_block_components(
    walkers: jax.Array,
    candidate_weights: jax.Array,
    rng_key: jax.Array,
    n_chunks: int,
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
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
        common_fn=_ptuccsd_mode_energy_common_rw_rh,
        terms_fn=_local_cholesky_head_terms,
        pair_fn=_ptuccsd_mode_chol_pair_terms,
        context_specs_fn=_local_cholesky_context_specs,
    )


@jax.jit
def _ptuccsd_mode_population_common_batch(walkers, ham_data, meas_ctx, trial_data):
    return jax.vmap(
        _ptuccsd_mode_energy_common_rw_rh,
        in_axes=(0, None, None, None),
    )(walkers, ham_data, meas_ctx, trial_data)


@jax.jit
def _ptuccsd_mode_population_term_batch(
    common,
    chol_indices,
    ham_data,
    meas_ctx,
    trial_data,
):
    return _local_cholesky_head_terms(
        common, chol_indices, ham_data, meas_ctx, trial_data, n_chunks=1
    )


def stream_ptuccsd_mode_population_statistics(
    walkers: jax.Array,
    candidate_weights: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
    *,
    n_walker_chunks: int = 10,
    chol_batch_size: int = 16,
) -> PtuccsdModePopulationStats:
    """Stream projected residual moments in walker and Cholesky batches."""
    return pt_sampling.stream_population_statistics(
        walkers,
        candidate_weights,
        ham_data,
        meas_ctx,
        trial_data,
        n_walker_chunks=n_walker_chunks,
        chol_batch_size=chol_batch_size,
        common_batch=_ptuccsd_mode_population_common_batch,
        term_batch=_ptuccsd_mode_population_term_batch,
        stats_type=PtuccsdModePopulationStats,
        label="PT-UCCSD",
    )


def average_ptuccsd_mode_population_statistics(
    population_stats: list[PtuccsdModePopulationStats],
) -> PtuccsdModePopulationStats:
    return pt_sampling.average_population_statistics(
        population_stats, stats_type=PtuccsdModePopulationStats
    )


def select_ptuccsd_mode_pair_sampling(
    stats: PtuccsdModePopulationStats,
    cfg: PtuccsdModePairTuningCfg,
    *,
    n_walkers: int,
    reference_guide_scores: np.ndarray,
    calibration_std_ha: float,
    calibration_source: str,
    final_error_target_ha: float | None,
    n_blocks: int,
) -> PtuccsdModePairTuningResult:
    return pt_sampling.select_pair_sampling(
        stats,
        cfg,
        n_walkers=n_walkers,
        reference_guide_scores=reference_guide_scores,
        calibration_std_ha=calibration_std_ha,
        calibration_source=calibration_source,
        final_error_target_ha=final_error_target_ha,
        n_blocks=n_blocks,
        sampling_type=PtuccsdModePairSamplingCfg,
        result_type=PtuccsdModePairTuningResult,
    )


def retune_ptuccsd_mode_pair_sampling(
    state,
    equilibration_components: jax.Array,
    equilibration_weights: jax.Array,
    params,
    ham_data: HamChol,
    estimator_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
    *,
    guide_data,
    guide_meas_ops: MeasOps,
    guide_meas_ctx,
    advance_blocks: BlockComponentsAdvanceFn,
    tuning_cfg: PtuccsdModePairTuningCfg,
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
        reference_overlap=reference_overlap_r,
        advance_blocks=advance_blocks,
        tuning_cfg=tuning_cfg,
        target_error=target_error,
        stream_statistics=stream_ptuccsd_mode_population_statistics,
        average_statistics=average_ptuccsd_mode_population_statistics,
        select_sampling=select_ptuccsd_mode_pair_sampling,
        configure_sampling=configure_ptuccsd_mode_pair_sampling,
        label="PT-UCCSD",
    )


def _energy_components_uw_rh(
    walker: tuple[jax.Array, jax.Array],
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return components from exact common data and Cholesky residuals."""

    common = _ptuccsd_mode_energy_common_uw_rh(
        walker,
        ham_data,
        meas_ctx,
        trial_data,
    )
    chol_components = _ptuccsd_mode_chol_terms(
        common,
        ham_data.chol,
        meas_ctx.rot_chol_a,
        meas_ctx.chol_b,
        meas_ctx.rot_chol_b,
        meas_ctx,
        trial_data,
    )
    chol_sum = jnp.sum(chol_components, axis=0)
    return (
        common.theta,
        common.electronic_0_base + chol_sum[0],
        common.h_t_base + chol_sum[1],
    )


def initial_components_ptuccsd_mode_rw_rh(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
) -> jax.Array:
    """Exact block-zero components with bounded, vectorized Cholesky batches.

    The initial walker does not use production pair sampling. Sum all residual
    terms in groups of cfg.chol_batch_size (64 by default), retaining only two
    scalars between groups, rather than materializing full-Cholesky products.
    """
    noa, nob = trial_data.nocc
    common = _ptuccsd_mode_energy_common_uw_rh(
        (walker[:, :noa], walker[:, :nob]), ham_data, meas_ctx, trial_data
    )
    # Vectorize each group even if production selected the scalar low-memory
    # path; initialization has only one representative walker.
    batch_ctx = replace(
        meas_ctx, base=replace(meas_ctx.base, cfg=replace(meas_ctx.cfg, memory_mode="high"))
    )

    def local_sum(common, chol_a, rot_a, chol_b, rot_b, trial):
        tensors = (chol_a, rot_a, chol_b, rot_b)
        batch_size = meas_ctx.cfg.chol_batch_size
        nchol = chol_a.shape[0]

        def terms(tensors: tuple[jax.Array, ...]):
            chol_a, rot_a, chol_b, rot_b = tensors
            values = _ptuccsd_mode_chol_terms(
                common, chol_a, rot_a, chol_b, rot_b, batch_ctx, trial
            )
            return jnp.sum(values, axis=0, dtype=jnp.complex128)

        total = jnp.zeros((2,), dtype=jnp.complex128)
        if meas_ctx.cfg.chol_mesh is not None:
            total = lax.pcast(total, ("model",), to="varying")
        nfull, remainder = divmod(nchol, batch_size)

        def accumulate(index, total):
            batches = tuple(
                lax.dynamic_slice_in_dim(tensor, index * batch_size, batch_size, axis=0)
                for tensor in tensors
            )
            return total + terms(batches)

        if nfull:
            total = lax.fori_loop(0, nfull, accumulate, total)
        if remainder:
            total = total + terms(tuple(t[nfull * batch_size :] for t in tensors))
        if meas_ctx.cfg.chol_mesh is not None:
            total = lax.psum(total, "model")
        return total

    args = (
        common,
        ham_data.chol,
        meas_ctx.rot_chol_a,
        meas_ctx.chol_b,
        meas_ctx.rot_chol_b,
        trial_data,
    )
    if meas_ctx.cfg.chol_mesh is not None:
        chol_sum = jax.shard_map(
            local_sum,
            mesh=meas_ctx.cfg.chol_mesh,
            in_specs=(P(), P("model"), P("model"), P("model"), P("model"), P()),
            out_specs=P(),
        )(*args)
    else:
        chol_sum = local_sum(*args)
    return jnp.stack(
        (common.theta, common.electronic_0_base + chol_sum[0], common.h_t_base + chol_sum[1])
    )


def components_ptuccsd_mode_uw_rh(
    walker: tuple[jax.Array, jax.Array],
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
) -> jax.Array:
    """Return guide-independent ``[theta, electronic_0, h_t]`` components."""

    return jnp.stack(_energy_components_uw_rh(walker, ham_data, meas_ctx, trial_data))


def components_ptuccsd_mode_rw_rh(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
) -> jax.Array:
    noa, nob = trial_data.nocc
    return components_ptuccsd_mode_uw_rh(
        (walker[:, :noa], walker[:, :nob]),
        ham_data,
        meas_ctx,
        trial_data,
    )


def energy_kernel_uw_rh(
    walker: tuple[jax.Array, jax.Array],
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
) -> jax.Array:
    components = components_ptuccsd_mode_uw_rh(walker, ham_data, meas_ctx, trial_data)
    return combine_first_order_energy(ham_data.h0, components)


def energy_kernel_rw_rh(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: PtuccsdModeMeasCtx,
    trial_data: PtuccsdThoulessModeTrial,
) -> jax.Array:
    components = components_ptuccsd_mode_rw_rh(walker, ham_data, meas_ctx, trial_data)
    return combine_first_order_energy(ham_data.h0, components)


def make_ptuccsd_mode_force_bias_ops(
    sys: System,
    *,
    memory_mode: Literal["low", "high"] = "high",
    mixed_precision: bool = True,
    testing: bool = False,
) -> MeasOps:
    """Build propagation-only mode operations containing the force bias.

    This deliberately omits ``k_energy`` for callers that need only the
    propagation kernel.  Use :func:`make_ptuccsd_mode_meas_ops` for a complete
    guide measurement bundle.
    """

    cfg = PtuccsdModeMeasCfg(
        memory_mode=memory_mode,
        mixed_real_dtype=jnp.float32 if mixed_precision else jnp.float64,
        mixed_complex_dtype=jnp.complex64 if mixed_precision else jnp.complex128,
        mixed_real_dtype_testing=jnp.float64 if testing else jnp.float32,
        mixed_complex_dtype_testing=jnp.complex128 if testing else jnp.complex64,
    )
    walker_kind = sys.walker_kind.lower()
    if walker_kind == "restricted":
        if sys.nup < sys.ndn:
            raise ValueError("Restricted PT-UCCSD mode force bias requires nup >= ndn.")
        overlap_fn = overlap_r
        force_bias_fn = force_bias_kernel_rw_rh
    elif walker_kind == "unrestricted":
        overlap_fn = overlap_u
        force_bias_fn = force_bias_kernel_uw_rh
    else:
        raise ValueError(
            "PT-UCCSD mode force bias supports restricted/unrestricted walkers, "
            f"got: {sys.walker_kind}"
        )

    meas_ops = MeasOps(
        overlap=overlap_fn,
        build_meas_ctx=lambda ham_data, trial_data: build_ptuccsd_mode_meas_ctx(
            ham_data,
            trial_data,
            cfg,
        ),
        kernels={k_force_bias: force_bias_fn},
    )
    object.__setattr__(meas_ops, _PTUCCSD_MODE_MEAS_CFG_ATTR, cfg)
    return meas_ops


def make_ptuccsd_mode_meas_ops(
    sys: System,
    *,
    n_mode_chunks: int = 1,
    memory_mode: Literal["low", "high"] = "high",
    mixed_precision: bool = True,
    testing: bool = False,
) -> MeasOps:
    """Build complete mode-native PT-UCCSD guide measurements."""

    cfg = PtuccsdModeMeasCfg(
        memory_mode=memory_mode,
        mixed_real_dtype=jnp.float32 if mixed_precision else jnp.float64,
        mixed_complex_dtype=jnp.complex64 if mixed_precision else jnp.complex128,
        mixed_real_dtype_testing=jnp.float64 if testing else jnp.float32,
        mixed_complex_dtype_testing=jnp.complex128 if testing else jnp.complex64,
    )
    walker_kind = sys.walker_kind.lower()
    if walker_kind == "restricted":
        if sys.nup < sys.ndn:
            raise ValueError("Restricted PT-UCCSD mode measurements require nup >= ndn.")
        overlap_fn = overlap_r
        force_bias_fn = force_bias_kernel_rw_rh
        energy_fn = energy_kernel_rw_rh
        components_fn = components_ptuccsd_mode_rw_rh
    elif walker_kind == "unrestricted":
        overlap_fn = overlap_u
        force_bias_fn = force_bias_kernel_uw_rh
        energy_fn = energy_kernel_uw_rh
        components_fn = components_ptuccsd_mode_uw_rh
    else:
        raise ValueError(
            "PT-UCCSD mode measurements support restricted/unrestricted walkers, "
            f"got: {sys.walker_kind}"
        )

    meas_ops = MeasOps(
        overlap=overlap_fn,
        build_meas_ctx=lambda ham_data, trial_data: build_ptuccsd_mode_meas_ctx(
            ham_data,
            trial_data,
            cfg,
            n_mode_chunks=n_mode_chunks,
        ),
        kernels={k_force_bias: force_bias_fn, k_energy: energy_fn},
        observables={o_pt_components: components_fn},
    )
    object.__setattr__(meas_ops, _PTUCCSD_MODE_MEAS_CFG_ATTR, cfg)
    return meas_ops


def make_ptuccsd_mode_estimator_ops(
    sys: System,
    *,
    n_mode_chunks: int = 1,
    memory_mode: Literal["low", "high"] = "high",
    mixed_precision: bool = True,
    testing: bool = False,
    component_sampling: InitialSampling[PtuccsdModePairSamplingCfg] | None = None,
    component_tuning: PtuccsdModePairTuningCfg | None = None,
) -> EstimatorOps:
    """Build a mode-native PT2-UCCSD estimator for a separate guide.

    A fixed ``component_sampling`` policy samples the Cholesky tails of the
    ``electronic_0`` and ``h_t`` numerators over walker--Cholesky pairs. Supplying ``component_tuning``
    gathers bounded post-equilibration population moments and installs an
    automatically selected production policy. Proposals and tuning use the
    real projected residual, but the block numerator remains fully complex.
    """

    if sys.walker_kind.lower() != "restricted" or sys.nup < sys.ndn:
        raise ValueError("PT-UCCSD mode estimators require a restricted walker with nup >= ndn.")
    if component_tuning is not None and component_sampling is None:
        raise ValueError("component_tuning requires an equilibration component_sampling config.")
    cfg = PtuccsdModeMeasCfg(
        memory_mode=memory_mode,
        mixed_real_dtype=jnp.float32 if mixed_precision else jnp.float64,
        mixed_complex_dtype=jnp.complex64 if mixed_precision else jnp.complex128,
        mixed_real_dtype_testing=jnp.float64 if testing else jnp.float32,
        mixed_complex_dtype_testing=jnp.complex128 if testing else jnp.complex64,
    )
    return EstimatorOps(
        reference_overlap=reference_overlap_r,
        components=components_ptuccsd_mode_rw_rh,
        initial_components=initial_components_ptuccsd_mode_rw_rh,
        combine_energy=combine_first_order_energy,
        component_names=("theta", "electronic_0", "h_t"),
        build_estimator_ctx=lambda ham_data, trial_data: build_ptuccsd_mode_meas_ctx(
            ham_data,
            trial_data,
            cfg,
            n_mode_chunks=n_mode_chunks,
            component_sampling=sampling_for_hamiltonian(component_sampling, ham_data),
        ),
        build_estimator_ctx_from_guide=lambda ham_data, trial_data, guide_data, guide_ctx: build_ptuccsd_mode_meas_ctx(
            ham_data,
            trial_data,
            cfg,
            n_mode_chunks=n_mode_chunks,
            component_sampling=sampling_for_hamiltonian(component_sampling, ham_data),
            guide_data=guide_data,
            guide_ctx=guide_ctx,
        ),
        block_components=(
            pair_sampled_ptuccsd_block_components if component_sampling is not None else None
        ),
        retune_block_components=(
            partial(retune_ptuccsd_mode_pair_sampling, tuning_cfg=component_tuning)
            if component_tuning is not None
            else None
        ),
        use_for_population_control=component_sampling is not None,
    )


__all__ = [
    "PtuccsdModeMeasCfg",
    "PtuccsdModeMeasCtx",
    "PtuccsdModePairSamplingCfg",
    "PtuccsdModePairTuningCfg",
    "PtuccsdModePairTuningResult",
    "PtuccsdModePopulationStats",
    "average_ptuccsd_mode_population_statistics",
    "build_ptuccsd_mode_meas_ctx",
    "components_ptuccsd_mode_rw_rh",
    "components_ptuccsd_mode_uw_rh",
    "energy_kernel_rw_rh",
    "energy_kernel_uw_rh",
    "force_bias_kernel_rw_rh",
    "force_bias_kernel_uw_rh",
    "get_ptuccsd_mode_meas_cfg",
    "make_ptuccsd_mode_estimator_ops",
    "make_ptuccsd_mode_force_bias_ops",
    "make_ptuccsd_mode_meas_ops",
    "pair_sampled_ptuccsd_block_components",
    "retune_ptuccsd_mode_pair_sampling",
    "select_ptuccsd_mode_pair_sampling",
    "stream_ptuccsd_mode_population_statistics",
]
