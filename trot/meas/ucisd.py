from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from numbers import Integral
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import tree_util
from jax.sharding import Mesh
from jax.typing import DTypeLike

from ..core.ops import MeasOps, k_energy, k_force_bias
from ..core.system import System
from ..ham.chol import HamChol
from ..sharding import cholesky_model_mesh
from ..trial.ucisd import UcisdKTrial, UcisdTrial, overlap_g, overlap_r, overlap_u
from ..trial.ucisd import k_overlap_r as ucisd_k_overlap_r
from .chol_contract import contract_cholesky
from .chol_setup import transform_cholesky
from ._ucisd_spin import (
    _energy_gl_batched_realimag,
    _greenp_from_active,
    _spin_sum_chol_contract as _spin_sum_chol_contract,
    energy_kernel_gw_rh,
    energy_kernel_uw_rh,
    force_bias_kernel_gw_rh,
    force_bias_kernel_uw_rh,
)


@dataclass(frozen=True)
class UcisdMeasCfg:
    memory_mode: str = "low"  # or Literal["low","high"]
    mixed_real_dtype: DTypeLike = jnp.float64
    mixed_complex_dtype: DTypeLike = jnp.complex128
    mixed_real_dtype_testing: DTypeLike = jnp.float32
    mixed_complex_dtype_testing: DTypeLike = jnp.complex64
    chol_batch_size: int = 64  # force bias; also doubles in low-memory mode
    chol_mesh: Mesh | None = None

    def __post_init__(self) -> None:
        if self.memory_mode not in {"low", "high"}:
            raise ValueError("memory_mode must be 'low' or 'high'.")
        if not isinstance(self.chol_batch_size, Integral) or self.chol_batch_size < 1:
            raise ValueError("chol_batch_size must be a positive integer.")


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class UcisdMeasCtx:
    h1_b: jax.Array  # (norb, norb)
    chol_b: jax.Array  # (n_chol, norb, norb)

    # half-rotated:
    rot_h1_a: jax.Array  # (nocc[0], norb)
    rot_h1_b: jax.Array  # (nocc[1], norb)
    rot_chol_a: jax.Array  # (n_chol, nocc[0], norb)
    rot_chol_b: jax.Array  # (n_chol, nocc[1], norb)
    rot_chol_flat_a: jax.Array  # (n_chol, nocc[0]*norb)
    rot_chol_flat_b: jax.Array  # (n_chol, nocc[1]*norb)

    lci1_a: jax.Array  # (n_chol, norb, nocc[0])
    lci1_b: jax.Array  # (n_chol, norb, nocc[1])

    cfg: UcisdMeasCfg

    def tree_flatten(self):
        children = (
            self.h1_b,
            self.chol_b,
            self.rot_h1_a,
            self.rot_h1_b,
            self.rot_chol_a,
            self.rot_chol_b,
            self.rot_chol_flat_a,
            self.rot_chol_flat_b,
            self.lci1_a,
            self.lci1_b,
        )
        aux = (self.cfg,)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        (cfg,) = aux
        (
            h1_b,
            chol_b,
            rot_h1_a,
            rot_h1_b,
            rot_chol_a,
            rot_chol_b,
            rot_chol_flat_a,
            rot_chol_flat_b,
            lci1_a,
            lci1_b,
        ) = children
        return cls(
            h1_b=h1_b,
            chol_b=chol_b,
            rot_h1_a=rot_h1_a,
            rot_h1_b=rot_h1_b,
            rot_chol_a=rot_chol_a,
            rot_chol_b=rot_chol_b,
            rot_chol_flat_a=rot_chol_flat_a,
            rot_chol_flat_b=rot_chol_flat_b,
            lci1_a=lci1_a,
            lci1_b=lci1_b,
            cfg=cfg,
        )


def energy_kernel_rw_rh(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: UcisdMeasCtx,
    trial_data: UcisdTrial | UcisdKTrial,
) -> jax.Array:
    if isinstance(trial_data, UcisdKTrial):
        return k_energy_rw_rh(walker, ham_data, UcisdKMeasCtx(meas_ctx), trial_data)
    n_elec_0 = trial_data.nocc[0]
    n_elec_1 = trial_data.nocc[1]
    return energy_kernel_uw_rh(
        (walker[:, :n_elec_0], walker[:, :n_elec_1]), ham_data, meas_ctx, trial_data
    )


def force_bias_kernel_rw_rh(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: UcisdMeasCtx,
    trial_data: UcisdTrial | UcisdKTrial,
) -> jax.Array:
    """Calculates force bias < psi_T | chol_gamma | walker > / < psi_T | walker >"""
    if isinstance(trial_data, UcisdKTrial):
        return k_force_bias_rw_rh(walker, ham_data, UcisdKMeasCtx(meas_ctx), trial_data)
    n_elec_0 = trial_data.nocc[0]
    n_elec_1 = trial_data.nocc[1]
    return force_bias_kernel_uw_rh(
        (walker[:, :n_elec_0], walker[:, :n_elec_1]), ham_data, meas_ctx, trial_data
    )


def build_meas_ctx(
    ham_data: HamChol, trial_data: UcisdTrial | UcisdKTrial, cfg: UcisdMeasCfg = UcisdMeasCfg()
) -> UcisdMeasCtx:
    if ham_data.basis != "restricted":
        raise ValueError("UCISD MeasOps currently assumes HamChol.basis == 'restricted'.")
    cfg = replace(cfg, chol_mesh=cholesky_model_mesh(ham_data.chol))
    n_oa, n_ob = trial_data.nocc
    cb = trial_data.mo_coeff_b  # (norb, nocc[1])
    cbH = trial_data.mo_coeff_b.conj().T  # (nocc[1], norb)
    h1_b = 0.5 * (cbH @ (ham_data.h1 + ham_data.h1.T) @ cb)
    chol_b = transform_cholesky(ham_data.chol, left=cbH, right=cb)
    rot_h1_a = ham_data.h1[:n_oa, :]  # (nocc[0], norb)
    rot_h1_b = ham_data.h1[:n_ob, :]  # (nocc[1], norb)
    rot_chol_a = ham_data.chol[:, :n_oa, :]
    rot_chol_b = chol_b[:, :n_ob, :]
    rot_chol_flat_a = rot_chol_a.reshape(rot_chol_a.shape[0], -1)
    rot_chol_flat_b = rot_chol_b.reshape(rot_chol_b.shape[0], -1)

    lci1_a = transform_cholesky(
        ham_data.chol, right=trial_data.c1a.T, column_slice=(n_oa, n_oa + trial_data.nvir[0])
    )
    lci1_b = transform_cholesky(
        chol_b, right=trial_data.c1b.T, column_slice=(n_ob, n_ob + trial_data.nvir[1])
    )
    return UcisdMeasCtx(
        h1_b=h1_b,
        chol_b=chol_b,
        rot_h1_a=rot_h1_a,
        rot_h1_b=rot_h1_b,
        rot_chol_a=rot_chol_a,
        rot_chol_b=rot_chol_b,
        rot_chol_flat_a=rot_chol_flat_a,
        rot_chol_flat_b=rot_chol_flat_b,
        lci1_a=lci1_a,
        lci1_b=lci1_b,
        cfg=cfg,
    )


def make_ucisd_meas_ops(
    sys: System,
    memory_mode: str = "high",
    mixed_precision: bool = True,
    testing: bool = False,
    *,
    chol_batch_size: int = 64,
) -> MeasOps:
    """Build UCISD measurements.

    For restricted/unrestricted walkers, ``memory_mode="low"`` batches doubles
    over ``chol_batch_size`` Cholesky vectors. Generalized walkers retain their
    existing full-Cholesky kernel.
    """
    wk = sys.walker_kind.lower()

    cfg = UcisdMeasCfg(
        memory_mode=memory_mode,
        chol_batch_size=chol_batch_size,
        mixed_real_dtype=jnp.float32 if mixed_precision else jnp.float64,
        mixed_complex_dtype=jnp.complex64 if mixed_precision else jnp.complex128,
        mixed_real_dtype_testing=jnp.float64 if testing else jnp.float32,
        mixed_complex_dtype_testing=jnp.complex128 if testing else jnp.complex64,
    )

    if wk == "restricted":
        overlap_fn = overlap_r
        kernels = {
            k_force_bias: force_bias_kernel_rw_rh,
            k_energy: energy_kernel_rw_rh,
        }
    elif wk == "unrestricted":
        overlap_fn = overlap_u
        kernels = {
            k_force_bias: force_bias_kernel_uw_rh,
            k_energy: energy_kernel_uw_rh,
        }
    elif wk == "generalized":
        overlap_fn = overlap_g
        kernels = {
            k_force_bias: force_bias_kernel_gw_rh,
            k_energy: energy_kernel_gw_rh,
        }
    else:
        raise ValueError(f"unknown walker_kind: {sys.walker_kind}")

    return MeasOps(
        overlap=overlap_fn,
        build_meas_ctx=lambda ham_data, trial_data: build_meas_ctx(ham_data, trial_data, cfg),
        kernels=kernels,
    )


_UCISD_K_MEAS_CFG_ATTR = "_ucisd_k_meas_cfg"


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class UcisdKMeasCtx:
    """Dense-independent UCISD measurement intermediates."""

    base: UcisdMeasCtx

    def tree_flatten(self):
        return (self.base,), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        del aux
        (base,) = children
        return cls(base=base)


class UcisdKEnergyCommon(NamedTuple):
    """Per-walker intermediates shared by all Cholesky contributions."""

    green_a: jax.Array
    green_b: jax.Array
    greenp_a: jax.Array
    greenp_b: jax.Array
    overlap: jax.Array
    m1_a: jax.Array
    m1_b: jax.Array
    m2_a: jax.Array
    m2_b: jax.Array
    z1_a: jax.Array
    z1_b: jax.Array
    base: jax.Array


def get_ucisd_k_meas_cfg(meas_ops: MeasOps) -> UcisdMeasCfg | None:
    cfg = getattr(meas_ops, _UCISD_K_MEAS_CFG_ATTR, None)
    return cfg if isinstance(cfg, UcisdMeasCfg) else None


def build_k_meas_ctx(
    ham_data: HamChol,
    trial_data: UcisdKTrial,
    *,
    cfg: UcisdMeasCfg = UcisdMeasCfg(memory_mode="high"),
) -> UcisdKMeasCtx:
    """Build full-Cholesky intermediates for combined-K UCISD estimators."""
    return UcisdKMeasCtx(base=build_meas_ctx(ham_data, trial_data, cfg))


def _greens_restricted(
    walker: jax.Array,
    trial_data: UcisdKTrial,
    *,
    compact_rows: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build alpha/beta Green functions from one shared restricted walker."""
    noa, nob = trial_data.nocc
    wa = walker[:, :noa]
    wb = trial_data.mo_coeff_b.T @ walker[:, :nob]
    green_a = jnp.linalg.solve(wa[:noa].T, wa.T)
    green_b = jnp.linalg.solve(wb[:nob].T, wb.T)
    green_occ_a = green_a[:, noa : noa + trial_data.nvir[0]]
    green_occ_b = green_b[:, nob : nob + trial_data.nvir[1]]
    nrows_a = noa + trial_data.nvir[0] if compact_rows else trial_data.norb
    nrows_b = nob + trial_data.nvir[1] if compact_rows else trial_data.norb
    greenp_a = _greenp_from_active(green_occ_a, nrows_a)
    greenp_b = _greenp_from_active(green_occ_b, nrows_b)
    return green_a, green_b, greenp_a, greenp_b


def _combined_pair_batch(
    trial_data: UcisdKTrial,
    matrices_a: jax.Array,
    matrices_b: jax.Array,
) -> tuple[jax.Array, tuple[int, ...]]:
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
    a = matrices_a.reshape((batch_size, trial_data.pair_dim[0]))
    b = matrices_b.reshape((batch_size, trial_data.pair_dim[1]))
    return jnp.concatenate((a, b), axis=1), leading_shape


def _k_apply_realimag(
    trial_data: UcisdKTrial,
    matrix_a: jax.Array,
    matrix_b: jax.Array,
    cfg: UcisdMeasCfg,
) -> tuple[jax.Array, jax.Array]:
    """Apply the spin blocks of K separately and combine after promotion."""
    expected_a = (trial_data.nocc[0], trial_data.nvir[0])
    expected_b = (trial_data.nocc[1], trial_data.nvir[1])
    if matrix_a.shape != expected_a or matrix_b.shape != expected_b:
        raise ValueError(
            f"matrix pair must have shapes {expected_a} and {expected_b}, got "
            f"{matrix_a.shape} and {matrix_b.shape}."
        )

    da, _ = trial_data.pair_dim
    kernel = trial_data.k.astype(cfg.mixed_real_dtype)
    kernel_aa = kernel[:da, :da]
    kernel_ab = kernel[:da, da:]
    kernel_bb = kernel[da:, da:]
    vector_a_r = jnp.real(matrix_a).reshape(-1).astype(cfg.mixed_real_dtype)
    vector_b_r = jnp.real(matrix_b).reshape(-1).astype(cfg.mixed_real_dtype)

    applied_aa_r = jnp.einsum("pq,q->p", kernel_aa, vector_a_r, optimize="optimal")
    applied_ab_r = jnp.einsum("pq,q->p", kernel_ab, vector_b_r, optimize="optimal")
    applied_ba_r = jnp.einsum("pq,p->q", kernel_ab, vector_a_r, optimize="optimal")
    applied_bb_r = jnp.einsum("pq,q->p", kernel_bb, vector_b_r, optimize="optimal")
    applied_a_r = applied_aa_r.astype(jnp.float64) + applied_ab_r.astype(jnp.float64)
    applied_b_r = applied_ba_r.astype(jnp.float64) + applied_bb_r.astype(jnp.float64)

    is_complex = jnp.issubdtype(matrix_a.dtype, jnp.complexfloating) or jnp.issubdtype(
        matrix_b.dtype, jnp.complexfloating
    )
    if not is_complex:
        return applied_a_r.reshape(expected_a), applied_b_r.reshape(expected_b)

    vector_a_i = jnp.imag(matrix_a).reshape(-1).astype(cfg.mixed_real_dtype)
    vector_b_i = jnp.imag(matrix_b).reshape(-1).astype(cfg.mixed_real_dtype)
    applied_aa_i = jnp.einsum("pq,q->p", kernel_aa, vector_a_i, optimize="optimal")
    applied_ab_i = jnp.einsum("pq,q->p", kernel_ab, vector_b_i, optimize="optimal")
    applied_ba_i = jnp.einsum("pq,p->q", kernel_ab, vector_a_i, optimize="optimal")
    applied_bb_i = jnp.einsum("pq,q->p", kernel_bb, vector_b_i, optimize="optimal")
    applied_a_i = applied_aa_i.astype(jnp.float64) + applied_ab_i.astype(jnp.float64)
    applied_b_i = applied_ba_i.astype(jnp.float64) + applied_bb_i.astype(jnp.float64)
    applied_a = applied_a_r.astype(jnp.complex128) + 1.0j * applied_a_i.astype(jnp.complex128)
    applied_b = applied_b_r.astype(jnp.complex128) + 1.0j * applied_b_i.astype(jnp.complex128)

    return applied_a.reshape(expected_a), applied_b.reshape(expected_b)


def _k_quadratic_batched_realimag(
    trial_data: UcisdKTrial,
    matrices_a: jax.Array,
    matrices_b: jax.Array,
    cfg: UcisdMeasCfg,
    n_mode_chunks: int = 1,
) -> jax.Array:
    """Evaluate the three spin-block quadratic terms with promoted reductions."""
    del n_mode_chunks
    vectors, leading_shape = _combined_pair_batch(trial_data, matrices_a, matrices_b)
    da, _ = trial_data.pair_dim
    vectors_a = vectors[:, :da]
    vectors_b = vectors[:, da:]
    kernel = trial_data.k.astype(cfg.mixed_real_dtype_testing)
    kernel_aa = kernel[:da, :da]
    kernel_ab = kernel[:da, da:]
    kernel_bb = kernel[da:, da:]

    is_complex = jnp.issubdtype(vectors.dtype, jnp.complexfloating)

    def block_bilinear(
        left: jax.Array,
        block: jax.Array,
        right: jax.Array,
    ) -> jax.Array:
        right_r = jnp.real(right).astype(cfg.mixed_real_dtype_testing)
        applied_r = jnp.einsum("pq,sq->sp", block, right_r, optimize="optimal")
        if not is_complex:
            return jnp.sum(
                left.astype(jnp.float64) * applied_r.astype(jnp.float64),
                axis=1,
                dtype=jnp.float64,
            )

        right_i = jnp.imag(right).astype(cfg.mixed_real_dtype_testing)
        applied_i = jnp.einsum("pq,sq->sp", block, right_i, optimize="optimal")
        applied = applied_r.astype(jnp.complex128)
        applied += 1.0j * applied_i.astype(jnp.complex128)
        return jnp.sum(
            left.astype(jnp.complex128) * applied,
            axis=1,
            dtype=jnp.complex128,
        )

    result = 0.5 * block_bilinear(vectors_a, kernel_aa, vectors_a)
    result += block_bilinear(vectors_a, kernel_ab, vectors_b)
    result += 0.5 * block_bilinear(vectors_b, kernel_bb, vectors_b)
    return result.reshape(leading_shape)


def _separate_spin_chol_contract(
    chol_a: jax.Array,
    chol_b: jax.Array,
    matrix_a: jax.Array,
    matrix_b: jax.Array,
    cfg: UcisdMeasCfg,
) -> jax.Array:
    """Contract each spin in its native basis before an accurate final sum.

    This mirrors the mixed-precision association of the default dense UCISD
    energy kernel: each expensive Cholesky contraction remains mixed precision,
    while the alpha and beta outputs are promoted before addition.  In
    particular, it avoids rotating the walker-dependent beta matrix through
    two additional mixed-precision GEMMs.
    """
    contracted_a = contract_cholesky(chol_a, matrix_a, cfg)
    contracted_b = contract_cholesky(chol_b, matrix_b, cfg)
    return contracted_a.astype(jnp.complex128) + contracted_b.astype(jnp.complex128)


def _force_bias_kernel_rw_rh_with_apply(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: Any,
    trial_data: Any,
    apply_fn: Callable[
        [Any, jax.Array, jax.Array, UcisdMeasCfg],
        tuple[jax.Array, jax.Array],
    ],
) -> jax.Array:
    """Combined-K UCISD force bias with a selectable kernel backend."""
    base = meas_ctx.base
    green_a, green_b, greenp_a, greenp_b = _greens_restricted(walker, trial_data, compact_rows=True)
    noa, nob = trial_data.nocc
    green_occ_a = green_a[:, noa : noa + trial_data.nvir[0]]
    green_occ_b = green_b[:, nob : nob + trial_data.nvir[1]]

    lg_a = jnp.einsum("gpj,pj->g", base.rot_chol_a, green_a, optimize="optimal")
    lg_b = jnp.einsum("gpj,pj->g", base.rot_chol_b, green_b, optimize="optimal")
    lg = lg_a + lg_b
    singles = jnp.einsum("pt,pt->", trial_data.c1a, green_occ_a, optimize="optimal")
    singles += jnp.einsum("pt,pt->", trial_data.c1b, green_occ_b, optimize="optimal")
    m1_a = (greenp_a @ trial_data.c1a.T) @ green_a
    m1_b = (greenp_b @ trial_data.c1b.T) @ green_b

    ya, yb = apply_fn(trial_data, green_occ_a, green_occ_b, base.cfg)
    doubles = 0.5 * jnp.einsum("pt,pt->", green_occ_a, ya, optimize="optimal")
    doubles += 0.5 * jnp.einsum("pt,pt->", green_occ_b, yb, optimize="optimal")
    m2_a = (greenp_a @ ya.T) @ green_a
    m2_b = (greenp_b @ yb.T) @ green_b
    overlap = 1.0 + singles + doubles

    # Corrections have zero rows outside each spin's occupied + FNO space.
    # Contract in the native bases using the beta Hamiltonian already in the
    # context, avoiding both square corrections and a per-walker beta rotation.
    correction = _separate_spin_chol_contract(
        ham_data.chol[:, : greenp_a.shape[0], :],
        base.chol_b[:, : greenp_b.shape[0], :],
        m1_a + m2_a,
        m1_b + m2_b,
        base.cfg,
    )
    return (lg * overlap - correction) / overlap


def k_force_bias_rw_rh(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: UcisdKMeasCtx,
    trial_data: UcisdKTrial,
) -> jax.Array:
    """Exact combined-K UCISD force bias for a restricted walker."""
    return _force_bias_kernel_rw_rh_with_apply(
        walker,
        ham_data,
        meas_ctx,
        trial_data,
        _k_apply_realimag,
    )


def _ucisd_k_energy_common(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: Any,
    trial_data: Any,
    apply_fn: Callable[
        [Any, jax.Array, jax.Array, UcisdMeasCfg],
        tuple[jax.Array, jax.Array],
    ] = _k_apply_realimag,
) -> UcisdKEnergyCommon:
    """Build the walker-only energy base and reusable K intermediates."""
    base = meas_ctx.base
    green_a, green_b, greenp_a, greenp_b = _greens_restricted(walker, trial_data)
    noa, nob = trial_data.nocc
    green_occ_a = green_a[:, noa : noa + trial_data.nvir[0]]
    green_occ_b = green_b[:, nob : nob + trial_data.nvir[1]]
    h1_a = 0.5 * (ham_data.h1 + ham_data.h1.T)
    h1_b = base.h1_b

    hg = jnp.einsum("pj,pj->", h1_a[:noa], green_a, optimize="optimal")
    hg += jnp.einsum("pj,pj->", h1_b[:nob], green_b, optimize="optimal")
    singles = jnp.einsum("pt,pt->", trial_data.c1a, green_occ_a, optimize="optimal")
    singles += jnp.einsum("pt,pt->", trial_data.c1b, green_occ_b, optimize="optimal")
    m1_a = (greenp_a @ trial_data.c1a.T) @ green_a
    m1_b = (greenp_b @ trial_data.c1b.T) @ green_b

    ya, yb = apply_fn(trial_data, green_occ_a, green_occ_b, base.cfg)
    doubles = 0.5 * jnp.einsum("pt,pt->", green_occ_a, ya, optimize="optimal")
    doubles += 0.5 * jnp.einsum("pt,pt->", green_occ_b, yb, optimize="optimal")
    m2_a = (greenp_a @ ya.T) @ green_a
    m2_b = (greenp_b @ yb.T) @ green_b
    overlap = 1.0 + singles + doubles

    one_body = hg * overlap
    one_body -= jnp.einsum("ij,ij->", h1_a, m1_a + m2_a, optimize="optimal")
    one_body -= jnp.einsum("ij,ij->", h1_b, m1_b + m2_b, optimize="optimal")
    return UcisdKEnergyCommon(
        green_a=green_a,
        green_b=green_b,
        greenp_a=greenp_a,
        greenp_b=greenp_b,
        overlap=overlap,
        m1_a=m1_a,
        m1_b=m1_b,
        m2_a=m2_a,
        m2_b=m2_b,
        z1_a=trial_data.c1a @ green_occ_a.T,
        z1_b=trial_data.c1b @ green_occ_b.T,
        base=ham_data.h0 + one_body / overlap,
    )


def _ucisd_k_chol_terms(
    common: UcisdKEnergyCommon,
    ham_data: HamChol,
    meas_ctx: Any,
    trial_data: Any,
    quadratic_fn: Callable[
        [Any, jax.Array, jax.Array, UcisdMeasCfg, int],
        jax.Array,
    ] = _k_quadratic_batched_realimag,
    chol_indices: jax.Array | None = None,
) -> jax.Array:
    """Return one walker's normalized contribution for selected Cholesky vectors.

    ``chol_indices=None`` retains the deterministic full-Cholesky path.  An
    explicit index array gathers every alpha- and beta-basis intermediate
    before any expensive contraction, which is required by retained-mode
    walker--Cholesky pair sampling.
    """
    base = meas_ctx.base
    cfg = base.cfg
    green_a = common.green_a
    green_b = common.green_b
    if chol_indices is None:
        chol_a = ham_data.chol
        chol_b = base.chol_b
        rot_chol_a = base.rot_chol_a
        rot_chol_b = base.rot_chol_b
        lci1_a = base.lci1_a
        lci1_b = base.lci1_b
    else:
        chol_a = ham_data.chol[chol_indices]
        chol_b = base.chol_b[chol_indices]
        rot_chol_a = base.rot_chol_a[chol_indices]
        rot_chol_b = base.rot_chol_b[chol_indices]
        lci1_a = base.lci1_a[chol_indices]
        lci1_b = base.lci1_b[chol_indices]

    lg_a = jnp.einsum("gpj,pj->g", rot_chol_a, green_a, optimize="optimal")
    lg_b = jnp.einsum("gpj,pj->g", rot_chol_b, green_b, optimize="optimal")
    lg = lg_a + lg_b
    q_a = jnp.einsum("gpj,qj->gpq", rot_chol_a, green_a, optimize="optimal")
    q_b = jnp.einsum("gpj,qj->gpq", rot_chol_b, green_b, optimize="optimal")
    e20 = 0.5 * lg * lg
    e20 -= 0.5 * jnp.sum(q_a * jnp.swapaxes(q_a, -1, -2), axis=(-1, -2))
    e20 -= 0.5 * jnp.sum(q_b * jnp.swapaxes(q_b, -1, -2), axis=(-1, -2))

    r1 = jnp.einsum("gpq,gqr,rp->g", q_a, q_a, common.z1_a, optimize="optimal")
    r1 += jnp.einsum("gpq,gqr,rp->g", q_b, q_b, common.z1_b, optimize="optimal")
    lci1g_a = jnp.einsum("gip,qi->gpq", lci1_a, green_a, optimize="optimal")
    lci1g_b = jnp.einsum("gip,qi->gpq", lci1_b, green_b, optimize="optimal")
    r1 -= jnp.einsum("gpq,gqp->g", lci1g_a, q_a, optimize="optimal")
    r1 -= jnp.einsum("gpq,gqp->g", lci1g_b, q_b, optimize="optimal")

    lm12 = _separate_spin_chol_contract(
        chol_a,
        chol_b,
        common.m1_a + common.m2_a,
        common.m1_b + common.m2_b,
        cfg,
    )
    gl_a = _energy_gl_batched_realimag(green_a, chol_a, cfg)
    gl_b = _energy_gl_batched_realimag(green_b, chol_b, cfg)
    rot_m2_a = jnp.einsum("gpi,ji->gpj", rot_chol_a, common.m2_a, optimize="optimal")
    rot_m2_b = jnp.einsum("gpi,ji->gpj", rot_chol_b, common.m2_b, optimize="optimal")
    r2 = jnp.einsum("gpi,gpi->g", gl_a, rot_m2_a, optimize="optimal")
    r2 += jnp.einsum("gpi,gpi->g", gl_b, rot_m2_b, optimize="optimal")

    x_a = jnp.einsum(
        "gpi,it->gpt",
        gl_a,
        common.greenp_a.astype(cfg.mixed_complex_dtype),
        optimize="optimal",
    )
    x_b = jnp.einsum(
        "gpi,it->gpt",
        gl_b,
        common.greenp_b.astype(cfg.mixed_complex_dtype),
        optimize="optimal",
    )
    r3 = quadratic_fn(
        trial_data,
        x_a,
        x_b,
        cfg,
        getattr(meas_ctx, "n_mode_chunks", 1),
    )
    numerator = common.overlap * e20 - lm12 * lg + r1 + r2 + r3
    return numerator / common.overlap


def k_energy_rw_rh(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: UcisdKMeasCtx,
    trial_data: UcisdKTrial,
) -> jax.Array:
    """Exact deterministic local energy from the full combined UCISD K."""
    if meas_ctx.base.cfg.memory_mode == "low":
        # Use the existing bounded Cholesky contraction on K's three spin blocks.
        noa, nob = trial_data.nocc
        return energy_kernel_uw_rh(
            (walker[:, :noa], walker[:, :nob]), ham_data, meas_ctx.base, trial_data.as_spin_blocks()
        )
    common = _ucisd_k_energy_common(walker, ham_data, meas_ctx, trial_data)
    chol_terms = _ucisd_k_chol_terms(common, ham_data, meas_ctx, trial_data)
    return common.base + jnp.sum(chol_terms, dtype=jnp.complex128)


def make_ucisd_k_meas_ops(
    sys: System,
    *,
    memory_mode: str = "high",
    mixed_precision: bool = True,
    chol_batch_size: int = 64,
) -> MeasOps:
    """Build exact combined-K UCISD measurements for restricted walkers."""
    if sys.walker_kind.lower() != "restricted":
        raise ValueError(
            f"UCISD K MeasOps currently supports only restricted walkers, got: {sys.walker_kind}"
        )
    cfg = UcisdMeasCfg(
        memory_mode=memory_mode,
        chol_batch_size=chol_batch_size,
        mixed_real_dtype=jnp.float32 if mixed_precision else jnp.float64,
        mixed_complex_dtype=jnp.complex64 if mixed_precision else jnp.complex128,
        mixed_real_dtype_testing=jnp.float32 if mixed_precision else jnp.float64,
        mixed_complex_dtype_testing=jnp.complex64 if mixed_precision else jnp.complex128,
    )
    meas_ops = MeasOps(
        overlap=ucisd_k_overlap_r,
        build_meas_ctx=lambda ham_data, trial_data: build_k_meas_ctx(
            ham_data,
            trial_data,
            cfg=cfg,
        ),
        kernels={k_force_bias: k_force_bias_rw_rh, k_energy: k_energy_rw_rh},
        observables={},
    )
    object.__setattr__(meas_ops, _UCISD_K_MEAS_CFG_ATTR, cfg)
    return meas_ops
