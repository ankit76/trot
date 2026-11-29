from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import lax, tree_util
from jax.typing import DTypeLike

from ..core.levels import LevelPack, LevelSpec
from ..core.ops import MeasOps, k_energy, k_force_bias, o_rdm1
from ..core.system import System
from ..ham.chol import HamChol, slice_ham_level
from ..trial.cisd import (
    CisdKTrial,
    CisdTrial,
    _CisdSpace,
    _raw_doubles_apply,
    k_overlap_r,
    overlap_r as cisd_overlap_r,
    slice_trial_orbital_prefix,
)
from ..trial.doubles_contract import apply_pair_kernel

_CISD_MEAS_CFG_ATTR = "_cisd_meas_cfg"


def _greens_restricted(walker: jax.Array, nocc: int) -> jax.Array:
    wocc = walker[:nocc, :]  # (nocc, nocc)
    return jnp.linalg.solve(wocc.T, walker.T)  # (nocc, norb)


def _active_green_blocks(
    green: jax.Array, trial_data: _CisdSpace, *, compact_rows: bool = False
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    Extract active occupied/virtual blocks from the full-space Green's function.

    Returns:
      green_act:  (nocc_act, norb_full)
      green_occ:  (nocc_act, nvir_act)
      greenp_act: (norb_full, nvir_act)
    """
    occ_act = trial_data.occ_act_slice
    vir_act = trial_data.vir_act_slice

    green_act = green[occ_act, :]
    green_occ = green[occ_act, vir_act]

    nrows = vir_act.stop if compact_rows else trial_data.norb
    greenp_act = jnp.zeros((nrows, trial_data.nvir), dtype=green.dtype)
    greenp_act = greenp_act.at[: trial_data.nocc_full, :].set(green[:, vir_act])
    greenp_act = greenp_act.at[vir_act, :].set(-jnp.eye(trial_data.nvir, dtype=green.dtype))
    return green_act, green_occ, greenp_act


@dataclass(frozen=True)
class CisdMeasCfg:
    memory_mode: str = "low"  # or Literal["low","high"]
    mixed_real_dtype: DTypeLike = jnp.float64
    mixed_complex_dtype: DTypeLike = jnp.complex128
    mixed_real_dtype_testing: DTypeLike = jnp.float32
    mixed_complex_dtype_testing: DTypeLike = jnp.complex64


def get_cisd_meas_cfg(meas_ops: MeasOps) -> CisdMeasCfg | None:
    cfg = getattr(meas_ops, _CISD_MEAS_CFG_ATTR, None)
    if isinstance(cfg, CisdMeasCfg):
        return cfg
    return None


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class CisdMeasCtx:
    rot_chol: jax.Array  # (n_chol, nocc_full, norb_full)
    lci1: jax.Array  # (n_chol, norb_full, nocc_act)
    cfg: CisdMeasCfg  # static

    def tree_flatten(self):
        children = (self.rot_chol, self.lci1)
        aux = (self.cfg,)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        (cfg,) = aux
        rot_chol, lci1 = children
        return cls(rot_chol=rot_chol, lci1=lci1, cfg=cfg)


def slice_meas_ctx_chol(ctx: CisdMeasCtx, nchol_keep: int | None) -> CisdMeasCtx:
    if nchol_keep is None:
        return ctx
    return CisdMeasCtx(
        rot_chol=ctx.rot_chol[:nchol_keep],
        lci1=ctx.lci1[:nchol_keep],
        cfg=ctx.cfg,
    )


def build_meas_ctx(
    ham_data: HamChol, trial_data: CisdTrial | CisdKTrial, cfg: CisdMeasCfg = CisdMeasCfg()
) -> CisdMeasCtx:
    if ham_data.basis != "restricted":
        raise ValueError("CISD MeasOps currently assumes HamChol.basis == 'restricted'.")

    chol = ham_data.chol  # (n_chol, norb_full, norb_full)
    nocc_full = trial_data.nocc_full

    rot_chol = chol[:, :nocc_full, :]  # (n_chol, nocc_full, norb_full)

    lci1 = jnp.einsum(
        "git,pt->gip",
        chol[:, :, trial_data.vir_act_slice],
        trial_data.ci1,
        optimize="optimal",
    )  # (n_chol, norb_full, nocc_act)

    return CisdMeasCtx(rot_chol=rot_chol, lci1=lci1, cfg=cfg)


def _force_bias_chol_contract_high_realimag(
    chol: jax.Array, mat: jax.Array, cfg: CisdMeasCfg
) -> jax.Array:
    chol_r = chol.astype(cfg.mixed_real_dtype)
    mat_r = jnp.real(mat).astype(cfg.mixed_real_dtype)
    mat_i = jnp.imag(mat).astype(cfg.mixed_real_dtype)
    imag_unit = jnp.asarray(1.0j, dtype=cfg.mixed_complex_dtype)

    real_part = jnp.einsum("gij,ij->g", chol_r, mat_r, optimize="optimal")
    imag_part = jnp.einsum("gij,ij->g", chol_r, mat_i, optimize="optimal")
    return real_part.astype(cfg.mixed_complex_dtype) + imag_unit * imag_part.astype(
        cfg.mixed_complex_dtype
    )


def _force_bias_chol_contract_low(chol: jax.Array, mat: jax.Array, cfg: CisdMeasCfg) -> jax.Array:
    mat_r = jnp.real(mat).astype(cfg.mixed_real_dtype)
    mat_i = jnp.imag(mat).astype(cfg.mixed_real_dtype)
    imag_unit = jnp.asarray(1.0j, dtype=cfg.mixed_complex_dtype)

    def scan_body(_, chol_i: jax.Array) -> tuple[None, jax.Array]:
        chol_i_r = chol_i.astype(cfg.mixed_real_dtype)
        real_part = jnp.einsum("ij,ij->", chol_i_r, mat_r, optimize="optimal")
        imag_part = jnp.einsum("ij,ij->", chol_i_r, mat_i, optimize="optimal")
        y = real_part.astype(cfg.mixed_complex_dtype) + imag_unit * imag_part.astype(
            cfg.mixed_complex_dtype
        )
        return None, y

    _, ys = lax.scan(scan_body, None, chol)
    return ys


def _force_bias_ci2g_low(
    ci2: jax.Array, green_occ: jax.Array, cfg: CisdMeasCfg
) -> tuple[jax.Array, jax.Array]:
    return _raw_doubles_apply(
        ci2.astype(cfg.mixed_real_dtype), green_occ.astype(cfg.mixed_complex_dtype), low_memory=True
    )


def _force_bias_ci2g_high_realimag(ci2, green_occ, cfg):
    dtype = jnp.result_type(cfg.mixed_real_dtype, jnp.complex64)
    direct, exchange = _raw_doubles_apply(ci2.astype(cfg.mixed_real_dtype), green_occ.astype(dtype))
    return direct.astype(cfg.mixed_complex_dtype), exchange.astype(cfg.mixed_complex_dtype)


def _ci1gp_low(
    ci1: jax.Array, green: jax.Array, trial_data: CisdTrial | CisdKTrial, cfg: CisdMeasCfg
) -> jax.Array:
    """
    Build ci1 @ greenp^T without materializing greenp.

    Nonzero columns of the result live only on:
      - occupied_full: green[:, vir_act] projected by ci1
      - active_virtual: -ci1
    """
    nocc_act = trial_data.nocc
    norb = trial_data.norb
    ci1_t = ci1.astype(cfg.mixed_real_dtype)
    green_t = green[:, trial_data.vir_act_slice].astype(cfg.mixed_complex_dtype)
    ci1gp = jnp.zeros((nocc_act, norb), dtype=cfg.mixed_complex_dtype)
    ci1gp = ci1gp.at[:, : trial_data.nocc_full].set(ci1_t @ green_t.T)
    ci1gp = ci1gp.at[:, trial_data.vir_act_slice].set(-ci1_t)
    return ci1gp


def _greenp_times_ci2g_t_low(
    ci2g: jax.Array, green: jax.Array, trial_data: CisdTrial | CisdKTrial, cfg: CisdMeasCfg
) -> jax.Array:
    """
    Build greenp @ ci2g^T without materializing greenp.

    Nonzero rows of the result live only on:
      - occupied_full: green[:, vir_act] @ ci2g^T
      - active_virtual: -ci2g^T
    """
    green_t = green[:, trial_data.vir_act_slice].astype(cfg.mixed_complex_dtype)
    out = jnp.zeros((trial_data.norb, trial_data.nocc), dtype=cfg.mixed_complex_dtype)
    out = out.at[: trial_data.nocc_full, :].set(green_t @ ci2g.T)
    out = out.at[trial_data.vir_act_slice, :].set(-ci2g.T)
    return out


def _energy_l2ci2_batched_realimag(
    glgp: jax.Array, ci2_t: jax.Array
) -> tuple[jax.Array, jax.Array]:
    x = glgp.astype(jnp.result_type(ci2_t.dtype, jnp.complex64))
    direct, exchange = _raw_doubles_apply(ci2_t, x)
    return (
        jnp.sum(x * direct, axis=(-2, -1)).astype(glgp.dtype),
        jnp.sum(x * exchange, axis=(-2, -1)).astype(glgp.dtype),
    )


def _energy_gl_batched_realimag(green: jax.Array, chol: jax.Array, cfg: CisdMeasCfg) -> jax.Array:
    green_r = jnp.real(green).astype(cfg.mixed_real_dtype)
    green_i = jnp.imag(green).astype(cfg.mixed_real_dtype)
    chol_r = chol.astype(cfg.mixed_real_dtype)
    imag_unit = jnp.asarray(1.0j, dtype=cfg.mixed_complex_dtype)

    real_part = jnp.einsum("pj,gji->gpi", green_r, chol_r, optimize="optimal")
    imag_part = jnp.einsum("pj,gji->gpi", green_i, chol_r, optimize="optimal")
    return real_part.astype(cfg.mixed_complex_dtype) + imag_unit * imag_part.astype(
        cfg.mixed_complex_dtype
    )


def make_level_pack(
    *,
    ham_data: HamChol,
    trial_data: CisdTrial | CisdKTrial,
    level: LevelSpec,
    orb_fullchol_ctx: CisdMeasCtx | None = None,
    orb_fullchol_ham: HamChol | None = None,
    memory_mode: str = "low",
    mixed_precision: bool = True,
) -> LevelPack:
    cfg = CisdMeasCfg(
        memory_mode=memory_mode,
        mixed_real_dtype=jnp.float32 if mixed_precision else jnp.float64,
        mixed_complex_dtype=jnp.complex64 if mixed_precision else jnp.complex128,
        mixed_real_dtype_testing=jnp.float32,
        mixed_complex_dtype_testing=jnp.complex64,
    )
    if level.nvir_keep is None:
        trial_orb = trial_data
        norb_keep = None
    else:
        trial_orb = slice_trial_orbital_prefix(trial_data, level.nvir_keep)
        norb_keep = int(trial_data.nocc_full) + int(level.nvir_keep)

    if orb_fullchol_ham is None:
        ham_orb_fullchol = slice_ham_level(ham_data, norb_keep=norb_keep, nchol_keep=None)
    else:
        ham_orb_fullchol = orb_fullchol_ham

    if orb_fullchol_ctx is None:
        ctx_orb_fullchol = build_meas_ctx(ham_orb_fullchol, trial_orb, cfg=cfg)
    else:
        ctx_orb_fullchol = orb_fullchol_ctx

    if level.nchol_keep is None:
        ham_lvl = ham_orb_fullchol
        ctx_lvl = ctx_orb_fullchol
    else:
        ham_lvl = slice_ham_level(ham_orb_fullchol, norb_keep=None, nchol_keep=level.nchol_keep)
        ctx_lvl = slice_meas_ctx_chol(ctx_orb_fullchol, level.nchol_keep)

    return LevelPack(
        level=level,
        ham_data=ham_lvl,
        trial_data=trial_orb,
        meas_ctx=ctx_lvl,
        norb_keep=norb_keep,
    )


def _k_apply_realimag(
    kernel: jax.Array,
    matrix: jax.Array,
    *,
    real_dtype: DTypeLike,
    complex_dtype: DTypeLike,
) -> jax.Array:
    """Apply a real pair-space K matrix at an explicit precision."""
    applied = apply_pair_kernel(kernel.astype(real_dtype), matrix.reshape(-1))
    return applied.astype(complex_dtype).reshape(matrix.shape)


def _k_quadratic_batched_realimag(
    kernel: jax.Array,
    matrices: jax.Array,
    *,
    real_dtype: DTypeLike,
    complex_dtype: DTypeLike,
) -> jax.Array:
    """Sum ``x_g.T @ K @ x_g`` over a batch of pair-space matrices."""
    vectors = matrices.reshape(matrices.shape[0], kernel.shape[0])
    applied = apply_pair_kernel(kernel.astype(real_dtype), vectors).astype(complex_dtype)
    return jnp.sum(vectors.astype(complex_dtype) * applied, dtype=complex_dtype)


def _apply_doubles(trial, green_occ, cfg, *, low_memory=False):
    if isinstance(trial, CisdKTrial):
        return _k_apply_realimag(
            trial.k,
            green_occ,
            real_dtype=cfg.mixed_real_dtype,
            complex_dtype=cfg.mixed_complex_dtype,
        )
    apply = _force_bias_ci2g_low if low_memory else _force_bias_ci2g_high_realimag
    direct, exchange = apply(trial.ci2, green_occ, cfg)
    return 2 * direct - exchange


def force_bias_kernel_rw_rh_high(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: CisdMeasCtx,
    trial_data: CisdTrial | CisdKTrial,
) -> jax.Array:
    """Restricted CISD force bias."""
    green = _greens_restricted(walker, trial_data.nocc_full)
    green_act, green_occ, greenp = _active_green_blocks(green, trial_data)

    lg = jnp.einsum("gpj,pj->g", meas_ctx.rot_chol, green, optimize="optimal")
    ci1g = jnp.einsum("pt,pt->", trial_data.ci1, green_occ, optimize="optimal")
    ci1gp = jnp.einsum("pt,it->pi", trial_data.ci1, greenp, optimize="optimal")
    gci1gp = jnp.einsum("pj,pi->ij", green_act, ci1gp, optimize="optimal")

    kg = _apply_doubles(trial_data, green_occ, meas_ctx.cfg)
    gkg = jnp.einsum("qu,qu->", kg, green_occ, optimize="optimal")
    overlap = 1.0 + 2.0 * ci1g + gkg

    cisd_green = -2.0 * (greenp @ kg.T) @ green_act
    correction = _force_bias_chol_contract_high_realimag(
        ham_data.chol,
        cisd_green - 2.0 * gci1gp,
        meas_ctx.cfg,
    )
    return (2.0 * lg + 4.0 * ci1g * lg + 2.0 * lg * gkg + correction) / overlap


# Historical names for the high-memory contraction.
force_bias_kernel_rw_rh_high_complex = force_bias_kernel_rw_rh_high
force_bias_kernel_rw_rh_high_realimag = force_bias_kernel_rw_rh_high


def force_bias_kernel_rw_rh_low(
    walker: jax.Array, ham_data: HamChol, meas_ctx: CisdMeasCtx, trial_data: CisdTrial | CisdKTrial
) -> jax.Array:
    ci1 = trial_data.ci1
    nocc_full = trial_data.nocc_full

    green = _greens_restricted(walker, nocc_full)
    green_act = green[trial_data.occ_act_slice, :]
    green_occ = green[trial_data.occ_act_slice, trial_data.vir_act_slice]
    green_act_t = green_act.astype(meas_ctx.cfg.mixed_complex_dtype)

    lg = jnp.einsum("gpj,pj->g", meas_ctx.rot_chol, green, optimize="optimal")
    ci1g = jnp.einsum("pt,pt->", ci1, green_occ, optimize="optimal")
    ci1gp = _ci1gp_low(ci1, green, trial_data, meas_ctx.cfg)

    ci2g = 2.0 * _apply_doubles(trial_data, green_occ, meas_ctx.cfg, low_memory=True)
    gci2g = jnp.einsum("qu,qu->", ci2g, green_occ, optimize="optimal")
    overlap = 1.0 + 2.0 * ci1g + 0.5 * gci2g

    fb_left = -_greenp_times_ci2g_t_low(ci2g, green, trial_data, meas_ctx.cfg) - 2.0 * ci1gp.T
    fb_corr_mat = fb_left @ green_act_t
    fb_corr = _force_bias_chol_contract_low(ham_data.chol, fb_corr_mat, meas_ctx.cfg)

    fb_0 = 2.0 * lg
    fb_1_1 = 4.0 * ci1g * lg
    fb_2_1 = lg * gci2g
    return (fb_0 + fb_1_1 + fb_2_1 + fb_corr) / overlap


def force_bias_kernel_rw_rh(
    walker: jax.Array, ham_data: HamChol, meas_ctx: CisdMeasCtx, trial_data: CisdTrial | CisdKTrial
) -> jax.Array:
    if meas_ctx.cfg.memory_mode == "low":
        return force_bias_kernel_rw_rh_low(walker, ham_data, meas_ctx, trial_data)
    return force_bias_kernel_rw_rh_high(walker, ham_data, meas_ctx, trial_data)


def energy_kernel_rw_rh(
    walker: jax.Array,
    ham_data: HamChol,
    meas_ctx: CisdMeasCtx,
    trial_data: CisdTrial | CisdKTrial,
) -> jax.Array:
    """Deterministic local energy with dense or spin-adapted doubles."""
    ci1 = trial_data.ci1
    green = _greens_restricted(walker, trial_data.nocc_full)
    green_act, green_occ, greenp = _active_green_blocks(green, trial_data)

    h1 = ham_data.h1

    hg = jnp.einsum("pj,pj->", h1[: trial_data.nocc_full, :], green, optimize="optimal")
    e1_0 = 2.0 * hg

    ci1g = jnp.einsum("pt,pt->", ci1, green_occ, optimize="optimal")
    ci1_green = (greenp @ ci1.T) @ green_act
    e1_1 = 4.0 * ci1g * hg - 2.0 * jnp.einsum("ij,ij->", h1, ci1_green, optimize="optimal")

    kg = _apply_doubles(trial_data, green_occ, meas_ctx.cfg)
    ci2_green = (greenp @ kg.T) @ green_act
    gkg = jnp.einsum("qu,qu->", kg, green_occ, optimize="optimal")
    e1_2 = 2.0 * hg * gkg - 2.0 * jnp.einsum("ij,ij->", h1, ci2_green, optimize="optimal")
    e1 = e1_0 + e1_1 + e1_2

    ci1g1 = ci1 @ green[:, trial_data.vir_act_slice].T

    def two_body(chol, rot_chol, lci1):
        lg = jnp.einsum("gpj,pj->g", rot_chol, green, optimize="optimal")
        e2_0_1 = 2.0 * (lg @ lg)
        lg1 = jnp.einsum("gpj,qj->gpq", rot_chol, green, optimize="optimal")
        e2_0_2 = -jnp.sum(lg1 * jnp.swapaxes(lg1, -1, -2))
        e2_0 = e2_0_1 + e2_0_2

        e2_1_1 = 2.0 * e2_0 * ci1g
        lci1g = _force_bias_chol_contract_high_realimag(chol, ci1_green, meas_ctx.cfg)
        e2_1_2 = -2.0 * (lci1g @ lg)
        e2_1_3_1 = jnp.einsum(
            "gpq,gqa,ap->",
            lg1,
            lg1[:, :, trial_data.occ_act_slice],
            ci1g1,
            optimize="optimal",
        )
        lci1g_mat = jnp.einsum("gia,qi->gaq", lci1, green, optimize="optimal")
        e2_1_3_2 = -jnp.einsum(
            "gaq,gqa->",
            lci1g_mat,
            lg1[:, :, trial_data.occ_act_slice],
            optimize="optimal",
        )
        e2_1 = e2_1_1 + 2.0 * (e2_1_2 + e2_1_3_1 + e2_1_3_2)

        e2_2_1 = e2_0 * gkg
        lci2g = _force_bias_chol_contract_high_realimag(chol, ci2_green, meas_ctx.cfg)
        e2_2_2_1 = -(lci2g @ lg)
        lci2_green = jnp.einsum("gpi,ji->gpj", rot_chol, ci2_green, optimize="optimal")
        gl = _energy_gl_batched_realimag(green, chol, meas_ctx.cfg)
        e2_2_2_2 = 0.5 * jnp.einsum("gpi,gpi->", gl, lci2_green, optimize="optimal")

        glgp = jnp.einsum("gpi,it->gpt", gl, greenp, optimize="optimal").astype(
            meas_ctx.cfg.mixed_complex_dtype_testing
        )
        glgp = glgp[:, trial_data.occ_act_slice, :]
        cfg = meas_ctx.cfg
        if isinstance(trial_data, CisdKTrial):
            e2_2_3 = _k_quadratic_batched_realimag(
                trial_data.k,
                glgp,
                real_dtype=cfg.mixed_real_dtype_testing,
                complex_dtype=cfg.mixed_complex_dtype_testing,
            )
        else:
            dtype = (
                cfg.mixed_real_dtype if cfg.memory_mode == "low" else cfg.mixed_real_dtype_testing
            )
            direct, exchange = _energy_l2ci2_batched_realimag(glgp, trial_data.ci2.astype(dtype))
            e2_2_3 = 2 * direct.sum() - exchange.sum()

        e2_2_2 = 4.0 * (e2_2_2_1 + e2_2_2_2)
        e2_2 = e2_2_1 + e2_2_2 + e2_2_3
        return e2_0 + e2_1 + e2_2

    factors = (ham_data.chol, meas_ctx.rot_chol, meas_ctx.lci1)
    if meas_ctx.cfg.memory_mode == "low":

        def accumulate(carry, factors_i):
            return carry + two_body(*(x[None] for x in factors_i)), None

        e2, _ = lax.scan(accumulate, jnp.zeros((), dtype=jnp.result_type(e1, 1j)), factors)
    else:
        e2 = two_body(*factors)

    overlap = 1.0 + 2.0 * ci1g + gkg
    return (e1 + e2) / overlap + ham_data.h0


def rdm1_kernel_rw(
    walker: jax.Array, ham_data: HamChol, meas_ctx: CisdMeasCtx, trial_data: CisdTrial | CisdKTrial
) -> jax.Array:
    """
    Mixed estimator 1RDM for CISD trial with restricted walker.

    gamma = G^0 - (ci1_green + ci2_green) / Omega

    Returns (2, norb, norb): [alpha, beta] (identical for restricted).
    """
    ci1 = trial_data.ci1
    nocc_full = trial_data.nocc_full
    norb = trial_data.norb

    green = _greens_restricted(walker, nocc_full)  # (nocc_full, norb_full)
    green_act, green_occ, greenp = _active_green_blocks(green, trial_data)

    # HF Green's function: G^0[:, :nocc_full] = green.T, G^0[:, nocc_full:] = 0
    g0 = jnp.zeros((norb, norb), dtype=green.dtype)
    g0 = g0.at[:, :nocc_full].set(green.T)

    # overlap components
    ci1g = jnp.einsum("pt,pt->", ci1, green_occ, optimize="optimal")

    # singles correction
    ci1_green = (greenp @ ci1.T) @ green_act  # (norb, norb)

    # doubles correction
    ci2g = _apply_doubles(trial_data, green_occ, meas_ctx.cfg)
    ci2_green = (greenp @ ci2g.T) @ green_act
    gci2g = jnp.einsum("qu,qu->", ci2g, green_occ, optimize="optimal")

    overlap = 1.0 + 2.0 * ci1g + gci2g
    gamma = g0 - (ci1_green + ci2_green) / overlap

    return jnp.stack([gamma, gamma], axis=0)


def _make_cisd_meas_ops(sys, memory_mode, mixed_precision, testing, overlap) -> MeasOps:
    if sys.walker_kind.lower() != "restricted":
        raise ValueError(
            f"CISD MeasOps currently supports only restricted walkers, got: {sys.walker_kind}"
        )

    cfg = CisdMeasCfg(
        memory_mode=memory_mode,
        mixed_real_dtype=jnp.float32 if mixed_precision else jnp.float64,
        mixed_complex_dtype=jnp.complex64 if mixed_precision else jnp.complex128,
        mixed_real_dtype_testing=jnp.float64 if testing else jnp.float32,
        mixed_complex_dtype_testing=jnp.complex128 if testing else jnp.complex64,
    )

    force_bias_kernel = (
        force_bias_kernel_rw_rh_high if memory_mode == "low" else force_bias_kernel_rw_rh
    )
    meas_ops = MeasOps(
        overlap=overlap,
        build_meas_ctx=lambda ham_data, trial_data: build_meas_ctx(ham_data, trial_data, cfg),
        kernels={k_force_bias: force_bias_kernel, k_energy: energy_kernel_rw_rh},
        observables={o_rdm1: rdm1_kernel_rw},
    )
    object.__setattr__(meas_ops, _CISD_MEAS_CFG_ATTR, cfg)
    return meas_ops


def make_cisd_meas_ops(
    sys: System, memory_mode: str = "high", mixed_precision: bool = True, testing: bool = False
) -> MeasOps:
    return _make_cisd_meas_ops(sys, memory_mode, mixed_precision, testing, cisd_overlap_r)


def make_cisd_k_meas_ops(
    sys: System, memory_mode: str = "high", mixed_precision: bool = True, testing: bool = False
) -> MeasOps:
    # setup recognizes this overlap when only the measurement operations are supplied.
    return _make_cisd_meas_ops(sys, memory_mode, mixed_precision, testing, k_overlap_r)


# Low-level K measurements historically defaulted to the high-memory context.
CisdKMeasCtx = CisdMeasCtx
get_cisd_k_meas_cfg = get_cisd_meas_cfg


def build_k_meas_ctx(ham_data, trial_data, cfg=CisdMeasCfg(memory_mode="high")):
    return build_meas_ctx(ham_data, trial_data, cfg)
