from __future__ import annotations

from typing import Literal
from trot import config

config.configure_once()

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trot.core.ops import k_energy, k_force_bias
from trot.meas.ptccsd import build_meas_ctx as build_pt2_dense_ctx
from trot.meas.ptccsd import combine_first_order_energy
from trot.meas.ptccsd import energy_kernel_rw_rh as pt2_dense_components
from trot.meas.ptccsd import project_first_order_energy_terms
from trot.meas.ptccsd_modes import (
    _components_pt_thouless_rw_rh_full,
    _force_bias_pt_thouless_rw_rh_full,
    _ptccsd_thouless_mode_chol_index_sum_for_walkers,
    _ptccsd_thouless_mode_chol_index_terms,
    _ptccsd_thouless_mode_chol_pair_terms,
    _ptccsd_thouless_mode_chol_terms,
    _ptccsd_thouless_mode_energy_common,
    PtccsdModePairSamplingCfg,
    build_ptccsd_thouless_mode_meas_ctx,
    components_pt_thouless_rw_rh,
    energy_pt_thouless_rw_rh as pt_thouless_mode_energy,
    force_bias_pt_thouless_rw_rh as pt_thouless_mode_force_bias,
    make_ptccsd_thouless_mode_estimator_ops,
    make_ptccsd_thouless_mode_meas_ops,
    pair_sampled_ptccsd_block_components,
)
from trot.trial.ptccsd import PtccsdTrial
from trot.trial.ptccsd_modes import (
    PtccsdThoulessModeTrial,
    decompose_t2_modes,
    overlap_ptccsd_thouless_r as pt_thouless_mode_overlap,
)
from tests.helpers.pt_guide_reference import exponential_overlap
from tests.helpers.pt_mode_cases import PtCases, make_restricted_case


@pytest.fixture(scope="module")
def pt_cases():
    return make_restricted_case()


def test_project_first_order_energy_terms_matches_combined_energy_change():
    components = jnp.asarray([0.23 - 0.07j, -1.8 + 0.4j, 0.31 - 0.2j], dtype=jnp.complex128)
    component_delta = jnp.asarray([0.17 + 0.11j, -0.09 + 0.05j], dtype=jnp.complex128)
    shifted = components.at[1:].add(component_delta)

    expected = combine_first_order_energy(0.6, shifted) - combine_first_order_energy(
        0.6, components
    )
    projected = project_first_order_energy_terms(components[0], component_delta)

    np.testing.assert_allclose(projected, expected, rtol=2.0e-15, atol=2.0e-15)


def test_restricted_discarded_norm_target_selects_minimum_rank(pt_cases: PtCases):
    t2 = np.asarray(pt_cases.dense.t2)
    nocc, nvir = t2.shape[:2]
    direct = t2.reshape(nocc * nvir, nocc * nvir)
    exchange = t2.transpose(0, 3, 2, 1).reshape(nocc * nvir, nocc * nvir)
    kernel = 2.0 * direct - exchange
    eigenvalues = np.sort(np.abs(np.linalg.eigvalsh(kernel)))[::-1]
    full_norm_sq = float(np.vdot(eigenvalues, eigenvalues).real)
    discarded_at_two = np.sqrt(np.sum(eigenvalues[2:] ** 2) / full_norm_sq)
    discarded_at_three = np.sqrt(np.sum(eigenvalues[3:] ** 2) / full_norm_sq)
    target = float(0.5 * (discarded_at_two + discarded_at_three))

    natural_values, _ = decompose_t2_modes(
        t2,
        mode_threshold=None,
        discarded_norm_target=target,
    )
    extended_values, _ = decompose_t2_modes(
        t2,
        mode_threshold=None,
        discarded_norm_target=target,
        minimum_rank=4,
    )

    assert natural_values.size == 3
    assert extended_values.size == 4


@pytest.mark.parametrize("n_mode_chunks", [1, 2, 5])
def test_dense_pt2_components_and_full_rank_modes_match(pt_cases: PtCases, n_mode_chunks: int):
    case = pt_cases
    dense_ctx = build_pt2_dense_ctx(case.ham, case.dense)
    mode_ctx = build_ptccsd_thouless_mode_meas_ctx(
        case.ham, case.mode_thouless, n_mode_chunks=n_mode_chunks
    )

    dense_components = jax.vmap(pt2_dense_components, in_axes=(0, None, None, None))(
        case.walkers, case.ham, dense_ctx, case.dense
    )
    mode_components = jax.vmap(
        components_pt_thouless_rw_rh,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, mode_ctx, case.mode_thouless)
    np.testing.assert_allclose(mode_components, dense_components, rtol=3.0e-10, atol=3.0e-10)

    weights = jnp.asarray([0.7, 1.2, 0.9, 1.4])
    dense_avg = jnp.sum(weights[:, None] * dense_components, axis=0) / jnp.sum(weights)
    mode_avg = jnp.sum(weights[:, None] * mode_components, axis=0) / jnp.sum(weights)

    def combine(components):
        theta, electronic_0, h_t = components
        return case.ham.h0 + electronic_0 + h_t - theta * electronic_0

    np.testing.assert_allclose(combine(mode_avg), combine(dense_avg), rtol=3.0e-10, atol=3.0e-10)


@pytest.mark.parametrize("memory_mode", ["high", "low"])
@pytest.mark.parametrize("n_mode_chunks", [1, 2, 5])
def test_half_green_thouless_kernels_match_full_green_oracle(
    pt_cases: PtCases,
    n_mode_chunks: int,
    memory_mode: Literal["high", "low"],
):
    case = pt_cases
    ctx = build_ptccsd_thouless_mode_meas_ctx(
        case.ham,
        case.mode_thouless,
        n_mode_chunks=n_mode_chunks,
        memory_mode=memory_mode,
    )

    full_force_bias = jax.vmap(
        _force_bias_pt_thouless_rw_rh_full,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, ctx, case.mode_thouless)
    half_force_bias = jax.vmap(
        pt_thouless_mode_force_bias,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, ctx, case.mode_thouless)
    np.testing.assert_allclose(half_force_bias, full_force_bias, rtol=3.0e-10, atol=3.0e-10)

    full_components = jax.vmap(
        _components_pt_thouless_rw_rh_full,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, ctx, case.mode_thouless)
    half_components = jax.vmap(
        components_pt_thouless_rw_rh,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, ctx, case.mode_thouless)
    np.testing.assert_allclose(half_components, full_components, rtol=3.0e-10, atol=3.0e-10)

    half_energy = jax.vmap(
        pt_thouless_mode_energy,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, ctx, case.mode_thouless)
    full_energy = (
        case.ham.h0
        + full_components[:, 1]
        + full_components[:, 2]
        - full_components[:, 0] * full_components[:, 1]
    )
    np.testing.assert_allclose(half_energy, full_energy, rtol=3.0e-10, atol=3.0e-10)


@pytest.mark.parametrize("memory_mode", ["high", "low"])
def test_half_green_thouless_kernels_match_full_oracle_in_complex_gauge(
    pt_cases: PtCases,
    memory_mode: Literal["high", "low"],
):
    """Exercise the identities without assuming the occupied block of C is I."""

    case = pt_cases
    occupied_gauge = jnp.asarray([[1.1 + 0.2j, -0.1 + 0.05j], [0.08 - 0.04j, 0.9 - 0.15j]])
    trial = PtccsdThoulessModeTrial(
        mo_t=case.mode_thouless.mo_t @ occupied_gauge,
        eigenvalues=case.mode_thouless.eigenvalues,
        modes=case.mode_thouless.modes,
    )
    ctx = build_ptccsd_thouless_mode_meas_ctx(
        case.ham,
        trial,
        n_mode_chunks=2,
        memory_mode=memory_mode,
    )

    full_force_bias = jax.vmap(
        _force_bias_pt_thouless_rw_rh_full,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, ctx, trial)
    half_force_bias = jax.vmap(
        pt_thouless_mode_force_bias,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, ctx, trial)
    np.testing.assert_allclose(half_force_bias, full_force_bias, rtol=3.0e-10, atol=3.0e-10)

    full_components = jax.vmap(
        _components_pt_thouless_rw_rh_full,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, ctx, trial)
    half_components = jax.vmap(
        components_pt_thouless_rw_rh,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, ctx, trial)
    np.testing.assert_allclose(half_components, full_components, rtol=3.0e-10, atol=3.0e-10)

    dense_trial = PtccsdTrial(
        mo_t=trial.mo_t,
        t2=case.dense.t2,
    )
    full_overlap = jax.vmap(exponential_overlap, in_axes=(0, None))(
        case.walkers,
        dense_trial,
    )
    half_overlap = jax.vmap(pt_thouless_mode_overlap, in_axes=(0, None))(
        case.walkers,
        trial,
    )
    np.testing.assert_allclose(half_overlap, full_overlap, rtol=3.0e-10, atol=3.0e-10)


@pytest.mark.parametrize("memory_mode", ["high", "low"])
@pytest.mark.parametrize("mixed_precision", [False, True])
def test_thouless_connected_residual_decomposition_matches_components(
    pt_cases: PtCases,
    memory_mode: Literal["high", "low"],
    mixed_precision: bool,
):
    case = pt_cases
    ops = make_ptccsd_thouless_mode_meas_ops(
        case.sys,
        n_mode_chunks=2,
        memory_mode=memory_mode,
        mixed_precision=mixed_precision,
    )
    ctx = ops.build_meas_ctx(case.ham, case.mode_thouless)
    full_precision_ctx = build_ptccsd_thouless_mode_meas_ctx(
        case.ham,
        case.mode_thouless,
        n_mode_chunks=2,
        memory_mode=memory_mode,
    )

    def reconstruct(walker):
        common = _ptccsd_thouless_mode_energy_common(
            walker,
            case.ham,
            ctx,
            case.mode_thouless,
        )
        chol_components = _ptccsd_thouless_mode_chol_terms(
            common,
            case.ham.chol,
            ctx.rot_chol,
            ctx,
            case.mode_thouless,
        )
        chol_sum = jnp.sum(chol_components, axis=0)
        return jnp.stack(
            [
                common.theta,
                common.electronic_0_base + chol_sum[0],
                common.h_t_base + chol_sum[1],
            ]
        )

    reconstructed = jax.jit(jax.vmap(reconstruct))(case.walkers)
    components = jax.vmap(
        components_pt_thouless_rw_rh,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, ctx, case.mode_thouless)
    full_precision = jax.vmap(
        components_pt_thouless_rw_rh,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, full_precision_ctx, case.mode_thouless)
    full_green_oracle = jax.vmap(
        _components_pt_thouless_rw_rh_full,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, ctx, case.mode_thouless)

    algebra_tolerance = 1.0e-7 if mixed_precision else 3.0e-12
    np.testing.assert_allclose(
        reconstructed,
        components,
        rtol=algebra_tolerance,
        atol=algebra_tolerance,
    )
    tolerance = 2.0e-4 if mixed_precision else 3.0e-10
    np.testing.assert_allclose(
        reconstructed,
        full_precision,
        rtol=tolerance,
        atol=tolerance,
    )
    np.testing.assert_allclose(
        reconstructed,
        full_green_oracle,
        rtol=tolerance,
        atol=tolerance,
    )


@pytest.mark.parametrize("memory_mode", ["high", "low"])
def test_thouless_residual_index_head_and_pair_kernels_are_exact(
    pt_cases: PtCases,
    memory_mode: Literal["high", "low"],
):
    case = pt_cases
    ctx = build_ptccsd_thouless_mode_meas_ctx(
        case.ham,
        case.mode_thouless,
        n_mode_chunks=2,
        memory_mode=memory_mode,
    )
    common = jax.vmap(
        _ptccsd_thouless_mode_energy_common,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, ctx, case.mode_thouless)
    all_terms = jax.vmap(
        _ptccsd_thouless_mode_chol_terms,
        in_axes=(0, None, None, None, None),
    )(common, case.ham.chol, ctx.rot_chol, ctx, case.mode_thouless)

    head_indices = jnp.asarray([4, 1, 3], dtype=jnp.int32)
    indexed_terms = jax.jit(
        lambda common_i, indices: _ptccsd_thouless_mode_chol_index_terms(
            common_i,
            indices,
            case.ham,
            ctx,
            case.mode_thouless,
            n_chunks=2,
        )
    )(jax.tree_util.tree_map(lambda value: value[2], common), head_indices)
    np.testing.assert_allclose(
        indexed_terms,
        all_terms[2, head_indices],
        rtol=3.0e-12,
        atol=3.0e-12,
    )

    head_sum = jax.jit(
        lambda common_i: _ptccsd_thouless_mode_chol_index_sum_for_walkers(
            common_i,
            head_indices,
            case.ham,
            ctx,
            case.mode_thouless,
            n_walker_chunks=2,
            chol_batch_size=2,
        )
    )(common)
    np.testing.assert_allclose(
        head_sum,
        jnp.sum(all_terms[:, head_indices], axis=1),
        rtol=3.0e-12,
        atol=3.0e-12,
    )

    empty_head = _ptccsd_thouless_mode_chol_index_sum_for_walkers(
        common,
        jnp.asarray([], dtype=jnp.int32),
        case.ham,
        ctx,
        case.mode_thouless,
        n_walker_chunks=2,
        chol_batch_size=2,
    )
    expected_empty = jnp.stack(
        (
            jnp.zeros_like(common.electronic_0_base),
            jnp.zeros_like(common.h_t_base),
        ),
        axis=-1,
    )
    np.testing.assert_array_equal(empty_head, expected_empty)

    sample_walker = jnp.asarray([3, 0, 2, 1, 3], dtype=jnp.int32)
    sample_chol = jnp.asarray([4, 0, 2, 1, 3], dtype=jnp.int32)
    pair_terms = jax.jit(
        lambda common_i, walker_i, chol_i: _ptccsd_thouless_mode_chol_pair_terms(
            common_i,
            walker_i,
            chol_i,
            case.ham,
            ctx,
            case.mode_thouless,
            n_chunks=2,
        )
    )(common, sample_walker, sample_chol)
    np.testing.assert_allclose(
        pair_terms,
        all_terms[sample_walker, sample_chol],
        rtol=3.0e-12,
        atol=3.0e-12,
    )


def test_ptccsd_sampled_tail_is_unbiased_for_complex_block_numerator(
    pt_cases: PtCases,
):
    case = pt_cases
    sampling = PtccsdModePairSamplingCfg(
        chol_head_size=1,
        pair_sample_size=16384,
        head_chol_batch_size=1,
        tail_probability_uniform_mix=0.05,
        track_half_sample_diagnostic=True,
    )
    ops = make_ptccsd_thouless_mode_estimator_ops(
        case.sys,
        n_mode_chunks=2,
        mixed_precision=False,
        component_sampling=sampling,
    )
    ctx = ops.build_estimator_ctx(case.ham, case.mode_thouless)
    candidate_weights = jnp.asarray(
        [1.0 + 0.5j, -0.35 + 0.8j, 0.9 - 0.4j, 0.6 + 0.2j],
        dtype=jnp.complex128,
    )
    common = jax.vmap(
        _ptccsd_thouless_mode_energy_common,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, ctx, case.mode_thouless)
    all_terms = jax.vmap(
        _ptccsd_thouless_mode_chol_terms,
        in_axes=(0, None, None, None, None),
    )(common, case.ham.chol, ctx.rot_chol, ctx, case.mode_thouless)
    exact_components = jax.vmap(
        components_pt_thouless_rw_rh,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, ctx, case.mode_thouless)
    exact_numerator = jnp.sum(candidate_weights[:, None] * exact_components, axis=0)

    rng_key = jax.random.PRNGKey(1213)
    result = jax.jit(pair_sampled_ptccsd_block_components, static_argnums=3)(
        case.walkers,
        candidate_weights,
        rng_key,
        2,
        case.ham,
        ctx,
        case.mode_thouless,
    )

    walker_prob = jnp.abs(candidate_weights) / jnp.sum(jnp.abs(candidate_weights))
    tail_terms = all_terms[:, ctx.chol_tail_indices]
    importance_values = (
        candidate_weights[:, None, None]
        * tail_terms
        / (walker_prob[:, None, None] * ctx.chol_tail_prob[None, :, None])
    )
    joint_prob = walker_prob[:, None] * ctx.chol_tail_prob[None, :]
    tail_mean = jnp.sum(joint_prob[:, :, None] * importance_values, axis=(0, 1))
    exact_tail_numerator = jnp.sum(
        candidate_weights[:, None, None] * tail_terms,
        axis=(0, 1),
    )
    real_variance = jnp.sum(
        joint_prob[:, :, None] * (jnp.real(importance_values) - jnp.real(tail_mean)) ** 2,
        axis=(0, 1),
    )
    imag_variance = jnp.sum(
        joint_prob[:, :, None] * (jnp.imag(importance_values) - jnp.imag(tail_mean)) ** 2,
        axis=(0, 1),
    )
    key_walker, key_chol = jax.random.split(rng_key)
    sample_walker = jax.random.choice(
        key_walker,
        case.walkers.shape[0],
        shape=(sampling.pair_sample_size,),
        replace=True,
        p=walker_prob,
    )
    sample_chol_rel = jax.random.choice(
        key_chol,
        ctx.chol_tail_indices.shape[0],
        shape=(sampling.pair_sample_size,),
        replace=True,
        p=ctx.chol_tail_prob,
    )
    sampled_importance = importance_values[sample_walker, sample_chol_rel]
    first_size = sampling.pair_sample_size // 2
    second_size = sampling.pair_sample_size - first_size
    scale = jnp.sqrt(first_size * second_size) / sampling.pair_sample_size
    half_difference = scale * (
        jnp.mean(sampled_importance[:first_size], axis=0)
        - jnp.mean(sampled_importance[first_size:], axis=0)
    )
    normalized_difference = half_difference / result.weight
    theta_mean = result.numerator[0] / result.weight
    expected_noise = normalized_difference[1] + (1.0 - theta_mean) * normalized_difference[0]
    real_tolerance = 8.0 * jnp.sqrt(real_variance / sampling.pair_sample_size) + 1.0e-10
    imag_tolerance = 8.0 * jnp.sqrt(imag_variance / sampling.pair_sample_size) + 1.0e-10

    np.testing.assert_allclose(result.weight, jnp.sum(candidate_weights), atol=2.0e-12)
    np.testing.assert_allclose(result.numerator[0], exact_numerator[0], atol=3.0e-12)
    np.testing.assert_allclose(tail_mean, exact_tail_numerator, atol=3.0e-12)
    assert bool(
        jnp.all(jnp.abs(jnp.real(result.numerator[1:] - exact_numerator[1:])) < real_tolerance)
    )
    assert bool(
        jnp.all(jnp.abs(jnp.imag(result.numerator[1:] - exact_numerator[1:])) < imag_tolerance)
    )
    np.testing.assert_allclose(
        result.diagnostics["pt_component_sampling_noise_real"],
        jnp.real(expected_noise),
        rtol=3.0e-12,
        atol=3.0e-12,
    )
    np.testing.assert_allclose(
        result.diagnostics["pt_component_sampling_noise_imag"],
        jnp.imag(expected_noise),
        rtol=3.0e-12,
        atol=3.0e-12,
    )


def test_ptccsd_head_rms_uses_real_phase_projected_walker_scores(pt_cases: PtCases):
    case = pt_cases
    sampling = PtccsdModePairSamplingCfg(
        chol_head_size=2,
        pair_sample_size=32,
        head_chol_batch_size=1,
        walker_guide_policy="head_rms",
        walker_guide_weight_mix=0.2,
    )
    ops = make_ptccsd_thouless_mode_estimator_ops(
        case.sys,
        n_mode_chunks=2,
        mixed_precision=False,
        component_sampling=sampling,
    )
    ctx = ops.build_estimator_ctx(case.ham, case.mode_thouless)
    candidate_weights = jnp.asarray(
        [1.0 + 0.6j, -0.4 + 0.7j, 1.2 - 0.3j, 0.5 + 0.1j],
        dtype=jnp.complex128,
    )
    common = jax.vmap(
        _ptccsd_thouless_mode_energy_common,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, ctx, case.mode_thouless)
    all_terms = jax.vmap(
        _ptccsd_thouless_mode_chol_terms,
        in_axes=(0, None, None, None, None),
    )(common, case.ham.chol, ctx.rot_chol, ctx, case.mode_thouless)
    normalized_weights = candidate_weights / jnp.sum(candidate_weights)
    theta_reference = jnp.sum(normalized_weights * common.theta)
    effective_head = (
        all_terms[:, ctx.chol_head_indices, 1]
        + (1.0 - theta_reference) * all_terms[:, ctx.chol_head_indices, 0]
    )
    projected_head = jnp.real(normalized_weights[:, None] * effective_head)
    head_scores = jnp.sqrt(jnp.sum(projected_head**2, axis=1))
    abs_prob = jnp.abs(candidate_weights) / jnp.sum(jnp.abs(candidate_weights))
    guided_prob = head_scores / jnp.sum(head_scores)
    expected_prob = 0.2 * abs_prob + 0.8 * guided_prob
    expected_ess = 1.0 / jnp.sum(expected_prob**2)

    result = jax.jit(pair_sampled_ptccsd_block_components, static_argnums=3)(
        case.walkers,
        candidate_weights,
        jax.random.PRNGKey(1223),
        2,
        case.ham,
        ctx,
        case.mode_thouless,
    )
    np.testing.assert_allclose(
        result.diagnostics["pt_walker_proposal_ess"],
        expected_ess,
        rtol=3.0e-12,
        atol=3.0e-12,
    )


def test_mode_meas_factories_expose_guide_kernels(pt_cases: PtCases):
    thouless_ops = make_ptccsd_thouless_mode_meas_ops(pt_cases.sys)
    assert thouless_ops.has_kernel(k_force_bias) and thouless_ops.has_kernel(k_energy)
    assert thouless_ops.build_meas_ctx(pt_cases.ham, pt_cases.mode_thouless).memory_mode == "high"


@pytest.mark.parametrize("memory_mode", ["high", "low"])
def test_ptccsd_thouless_mixed_precision_matches_cisd_accuracy_policy(
    pt_cases: PtCases,
    memory_mode: Literal["high", "low"],
):
    case = pt_cases
    mixed_trial = PtccsdThoulessModeTrial(
        mo_t=case.mode_thouless.mo_t,
        eigenvalues=case.mode_thouless.eigenvalues,
        modes=case.mode_thouless.modes.astype(jnp.float32),
    )
    full_ctx = build_ptccsd_thouless_mode_meas_ctx(
        case.ham,
        case.mode_thouless,
        n_mode_chunks=2,
        memory_mode=memory_mode,
    )
    mixed_ops = make_ptccsd_thouless_mode_meas_ops(
        case.sys,
        n_mode_chunks=2,
        memory_mode=memory_mode,
    )
    mixed_ctx = mixed_ops.build_meas_ctx(case.ham, mixed_trial)

    assert mixed_ctx.cfg.mixed_real_dtype == jnp.float32
    assert mixed_ctx.cfg.mixed_complex_dtype == jnp.complex64

    full_fb = jax.vmap(
        pt_thouless_mode_force_bias,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, full_ctx, case.mode_thouless)
    mixed_fb = jax.vmap(
        pt_thouless_mode_force_bias,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, mixed_ctx, mixed_trial)
    full_components = jax.vmap(
        components_pt_thouless_rw_rh,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, full_ctx, case.mode_thouless)
    mixed_components = jax.vmap(
        components_pt_thouless_rw_rh,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, mixed_ctx, mixed_trial)
    full_energy = jax.vmap(
        pt_thouless_mode_energy,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, full_ctx, case.mode_thouless)
    mixed_energy = jax.vmap(
        pt_thouless_mode_energy,
        in_axes=(0, None, None, None),
    )(case.walkers, case.ham, mixed_ctx, mixed_trial)

    fb_error = float(jnp.linalg.norm(mixed_fb - full_fb) / jnp.linalg.norm(full_fb))
    component_error = float(jnp.max(jnp.abs(mixed_components - full_components)))
    energy_error = float(jnp.max(jnp.abs(mixed_energy - full_energy)))
    assert fb_error < 2.0e-5
    assert component_error < 2.0e-4
    assert energy_error < 2.0e-4
