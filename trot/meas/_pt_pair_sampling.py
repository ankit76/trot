"""Walker–Cholesky pair sampling and calibration for projected PT components."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import tree_util

from .. import walkers as wk
from ..core.ops import (
    BlockComponentEstimate,
    BlockComponentRetuneResult,
    d_pt_component_sampling_noise_imag,
    d_pt_component_sampling_noise_real,
    d_pt_estimator_phase_coherence,
    d_pt_walker_proposal_ess,
)
from .cisd_modes import CisdModePopulationStats, select_cisd_mode_pair_sampling
from .pair_sampling import local_cholesky_component_head, local_cholesky_tail
from .ptccsd import combine_first_order_energy, project_first_order_energy_terms


@dataclass(frozen=True)
class PairSamplingCfg:
    """Fixed walker--Cholesky sampling policy for the PT component numerator."""

    chol_head_size: int
    pair_sample_size: int
    rank_head_by_guide: bool = False
    guide_chol_batch_size: int = 16
    head_chol_batch_size: int = 0
    tail_probability_uniform_mix: float = 0.0
    track_half_sample_diagnostic: bool = False
    walker_guide_policy: Literal["abs_weight", "head_rms"] = "abs_weight"
    walker_guide_weight_mix: float = 0.1

    def __post_init__(self) -> None:
        if self.chol_head_size < 0:
            raise ValueError("chol_head_size must be nonnegative.")
        if self.pair_sample_size <= 0:
            raise ValueError("pair_sample_size must be positive.")
        if self.guide_chol_batch_size <= 0:
            raise ValueError("guide_chol_batch_size must be positive.")
        if self.head_chol_batch_size < 0:
            raise ValueError("head_chol_batch_size must be nonnegative.")
        if not 0.0 <= self.tail_probability_uniform_mix <= 1.0:
            raise ValueError("tail_probability_uniform_mix must lie in [0, 1].")
        if self.walker_guide_policy not in ("abs_weight", "head_rms"):
            raise ValueError("walker_guide_policy must be 'abs_weight' or 'head_rms'.")
        if not 0.0 < self.walker_guide_weight_mix <= 1.0:
            raise ValueError("walker_guide_weight_mix must lie in (0, 1].")
        if self.track_half_sample_diagnostic and self.pair_sample_size < 2:
            raise ValueError(
                "track_half_sample_diagnostic requires pair_sample_size to be at least two."
            )


def configure_pair_sampling(meas_ctx, sampling, guide_scores, *, n_chol):
    """Attach an exact head and strictly positive fixed tail proposal."""

    if meas_ctx.model_sampling is not None:
        raise ValueError(
            "Local Cholesky sampling requires a frozen guide; rebuild the context to reconfigure."
        )
    scores = jnp.asarray(guide_scores, dtype=jnp.float64)
    if scores.shape != (n_chol,):
        raise ValueError(f"guide_scores must have shape {(n_chol,)}, got {scores.shape}.")
    if sampling.chol_head_size > n_chol:
        raise ValueError(
            f"chol_head_size must not exceed the number of Cholesky vectors ({n_chol})."
        )

    if sampling.rank_head_by_guide:
        order = jnp.argsort(-scores)
    else:
        order = jnp.arange(n_chol, dtype=jnp.int32)
    head_indices = jnp.sort(order[: sampling.chol_head_size]).astype(jnp.int32)
    tail_indices = jnp.sort(order[sampling.chol_head_size :]).astype(jnp.int32)
    if int(tail_indices.shape[0]) == 0:
        tail_prob = jnp.empty((0,), dtype=jnp.float64)
    else:
        tail_scores = jnp.maximum(scores[tail_indices], 1.0e-300)
        tail_prob = tail_scores / jnp.sum(tail_scores, dtype=jnp.float64)
        uniform_mix = sampling.tail_probability_uniform_mix
        if uniform_mix > 0.0:
            uniform_prob = jnp.full_like(tail_prob, 1.0 / tail_prob.shape[0])
            tail_prob = (1.0 - uniform_mix) * tail_prob + uniform_mix * uniform_prob
    return replace(
        meas_ctx,
        reference_chol_scores=scores,
        chol_head_indices=head_indices,
        chol_tail_indices=tail_indices,
        chol_tail_prob=tail_prob,
        component_sampling=sampling,
    )


def head_moments(
    common,
    chol_indices,
    ham_data,
    meas_ctx,
    trial_data,
    *,
    terms_fn,
    n_walker_chunks,
    chol_batch_size,
    theta_reference,
    compute_projection_moments,
):
    """Sum the exact head in batches, optionally accumulating its projection moments.

    terms_fn returns (n_walkers, n_indices, 2) for the two Cholesky-resolved components.
    """

    head_size = int(chol_indices.shape[0])
    zero_total = jnp.stack(
        (
            jnp.zeros_like(common.electronic_0_base),
            jnp.zeros_like(common.h_t_base),
        ),
        axis=-1,
    )
    zero_real = jnp.zeros_like(jnp.real(common.h_t_base), dtype=jnp.float64)
    if head_size == 0:
        return zero_total, zero_real, zero_real, zero_real

    batch_size = head_size if chol_batch_size <= 0 else min(chol_batch_size, head_size)
    n_batches = math.ceil(head_size / batch_size)
    padded_size = n_batches * batch_size
    padded_indices = jnp.pad(chol_indices, (0, padded_size - head_size)).reshape(
        n_batches, batch_size
    )
    valid = (jnp.arange(padded_size) < head_size).reshape(n_batches, batch_size)

    def scan_batch(carry, xs):
        total, real_sq, imag_sq, real_imag = carry
        indices_i, valid_i = xs
        terms_i = terms_fn(
            common, indices_i, ham_data, meas_ctx, trial_data, n_chunks=n_walker_chunks
        )
        terms_i = jnp.where(valid_i[None, :, None], terms_i, 0.0)
        total = total + jnp.sum(terms_i, axis=1)
        if compute_projection_moments:
            effective_i = project_first_order_energy_terms(theta_reference, terms_i)
            terms_real = jnp.real(effective_i).astype(jnp.float64)
            terms_imag = jnp.imag(effective_i).astype(jnp.float64)
            real_sq = real_sq + jnp.sum(terms_real**2, axis=1, dtype=jnp.float64)
            imag_sq = imag_sq + jnp.sum(terms_imag**2, axis=1, dtype=jnp.float64)
            real_imag = real_imag + jnp.sum(
                terms_real * terms_imag,
                axis=1,
                dtype=jnp.float64,
            )
        return (total, real_sq, imag_sq, real_imag), None

    moments, _ = jax.lax.scan(
        scan_batch,
        (zero_total, zero_real, zero_real, zero_real),
        (padded_indices, valid),
    )
    return moments


def _walker_proposal(
    estimator_weights,
    estimator_weight,
    valid,
    head_real_sq,
    head_imag_sq,
    head_real_imag,
    sampling,
):
    """Mix absolute walker weights with the real projected head score if requested."""
    abs_weights = jnp.abs(estimator_weights).astype(jnp.float64)
    abs_weight_sum = jnp.sum(abs_weights, dtype=jnp.float64)
    abs_weight_sum_safe = jnp.where(abs_weight_sum == 0.0, 1.0, abs_weight_sum)
    abs_weight_prob = abs_weights / abs_weight_sum_safe
    abs_weight_prob = jnp.where(
        abs_weight_sum == 0.0,
        jnp.full_like(abs_weight_prob, 1.0 / estimator_weights.shape[0]),
        abs_weight_prob,
    )
    if sampling.walker_guide_policy != "head_rms":
        return abs_weight_prob, abs_weight_sum

    estimator_weight_safe = jnp.where(estimator_weight == 0.0, 1.0, estimator_weight)
    normalized_weights = estimator_weights / estimator_weight_safe
    normalized_real = jnp.real(normalized_weights).astype(jnp.float64)
    normalized_imag = jnp.imag(normalized_weights).astype(jnp.float64)
    projected_head_sq = (
        normalized_real**2 * head_real_sq
        + normalized_imag**2 * head_imag_sq
        - 2.0 * normalized_real * normalized_imag * head_real_imag
    )
    head_scores = jnp.sqrt(jnp.maximum(projected_head_sq, 0.0))
    head_scores = jnp.where(
        valid & (estimator_weight != 0.0) & jnp.isfinite(head_scores),
        head_scores,
        0.0,
    )
    head_score_sum = jnp.sum(head_scores, dtype=jnp.float64)
    head_score_sum_safe = jnp.where(head_score_sum == 0.0, 1.0, head_score_sum)
    guided_prob = head_scores / head_score_sum_safe
    guided_prob = jnp.where(
        head_score_sum == 0.0,
        abs_weight_prob,
        guided_prob,
    )
    weight_mix = sampling.walker_guide_weight_mix
    walker_prob = weight_mix * abs_weight_prob + (1.0 - weight_mix) * guided_prob
    return walker_prob, abs_weight_sum


def sample_block_components(
    walkers,
    candidate_weights,
    rng_key,
    n_chunks,
    ham_data,
    meas_ctx,
    trial_data,
    *,
    common_fn,
    terms_fn,
    pair_fn,
    context_specs_fn,
) -> BlockComponentEstimate:
    """Estimate the block PT component numerator with an exact denominator.

    ``theta`` and both one-body bases remain exact. The Cholesky head and tail
    contribute jointly to the unnormalized ``electronic_0`` and ``h_t``
    numerators. Spin-specific kernels supply the walker intermediates and
    evaluate either a batch of Cholesky indices or individually drawn pairs.
    """

    sampling = meas_ctx.component_sampling
    if sampling is None:
        raise ValueError("PT block component sampling requires a component sampling config.")
    n_walkers = int(walkers.shape[0])
    if candidate_weights.shape != (n_walkers,):
        raise ValueError(
            f"candidate_weights must have shape {(n_walkers,)}, got " f"{candidate_weights.shape}."
        )

    common = wk.vmap_chunked(
        common_fn,
        n_chunks=n_chunks,
        in_axes=(0, None, None, None),
    )(walkers, ham_data, meas_ctx, trial_data)

    finite_common = jnp.ones((n_walkers,), dtype=jnp.bool_)
    for value in tree_util.tree_leaves(common):
        finite_common = finite_common & jnp.all(jnp.isfinite(value.reshape(n_walkers, -1)), axis=1)
    finite_weights = jnp.isfinite(candidate_weights)
    preliminary_valid = finite_common & finite_weights
    preliminary_weights = jnp.where(preliminary_valid, candidate_weights, 0.0)
    preliminary_weight = jnp.sum(preliminary_weights)
    preliminary_weight_safe = jnp.where(preliminary_weight == 0.0, 1.0, preliminary_weight)
    theta_reference = jnp.sum(preliminary_weights * common.theta)
    theta_reference /= preliminary_weight_safe
    theta_reference = jnp.where(preliminary_weight == 0.0, 0.0, theta_reference)

    if meas_ctx.model_sampling is not None:
        head_sum, head_real_sq, head_imag_sq, head_real_imag = local_cholesky_component_head(
            common,
            theta_reference,
            ham_data,
            meas_ctx,
            trial_data,
            terms_fn=terms_fn,
            project_fn=project_first_order_energy_terms,
            context_specs_fn=context_specs_fn,
            n_chunks=n_chunks,
        )
    else:
        head_sum, head_real_sq, head_imag_sq, head_real_imag = head_moments(
            common,
            meas_ctx.chol_head_indices,
            ham_data,
            meas_ctx,
            trial_data,
            terms_fn=terms_fn,
            n_walker_chunks=n_chunks,
            chol_batch_size=sampling.head_chol_batch_size,
            theta_reference=theta_reference,
            compute_projection_moments=(sampling.walker_guide_policy == "head_rms"),
        )
    exact_components = jnp.stack(
        (
            common.theta,
            common.electronic_0_base + head_sum[:, 0],
            common.h_t_base + head_sum[:, 1],
        ),
        axis=1,
    )

    finite_components = jnp.all(jnp.isfinite(exact_components), axis=1)
    valid = preliminary_valid & finite_components
    estimator_weights = jnp.where(valid, candidate_weights, 0.0)
    safe_components = jnp.where(valid[:, None], exact_components, 0.0)
    estimator_weight = jnp.sum(estimator_weights)
    numerator = jnp.sum(estimator_weights[:, None] * safe_components, axis=0)

    walker_prob, abs_weight_sum = _walker_proposal(
        estimator_weights,
        estimator_weight,
        valid,
        head_real_sq,
        head_imag_sq,
        head_real_imag,
        sampling,
    )
    diagnostics: dict[str, jax.Array] = {
        d_pt_estimator_phase_coherence: jnp.where(
            abs_weight_sum == 0.0,
            0.0,
            jnp.abs(estimator_weight) / jnp.where(abs_weight_sum == 0.0, 1.0, abs_weight_sum),
        ),
        d_pt_walker_proposal_ess: jnp.where(
            abs_weight_sum == 0.0,
            0.0,
            1.0 / jnp.sum(walker_prob**2, dtype=jnp.float64),
        ),
    }

    tail_size = int(meas_ctx.chol_tail_indices.shape[0])
    if tail_size == 0:
        if sampling.track_half_sample_diagnostic:
            diagnostics[d_pt_component_sampling_noise_real] = jnp.asarray(0.0, dtype=jnp.float64)
            diagnostics[d_pt_component_sampling_noise_imag] = jnp.asarray(0.0, dtype=jnp.float64)
        return BlockComponentEstimate(
            weight=estimator_weight,
            numerator=numerator,
            diagnostics=diagnostics,
        )

    def sample_tail(key):
        key_walker, key_chol = jax.random.split(key)
        sample_walker = jax.random.choice(
            key_walker,
            n_walkers,
            shape=(sampling.pair_sample_size,),
            replace=True,
            p=walker_prob,
        )
        sample_chol_rel = jax.random.choice(
            key_chol,
            tail_size,
            shape=(sampling.pair_sample_size,),
            replace=True,
            p=meas_ctx.chol_tail_prob,
        )
        sample_chol = meas_ctx.chol_tail_indices[sample_chol_rel]
        walker_batch_size = (n_walkers + n_chunks - 1) // n_chunks
        pair_n_chunks = (sampling.pair_sample_size + walker_batch_size - 1) // walker_batch_size
        component_terms = pair_fn(
            common,
            sample_walker,
            sample_chol,
            ham_data,
            meas_ctx,
            trial_data,
            n_chunks=pair_n_chunks,
        )
        importance_samples = (
            estimator_weights[sample_walker, None]
            * component_terms
            / (walker_prob[sample_walker, None] * meas_ctx.chol_tail_prob[sample_chol_rel, None])
        )
        tail_numerator = jnp.mean(importance_samples, axis=0)
        if not sampling.track_half_sample_diagnostic:
            return tail_numerator, jnp.zeros_like(tail_numerator)

        first_size = sampling.pair_sample_size // 2
        second_size = sampling.pair_sample_size - first_size
        first_mean = jnp.mean(importance_samples[:first_size], axis=0)
        second_mean = jnp.mean(importance_samples[first_size:], axis=0)
        scale = math.sqrt(first_size * second_size) / sampling.pair_sample_size
        return tail_numerator, scale * (first_mean - second_mean)

    zero_tail = jnp.zeros((2,), dtype=numerator.dtype)
    if meas_ctx.model_sampling is not None:
        tail_numerator, half_difference = local_cholesky_tail(
            common,
            estimator_weights,
            walker_prob,
            rng_key,
            ham_data,
            meas_ctx,
            trial_data,
            pair_fn=pair_fn,
            context_specs_fn=context_specs_fn,
            n_chunks=n_chunks,
            components=True,
        )
    else:
        tail_numerator, half_difference = jax.lax.cond(
            abs_weight_sum > 0.0,
            sample_tail,
            lambda key: (zero_tail, zero_tail),
            rng_key,
        )
    numerator = numerator.at[1:].add(tail_numerator)
    if sampling.track_half_sample_diagnostic:
        estimator_weight_safe = jnp.where(estimator_weight == 0.0, 1.0, estimator_weight)
        normalized_difference = half_difference / estimator_weight_safe
        theta_mean = numerator[0] / estimator_weight_safe
        energy_difference = project_first_order_energy_terms(theta_mean, normalized_difference)
        diagnostics[d_pt_component_sampling_noise_real] = jnp.real(energy_difference)
        diagnostics[d_pt_component_sampling_noise_imag] = jnp.imag(energy_difference)
    return BlockComponentEstimate(
        weight=estimator_weight,
        numerator=numerator,
        diagnostics=diagnostics,
    )


def stream_population_statistics(
    walkers,
    candidate_weights,
    ham_data,
    meas_ctx,
    trial_data,
    *,
    common_batch,
    term_batch,
    n_walker_chunks,
    chol_batch_size,
    stats_type,
    label,
):
    """Stream real projected residual moments without storing all pairs."""

    if n_walker_chunks <= 0:
        raise ValueError("n_walker_chunks must be positive.")
    if chol_batch_size <= 0:
        raise ValueError("chol_batch_size must be positive.")
    start_time = time.perf_counter()
    n_walkers = int(walkers.shape[0])
    n_chol = int(ham_data.chol.shape[0])
    if n_walkers <= 0:
        raise ValueError(f"{label} calibration requires at least one walker.")
    if n_chol <= 0:
        raise ValueError(f"{label} calibration requires at least one Cholesky vector.")
    if candidate_weights.shape != (n_walkers,):
        raise ValueError(
            f"candidate_weights must have shape {(n_walkers,)}, got " f"{candidate_weights.shape}."
        )

    candidate_np = np.asarray(jax.device_get(candidate_weights), dtype=np.complex128)
    walker_batch_size = math.ceil(n_walkers / min(n_walker_chunks, n_walkers))
    valid = np.isfinite(candidate_np)
    theta_values = np.zeros(n_walkers, dtype=np.complex128)

    # Pad the final batch so both passes reuse the same compiled kernels.
    def walker_batches():
        for start in range(0, n_walkers, walker_batch_size):
            stop = min(start + walker_batch_size, n_walkers)
            indices = np.minimum(
                start + np.arange(walker_batch_size, dtype=np.int32), n_walkers - 1
            )
            yield start, stop, common_batch(
                walkers[jnp.asarray(indices)], ham_data, meas_ctx, trial_data
            )

    # Determine the denominator first. Recompute the walker intermediates in the
    # moments pass so memory stays bounded in both walkers and Cholesky vectors.
    for walker_start, walker_stop, common in walker_batches():
        valid_walkers = walker_stop - walker_start
        common_np = tree_util.tree_map(
            lambda value: np.asarray(jax.device_get(value)),
            common,
        )
        finite_common = np.ones(walker_batch_size, dtype=bool)
        for value in tree_util.tree_leaves(common_np):
            finite_common &= np.all(
                np.isfinite(value.reshape(walker_batch_size, -1)),
                axis=1,
            )
        valid[walker_start:walker_stop] &= finite_common[:valid_walkers]
        theta_values[walker_start:walker_stop] = np.asarray(
            common_np.theta[:valid_walkers],
            dtype=np.complex128,
        )

    estimator_weights = np.where(valid, candidate_np, 0.0)
    estimator_weight = np.sum(estimator_weights, dtype=np.complex128)
    abs_weight_sum = float(np.sum(np.abs(estimator_weights), dtype=np.float64))
    if not np.isfinite(estimator_weight) or abs(estimator_weight) == 0.0:
        raise ValueError(f"{label} calibration population has zero or nonfinite estimator weight.")
    if not np.isfinite(abs_weight_sum) or abs_weight_sum <= 0.0:
        raise ValueError(f"{label} calibration population has no finite absolute estimator weight.")

    normalized_weights = estimator_weights / estimator_weight
    theta_reference = np.sum(
        normalized_weights * theta_values,
        dtype=np.complex128,
    )
    walker_prob = np.abs(estimator_weights) / abs_weight_sum
    term_means = np.zeros(n_chol, dtype=np.float64)
    term_second_moments = np.zeros(n_chol, dtype=np.float64)
    block_numerator = np.zeros(3, dtype=np.complex128)

    for walker_start, walker_stop, common in walker_batches():
        valid_walkers = walker_stop - walker_start
        batch_weights = np.zeros(walker_batch_size, dtype=np.complex128)
        batch_weights[:valid_walkers] = estimator_weights[walker_start:walker_stop]
        batch_normalized = batch_weights / estimator_weight
        batch_prob = np.zeros(walker_batch_size, dtype=np.float64)
        batch_prob[:valid_walkers] = walker_prob[walker_start:walker_stop]
        component_sum = np.zeros((walker_batch_size, 2), dtype=np.complex128)

        for chol_start in range(0, n_chol, chol_batch_size):
            chol_stop = min(chol_start + chol_batch_size, n_chol)
            valid_chol = chol_stop - chol_start
            chol_indices = np.minimum(
                chol_start + np.arange(chol_batch_size, dtype=np.int32),
                n_chol - 1,
            )
            terms = term_batch(
                common,
                jnp.asarray(chol_indices),
                ham_data,
                meas_ctx,
                trial_data,
            )
            terms_np = np.asarray(jax.device_get(terms), dtype=np.complex128)[:, :valid_chol, :]
            terms_np = np.where(batch_prob[:, None, None] > 0.0, terms_np, 0.0)
            component_sum += np.sum(terms_np, axis=1, dtype=np.complex128)
            effective = project_first_order_energy_terms(theta_reference, terms_np)
            projected = np.real(batch_normalized[:, None] * effective)
            term_means[chol_start:chol_stop] += np.sum(
                projected,
                axis=0,
                dtype=np.float64,
            )
            term_second_moments[chol_start:chol_stop] += np.sum(
                np.where(
                    batch_prob[:, None] > 0.0,
                    projected**2 / np.maximum(batch_prob[:, None], 1.0e-300),
                    0.0,
                ),
                axis=0,
                dtype=np.float64,
            )

        theta, electronic_0, h_t = jax.device_get(
            (common.theta, common.electronic_0_base, common.h_t_base)
        )
        full_components = np.stack(
            (
                np.asarray(theta, dtype=np.complex128),
                np.asarray(electronic_0, dtype=np.complex128) + component_sum[:, 0],
                np.asarray(h_t, dtype=np.complex128) + component_sum[:, 1],
            ),
            axis=1,
        )
        full_components = np.where(
            batch_prob[:, None] > 0.0,
            full_components,
            0.0,
        )
        block_numerator += np.sum(
            batch_weights[:, None] * full_components,
            axis=0,
            dtype=np.complex128,
        )

    block_components = block_numerator / estimator_weight
    exact_energy = float(
        np.real(
            np.asarray(
                combine_first_order_energy(ham_data.h0, jnp.asarray(block_components))
            ).reshape(())
        )
    )
    phase_coherence = float(abs(estimator_weight) / abs_weight_sum)
    return stats_type(
        term_means=term_means,
        term_second_moments=term_second_moments,
        rms_scores=np.sqrt(np.maximum(term_second_moments, 0.0)),
        exact_block_energy_ha=exact_energy,
        phase_coherence=phase_coherence,
        wall_seconds=time.perf_counter() - start_time,
        population_term_means=term_means[None, :],
        population_term_second_moments=term_second_moments[None, :],
        population_exact_energies_ha=np.asarray([exact_energy], dtype=np.float64),
    )


def average_population_statistics(population_stats, *, stats_type):
    if not population_stats:
        raise ValueError("population_stats must be nonempty.")
    population_means = np.stack([stats.term_means for stats in population_stats])
    population_seconds = np.stack([stats.term_second_moments for stats in population_stats])
    exact_energies = np.asarray(
        [stats.exact_block_energy_ha for stats in population_stats], dtype=np.float64
    )
    second_moments = np.mean(population_seconds, axis=0, dtype=np.float64)
    return stats_type(
        term_means=np.mean(population_means, axis=0, dtype=np.float64),
        term_second_moments=second_moments,
        rms_scores=np.sqrt(np.maximum(second_moments, 0.0)),
        exact_block_energy_ha=float(exact_energies[-1]),
        phase_coherence=float(np.mean([stats.phase_coherence for stats in population_stats])),
        wall_seconds=float(sum(stats.wall_seconds for stats in population_stats)),
        population_term_means=population_means,
        population_term_second_moments=population_seconds,
        population_exact_energies_ha=exact_energies,
    )


def select_pair_sampling(
    stats,
    cfg,
    *,
    n_walkers,
    reference_guide_scores,
    calibration_std_ha,
    calibration_source,
    final_error_target_ha,
    n_blocks,
    sampling_type,
    result_type,
):
    """Select a head size and tail pair budget from the projected residual moments."""
    cisd_stats = CisdModePopulationStats(
        term_means=stats.term_means,
        term_second_moments=stats.term_second_moments,
        rms_scores=stats.rms_scores,
        local_energies=np.asarray([stats.exact_block_energy_ha]),
        exact_block_energy_ha=stats.exact_block_energy_ha,
        independent_population_std_ha=calibration_std_ha,
        wall_seconds=stats.wall_seconds,
        population_term_means=stats.population_term_means,
        population_term_second_moments=stats.population_term_second_moments,
    )
    selected = select_cisd_mode_pair_sampling(
        cisd_stats,
        cfg.as_cisd_cfg(),
        n_walkers=n_walkers,
        reference_guide_scores=reference_guide_scores,
        calibration_std_ha=calibration_std_ha,
        calibration_source=calibration_source,
        final_error_target_ha=final_error_target_ha,
        n_blocks=n_blocks,
    )
    sampling = sampling_type(
        chol_head_size=selected.sampling.chol_head_size,
        pair_sample_size=selected.sampling.pair_sample_size,
        rank_head_by_guide=True,
        guide_chol_batch_size=cfg.tuning_chol_batch_size,
        head_chol_batch_size=cfg.production_head_chol_batch_size,
        tail_probability_uniform_mix=cfg.tail_probability_uniform_mix,
        track_half_sample_diagnostic=cfg.track_half_sample_diagnostic,
        walker_guide_policy=cfg.walker_guide_policy,
        walker_guide_weight_mix=cfg.walker_guide_weight_mix,
    )
    return result_type(
        sampling=sampling,
        chol_head_fraction=selected.chol_head_fraction,
        estimated_tail_std_ha=selected.estimated_tail_std_ha,
        guarded_tail_std_ha=selected.guarded_tail_std_ha,
        target_tail_std_ha=selected.target_tail_std_ha,
        target_tail_std_source=selected.target_tail_std_source,
        estimated_pair_evaluations=selected.estimated_pair_evaluations,
    )


def retune_pair_sampling(
    state,
    params,
    ham_data,
    estimator_ctx,
    trial_data,
    *,
    guide_data,
    guide_meas_ops,
    reference_overlap,
    advance_blocks,
    tuning_cfg,
    target_error,
    stream_statistics,
    average_statistics,
    select_sampling,
    configure_sampling,
    label,
) -> BlockComponentRetuneResult:
    """Tune the real projected residual variance and install a production sampler."""

    if estimator_ctx.model_sampling is not None:
        raise ValueError(
            "Local Cholesky sampling requires frozen settings (no automatic retuning)."
        )
    if tuning_cfg.tuning_population_count < 2 and tuning_cfg.target_tail_std_ha is None:
        raise ValueError(
            f"{label} pair tuning requires at least two deterministic calibration "
            "populations or target_tail_std_ha."
        )
    population_stats = []
    for population_index in range(tuning_cfg.tuning_population_count):
        if population_index > 0:
            spacing = tuning_cfg.tuning_population_spacing_blocks
            print(
                f"[{label} sampling] advancing {spacing} calibration blocks before "
                f"population {population_index + 1}/{tuning_cfg.tuning_population_count}."
            )
            state, _, _ = advance_blocks(state, n_blocks=spacing)
            jax.block_until_ready(state)

        n_chunks = min(tuning_cfg.tuning_n_chunks, int(state.walkers.shape[0]))
        guide_overlaps = wk.vmap_chunked(
            guide_meas_ops.overlap,
            n_chunks=n_chunks,
            in_axes=(0, None),
        )(state.walkers, guide_data)
        reference_overlaps = wk.vmap_chunked(
            reference_overlap,
            n_chunks=n_chunks,
            in_axes=(0, None),
        )(state.walkers, trial_data)
        overlap_ratio = reference_overlaps / guide_overlaps
        candidate_weights = jnp.where(
            jnp.isfinite(overlap_ratio),
            state.weights * overlap_ratio,
            0.0,
        )
        print(
            f"[{label} sampling] streaming real projected population statistics: "
            f"population={population_index + 1}/{tuning_cfg.tuning_population_count}, "
            f"chol_batch_size={tuning_cfg.tuning_chol_batch_size}."
        )
        stats_i = stream_statistics(
            state.walkers,
            candidate_weights,
            ham_data,
            estimator_ctx,
            trial_data,
            n_walker_chunks=tuning_cfg.tuning_n_chunks,
            chol_batch_size=tuning_cfg.tuning_chol_batch_size,
        )
        population_stats.append(stats_i)
        print(
            f"[{label} sampling] population {population_index + 1}: "
            f"exact projected energy={stats_i.exact_block_energy_ha:.10f} Ha, "
            f"phase_coherence={stats_i.phase_coherence:.3e}, "
            f"statistics_seconds={stats_i.wall_seconds:.1f}."
        )

    stats = average_statistics(population_stats)
    snapshot_energies = np.asarray(stats.population_exact_energies_ha, dtype=np.float64)
    if snapshot_energies.size > 1:
        calibration_std = float(np.std(snapshot_energies, ddof=1))
        calibration_source = "exact calibration-population standard deviation"
    else:
        calibration_std = float("nan")
        calibration_source = "unavailable (one calibration population)"
    selected = select_sampling(
        stats,
        tuning_cfg,
        n_walkers=int(state.walkers.shape[0]),
        reference_guide_scores=np.asarray(
            jax.device_get(estimator_ctx.reference_chol_scores), dtype=np.float64
        ),
        calibration_std_ha=calibration_std,
        calibration_source=calibration_source,
        final_error_target_ha=target_error,
        n_blocks=int(params.n_blocks),
    )
    production_scores = (
        stats.rms_scores
        if tuning_cfg.guide_policy == "population_rms"
        else np.asarray(jax.device_get(estimator_ctx.reference_chol_scores))
    )
    production_ctx = configure_sampling(
        estimator_ctx,
        selected.sampling,
        jnp.asarray(production_scores, dtype=jnp.float64),
    )
    print(
        f"[{label} sampling] selected real-projected estimator: "
        f"chol_head_size={selected.sampling.chol_head_size}/{stats.rms_scores.size} "
        f"({selected.chol_head_fraction:.3%}), "
        f"pair_sample_size={selected.sampling.pair_sample_size}, "
        f"tail_std={selected.estimated_tail_std_ha:.3e} Ha, "
        f"target={selected.target_tail_std_ha:.3e} Ha, "
        f"target_source={selected.target_tail_std_source}, "
        f"walker_guide={selected.sampling.walker_guide_policy}, "
        f"phase_coherence={stats.phase_coherence:.3e}, "
        f"work_proxy={selected.estimated_pair_evaluations} pairs."
    )
    return BlockComponentRetuneResult(
        state=state,
        estimator_ctx=production_ctx,
        initial_n_chunks=tuning_cfg.production_initial_n_chunks,
        settling_blocks=tuning_cfg.settling_blocks,
    )
