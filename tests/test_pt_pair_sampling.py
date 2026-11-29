"""Pair sampling and calibration against deterministic closed- and open-shell PT components."""

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

from trot import config

config.configure_once()

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.helpers.pt_mode_cases import (
    make_restricted_case,
    make_unrestricted_case,
    restricted_walker_population,
)
from trot.core.ops import BlockComponentEstimate
from trot.core.system import System
from trot.meas import ptccsd_modes as restricted
from trot.meas import ptuccsd_modes as unrestricted


def _restricted_terms(walkers, ham, ctx, trial):
    common = jax.vmap(restricted._ptccsd_thouless_mode_energy_common, (0, None, None, None))(
        walkers, ham, ctx, trial
    )
    return jax.vmap(restricted._ptccsd_thouless_mode_chol_terms, (0, None, None, None, None))(
        common, ham.chol, ctx.rot_chol, ctx, trial
    )


def _unrestricted_terms(walkers, ham, ctx, trial):
    common = jax.vmap(unrestricted._ptuccsd_mode_energy_common_rw_rh, (0, None, None, None))(
        walkers, ham, ctx, trial
    )
    return unrestricted._ptuccsd_mode_chol_terms_for_walkers(
        common, ham.chol, ctx.rot_chol_a, ctx.chol_b, ctx.rot_chol_b, ctx, trial, n_chunks=2
    )


@pytest.fixture(scope="module", params=["restricted", "unrestricted"])
def sampler(request):
    if request.param == "restricted":
        case = make_restricted_case()
        return SimpleNamespace(
            ham=case.ham,
            trial=case.mode_thouless,
            walkers=case.walkers,
            atol=3e-12,
            sampling=restricted.PtccsdModePairSamplingCfg,
            tuning=restricted.PtccsdModePairTuningCfg,
            estimator=partial(
                restricted.make_ptccsd_thouless_mode_estimator_ops,
                case.sys,
                mixed_precision=False,
                n_mode_chunks=2,
            ),
            guide=restricted.make_ptccsd_thouless_mode_meas_ops(
                case.sys, mixed_precision=False, exponentiate_t2=False
            ),
            block_components=restricted.pair_sampled_ptccsd_block_components,
            stream=restricted.stream_ptccsd_mode_population_statistics,
            all_terms=_restricted_terms,
        )
    case = make_unrestricted_case()
    sys = System(case.mode.norb, case.mode.nocc, walker_kind="restricted")
    return SimpleNamespace(
        ham=case.ham,
        trial=case.mode,
        walkers=restricted_walker_population(case),
        atol=4e-11,
        sampling=unrestricted.PtuccsdModePairSamplingCfg,
        tuning=unrestricted.PtuccsdModePairTuningCfg,
        estimator=partial(
            unrestricted.make_ptuccsd_mode_estimator_ops,
            sys,
            mixed_precision=False,
            testing=True,
            n_mode_chunks=3,
        ),
        guide=unrestricted.make_ptuccsd_mode_meas_ops(sys, mixed_precision=False),
        block_components=unrestricted.pair_sampled_ptuccsd_block_components,
        stream=unrestricted.stream_ptuccsd_mode_population_statistics,
        all_terms=_unrestricted_terms,
    )


def test_sampling_configuration_and_factory(sampler):
    sampling = sampler.sampling(chol_head_size=2, pair_sample_size=16)
    assert not sampling.rank_head_by_guide
    assert sampling.head_chol_batch_size == 0
    assert sampling.tail_probability_uniform_mix == 0.0

    exact = sampler.estimator()
    sampled = sampler.estimator(component_sampling=sampling)
    assert exact.block_components is None
    assert not exact.use_for_population_control
    assert sampled.block_components is sampler.block_components
    assert sampled.use_for_population_control
    assert sampled.retune_block_components is None

    ctx = sampled.build_estimator_ctx(sampler.ham, sampler.trial)
    nchol = sampler.ham.chol.shape[0]
    assert ctx.component_sampling == sampling
    assert ctx.reference_chol_scores.shape == (nchol,)
    assert ctx.chol_head_indices.shape == (2,)
    assert ctx.chol_tail_indices.shape == (nchol - 2,)
    np.testing.assert_allclose(ctx.chol_tail_prob.sum(), 1.0, atol=1e-14)
    assert np.all(ctx.chol_tail_prob > 0)

    with pytest.raises(ValueError, match="requires an equilibration"):
        sampler.estimator(component_tuning=sampler.tuning())
    with pytest.raises(ValueError, match="must not exceed"):
        ops = sampler.estimator(component_sampling=replace(sampling, chol_head_size=nchol + 1))
        ops.build_estimator_ctx(sampler.ham, sampler.trial)
    with pytest.raises(ValueError, match="at least two"):
        replace(sampling, pair_sample_size=1, track_half_sample_diagnostic=True)


@pytest.mark.parametrize("memory_mode", ["high", "low"])
def test_full_head_matches_exact_complex_numerator(sampler, memory_mode):
    walkers, ham, trial = sampler.walkers, sampler.ham, sampler.trial
    sampling = sampler.sampling(
        chol_head_size=ham.chol.shape[0],
        pair_sample_size=8,
        head_chol_batch_size=2 if memory_mode == "low" else 0,
        track_half_sample_diagnostic=True,
    )
    ops = sampler.estimator(memory_mode=memory_mode, component_sampling=sampling)
    ctx = ops.build_estimator_ctx(ham, trial)
    weights = jnp.array([1.0 + 0.2j, 0.7 - 0.1j, 1.3 + 0.4j, 0.9 - 0.3j])[: len(walkers)]
    components = jax.vmap(ops.components, (0, None, None, None))(walkers, ham, ctx, trial)
    evaluate = jax.jit(ops.block_components, static_argnums=3)
    result, other = [
        evaluate(walkers, weights, jax.random.PRNGKey(seed), 2, ham, ctx, trial)
        for seed in (1201, 1203)
    ]
    assert isinstance(result, BlockComponentEstimate)
    assert ctx.chol_tail_indices.size == 0
    np.testing.assert_allclose(result.weight, weights.sum(), rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(
        result.numerator, weights @ components, rtol=sampler.atol, atol=sampler.atol
    )
    np.testing.assert_array_equal(result.numerator, other.numerator)
    for name in ("pt_component_sampling_noise_real", "pt_component_sampling_noise_imag"):
        np.testing.assert_array_equal(result.diagnostics[name], 0.0)


@pytest.mark.parametrize("memory_mode", ["high", "low"])
def test_streamed_tuning_statistics_match_full_cholesky_table(sampler, memory_mode):
    walkers, ham, trial = sampler.walkers, sampler.ham, sampler.trial
    sampling = sampler.sampling(chol_head_size=1, pair_sample_size=8)
    ops = sampler.estimator(memory_mode=memory_mode, component_sampling=sampling)
    ctx = ops.build_estimator_ctx(ham, trial)
    weights = jnp.array([1.0 + 0.4j, -0.2 + 0.6j, 1.1 - 0.5j, 0.8 + 0.2j])[: len(walkers)]
    stats = sampler.stream(walkers, weights, ham, ctx, trial, n_walker_chunks=2, chol_batch_size=2)

    components = jax.vmap(ops.components, (0, None, None, None))(walkers, ham, ctx, trial)
    normalized = weights / weights.sum()
    theta, e0, ht = normalized @ components
    terms = sampler.all_terms(walkers, ham, ctx, trial)
    projected = (normalized[:, None] * (terms[..., 1] + (1 - theta) * terms[..., 0])).real
    walker_prob = abs(weights) / abs(weights).sum()
    np.testing.assert_allclose(stats.term_means, projected.sum(axis=0), atol=sampler.atol)
    expected_seconds = (projected**2 / walker_prob[:, None]).sum(axis=0)
    expected_energy = (ham.h0 + e0 + ht - theta * e0).real
    np.testing.assert_allclose(stats.term_second_moments, expected_seconds, atol=sampler.atol)
    np.testing.assert_allclose(stats.exact_block_energy_ha, expected_energy, atol=sampler.atol)


def test_component_tuning_installs_selected_context(sampler):
    sampling = sampler.sampling(chol_head_size=1, pair_sample_size=8)
    tuning = sampler.tuning(
        target_tail_std_ha=1e6,
        candidate_sample_sizes=(8,),
        tuning_population_count=1,
        minimum_head_fraction=0.0,
        maximum_head_fraction=1.0,
        walker_guide_policy="head_rms",
        tuning_n_chunks=2,
        tuning_chol_batch_size=2,
        settling_blocks=0,
    )
    ops = sampler.estimator(component_sampling=sampling, component_tuning=tuning)
    ctx = ops.build_estimator_ctx(sampler.ham, sampler.trial)
    state = SimpleNamespace(
        walkers=sampler.walkers, weights=jnp.array([1.0, 0.7, 1.2, 0.9])[: len(sampler.walkers)]
    )

    def unexpected_advance(*args, **kwargs):
        pytest.fail("Calibrating from one population advanced propagation")

    result = ops.retune_block_components(
        state,
        jnp.zeros((0, 3), dtype=complex),
        jnp.zeros(0, dtype=complex),
        SimpleNamespace(n_blocks=20),
        sampler.ham,
        ctx,
        sampler.trial,
        guide_data=sampler.trial,
        guide_meas_ops=sampler.guide,
        guide_meas_ctx=None,
        advance_blocks=unexpected_advance,
        target_error=None,
    )
    assert result.state is state
    selected = result.estimator_ctx.component_sampling
    assert selected.chol_head_size == 0
    assert selected.pair_sample_size == 8
    assert selected.walker_guide_policy == "head_rms"
