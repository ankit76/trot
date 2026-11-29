from __future__ import annotations

import json
from dataclasses import replace

from trot import config

config.configure_once(use_gpu=False)

import h5py
import jax
import numpy as np
import pytest

from trot.afqmc import Afqmc
from trot.cisd_workflow import (
    CisdModeConfig,
    CisdPairSamplingConfig,
    CisdWorkflowConfig,
    prepare_cc_modes,
    prepare_cisd_modes,
)
from trot.driver import MixedEstimatorQmcResult
from trot.meas.cisd_modes import CisdModeMeasCtx, get_cisd_mode_meas_cfg
from trot.meas.ucisd_modes import UcisdModeMeasCtx, get_ucisd_mode_meas_cfg
from trot.setup import make_estimator, make_guide, setup
from trot.staging import HamInput, StagedInputs, TrialInput, dump, load, stage
from trot.trial.cisd import CisdKTrial, CisdTrial
from trot.trial.ucisd import UcisdKTrial
from trot.trial.cisd_modes import CisdModeTrial
from trot.trial.ucisd_modes import UcisdModeTrial


def _ham_input(*, norb: int, nelec: tuple[int, int], seed: int = 91) -> HamInput:
    rng = np.random.default_rng(seed)
    h1 = rng.standard_normal((norb, norb))
    h1 = 0.5 * (h1 + h1.T)
    chol = rng.standard_normal((5, norb, norb))
    chol = 0.5 * (chol + chol.transpose(0, 2, 1))
    return HamInput(
        h0=0.25,
        h1=h1,
        chol=chol,
        nelec=nelec,
        norb=norb,
        chol_cut=1.0e-5,
        frozen=0,
        source_kind="cc",
        basis="restricted",
    )


def _staged_cisd(seed: int = 103) -> StagedInputs:
    rng = np.random.default_rng(seed)
    norb = 4
    nocc = 2
    nvir = norb - nocc
    ci1 = 0.03 * rng.standard_normal((nocc, nvir))
    ci2_pair = 0.02 * rng.standard_normal((nocc * nvir, nocc * nvir))
    ci2_pair = 0.5 * (ci2_pair + ci2_pair.T)
    ci2 = ci2_pair.reshape(nocc, nvir, nocc, nvir)
    trial = TrialInput(
        kind="cisd",
        data={
            "ci1": ci1,
            "ci2": ci2,
            "nocc_t_core": np.asarray(0, dtype=np.int64),
            "nvir_t_outer": np.asarray(0, dtype=np.int64),
        },
        frozen=0,
        source_kind="cc",
    )
    return StagedInputs(
        ham=_ham_input(norb=norb, nelec=(nocc, nocc), seed=seed + 1),
        trial=trial,
        meta={
            "format_version": 1,
            "source_kind": "cc",
            "frozen": 0,
            "chol_cut": 1.0e-5,
        },
    )


def _staged_ucisd(seed: int = 127) -> StagedInputs:
    rng = np.random.default_rng(seed)
    norb = 4
    noa, nob = 2, 1
    nva, nvb = norb - noa, norb - nob
    trial = TrialInput(
        kind="ucisd",
        data={
            "mo_coeff_a": np.eye(norb),
            "mo_coeff_b": np.eye(norb),
            "ci1a": 0.03 * rng.standard_normal((noa, nva)),
            "ci1b": 0.03 * rng.standard_normal((nob, nvb)),
            "ci2aa": np.zeros((noa, nva, noa, nva)),
            "ci2ab": 0.02 * rng.standard_normal((noa, nva, nob, nvb)),
            "ci2bb": np.zeros((nob, nvb, nob, nvb)),
        },
        frozen=0,
        source_kind="cc",
    )
    return StagedInputs(
        ham=_ham_input(norb=norb, nelec=(noa, nob), seed=seed + 1),
        trial=trial,
        meta={
            "format_version": 1,
            "source_kind": "cc",
            "frozen": 0,
            "chol_cut": 1.0e-5,
        },
    )


def test_prepare_cisd_modes_preserves_raw_and_round_trips_derived(tmp_path):
    path = tmp_path / "afqmc.h5"
    staged = _staged_cisd()
    dump(staged, path)
    mode_config = CisdModeConfig(
        threshold=None,
        discarded_norm_target=0.1,
        solver="dense",
    )

    prepared = prepare_cisd_modes(path, mode_config, verbose=False)

    raw = load(path)
    derived = load(path, derived_trial_key=prepared.cache_key)
    assert "ci2" in raw.trial.data
    assert "ci2" not in derived.trial.data
    assert {"ci1", "eigenvalues", "modes"} <= set(derived.trial.data)
    assert derived.meta["trial_representation"]["mode_rank"] == prepared.metadata["mode_rank"]
    with h5py.File(path, "r") as handle:
        assert f"trial/derived/{prepared.cache_key}/data/modes" in handle
        assert "trial/data/ci2" in handle


def test_prepare_ucisd_modes_preserves_raw_and_round_trips_derived(tmp_path, monkeypatch):
    path = tmp_path / "afqmc.h5"
    staged = _staged_ucisd()
    dump(staged, path)
    mode_config = CisdModeConfig(
        threshold=None,
        discarded_norm_target=0.1,
        solver="dense",
    )

    prepared = prepare_cisd_modes(path, mode_config, verbose=False)
    raw = load(path)
    derived = load(path, derived_trial_key=prepared.cache_key)

    assert "ci2ab" in raw.trial.data
    assert "ci2ab" not in derived.trial.data
    assert {
        "mo_coeff_a",
        "mo_coeff_b",
        "c1a",
        "c1b",
        "eigenvalues",
        "modes",
    } <= set(derived.trial.data)

    assert prepared.metadata["representation"] == "ucisd_modes"
    with h5py.File(path, "r+") as handle:
        group = handle[f"trial/derived/{prepared.cache_key}"]
        metadata = dict(prepared.metadata, representation="ucisd_k_modes")
        group.attrs["metadata_json"] = json.dumps(metadata)

    def unexpected_factorization(*args, **kwargs):
        pytest.fail("A cached combined-K guide should reuse its stored modes.")

    monkeypatch.setattr("trot.trial.ucisd_modes.factorize_ucisd_k_modes", unexpected_factorization)
    guide = make_guide(path, "cisd", modes=mode_config, mixed_precision=False)
    assert isinstance(guide.data, UcisdModeTrial)
    np.testing.assert_array_equal(guide.data.modes, prepared.data["modes"])


def test_trial_and_measurement_import_aliases():
    from importlib import import_module

    from trot.meas import (
        ptuccsd,
        ptuccsd_thouless,  # pyright: ignore[reportAttributeAccessIssue]
        ucisd_k_modes,  # pyright: ignore[reportAttributeAccessIssue]
        ucisd_modes,
    )
    from trot.meas.pt2uccsd import (  # pyright: ignore[reportMissingImports]
        make_pt2uccsd_estimator_ops,
    )
    from trot.trial import (
        ptuccsd as pt_trial,
        ptuccsd_thouless as old_pt_trial,  # pyright: ignore[reportAttributeAccessIssue]
    )
    from trot.trial import (
        ucisd_k_modes as old_ci_trial,  # pyright: ignore[reportAttributeAccessIssue]
        ucisd_modes as ci_trial,
    )
    from trot.trial.pt2ccsd import Pt2ccsdTrial  # pyright: ignore[reportMissingImports]
    from trot.trial.ptccsd import PtccsdTrial

    renames = (
        ("ucisd_k_modes", "ucisd_modes"),
        ("pt2ccsd", "ptccsd"),
        ("pt2uccsd", "ptuccsd"),
        ("ptuccsd_thouless", "ptuccsd"),
    )
    for package in ("trot.trial", "trot.meas"):
        for old, new in renames:
            assert import_module(f"{package}.{old}") is import_module(f"{package}.{new}")

    for name in ("cisd", "ucisd"):
        trial = import_module(f"trot.trial.{name}")
        meas = import_module(f"trot.meas.{name}")
        old_trial = import_module(f"trot.trial.{name}_k")
        old_meas = import_module(f"trot.meas.{name}_k")
        assert old_trial.overlap_r is trial.k_overlap_r
        assert old_meas.build_meas_ctx is meas.build_k_meas_ctx
        assert getattr(old_trial, f"make_{name}_k_trial_data") is getattr(
            trial, f"make_{name}_k_trial_data"
        )
        assert getattr(old_meas, f"make_{name}_k_meas_ops") is getattr(
            meas, f"make_{name}_k_meas_ops"
        )
    assert Pt2ccsdTrial is PtccsdTrial
    assert make_pt2uccsd_estimator_ops is ptuccsd.make_ptuccsd_estimator_ops
    assert old_ci_trial.UcisdKModeTrial is ci_trial.UcisdModeTrial
    assert ucisd_k_modes.make_ucisd_k_mode_meas_ops is ucisd_modes.make_ucisd_mode_meas_ops
    assert old_pt_trial.make_ptuccsd_thouless_trial_data is pt_trial.make_ptuccsd_trial_data
    assert (
        ptuccsd_thouless.make_ptuccsd_thouless_estimator_ops is ptuccsd.make_ptuccsd_estimator_ops
    )


def test_multiple_mode_selections_coexist_in_one_stage_cache(tmp_path):
    path = tmp_path / "afqmc.h5"
    dump(_staged_cisd(), path)
    loose = CisdModeConfig(
        threshold=None,
        discarded_norm_target=0.2,
        solver="dense",
    )
    tight = replace(loose, discarded_norm_target=0.05)

    loose_modes = prepare_cisd_modes(path, loose, verbose=False)
    tight_modes = prepare_cisd_modes(path, tight, verbose=False)

    assert loose_modes.cache_key != tight_modes.cache_key
    with h5py.File(path, "r") as handle:
        derived = handle["trial/derived"]
        assert isinstance(derived, h5py.Group)
        assert loose_modes.cache_key in derived
        assert tight_modes.cache_key in derived
        assert "trial/data/ci2" in handle


def test_setup_full_rank_cisd_modes_matches_dense_overlap():
    staged = _staged_cisd()
    dense = setup(
        staged,
        walker_kind="restricted",
        mixed_precision=False,
    )
    workflow = CisdWorkflowConfig(
        modes=CisdModeConfig(
            threshold=None,
            discarded_norm_target=0.0,
            solver="dense",
        )
    )
    mode = setup(
        staged,
        walker_kind="restricted",
        mixed_precision=False,
        cisd_workflow=workflow,
    )

    assert isinstance(dense.trial_data, CisdKTrial)
    assert isinstance(mode.trial_data, CisdModeTrial)
    walker = np.eye(staged.ham.norb, staged.ham.nelec[0], dtype=np.complex128)
    walker[2:, :] += np.asarray([[0.12j, 0.03], [-0.04, 0.09j]])
    dense_overlap = dense.trial_ops.overlap(jax.numpy.asarray(walker), dense.trial_data)
    mode_overlap = mode.trial_ops.overlap(jax.numpy.asarray(walker), mode.trial_data)
    np.testing.assert_allclose(mode_overlap, dense_overlap, rtol=1.0e-11, atol=1.0e-11)
    assert get_cisd_mode_meas_cfg(mode.meas_ops) is not None
    assert mode.meas_ops.block_energy is None


@pytest.mark.parametrize(
    "staged_factory,trial_type,cfg_getter",
    [
        (_staged_cisd, CisdModeTrial, get_cisd_mode_meas_cfg),
        (_staged_ucisd, UcisdModeTrial, get_ucisd_mode_meas_cfg),
    ],
)
def test_setup_pair_sampled_cisd_workflow(
    staged_factory,
    trial_type,
    cfg_getter,
):
    workflow = CisdWorkflowConfig(
        modes=CisdModeConfig(
            threshold=None,
            discarded_norm_target=0.1,
            solver="dense",
        ),
        pair_sampling=CisdPairSamplingConfig(
            initial_pair_sample_size=32,
            tuning_population_count=2,
        ),
    )
    job = setup(
        staged_factory(),
        walker_kind="restricted",
        mixed_precision=False,
        cisd_workflow=workflow,
    )

    assert isinstance(job.trial_data, trial_type)
    assert cfg_getter(job.meas_ops) is not None
    assert job.meas_ops.block_energy is not None
    assert job.meas_ops.retune_block_energy is not None
    assert job.staged.meta["cisd_workflow"]["pair_sampling"] is not None
    state, meas_ctx, prop_ctx = job._prepare_runtime()
    assert state.walkers.shape[0] == job.params.n_walkers
    assert isinstance(meas_ctx, (CisdModeMeasCtx, UcisdModeMeasCtx))
    assert meas_ctx.energy_sampling is not None
    assert prop_ctx is not None


def test_afqmc_from_staged_selects_cached_modes_without_raw_doubles(tmp_path):
    path = tmp_path / "afqmc.h5"
    staged = _staged_cisd()
    dump(staged, path)
    workflow = CisdWorkflowConfig(
        modes=CisdModeConfig(
            threshold=None,
            discarded_norm_target=0.1,
            solver="dense",
        )
    )
    prepared = prepare_cisd_modes(path, workflow.modes, verbose=False)

    af = Afqmc.from_staged(path, cisd_workflow=workflow)
    assert af.staged is not None
    assert "ci2" not in af.staged.trial.data
    assert af.staged.meta["trial_representation"]["cache_key"] == prepared.cache_key
    af.walker_kind = "restricted"
    af.mixed_precision = False
    job = af.build_job()
    assert isinstance(job.trial_data, CisdModeTrial)


def test_afqmc_prepares_modes_alongside_raw_trial(tmp_path):
    path = tmp_path / "afqmc.h5"
    dump(_staged_ucisd(), path)
    workflow = CisdWorkflowConfig(
        modes=CisdModeConfig(
            threshold=None,
            discarded_norm_target=0.1,
            solver="dense",
        )
    )
    af = Afqmc.from_staged(path, cisd_workflow=workflow)

    prepared = af.prepare_cisd_trial_cache()

    raw = load(path)
    derived = load(path, derived_trial_key=prepared.cache_key)
    assert "ci2ab" in raw.trial.data
    assert "ci2ab" not in derived.trial.data
    assert prepared.metadata["discarded_norm_target"] == pytest.approx(0.1)


def test_save_staged_preserves_raw_and_cached_modes(tmp_path):
    source = tmp_path / "afqmc.h5"
    destination = tmp_path / "copy.h5"
    dump(_staged_cisd(), source)
    workflow = CisdWorkflowConfig(
        modes=CisdModeConfig(
            threshold=None,
            discarded_norm_target=0.1,
            solver="dense",
        )
    )
    af = Afqmc.from_staged(source, cisd_workflow=workflow)
    prepared = af.prepare_cisd_trial_cache()

    af.save_staged(destination)

    assert "ci2" in load(destination).trial.data
    assert (
        "ci2"
        not in load(
            destination,
            derived_trial_key=prepared.cache_key,
        ).trial.data
    )


def test_cisd_workflow_rejects_non_cisd_trial():
    staged = _staged_cisd()
    staged = replace(staged, trial=replace(staged.trial, kind="rhf"))
    with pytest.raises(ValueError, match="requires staged trial kind"):
        setup(
            staged,
            walker_kind="restricted",
            cisd_workflow=CisdWorkflowConfig(),
        )


def test_cisd_workflow_rejects_manual_trial_overrides():
    with pytest.raises(ValueError, match="cannot be combined"):
        setup(
            _staged_cisd(),
            walker_kind="restricted",
            cisd_workflow=CisdWorkflowConfig(),
            trial_data=object(),
        )


@pytest.mark.parametrize("source", [_staged_cisd, _staged_ucisd])
def test_independent_modes_from_legacy_archive(source, tmp_path, monkeypatch):
    staged = source()
    path = tmp_path / "legacy.h5"
    dump(staged, path)
    guide_cfg = CisdModeConfig(discarded_norm_target=0.25)
    pt_cfg = CisdModeConfig()
    reads = []
    read_array = h5py.Dataset.__array__

    def record_read(dataset, *args, **kwargs):
        reads.append(dataset.name)
        return read_array(dataset, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, "__array__", record_read)
    guide = prepare_cc_modes(path, guide_cfg)
    pt = prepare_cc_modes(path, pt_cfg, method="ptccsd")
    assert all(name.startswith("/trial/") for name in reads)
    assert guide.cache_key != pt.cache_key
    assert pt.cache_key != pt_cfg.cache_key(staged.trial.kind, "cisd")

    reads.clear()
    make_estimator(path, modes=pt_cfg)
    make_guide(path, "hf")
    assert "/ham/chol" not in reads and "/ham/h1" not in reads
    assert not any(name.startswith("/trial/data/ci2") for name in reads)

    reads.clear()
    af = Afqmc.from_staged(path, guide_modes=guide_cfg, estimator_modes=pt_cfg)
    af.mixed_precision = False
    job = af.build_job()
    assert af.staged.meta["trial_representation"]["cache_key"] == guide.cache_key
    assert not any(name.startswith("/trial/data/") for name in reads)
    assert reads.count("/ham/chol") == 1
    reads.clear()
    hf_job = setup(path, guide="hf", estimator="ptccsd", estimator_modes=pt_cfg)
    assert hf_job.guide.kind in ("rhf", "uhf")
    assert not any(name.startswith("/trial/data/") for name in reads)

    dense = make_estimator(staged, mixed_precision=False)
    walker = np.eye(job.sys.norb, job.sys.nup).astype(complex)
    walker[job.sys.nup :] += 0.1 + 0.07j
    values = []
    for estimator in (dense, job.estimator):
        ctx = estimator.ops.build_estimator_ctx(job.ham_data, estimator.data)
        values.append(estimator.ops.components(walker, job.ham_data, ctx, estimator.data))
    np.testing.assert_allclose(values[0][:2], values[1][:2], atol=1e-11, rtol=1e-11)
    # The production dense UCC doubles contraction uses FP32 for part of h_t.
    np.testing.assert_allclose(values[0][2], values[1][2], atol=1e-8, rtol=2e-7)

    af.guide_modes = pt_cfg
    assert af.build_job().staged.meta["trial_representation"]["cache_key"] == pt_cfg.cache_key(
        staged.trial.kind
    )


def test_guide_and_estimator_public_entry_points(tmp_path):
    from trot.prop.types import QmcParams

    staged = _staged_cisd()
    params = QmcParams(n_walkers=4, n_eql_blocks=1, n_blocks=6, n_prop_steps=1, seed=17)
    af = Afqmc(staged)
    af.params = params
    af.mixed_precision = False
    job = af.build_job()
    assert job.guide.kind == "cisd"
    assert job.estimator.kind == "ptccsd"
    c1, c2 = (staged.trial.data[k] for k in ("ci1", "ci2"))
    np.testing.assert_allclose(job.estimator.data.t2, c2 - np.einsum("ia,jb->iajb", c1, c1))
    energy, _ = af.kernel(sample_dir=tmp_path / "pt", observable_names=("rdm1",))
    assert isinstance(af.qmc_result, MixedEstimatorQmcResult)
    assert af.qmc_result.block_observables["rdm1"].shape[0] == params.n_blocks
    assert energy == af.qmc_result.estimator_mean_energy
    assert af.qmc_result.estimator_block_components.shape == (params.n_blocks, 3)
    production = slice(1 + params.n_eql_blocks, None)
    kept = af.qmc_result.estimator_block_keep_mask
    np.testing.assert_array_equal(
        af.qmc_result.block_energies[production], af.qmc_result.estimator_block_proxy_energies[kept]
    )
    np.testing.assert_array_equal(
        af.qmc_result.block_weights[production], af.qmc_result.estimator_block_weights[kept]
    )

    hf = make_guide(staged, "hf", mixed_precision=False)
    cisd = make_estimator(staged, "cisd", mixed_precision=False)
    stopping_params = replace(params, n_blocks=40, error_method="blocking")
    mixed = setup(staged, guide=hf, estimator=cisd, mixed_precision=False, params=stopping_params)
    result = mixed.kernel(target_error=100.0, sample_dir=tmp_path / "mixed")
    assert isinstance(result, MixedEstimatorQmcResult)
    assert 0 < result.estimator_analysis["n_raw_blocks"] < stopping_params.n_blocks
    with np.load(next((tmp_path / "mixed").glob("*.npz"))) as samples:
        assert samples["sampling_complete"]
        assert len(samples["weights"]) == result.estimator_analysis["n_raw_blocks"]
    assert mixed.ham_data.chol.shape == staged.ham.chol.shape
    assert result.estimator_component_names == ("energy",)
    assert np.isfinite(result.mean_energy)
    assert setup(staged, estimator="cisd").estimator is None


@pytest.mark.parametrize("staged_factory", [_staged_cisd, _staged_ucisd])
def test_compression_selects_and_persists_pair_sampled_cc_roles(staged_factory, tmp_path):
    from trot.core.ops import d_energy_sampling_noise, d_pt_component_sampling_noise_real
    from trot.prop.types import QmcParams

    source = staged_factory()
    # A weak Cholesky tail makes sampling cheaper than an all-head plan even on this small fixture.
    tail = np.repeat(0.001 * source.ham.chol[:1], 40, axis=0)
    source = replace(source, ham=replace(source.ham, chol=np.concatenate((source.ham.chol, tail))))
    dense = setup(source)
    exact_type = CisdKTrial if source.trial.kind == "cisd" else UcisdKTrial
    assert isinstance(dense.trial_data, exact_type)
    assert isinstance(make_estimator(source, "cisd").data, exact_type)
    assert dense.meas_ops.block_energy is dense.estimator.ops.block_components is None
    assert dense.estimator.ops.use_for_population_control

    path = tmp_path / "cc.h5"
    staged = stage(source, cache=path, compression=0.01)
    af = Afqmc.from_staged(path)
    af.params = QmcParams(n_walkers=12, n_prop_steps=1, n_eql_blocks=1, n_blocks=5, seed=17)
    job = af.build_job()
    assert job.guide.kind == staged.trial.kind and job.estimator.kind == "ptccsd"
    assert job.meas_ops.retune_block_energy is None and job.estimator.ops.retune_block_components
    assert job.estimator.ops.use_for_population_control
    assert make_guide(path).meas_ops.block_energy and make_estimator(path).ops.block_components
    assert {m.metadata["discarded_norm_target"] for m in af.staged.prepared_modes.values()} == {
        0.01
    }

    af.kernel(sample_dir=tmp_path / "samples")
    assert isinstance(af.qmc_result, MixedEstimatorQmcResult)
    diagnostics = af.qmc_result.guide_block_diagnostics
    assert f"guide_{d_energy_sampling_noise}" not in diagnostics
    assert af.qmc_result.guide_energy_label == "Shift"
    assert np.any(diagnostics[f"estimator_{d_pt_component_sampling_noise_real}"] != 0)
    assert np.isfinite(af.qmc_result.estimator_mean_energy)

    af.measure_guide_energy = True
    paired = af.build_job()
    assert not paired.estimator.ops.use_for_population_control
    assert paired.meas_ops.retune_block_energy and paired.estimator.ops.retune_block_components
    if source.trial.kind == "cisd":
        af.kernel(sample_dir=tmp_path / "paired")
        assert af.qmc_result.guide_energy_label == "Guide"
        assert np.any(
            af.qmc_result.guide_block_diagnostics[f"guide_{d_energy_sampling_noise}"] != 0
        )

    af.pair_sampling = False
    det = af.build_job()
    assert det.meas_ops.block_energy is det.estimator.ops.block_components is None
    assert set(det.staged.prepared_modes) == set(job.staged.prepared_modes)
    assert setup(path, guide="hf").estimator.ops.retune_block_components
    assert setup(path, estimator="cisd").estimator is None
    assert setup(path, compression=0).estimator.ops.block_components is None
    full = setup(source, pair_sampling=True)
    assert full.estimator.ops.block_components
    for modes in full.staged.prepared_modes.values():
        assert modes.metadata["discarded_norm_target"] == 0.0
    assert setup(path).meas_ops.block_energy is None
    assert setup(path, estimator="guide").meas_ops.block_energy


def test_restricted_cisd_measurement_override_selects_requested_representation():
    from trot.meas.cisd import make_cisd_meas_ops
    from trot.meas.cisd import make_cisd_k_meas_ops

    source = _staged_cisd()
    sys = make_guide(source).system
    assert sys is not None
    assert isinstance(setup(source, meas_ops=make_cisd_k_meas_ops(sys)).trial_data, CisdKTrial)
    assert isinstance(setup(source, meas_ops=make_cisd_meas_ops(sys)).trial_data, CisdTrial)


def test_dense_ucisd_guide_with_low_memory_override():
    from trot.core.ops import k_energy, k_force_bias
    from trot.meas.ucisd import make_ucisd_meas_ops
    from trot.meas.ucisd import make_ucisd_k_meas_ops
    from trot.trial.ucisd import UcisdTrial

    source = _staged_ucisd()
    guide = make_guide(source)
    assert guide.system is not None
    ops = make_ucisd_meas_ops(
        guide.system, memory_mode="low", chol_batch_size=2, mixed_precision=False, testing=True
    )
    # A partial override may use the raw trial; existing scripts can also apply
    # the same measurement factory to the default K trial after setup.
    job = setup(source, meas_ops=ops)
    assert isinstance(job.trial_data, UcisdTrial)
    k_override = setup(source, meas_ops=make_ucisd_k_meas_ops(guide.system, memory_mode="low"))
    assert isinstance(k_override.trial_data, UcisdKTrial)
    walker = jax.numpy.asarray(np.eye(guide.system.norb, guide.system.nup) + 0.03j)
    ctx = ops.build_meas_ctx(job.ham_data, guide.data)
    for name in (k_energy, k_force_bias):
        fn = jax.jit(ops.require_kernel(name))
        np.testing.assert_allclose(
            fn(walker, job.ham_data, ctx, guide.data),
            fn(walker, job.ham_data, ctx, job.trial_data),
            atol=1e-9,
        )
    for kind in ("unrestricted", "generalized"):
        assert isinstance(make_guide(source, walker_kind=kind).data, UcisdTrial)
    complex_data = dict(source.trial.data)
    complex_data["ci1a"] = complex_data["ci1a"] + 0.02j
    trial = replace(source.trial, data=complex_data)
    raw = make_guide(replace(source, trial=trial)).data
    np.testing.assert_array_equal(raw.c1a, complex_data["ci1a"])


def test_staged_sampling_override_is_independent_of_tolerance(tmp_path):
    path = tmp_path / "source.h5"
    copy = tmp_path / "deterministic.h5"
    stage(_staged_cisd(), cache=path, compression=0.01)
    af = Afqmc.from_staged(path, pair_sampling=False)
    af.save_staged(copy)
    assert setup(copy, compression=0.02).estimator.ops.block_components is None
    assert setup(path).estimator.ops.block_components
    af.pair_sampling = None
    assert af.build_job().estimator.ops.block_components

    guide_cfg = CisdModeConfig(discarded_norm_target=0.02)
    stage(path, compression=0.01, guide_modes=guide_cfg)
    saved = setup(path)
    assert saved.staged.meta["trial_representation"]["discarded_norm_target"] == 0.02
    assert make_estimator(path).data.mode_rank == saved.estimator.data.mode_rank
