"""Small checks for additive FP notebook support; no production calculations."""

from dataclasses import replace
from functools import partial
from typing import TypedDict

from trot import config

config.configure_once()

import jax.numpy as jnp
import numpy as np

from trot.core.ops import MeasOps, TrialOps, k_energy
from trot.core.system import System
from trot.driver import run_qmc_fp
from trot.ham.chol import HamChol
from trot.meas.rhf import make_rhf_meas_ops
from trot.prop.afqmc_fp import make_prop_ops_fp
from trot.prop.blocks import block_fp
from trot.prop.types import PropOps, QmcParamsFp
from trot.stat_utils import jackknife_ratios
from trot.trial.rhf import RhfTrial, make_rhf_trial_ops


class _DimerInputs(TypedDict):
    sys: System
    params: QmcParamsFp
    ham_data: HamChol
    trial_data: RhfTrial
    trial_ops: TrialOps
    meas_ops: MeasOps


def _dimer(U=0.0) -> tuple[_DimerInputs, PropOps]:
    sys = System(norb=2, nelec=(1, 1), walker_kind="restricted")
    ham = HamChol(
        h0=jnp.array(0.0),
        h1=jnp.array([[0.0, -1.0], [-1.0, 0.0]]),
        chol=jnp.sqrt(U) * jnp.einsum("gi,gj->gij", jnp.eye(2), jnp.eye(2)),
    )
    trial = RhfTrial(jnp.array([[1.0], [0.0]]))
    ops, meas = make_rhf_trial_ops(sys), make_rhf_meas_ops(sys)
    prop = make_prop_ops_fp(ham.basis, sys.walker_kind, sys)
    params = QmcParamsFp(
        dt=0.1,
        n_walkers=4,
        n_prop_steps=2,
        n_qr_blocks=1,
        n_blocks=2,
        n_traj=3,
        seed=8,
        ene0=0.0,
    )
    inputs = _DimerInputs(
        sys=sys,
        params=params,
        ham_data=ham,
        trial_data=trial,
        trial_ops=ops,
        meas_ops=meas,
    )
    return inputs, prop


def test_default_fp_retains_energies_errors_and_seed_sequence(tmp_path, monkeypatch):
    from trot.sample_io import BlockSampleWriter

    writes = []
    original_write = BlockSampleWriter.write

    def record_write(self, completed_blocks, **kwargs):
        writes.append(kwargs["n_trajectories_completed"])
        original_write(self, completed_blocks, **kwargs)

    monkeypatch.setattr(BlockSampleWriter, "write", record_write)
    args, prop = _dimer()
    seeds = []

    def initialize(**kwargs):
        seeds.append(kwargs["params"].seed)
        return prop.init_prop_state(**kwargs)

    recording_prop = replace(prop, init_prop_state=initialize)
    result = run_qmc_fp(**args, prop_ops=recording_prop, block_fn=block_fp, sample_dir=tmp_path)
    np.testing.assert_allclose(result.mean_energy, -2 * np.tanh([0.0, 0.2, 0.4]), atol=1e-12)
    np.testing.assert_allclose(result.stderr_energy, 0.0, atol=1e-12)
    np.testing.assert_allclose(result.block_diagnostics["phase_coherence"], 1.0)
    assert seeds == [8, 9, 11]
    assert result.error_method == "trajectory_standard_error"
    assert writes == [1, 2, 3]
    with np.load(next(tmp_path.glob("*.npz")), allow_pickle=False) as saved:
        assert saved["sampling_complete"]
        assert saved["n_trajectories_completed"] == 3
        np.testing.assert_array_equal(saved["block_energies"], result.block_energies)
        np.testing.assert_array_equal(saved["block_weights"], result.block_weights)


def test_optional_jackknife_changes_only_the_error_analysis():
    args, prop = _dimer(U=2.0)
    standard = run_qmc_fp(**args, prop_ops=prop, block_fn=block_fp)
    jackknife = run_qmc_fp(**args, prop_ops=prop, block_fn=block_fp, error_method="jackknife")
    np.testing.assert_array_equal(standard.block_energies, jackknife.block_energies)
    np.testing.assert_array_equal(standard.block_weights, jackknife.block_weights)
    np.testing.assert_array_equal(standard.mean_energy, jackknife.mean_energy)
    np.testing.assert_allclose(
        standard.stderr_energy,
        np.std(standard.block_energies, axis=0) / np.sqrt(2),
    )
    num = np.asarray(jackknife.block_energies * jackknife.block_weights)
    den = np.asarray(jackknife.block_weights)
    expected = [jackknife_ratios(num[:, i], den[:, i])[1] for i in range(3)]
    np.testing.assert_allclose(jackknife.stderr_energy, expected)
    assert jackknife.error_method == "trajectory_jackknife"


def test_standard_fp_local_energy_cutoff_is_preserved():
    args, prop = _dimer()
    state = prop.init_prop_state(**args)
    identity_prop = replace(prop, step=lambda state, **kwargs: state)
    overlap = args["trial_ops"].overlap
    for local_energy, expected in [(100.0, 0.0), (2.0, 2.0)]:
        args["meas_ops"] = MeasOps(
            overlap=overlap,
            kernels={k_energy: lambda w, h, ctx, trial: jnp.array(local_energy)},
        )
        _, obs = block_fp(
            state,
            **args,
            meas_ctx=None,
            prop_ops=identity_prop,
            prop_ctx=None,
        )
        np.testing.assert_allclose(obs.scalars["energy"], expected)
        np.testing.assert_allclose(obs.scalars["weighted_abs_overlap"], 4.0)


def test_fp_cutoff_opt_out_keeps_large_energies_without_changing_walkers():
    args, prop = _dimer()
    args["params"] = replace(args["params"], n_traj=2, n_blocks=1)
    identity_prop = replace(prop, step=lambda state, **kwargs: state)
    args["meas_ops"] = MeasOps(
        overlap=args["trial_ops"].overlap,
        kernels={k_energy: lambda w, h, ctx, trial: jnp.array(100.0)},
    )
    clipped = run_qmc_fp(**args, prop_ops=identity_prop, block_fn=block_fp)
    unclipped = run_qmc_fp(
        **args, prop_ops=identity_prop, block_fn=partial(block_fp, clip_local_energy=False)
    )
    np.testing.assert_allclose(clipped.block_energies[:, 1:], 0.0)
    np.testing.assert_allclose(unclipped.block_energies[:, 1:], 100.0)
    np.testing.assert_array_equal(clipped.block_weights, unclipped.block_weights)
    np.testing.assert_array_equal(
        clipped.block_diagnostics["weighted_overlaps"],
        unclipped.block_diagnostics["weighted_overlaps"],
    )
