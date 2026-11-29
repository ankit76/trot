"""Seeded closed- and open-shell systems for the PT mode tests."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from trot.core.system import System
from trot.ham.chol import HamChol
from trot.trial.ptccsd import PtccsdTrial
from trot.trial.ptccsd_modes import PtccsdThoulessModeTrial, decompose_t2_modes
from trot.trial.ptuccsd import PtuccsdTrial
from trot.trial.ptuccsd_modes import PtuccsdThoulessModeTrial, factorize_t2_modes


@dataclass(frozen=True)
class PtCases:
    sys: System
    ham: HamChol
    walkers: jax.Array
    dense: PtccsdTrial
    mode_thouless: PtccsdThoulessModeTrial


def make_restricted_case() -> PtCases:
    rng = np.random.default_rng(8127)
    nocc, nvir, nchol = 2, 3, 5
    norb = nocc + nvir

    t1 = 0.08 * rng.normal(size=(nocc, nvir))
    raw = 0.04 * rng.normal(size=(nocc, nvir, nocc, nvir))
    t2 = 0.5 * (raw + raw.transpose(2, 3, 0, 1))
    eigenvalues, modes = decompose_t2_modes(t2)

    h1_raw = rng.normal(size=(norb, norb))
    h1 = 0.5 * (h1_raw + h1_raw.T)
    chol_raw = rng.normal(size=(nchol, norb, norb))
    chol = 0.5 * (chol_raw + chol_raw.transpose(0, 2, 1))
    ham = HamChol(
        h0=jnp.asarray(0.37),
        h1=jnp.asarray(h1),
        chol=jnp.asarray(chol),
        basis="restricted",
    )

    walkers = []
    for _ in range(4):
        walker = np.eye(norb, nocc) + 0.12 * rng.normal(size=(norb, nocc))
        walker = walker + 0.07j * rng.normal(size=(norb, nocc))
        walkers.append(walker)
    walkers_array = jnp.asarray(np.stack(walkers))

    mo_t = jnp.vstack([jnp.eye(nocc), jnp.asarray(t1).T])
    dense = PtccsdTrial(mo_t=mo_t, t2=jnp.asarray(t2))
    mode_thouless = PtccsdThoulessModeTrial(
        mo_t=mo_t,
        eigenvalues=jnp.asarray(eigenvalues),
        modes=jnp.asarray(modes),
    )
    sys = System(norb=norb, nelec=(nocc, nocc), walker_kind="restricted")
    return PtCases(
        sys=sys,
        ham=ham,
        walkers=walkers_array,
        dense=dense,
        mode_thouless=mode_thouless,
    )


def same_spin_tensor(
    rng: np.random.Generator,
    nocc: int,
    nvir: int,
) -> np.ndarray:
    raw = rng.standard_normal((nocc, nvir, nocc, nvir))
    return 0.25 * (
        raw
        - raw.transpose(2, 1, 0, 3)
        - raw.transpose(0, 3, 2, 1)
        + raw.transpose(2, 3, 0, 1)
    )


@dataclass(frozen=True)
class TrialCases:
    dense: PtuccsdTrial
    mode: PtuccsdThoulessModeTrial
    kernel: np.ndarray
    walker_r: jax.Array
    ham: HamChol


def make_unrestricted_case() -> TrialCases:
    rng = np.random.default_rng(2501)
    norb, noa, nob = 6, 3, 2
    nva, nvb = norb - noa, norb - nob
    mo_t_a = np.vstack([np.eye(noa), 0.06 * rng.standard_normal((nva, noa))])
    mo_t_b = np.vstack([np.eye(nob), 0.06 * rng.standard_normal((nvb, nob))])
    beta_rotation, _ = np.linalg.qr(
        np.eye(norb) + 0.12 * rng.standard_normal((norb, norb))
    )
    t2aa = 0.03 * same_spin_tensor(rng, noa, nva)
    t2ab = 0.03 * rng.standard_normal((noa, nva, nob, nvb))
    t2bb = 0.03 * same_spin_tensor(rng, nob, nvb)
    factorization = factorize_t2_modes(
        t2aa,
        t2ab,
        t2bb,
        mode_threshold=0.0,
        solver="dense",
    )
    dense = PtuccsdTrial(
        mo_t_a=jnp.asarray(mo_t_a),
        mo_t_b=jnp.asarray(mo_t_b),
        mo_coeff_b=jnp.asarray(beta_rotation),
        t2aa=jnp.asarray(t2aa),
        t2ab=jnp.asarray(t2ab),
        t2bb=jnp.asarray(t2bb),
    )
    mode = PtuccsdThoulessModeTrial(
        mo_t_a=dense.mo_t_a,
        mo_t_b=dense.mo_t_b,
        mo_coeff_b=dense.mo_coeff_b,
        eigenvalues=jnp.asarray(factorization.eigenvalues),
        modes=jnp.asarray(factorization.modes),
    )
    da = noa * nva
    db = nob * nvb
    kernel = np.empty((da + db, da + db))
    kernel[:da, :da] = t2aa.reshape(da, da)
    kernel[:da, da:] = t2ab.reshape(da, db)
    kernel[da:, :da] = t2ab.reshape(da, db).T
    kernel[da:, da:] = t2bb.reshape(db, db)
    walker_r = jnp.asarray(
        np.eye(norb, noa)
        + 0.11 * rng.standard_normal((norb, noa))
        + 0.05j * rng.standard_normal((norb, noa))
    )
    h1 = rng.standard_normal((norb, norb))
    h1 = 0.5 * (h1 + h1.T)
    chol = rng.standard_normal((7, norb, norb))
    chol = 0.5 * (chol + chol.transpose(0, 2, 1))
    ham = HamChol(
        h0=jnp.asarray(0.31),
        h1=jnp.asarray(h1),
        chol=jnp.asarray(chol),
        basis="restricted",
    )
    return TrialCases(
        dense=dense,
        mode=mode,
        kernel=kernel,
        walker_r=walker_r,
        ham=ham,
    )


def restricted_walker_population(case: TrialCases) -> jax.Array:
    return jnp.stack(
        (
            case.walker_r,
            case.walker_r + 0.01j * jnp.roll(case.walker_r, 1, axis=0),
            case.walker_r - 0.015 * jnp.roll(case.walker_r, 2, axis=0),
        )
    )
