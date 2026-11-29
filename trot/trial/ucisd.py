from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import tree_util

from ..core.ops import TrialOps
from ..core.system import System
from .doubles_contract import apply_doubles, apply_pair_kernel


def build_ucisd_kernel(
    ci2aa: jax.Array | np.ndarray,
    ci2ab: jax.Array | np.ndarray,
    ci2bb: jax.Array | np.ndarray,
) -> jax.Array:
    """Return the symmetric UCISD doubles kernel in combined pair space.

    With flattened occupied--virtual pair dimensions ``Da`` and ``Db``,

    ``K = [[Caa, Cab], [Cab.T, Cbb]]``.

    The doubles overlap is ``0.5 * z.T @ K @ z`` for
    ``z = concatenate((g_alpha, g_beta))``. Contractions are bilinear; no
    complex conjugation is implied.
    """
    # Staged inputs live on the CPU. Only the assembled K needs device storage.
    xp = np if all(isinstance(x, np.ndarray) for x in (ci2aa, ci2ab, ci2bb)) else jnp
    ci2aa, ci2ab, ci2bb = map(xp.asarray, (ci2aa, ci2ab, ci2bb))
    if ci2aa.ndim != 4 or ci2ab.ndim != 4 or ci2bb.ndim != 4:
        raise ValueError("UCISD doubles blocks must all have rank 4.")

    noa, nva, noa_2, nva_2 = ci2aa.shape
    nob, nvb, nob_2, nvb_2 = ci2bb.shape
    if (noa_2, nva_2) != (noa, nva):
        raise ValueError(
            "ci2aa must have shape (nocc_a, nvir_a, nocc_a, nvir_a), " f"got {ci2aa.shape}."
        )
    if (nob_2, nvb_2) != (nob, nvb):
        raise ValueError(
            "ci2bb must have shape (nocc_b, nvir_b, nocc_b, nvir_b), " f"got {ci2bb.shape}."
        )
    if ci2ab.shape != (noa, nva, nob, nvb):
        raise ValueError(f"ci2ab must have shape {(noa, nva, nob, nvb)}, got {ci2ab.shape}.")

    da = int(noa * nva)
    db = int(nob * nvb)
    aa = ci2aa.reshape(da, da)
    ab = ci2ab.reshape(da, db)
    bb = ci2bb.reshape(db, db)
    return jnp.asarray(xp.block([[aa, ab], [ab.T, bb]]))


class _UcisdSpace:
    """Full UHF orbital basis and retained occupied–virtual pairs in each spin."""

    mo_coeff_b: jax.Array
    c1a: jax.Array
    c1b: jax.Array

    @property
    def norb(self) -> int:
        return int(self.mo_coeff_b.shape[0])

    @property
    def nocc(self) -> tuple[int, int]:
        return (int(self.c1a.shape[0]), int(self.c1b.shape[0]))

    @property
    def nvir(self) -> tuple[int, int]:
        return (int(self.c1a.shape[1]), int(self.c1b.shape[1]))

    @property
    def pair_dim(self) -> tuple[int, int]:
        return (
            int(self.nocc[0] * self.nvir[0]),
            int(self.nocc[1] * self.nvir[1]),
        )


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class UcisdKTrial(_UcisdSpace):
    """Exact UCISD trial stored as one symmetric doubles kernel.

    Alpha and beta amplitudes retain their own UHF orbital bases. The kernel
    acts only in the concatenated occupied--virtual pair space; walkers remain
    restricted so spin projection is preserved.
    """

    mo_coeff_a: jax.Array
    mo_coeff_b: jax.Array
    c1a: jax.Array
    c1b: jax.Array
    k: jax.Array

    def __post_init__(self) -> None:
        arrays = (self.mo_coeff_a, self.mo_coeff_b, self.c1a, self.c1b, self.k)
        # JAX may reconstruct registered pytrees once with opaque placeholders.
        if not all(hasattr(value, "ndim") for value in arrays):
            return
        if self.mo_coeff_a.ndim != 2 or self.mo_coeff_b.ndim != 2:
            raise ValueError("mo_coeff_a and mo_coeff_b must have rank 2.")
        if self.c1a.ndim != 2 or self.c1b.ndim != 2:
            raise ValueError("c1a and c1b must have rank 2.")
        if self.mo_coeff_b.shape != (self.norb, self.norb):
            raise ValueError("mo_coeff_b must contain the full beta orbital rotation.")
        if self.mo_coeff_a.shape[0] != self.norb or self.mo_coeff_a.shape[1] < self.nocc[0]:
            raise ValueError(
                "mo_coeff_a must contain the occupied alpha orbitals in the full basis."
            )
        if self.k.ndim != 2:
            raise ValueError(f"k must have rank 2, got shape {self.k.shape}.")
        combined_dim = sum(self.pair_dim)
        if self.k.shape != (combined_dim, combined_dim):
            raise ValueError(
                f"k must have shape {(combined_dim, combined_dim)}, got {self.k.shape}."
            )
        if jnp.issubdtype(self.k.dtype, jnp.complexfloating):
            raise ValueError("UcisdKTrial currently requires a real K matrix.")

    def tree_flatten(self):
        return (self.mo_coeff_a, self.mo_coeff_b, self.c1a, self.c1b, self.k), None

    def as_spin_blocks(self):
        """Expose K's three blocks to a caller using spin-block measurements."""
        da, _ = self.pair_dim
        a = self.c1a.shape
        b = self.c1b.shape
        return UcisdTrial(
            self.mo_coeff_a,
            self.mo_coeff_b,
            self.c1a,
            self.c1b,
            self.k[:da, :da].reshape(*a, *a),
            self.k[:da, da:].reshape(*a, *b),
            self.k[da:, da:].reshape(*b, *b),
        )

    @classmethod
    def tree_unflatten(cls, aux, children):
        del aux
        return cls(*children)


def get_rdm1(trial_data: _UcisdSpace) -> jax.Array:
    """Return the UHF reference density matrices in the alpha orbital basis."""
    norb = trial_data.norb
    noa, nob = trial_data.nocc
    occ_a = jnp.arange(norb) < noa
    c_b = trial_data.mo_coeff_b
    dm_a = jnp.diag(occ_a)
    dm_b = c_b[:, :nob] @ c_b[:, :nob].conj().T
    return jnp.stack((dm_a, dm_b), axis=0)


def combined_pair_vector(
    trial_data: _UcisdSpace,
    matrix_a: jax.Array,
    matrix_b: jax.Array,
) -> jax.Array:
    expected_a = (trial_data.nocc[0], trial_data.nvir[0])
    expected_b = (trial_data.nocc[1], trial_data.nvir[1])
    if matrix_a.shape != expected_a or matrix_b.shape != expected_b:
        raise ValueError(
            f"matrix pair must have shapes {expected_a} and {expected_b}, got "
            f"{matrix_a.shape} and {matrix_b.shape}."
        )
    return jnp.concatenate((matrix_a.reshape(-1), matrix_b.reshape(-1)))


def k_apply(
    trial_data: UcisdKTrial,
    matrix_a: jax.Array,
    matrix_b: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Apply the exact combined UCISD kernel to alpha/beta pair matrices."""
    vector = combined_pair_vector(trial_data, matrix_a, matrix_b)
    applied = apply_pair_kernel(trial_data.k, vector)
    da, _ = trial_data.pair_dim
    shape_a = (trial_data.nocc[0], trial_data.nvir[0])
    shape_b = (trial_data.nocc[1], trial_data.nvir[1])
    return applied[:da].reshape(shape_a), applied[da:].reshape(shape_b)


def k_quadratic(
    trial_data: UcisdKTrial,
    matrix_a: jax.Array,
    matrix_b: jax.Array,
    applied: tuple[jax.Array, jax.Array] | None = None,
) -> jax.Array:
    """Return ``0.5 * z.T @ K @ z`` using a bilinear contraction."""
    if applied is None:
        applied = k_apply(trial_data, matrix_a, matrix_b)
    applied_a, applied_b = applied
    dtype = (
        jnp.complex128
        if jnp.issubdtype(matrix_a.dtype, jnp.complexfloating)
        or jnp.issubdtype(matrix_b.dtype, jnp.complexfloating)
        else jnp.float64
    )
    quadratic = jnp.sum(matrix_a * applied_a, dtype=dtype)
    quadratic += jnp.sum(matrix_b * applied_b, dtype=dtype)
    return 0.5 * quadratic


def _collinear_overlap(walkers, trial_data, quadratic):
    wa, wb = walkers
    noa, nob = trial_data.nocc
    wb = trial_data.mo_coeff_b.T @ wb[:, :nob]
    woa, wob = wa[:noa], wb[:nob]
    ga = jnp.linalg.solve(woa.T, wa.T)[:, noa : noa + trial_data.nvir[0]]
    gb = jnp.linalg.solve(wob.T, wb.T)[:, nob : nob + trial_data.nvir[1]]
    singles = jnp.einsum("ia,ia->", trial_data.c1a, ga) + jnp.einsum("ia,ia->", trial_data.c1b, gb)
    det = jnp.linalg.det(woa) * jnp.linalg.det(wob)
    return det * (1.0 + singles + quadratic(trial_data, ga, gb))


def _restricted_overlap(walker, trial_data, quadratic):
    noa, nob = trial_data.nocc
    return _collinear_overlap((walker[:, :noa], walker[:, :nob]), trial_data, quadratic)


def k_overlap_r(walker: jax.Array, trial_data: UcisdKTrial) -> jax.Array:
    return _restricted_overlap(walker, trial_data, k_quadratic)


def make_ucisd_k_trial_data(data: Mapping[str, Any], sys: System) -> UcisdKTrial:
    """Build an exact combined-K UCISD trial from K or dense spin blocks."""
    del sys
    if "k" in data:
        kernel = jnp.asarray(data["k"])
    elif all(key in data for key in ("ci2aa", "ci2ab", "ci2bb")):
        kernel = build_ucisd_kernel(data["ci2aa"], data["ci2ab"], data["ci2bb"])
    else:
        raise KeyError("K-native UCISD trial data requires 'k' or all three dense ci2 blocks.")

    c1a = jnp.asarray(data["ci1a"] if "ci1a" in data else data["c1a"])
    c1b = jnp.asarray(data["ci1b"] if "ci1b" in data else data["c1b"])
    if any(jnp.iscomplexobj(x) for x in (kernel, c1a, c1b)):
        raise ValueError("UcisdKTrial requires real singles amplitudes and a real K matrix.")
    return UcisdKTrial(
        mo_coeff_a=jnp.asarray(data["mo_coeff_a"]),
        mo_coeff_b=jnp.asarray(data["mo_coeff_b"]),
        c1a=c1a.astype(jnp.float64),
        c1b=c1b.astype(jnp.float64),
        k=kernel.astype(jnp.float64),
    )


def make_ucisd_k_trial_ops(sys: System) -> TrialOps:
    """Build combined-K UCISD trial operations for restricted walkers."""
    if sys.walker_kind.lower() != "restricted":
        raise ValueError(
            "UCISD K trial currently supports only restricted walkers, got: " f"{sys.walker_kind}"
        )
    return TrialOps(overlap=k_overlap_r, get_rdm1=get_rdm1)


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class UcisdTrial(_UcisdSpace):
    """
    Unrestricted CISD trial in an MO basis where the reference
    determinant occupies the first nocc[0] alpha and nocc[1] beta orbitals.

    Each spin basis is ordered [occupied | retained virtual | discarded virtual].
    nvir counts retained trial virtuals; norb remains the full Hamiltonian dimension.

    Arrays:
      mo_coeff_b: (norb, norb), full beta-to-alpha orbital rotation
      c1a : (nocc[0], nvir[0])                      singles coefficients c_{i,alpha a,alpha}
      c1b : (nocc[1], nvir[1])                      singles coefficients c_{i,beta  a,beta }
      c2aa: (nocc[0], nvir[0], nocc[0], nvir[0])    doubles coefficients c_{i,alpha a,alpha j,alpha b,alpha}
      c2ab: (nocc[0], nvir[0], nocc[1], nvir[1])    doubles coefficients c_{i,alpha a,alpha j,beta  b,beta }
      c2bb: (nocc[1], nvir[1], nocc[1], nvir[1])    doubles coefficients c_{i,beta  a,beta  j,beta  b,beta }
    """

    mo_coeff_a: jax.Array
    mo_coeff_b: jax.Array
    c1a: jax.Array
    c1b: jax.Array
    c2aa: jax.Array
    c2ab: jax.Array
    c2bb: jax.Array

    def tree_flatten(self):
        return (
            self.mo_coeff_a,
            self.mo_coeff_b,
            self.c1a,
            self.c1b,
            self.c2aa,
            self.c2ab,
            self.c2bb,
        ), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        (
            mo_coeff_a,
            mo_coeff_b,
            c1a,
            c1b,
            c2aa,
            c2ab,
            c2bb,
        ) = children
        return cls(
            mo_coeff_a=mo_coeff_a,
            mo_coeff_b=mo_coeff_b,
            c1a=c1a,
            c1b=c1b,
            c2aa=c2aa,
            c2ab=c2ab,
            c2bb=c2bb,
        )


def _spin_block_quadratic(trial, ga, gb):
    return (
        0.5 * jnp.sum(apply_doubles(trial.c2aa, ga) * ga)
        + 0.5 * jnp.sum(apply_doubles(trial.c2bb, gb) * gb)
        + jnp.sum(apply_doubles(trial.c2ab, ga) * gb)
    )


def overlap_r(walker: jax.Array, trial_data: UcisdTrial | UcisdKTrial) -> jax.Array:
    quadratic = k_quadratic if isinstance(trial_data, UcisdKTrial) else _spin_block_quadratic
    return _restricted_overlap(walker, trial_data, quadratic)


def overlap_u(walker: tuple[jax.Array, jax.Array], trial_data: UcisdTrial) -> jax.Array:
    return _collinear_overlap(walker, trial_data, _spin_block_quadratic)


def overlap_g(walker: jax.Array, trial_data: UcisdTrial) -> jax.Array:
    n_oa, n_ob = trial_data.nocc
    norb = trial_data.norb
    c1a = trial_data.c1a
    c1b = trial_data.c1b
    c2aa = trial_data.c2aa
    c2ab = trial_data.c2ab
    c2bb = trial_data.c2bb
    c_a = trial_data.mo_coeff_a
    c_b = trial_data.mo_coeff_b

    _, ci1A, ci2AA = n_oa, c1a, c2aa
    noccB, ci1B, ci2BB = n_ob, c1b, c2bb
    ci2AB = c2ab

    w = jnp.vstack(
        [
            walker[:norb],
            c_b.T @ walker[norb:, :],
        ]
    )  # put walker_dn in the basis of alpha reference

    Atrial, Btrial = (
        c_a[:, :n_oa],
        c_b[:, :n_ob],
    )
    bra = jnp.block([[Atrial, 0 * Btrial], [0 * Atrial, Btrial]])
    o0 = jnp.linalg.det(bra.T.conj() @ walker)

    bra = jnp.block(
        [
            [Atrial, 0 * Btrial],
            [
                0 * Atrial,
                (c_b.T @ c_b)[:, :noccB],
            ],
        ]
    )

    g = (w @ jnp.linalg.inv(bra.T.conj() @ w) @ bra.T.conj()).T

    g_aa = g[:n_oa, n_oa : n_oa + trial_data.nvir[0]]
    g_bb = g[norb : norb + n_ob, norb + n_ob : norb + n_ob + trial_data.nvir[1]]
    g_ab = g[:n_oa, norb + n_ob : norb + n_ob + trial_data.nvir[1]]
    g_ba = g[norb : norb + n_ob, n_oa : n_oa + trial_data.nvir[0]]

    o1 = jnp.einsum("ia,ia", ci1A, g_aa) + jnp.einsum(
        "ia,ia",
        ci1B,
        g_bb,
    )

    # AA
    o2 = jnp.einsum("iajb, ia, jb", ci2AA, g_aa, g_aa)

    # BB
    o2 += jnp.einsum("iajb, ia, jb", ci2BB, g_bb, g_bb)

    # AB
    o2 += 2.0 * jnp.einsum("iajb, ia, jb", ci2AB, g_aa, g_bb)
    o2 -= 2.0 * jnp.einsum("iajb, ib, ja", ci2AB, g_ab, g_ba)

    return (1.0 + o1 + 0.5 * o2) * o0


def make_ucisd_trial_ops(sys: System) -> TrialOps:
    wk = sys.walker_kind.lower()

    if wk == "restricted":
        overlap_fn = overlap_r
    elif wk == "unrestricted":
        overlap_fn = overlap_u
    elif wk == "generalized":
        overlap_fn = overlap_g
    else:
        raise ValueError(f"unknown walker_kind: {sys.walker_kind}")
    return TrialOps(
        overlap=overlap_fn,
        get_rdm1=get_rdm1,
    )


def make_ucisd_trial_data(data: Mapping[str, Any], sys: System) -> UcisdTrial:
    """Build a spin-block trial for unrestricted/generalized walkers and raw-tensor operations."""
    return UcisdTrial(
        mo_coeff_a=jnp.asarray(data["mo_coeff_a"]),
        mo_coeff_b=jnp.asarray(data["mo_coeff_b"]),
        c1a=jnp.asarray(data["ci1a"]),
        c1b=jnp.asarray(data["ci1b"]),
        c2aa=jnp.asarray(data["ci2aa"]),
        c2ab=jnp.asarray(data["ci2ab"]),
        c2bb=jnp.asarray(data["ci2bb"]),
    )
