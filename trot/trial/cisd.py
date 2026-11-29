from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, tree_util

from ..core.ops import TrialOps
from ..core.system import System
from .doubles_contract import apply_pair_kernel


def build_spin_adapted_kernel(ci2: jax.Array) -> jax.Array:
    """Return the restricted CISD pair-space kernel ``K = 2 C - C_ex``.

    ``ci2`` is ordered as ``ci2[i, a, j, b]`` and the returned matrix is
    ordered by the flattened pair indices ``(i, a)`` and ``(j, b)``.
    """
    ci2 = jnp.asarray(ci2)
    if ci2.ndim != 4:
        raise ValueError(f"ci2 must have rank 4, got shape {ci2.shape}.")
    nocc, nvir, nocc_2, nvir_2 = ci2.shape
    if (nocc_2, nvir_2) != (nocc, nvir):
        raise ValueError(f"ci2 must have shape (nocc, nvir, nocc, nvir), got {ci2.shape}.")

    pair_dim = int(nocc * nvir)
    direct = ci2.reshape(pair_dim, pair_dim)
    exchange = jnp.transpose(ci2, (0, 3, 2, 1)).reshape(pair_dim, pair_dim)
    return 2.0 * direct - exchange


def host_spin_adapted_kernel(
    amplitudes: np.ndarray, *, order: Literal["C", "F"] = "C"
) -> np.ndarray:
    """Build real K a slab at a time for transfer to a device or LAPACK."""
    amplitudes = np.asarray(amplitudes)
    if amplitudes.ndim != 4:
        raise ValueError(f"restricted doubles amplitudes must have rank 4, got {amplitudes.shape}.")
    nocc, nvir, nocc_2, nvir_2 = amplitudes.shape
    if (nocc_2, nvir_2) != (nocc, nvir):
        raise ValueError(
            "restricted doubles amplitudes must have shape "
            f"{(nocc, nvir, nocc, nvir)}, got {amplitudes.shape}."
        )
    if np.iscomplexobj(amplitudes):
        raise ValueError("The spin-adapted kernel requires real amplitudes.")
    amplitudes = np.asarray(amplitudes, dtype=np.float64)

    # Form K_(ia,jb) = 2 A_(ia,jb) - A_(ib,ja) one occupied slab at a
    # time, avoiding a second full exchange-permuted amplitude tensor.
    pair_dim = nocc * nvir
    kernel = np.empty((pair_dim, pair_dim), dtype=np.float64, order=order)
    for occupied in range(nocc):
        slab = amplitudes[occupied]
        kernel[occupied * nvir : (occupied + 1) * nvir] = (
            2.0 * slab - slab.transpose(2, 1, 0)
        ).reshape(nvir, pair_dim)
    return kernel


class _CisdSpace:
    """Active and full orbital ranges shared by restricted CISD trials."""

    ci1: jax.Array
    nocc_t_core: int
    nvir_t_outer: int

    @property
    def nocc(self) -> int:
        """Number of active occupied orbitals."""
        return int(self.ci1.shape[0])

    @property
    def nvir(self) -> int:
        """Number of active virtual orbitals."""
        return int(self.ci1.shape[1])

    @property
    def nocc_full(self) -> int:
        """Number of occupied orbitals in the full AFQMC correlation space."""
        return int(self.nocc_t_core + self.nocc)

    @property
    def nvir_full(self) -> int:
        """Number of virtual orbitals in the full AFQMC correlation space."""
        return int(self.nvir + self.nvir_t_outer)

    @property
    def norb(self) -> int:
        """Number of orbitals in the full AFQMC correlation space."""
        return int(self.nocc_full + self.nvir_full)

    @property
    def occ_act_slice(self) -> slice:
        return slice(self.nocc_t_core, self.nocc_full)

    @property
    def vir_act_slice(self) -> slice:
        return slice(self.nocc_full, self.nocc_full + self.nvir)

    @property
    def norb_act(self) -> int:
        return int(self.nocc + self.nvir)


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class CisdKTrial(_CisdSpace):
    """Restricted CISD trial stored directly as its spin-adapted K matrix.

    The dense doubles tensor is replaced by

    ``K_(ia,jb) = 2 c_(ia,jb) - c_(ib,ja)``.

    This is the default real restricted guide. It evaluates the full doubles
    contribution without retaining ``ci2`` or diagonalizing K.
    """

    ci1: jax.Array
    k: jax.Array
    nocc_t_core: int = 0
    nvir_t_outer: int = 0

    def __post_init__(self) -> None:
        # JAX transformations may reconstruct registered PyTrees once with
        # opaque placeholder leaves while inferring axes.
        if not all(hasattr(value, "ndim") for value in (self.ci1, self.k)):
            return

        if self.ci1.ndim != 2:
            raise ValueError(f"ci1 must have rank 2, got shape {self.ci1.shape}.")
        if self.k.ndim != 2:
            raise ValueError(f"k must have rank 2, got shape {self.k.shape}.")
        pair_dim = self.nocc * self.nvir
        if self.k.shape != (pair_dim, pair_dim):
            raise ValueError(f"k must have shape {(pair_dim, pair_dim)}, got {self.k.shape}.")
        if jnp.issubdtype(self.k.dtype, jnp.complexfloating):
            raise ValueError("CisdKTrial currently requires a real K matrix.")
        if self.nocc_t_core < 0 or self.nvir_t_outer < 0:
            raise ValueError("nocc_t_core and nvir_t_outer must be nonnegative.")

    @property
    def pair_dim(self) -> int:
        return int(self.nocc * self.nvir)

    def tree_flatten(self):
        children = (self.ci1, self.k)
        aux = (self.nocc_t_core, self.nvir_t_outer)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        nocc_t_core, nvir_t_outer = aux
        ci1, k = children
        return cls(
            ci1=ci1,
            k=k,
            nocc_t_core=nocc_t_core,
            nvir_t_outer=nvir_t_outer,
        )


def get_rdm1(trial_data: _CisdSpace) -> jax.Array:
    """Return the restricted reference determinant density matrix."""
    occ = jnp.arange(trial_data.norb) < trial_data.nocc_full
    dm = jnp.diag(occ)
    return jnp.stack([dm, dm], axis=0).astype(float)


def k_apply(trial_data: CisdKTrial, matrix: jax.Array) -> jax.Array:
    """Return ``K @ matrix`` using the stored K precision.

    K is real, so real and imaginary components are contracted separately.
    The operation is bilinear; no complex conjugation is applied.
    """
    expected_shape = (trial_data.nocc, trial_data.nvir)
    if matrix.shape != expected_shape:
        raise ValueError(f"matrix must have shape {expected_shape}, got {matrix.shape}.")

    return apply_pair_kernel(trial_data.k, matrix.reshape(-1)).reshape(expected_shape)


def k_quadratic(
    trial_data: CisdKTrial,
    matrix: jax.Array,
    applied: jax.Array | None = None,
) -> jax.Array:
    """Return the bilinear contraction ``matrix.T @ K @ matrix``."""
    if applied is None:
        applied = k_apply(trial_data, matrix)
    accumulator_dtype = (
        jnp.complex128 if jnp.issubdtype(matrix.dtype, jnp.complexfloating) else jnp.float64
    )
    return jnp.sum(matrix * applied, dtype=accumulator_dtype)


def _restricted_overlap(walker, trial_data, quadratic):
    wocc = walker[: trial_data.nocc_full, :]
    green = jnp.linalg.solve(wocc.T, walker.T)
    x = green[trial_data.occ_act_slice, trial_data.vir_act_slice]
    singles = jnp.einsum("ia,ia->", trial_data.ci1, x)
    det = jnp.linalg.det(wocc)
    return (1.0 + 2.0 * singles + quadratic(trial_data, x)) * det * det


def k_overlap_r(walker: jax.Array, trial_data: CisdKTrial) -> jax.Array:
    return _restricted_overlap(walker, trial_data, k_quadratic)


def make_cisd_k_trial_data(data: Mapping[str, Any], sys: System) -> CisdKTrial:
    """Build an exact K-native trial from ``k`` or a temporary dense ``ci2``.

    The returned trial always stores ``ci1`` and K in float64. If ``ci2`` is
    supplied, it is used only to construct K and is not retained by the trial.
    """
    del sys

    ci1 = jnp.asarray(data["ci1"])
    if jnp.iscomplexobj(ci1):
        raise ValueError("CisdKTrial requires real singles amplitudes.")
    if "k" in data:
        kernel = jnp.asarray(data["k"])
    elif "ci2" in data:
        ci2 = data["ci2"]
        if isinstance(ci2, np.ndarray):
            kernel = jnp.asarray(host_spin_adapted_kernel(ci2))
        else:
            if jnp.iscomplexobj(ci2):
                raise ValueError("CisdKTrial requires a real K matrix.")
            kernel = build_spin_adapted_kernel(jnp.asarray(ci2, dtype=jnp.float64))
    else:
        raise KeyError("K-native CISD trial data requires 'k' or 'ci2'.")

    if jnp.iscomplexobj(kernel):
        raise ValueError("CisdKTrial requires a real K matrix.")
    nocc_t_core = int(jnp.asarray(data.get("nocc_t_core", 0)).item())
    nvir_t_outer = int(jnp.asarray(data.get("nvir_t_outer", 0)).item())
    return CisdKTrial(
        ci1=ci1.astype(jnp.float64),
        k=kernel.astype(jnp.float64),
        nocc_t_core=nocc_t_core,
        nvir_t_outer=nvir_t_outer,
    )


def make_cisd_k_trial_ops(sys: System) -> TrialOps:
    """Build restricted, closed-shell trial operations for ``CisdKTrial``."""
    if sys.nup != sys.ndn:
        raise ValueError("Restricted CISD K trial requires nup == ndn.")
    if sys.walker_kind.lower() != "restricted":
        raise ValueError(
            f"CISD K trial currently supports only restricted walkers, got: {sys.walker_kind}"
        )
    return TrialOps(overlap=k_overlap_r, get_rdm1=get_rdm1)


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class CisdTrial(_CisdSpace):
    """
    Restricted CISD trial in an MO basis where the reference
    determinant occupies the first ``nocc_full`` orbitals.

    Arrays:
      ci1: (nocc_act, nvir_act)                 singles coefficients c_{i a}
      ci2: (nocc_act, nvir_act, nocc_act, nvir_act)
           doubles coefficients c_{i a j b}

    Layout in the full AFQMC correlation space:
      [trial-core | trial-active-occ | trial-active-vir | trial-outer]

    The CI amplitudes refer only to the active occupied/virtual blocks.
    """

    ci1: jax.Array
    ci2: jax.Array
    nocc_t_core: int = 0
    nvir_t_outer: int = 0

    def tree_flatten(self):
        children = (self.ci1, self.ci2)
        aux = (self.nocc_t_core, self.nvir_t_outer)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        nocc_t_core, nvir_t_outer = aux
        ci1, ci2 = children
        return cls(
            ci1=ci1,
            ci2=ci2,
            nocc_t_core=nocc_t_core,
            nvir_t_outer=nvir_t_outer,
        )


def _raw_doubles_apply(ci2, x, *, low_memory=False):
    """Apply direct and exchange doubles to one or more occupied–virtual matrices."""
    if low_memory:
        # Scan occupied slabs without flattening or permuting the four-index tensor.
        zero = jnp.zeros(ci2.shape[2:], dtype=jnp.result_type(ci2, x))

        def accumulate(carry, slab):
            direct, exchange = carry
            ci2_i, x_i = slab
            direct += jnp.einsum("ajb,a->jb", ci2_i, x_i)
            exchange += jnp.einsum("ajb,b->ja", ci2_i, x_i)
            return (direct, exchange), None

        return lax.scan(accumulate, (zero, zero), (ci2, x))[0]

    def apply(v):
        direct = jnp.einsum("iajb,...ia->...jb", ci2, v)
        exchange = jnp.einsum("iajb,...ib->...ja", ci2, v)
        return direct, exchange

    if jnp.iscomplexobj(x) and not jnp.iscomplexobj(ci2):
        dr, er = apply(x.real)
        di, ei = apply(x.imag)
        return lax.complex(dr, di), lax.complex(er, ei)
    return apply(x)


def _raw_quadratic(trial_data, x, *, low_memory=False):
    direct, exchange = _raw_doubles_apply(trial_data.ci2, x, low_memory=low_memory)
    return jnp.sum(x * (2.0 * direct - exchange))


def overlap_r_high_complex(walker: jax.Array, trial_data: CisdTrial | CisdKTrial) -> jax.Array:
    quadratic = k_quadratic if isinstance(trial_data, CisdKTrial) else _raw_quadratic
    return _restricted_overlap(walker, trial_data, quadratic)


def overlap_r_high(walker: jax.Array, trial_data: CisdTrial | CisdKTrial) -> jax.Array:
    value = overlap_r_high_complex(walker, trial_data)
    # The raw real/imaginary entry point also returns a complex overlap for real walkers.
    return value if isinstance(trial_data, CisdKTrial) else value.astype(jnp.result_type(value, 1j))


def overlap_r_low(walker: jax.Array, trial_data: CisdTrial | CisdKTrial) -> jax.Array:
    if isinstance(trial_data, CisdKTrial):
        return k_overlap_r(walker, trial_data)
    return _restricted_overlap(walker, trial_data, partial(_raw_quadratic, low_memory=True))


overlap_r = overlap_r_high
overlap_r_high_realimag = overlap_r_high


def make_cisd_trial_ops(sys: System, memory_mode: Literal["high", "low"] = "high") -> TrialOps:
    if sys.nup != sys.ndn:
        raise ValueError("Restricted CISD trial requires nup == ndn.")
    if sys.walker_kind.lower() != "restricted":
        raise ValueError(
            f"CISD trial currently supports only restricted walkers, got: {sys.walker_kind}"
        )
    if memory_mode not in ("high", "low"):
        raise ValueError(f"Unsupported CISD trial memory_mode: {memory_mode!r}")

    overlap = overlap_r_low if memory_mode == "low" else overlap_r_high
    return TrialOps(overlap=overlap, get_rdm1=get_rdm1)


def make_cisd_trial_data(data: Mapping[str, Any], sys: System) -> CisdTrial:
    """Build the four-index trial for callers that operate on raw CI amplitudes."""
    ci1 = jnp.asarray(data["ci1"])
    ci2 = jnp.asarray(data["ci2"])
    nocc_t_core = int(jnp.asarray(data.get("nocc_t_core", 0)).item())
    nvir_t_outer = int(jnp.asarray(data.get("nvir_t_outer", 0)).item())
    return CisdTrial(
        ci1=ci1,
        ci2=ci2,
        nocc_t_core=nocc_t_core,
        nvir_t_outer=nvir_t_outer,
    )


def _slice_virtual_amplitudes(trial, keep, outer):
    ci1 = trial.ci1[:, :keep]
    if isinstance(trial, CisdKTrial):
        tensor = trial.k.reshape(trial.nocc, trial.nvir, trial.nocc, trial.nvir)
        size = ci1.size
        k = tensor[:, :keep, :, :keep].reshape(size, size)
        return replace(trial, ci1=ci1, k=k, nvir_t_outer=outer)
    ci2 = trial.ci2[:, :keep, :, :keep]
    return replace(trial, ci1=ci1, ci2=ci2, nvir_t_outer=outer)


def slice_trial_level(
    trial: CisdTrial | CisdKTrial, nvir_keep: int | None
) -> CisdTrial | CisdKTrial:
    """
    Return a trial object whose ci1/ci2 are sliced to keep only the first nvir_keep virtuals.

    The full orbital space is preserved: active virtuals outside the kept amplitude
    prefix are moved into nvir_t_outer.
    """
    if nvir_keep is None:
        return trial

    return _slice_virtual_amplitudes(
        trial, nvir_keep, trial.nvir_t_outer + (trial.nvir - nvir_keep)
    )


def slice_trial_orbital_prefix(
    trial: CisdTrial | CisdKTrial, nvir_keep: int | None
) -> CisdTrial | CisdKTrial:
    """
    Return a trial object for an orbital-prefix level with nocc_full+nvir_keep orbitals.

    This is different from slice_trial_level: here the orbital space itself is
    truncated, so nvir_t_outer is kept only when the requested virtual prefix
    extends beyond the active CI-amplitude virtual block.
    """
    if nvir_keep is None:
        return trial
    if nvir_keep < 0 or nvir_keep > trial.nvir_full:
        raise ValueError(f"nvir_keep={nvir_keep} must be in [0, {trial.nvir_full}] for this trial.")

    nvir_amp_keep = min(int(nvir_keep), trial.nvir)
    nvir_outer_keep = int(nvir_keep) - nvir_amp_keep
    return _slice_virtual_amplitudes(trial, nvir_amp_keep, nvir_outer_keep)
