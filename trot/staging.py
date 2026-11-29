from __future__ import annotations

import copy
import json
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Tuple, TypeAlias, Union, cast

import h5py
import numpy as np
from numpy.typing import ArrayLike, NDArray

print = partial(print, flush=True)

from .cc_amplitudes import CcAmplitudes, connected_amplitudes, thouless_reference
from .ham.chol import HamBasis

if TYPE_CHECKING:
    from .cisd_workflow import CcModeConfig, PreparedCisdModes, _ModeRequests

# This file contains staging utilities to convert pyscf mf/cc objects
# into serializable data classes representing Hamiltonian and trial
# wavefunction inputs which can be used for building AFQMC objects.

Array: TypeAlias = NDArray[Any]
TrialFrozen: TypeAlias = int | NDArray | tuple[NDArray, NDArray]

# to keep track of format versions when loading/saving staged inputs
STAGE_FORMAT_VERSION = 2


def _stage_begin(message: str) -> float:
    print(f"[stage] {message}...")
    return time.time()


def _stage_end(start: float, message: str, *, details: str | None = None) -> None:
    suffix = f" | {details}" if details else ""
    print(f"[stage] {message} in {time.time() - start:.2f}s{suffix}")


def _normalize_frozen_list(frozen: Any, *, nmo: int) -> NDArray:
    frozen_arr = np.asarray(frozen, dtype=np.int64)
    if frozen_arr.ndim != 1:
        raise ValueError("cc.frozen must be a one-dimensional list of MO indices.")
    if frozen_arr.size == 0:
        return frozen_arr

    frozen_arr = np.sort(frozen_arr)
    if np.unique(frozen_arr).size != frozen_arr.size:
        raise ValueError("cc.frozen contains duplicate MO indices.")
    if frozen_arr[0] < 0 or frozen_arr[-1] >= nmo:
        raise ValueError(f"cc.frozen indices must lie in [0, {nmo}).")

    return frozen_arr


def _mo_coeff_signature(mo_coeff: Any) -> tuple[tuple[int, ...], ...]:
    if isinstance(mo_coeff, (tuple, list)) or np.ndim(mo_coeff) == 3:
        return tuple(tuple(int(dim) for dim in np.asarray(block).shape) for block in mo_coeff)
    return (tuple(int(dim) for dim in np.asarray(mo_coeff).shape),)


def _mo_coeff_nmo(mo_coeff: Any) -> int:
    if isinstance(mo_coeff, (tuple, list)):
        shapes = [np.asarray(block).shape for block in mo_coeff]
        if len(shapes) == 0:
            raise ValueError("Spin-separated MO coefficients cannot be empty.")
        if any(len(shape) == 0 for shape in shapes):
            raise ValueError("MO coefficient blocks must have at least one dimension.")
        nmo = int(shapes[0][-1])
        if any(int(shape[-1]) != nmo for shape in shapes):
            raise ValueError(
                "Spin-separated MO coefficient blocks must have the same number of orbitals."
            )
        return nmo

    shape = np.asarray(mo_coeff).shape
    if len(shape) == 0:
        raise ValueError("MO coefficients must have at least one dimension.")
    return int(shape[-1])


def _copy_scf_with_cc_mo_coeff(cc: Any, mf: Any) -> Any:
    if not hasattr(cc, "mo_coeff") or cc.mo_coeff is None:
        return mf

    cc_sig = _mo_coeff_signature(cc.mo_coeff)
    mf_sig = _mo_coeff_signature(mf.mo_coeff)
    if cc_sig != mf_sig:
        raise ValueError(
            "CC object mo_coeff shape does not match the underlying SCF mo_coeff shape: "
            f"{cc_sig} != {mf_sig}."
        )

    mf_copy = copy.copy(mf)
    mf_copy.mo_coeff = cc.mo_coeff
    return mf_copy


def _freeze_core_from_mo_cholesky(
    *,
    h0: float,
    h1: NDArray,
    chol: NDArray,
    norb_frozen: int,
    nelec: Tuple[int, int],
) -> tuple[float, NDArray, NDArray, Tuple[int, int]]:
    nmo = int(h1.shape[0])
    if h1.shape != (nmo, nmo):
        raise ValueError(f"h1 must be square, got shape {h1.shape}.")
    if chol.ndim != 3 or chol.shape[1:] != (nmo, nmo):
        raise ValueError(f"chol must have shape (nchol, {nmo}, {nmo}), got {chol.shape}.")
    if norb_frozen < 0:
        raise ValueError(f"norb_frozen must be non-negative, got {norb_frozen}.")
    if norb_frozen > min(nelec):
        raise ValueError(f"norb_frozen={norb_frozen} exceeds min(nelec)={min(nelec)}")
    if norb_frozen >= nmo:
        raise ValueError(f"norb_frozen={norb_frozen} leaves no active orbitals (nmo={nmo}).")
    if norb_frozen == 0:
        return float(h0), np.asarray(h1), np.asarray(chol), nelec

    nelec_active = (int(nelec[0] - norb_frozen), int(nelec[1] - norb_frozen))
    if nelec_active[0] < 0 or nelec_active[1] < 0:
        raise ValueError(
            f"norb_frozen={norb_frozen} leaves negative active electron count "
            f"{nelec_active} from nelec={nelec}."
        )
    if sum(nelec_active) <= 0:
        raise ValueError("Frozen core left no active electrons.")

    core = slice(0, norb_frozen)
    act = slice(norb_frozen, nmo)

    chol_core = np.asarray(chol[:, core, core])
    chol_act = np.asarray(chol[:, act, act])
    chol_act_core = np.asarray(chol[:, act, core])
    chol_core_act = np.asarray(chol[:, core, act])

    core_trace = np.trace(chol_core, axis1=1, axis2=2)
    vj = 2.0 * np.einsum("x,xpq->pq", core_trace, chol_act, optimize=True)
    vk = np.einsum("xpi,xiq->pq", chol_act_core, chol_core_act, optimize=True)

    h1_eff = np.asarray(h1[act, act]) + vj - vk

    e1_core = 2.0 * np.trace(np.asarray(h1[core, core]))
    ej_core = 2.0 * np.dot(core_trace, core_trace)
    ek_core = np.einsum("xij,xji->", chol_core, chol_core, optimize=True)
    ecore = float(np.real(h0 + e1_core + ej_core - ek_core))

    return ecore, np.asarray(h1_eff), np.array(chol_act, copy=True), nelec_active


def _infer_restricted_trial_freeze_from_cc(
    *,
    cc_frozen: Any,
    nmo_full: int,
    nocc_full: int,
    norb_frozen: int,
    t1_shape: tuple[int, int],
) -> tuple[int, int]:
    frozen = _normalize_frozen_list(cc_frozen, nmo=nmo_full)
    occ_frozen = frozen[frozen < nocc_full]
    vir_frozen = frozen[frozen >= nocc_full]

    nocc_cc_frozen = int(occ_frozen.size)
    nvir_cc_frozen = int(vir_frozen.size)

    if occ_frozen.size and not np.array_equal(
        occ_frozen, np.arange(nocc_cc_frozen, dtype=np.int64)
    ):
        raise ValueError(
            "Occupied orbitals in list-valued cc.frozen must form a contiguous prefix."
        )

    vir_expected = np.arange(nmo_full - nvir_cc_frozen, nmo_full, dtype=np.int64)
    if vir_frozen.size and not np.array_equal(vir_frozen, vir_expected):
        raise ValueError("Virtual orbitals in list-valued cc.frozen must form a contiguous suffix.")

    if norb_frozen > nocc_cc_frozen:
        raise ValueError("norb_frozen cannot exceed the number of occupied orbitals frozen in CC.")

    nocc_act_expected = nocc_full - nocc_cc_frozen
    nvir_act_expected = (nmo_full - nocc_full) - nvir_cc_frozen
    if t1_shape != (nocc_act_expected, nvir_act_expected):
        raise ValueError("cc.frozen is inconsistent with the CC singles amplitude shape.")

    nocc_t_core = nocc_cc_frozen - norb_frozen
    nvir_t_outer = nvir_cc_frozen
    return nocc_t_core, nvir_t_outer


def modified_cholesky(
    mat: Array,
    max_error: float = 1e-6,
) -> Array:
    """Modified cholesky decomposition for a given matrix.

    Args:
        mat (Array): Matrix to decompose.
        max_error (float, optional): Maximum error allowed. Defaults to 1e-6.

    Returns:
        Array: Cholesky vectors.
    """
    diag = mat.diagonal()
    norb = int(((-1 + (1 + 8 * mat.shape[0]) ** 0.5) / 2))
    size = mat.shape[0]
    nchol_max = size
    chol_vecs = np.zeros((nchol_max, nchol_max))
    # ndiag = 0
    nu = np.argmax(diag)
    delta_max = diag[nu]
    Mapprox = np.zeros(size)
    chol_vecs[0] = np.copy(mat[nu]) / delta_max**0.5

    nchol = 0
    while abs(delta_max) > max_error and (nchol + 1) < nchol_max:
        Mapprox += chol_vecs[nchol] * chol_vecs[nchol]
        delta = diag - Mapprox
        nu = np.argmax(np.abs(delta))
        delta_max = np.abs(delta[nu])
        R = np.dot(chol_vecs[: nchol + 1, nu], chol_vecs[: nchol + 1, :])
        chol_vecs[nchol + 1] = (mat[nu] - R) / (delta_max + 1e-10) ** 0.5
        nchol += 1

    chol0 = chol_vecs[:nchol]
    nchol = chol0.shape[0]
    chol = np.zeros((nchol, norb, norb))
    for i in range(nchol):
        for m in range(norb):
            for n in range(m + 1):
                triind = m * (m + 1) // 2 + n
                chol[i, m, n] = chol0[i, triind]
                chol[i, n, m] = chol0[i, triind]
    return chol


def chunked_cholesky(mol, max_error=1e-6, verbose=False, cmax=10) -> NDArray:
    """Modified cholesky decomposition from pyscf eris.

    See, e.g. [Motta17]_

    Only works for molecular systems. (copied from pauxy)

    Parameters
    ----------
    mol : :class:`pyscf.mol`
        pyscf mol object.
    orthoAO: :class:`numpy.ndarray`
        Orthogonalising matrix for AOs. (e.g., mo_coeff).
    delta : float
        Accuracy desired.
    verbose : bool
        If true print out convergence progress.
    cmax : int
        nchol = cmax * M, where M is the number of basis functions.
        Controls buffer size for cholesky vectors.

    Returns
    -------
    chol_vecs : :class:`numpy.ndarray`
        Matrix of cholesky vectors in AO basis.
    """
    nao = mol.nao_nr()
    diag = np.zeros(nao * nao)
    nchol_max = cmax * nao
    chol_vecs = np.zeros((nchol_max, nao * nao))
    ndiag = 0
    dims = [0]
    nao_per_i = 0
    for i in range(0, mol.nbas):
        l = mol.bas_angular(i)
        nc = mol.bas_nctr(i)
        nao_per_i += (2 * l + 1) * nc
        dims.append(nao_per_i)
    # print (dims)
    for i in range(0, mol.nbas):
        shls = (i, i + 1, 0, mol.nbas, i, i + 1, 0, mol.nbas)
        buf = mol.intor("int2e_sph", shls_slice=shls)
        di, dk, dj, dl = buf.shape
        diag[ndiag : ndiag + di * nao] = buf.reshape(di * nao, di * nao).diagonal()
        ndiag += di * nao
    nu = np.argmax(diag)
    delta_max = diag[nu]
    if verbose:
        print("# Generating Cholesky decomposition of ERIs.")
        print("# max number of cholesky vectors = %d" % nchol_max)
        print("# iteration %5d: delta_max = %f" % (0, delta_max))
    j = nu // nao
    l = nu % nao
    sj = np.searchsorted(dims, j)
    sl = np.searchsorted(dims, l)
    if dims[sj] != j and j != 0:
        sj -= 1
    if dims[sl] != l and l != 0:
        sl -= 1
    Mapprox = np.zeros(nao * nao)
    # ERI[:,jl]
    eri_col = mol.intor("int2e_sph", shls_slice=(0, mol.nbas, 0, mol.nbas, sj, sj + 1, sl, sl + 1))
    cj, cl = max(j - dims[sj], 0), max(l - dims[sl], 0)
    chol_vecs[0] = np.copy(eri_col[:, :, cj, cl].reshape(nao * nao)) / delta_max**0.5

    nchol = 0
    while abs(delta_max) > max_error:
        # Update cholesky vector
        start = time.time()
        # M'_ii = L_i^x L_i^x
        Mapprox += chol_vecs[nchol] * chol_vecs[nchol]
        # D_ii = M_ii - M'_ii
        delta = diag - Mapprox
        nu = np.argmax(np.abs(delta))
        delta_max = np.abs(delta[nu])
        # Compute ERI chunk.
        # shls_slice computes shells of integrals as determined by the angular
        # momentum of the basis function and the number of contraction
        # coefficients. Need to search for AO index within this shell indexing
        # scheme.
        # AO index.
        j = nu // nao
        l = nu % nao
        # Associated shell index.
        sj = np.searchsorted(dims, j)
        sl = np.searchsorted(dims, l)
        if dims[sj] != j and j != 0:
            sj -= 1
        if dims[sl] != l and l != 0:
            sl -= 1
        # Compute ERI chunk.
        eri_col = mol.intor(
            "int2e_sph", shls_slice=(0, mol.nbas, 0, mol.nbas, sj, sj + 1, sl, sl + 1)
        )
        # Select correct ERI chunk from shell.
        cj, cl = max(j - dims[sj], 0), max(l - dims[sl], 0)
        Munu0 = eri_col[:, :, cj, cl].reshape(nao * nao)
        # Updated residual = \sum_x L_i^x L_nu^x
        R = np.dot(chol_vecs[: nchol + 1, nu], chol_vecs[: nchol + 1, :])
        chol_vecs[nchol + 1] = (Munu0 - R) / (delta_max) ** 0.5
        nchol += 1
        if verbose:
            step_time = time.time() - start
            info = (nchol, delta_max, step_time)
            print("# iteration %5d: delta_max = %13.8e: time = %13.8e" % info)

    return chol_vecs[:nchol]


def _rotate_chol_to_mo(chol_vec: Array, basis_coeff: Array) -> Array:
    """Rotate AO-space Cholesky into an MO basis."""
    C = np.asarray(basis_coeff)
    nao, norb = C.shape
    nchol = int(chol_vec.shape[0])
    out_dtype = np.result_type(chol_vec.dtype, C.dtype)

    reuse_storage = nao == norb and out_dtype == chol_vec.dtype
    if reuse_storage:
        chol = chol_vec.reshape(nchol, nao, nao)
    else:
        chol = np.empty((nchol, norb, norb), dtype=out_dtype)

    Cdag = np.asarray(C.conj().T)
    tmp = np.empty((nao, norb), dtype=out_dtype)
    for i in range(nchol):
        chol_i_ao = chol_vec[i].reshape(nao, nao)
        np.dot(chol_i_ao, C, out=tmp)
        np.dot(Cdag, tmp, out=chol[i])

    return chol


def _rotate_chol_to_ghf_mo(chol_vec: Array, basis_coeff: Array) -> Array:
    """Rotate spatial AO Cholesky factors into a generalized-spin MO basis."""
    C = np.asarray(basis_coeff)
    nao2, nmo = C.shape
    if nao2 % 2 != 0:
        raise ValueError(f"Expected even GHF AO dimension, got {nao2}")

    nao = nao2 // 2
    nchol = int(chol_vec.shape[0])
    out_dtype = np.result_type(chol_vec.dtype, C.dtype)
    chol = np.empty((nchol, nmo, nmo), dtype=out_dtype)

    Cdag = np.asarray(C.conj().T)
    chol_i_full = np.zeros((nao2, nao2), dtype=out_dtype)
    tmp = np.empty((nao2, nmo), dtype=out_dtype)
    for i in range(nchol):
        chol_i = chol_vec[i].reshape(nao, nao)
        chol_i_full.fill(0)
        chol_i_full[:nao, :nao] = chol_i
        chol_i_full[nao:, nao:] = chol_i
        np.dot(chol_i_full, C, out=tmp)
        np.dot(Cdag, tmp, out=chol[i])

    return chol


def _stage_frozen(frozen: int | ArrayLike | None) -> int | NDArray | None:
    if isinstance(frozen, (list, tuple, np.ndarray)):
        frozen = np.asarray(frozen, dtype=int)
    elif frozen is None:
        frozen = None
    elif isinstance(frozen, int):
        frozen = int(frozen)
    else:
        raise TypeError(f"Unsupported type '{type(frozen)}'.")

    return frozen


def _resolve_stage_frozen_arg(
    norb_frozen_core: int | None,
    norb_frozen: int | None,
    frozen_orbitals: ArrayLike | None,
) -> int | ArrayLike | None:
    if norb_frozen_core is not None and norb_frozen is not None and norb_frozen_core != norb_frozen:
        raise ValueError("norb_frozen_core and norb_frozen must match when both are passed.")
    core_frozen = norb_frozen_core if norb_frozen_core is not None else norb_frozen
    if core_frozen is not None and frozen_orbitals is not None:
        raise ValueError("Pass only one of norb_frozen_core/norb_frozen or frozen_orbitals.")
    if frozen_orbitals is not None:
        return frozen_orbitals
    return core_frozen


def _freeze_meta_value(frozen: int | NDArray | None) -> int | list[int] | None:
    if isinstance(frozen, np.ndarray):
        arr = np.asarray(frozen, dtype=np.int64).reshape(-1)
        return [int(x) for x in arr]
    if isinstance(frozen, int):
        return frozen
    if isinstance(frozen, np.integer):
        return int(frozen.item())
    if frozen is None:
        return None
    raise TypeError(f"Unsupported frozen metadata type: {type(frozen)}")


def _freeze_from_meta_value(frozen: Any) -> int | NDArray | None:
    if frozen is None:
        return None
    if isinstance(frozen, list):
        return np.asarray(frozen, dtype=np.int64)
    if isinstance(frozen, np.ndarray):
        return np.asarray(frozen, dtype=np.int64)
    if isinstance(frozen, (int, np.integer)):
        return int(frozen)
    raise TypeError(f"Unsupported frozen metadata type: {type(frozen)}")


def _dump_frozen(group: h5py.Group, frozen: TrialFrozen, *, attr_name: str = "frozen") -> None:
    if isinstance(frozen, tuple):
        spin_group = group.create_group(attr_name)
        for spin, indices in zip(("alpha", "beta"), frozen):
            spin_group.create_dataset(spin, data=np.asarray(indices, dtype=np.int64))
    elif isinstance(frozen, np.ndarray):
        group.create_dataset(attr_name, data=np.asarray(frozen, dtype=np.int64))
    else:
        group.attrs[attr_name] = int(frozen)


def _load_frozen(group: h5py.Group, *, attr_name: str = "frozen") -> TrialFrozen:
    if attr_name in group:
        dataset = group[attr_name]
        if isinstance(dataset, h5py.Group):
            return (
                np.asarray(dataset["alpha"], dtype=np.int64),
                np.asarray(dataset["beta"], dtype=np.int64),
            )
        if not isinstance(dataset, h5py.Dataset):
            raise TypeError(f"Expected dataset '{attr_name}', got {type(dataset)}")
        return np.asarray(dataset[...], dtype=np.int64)

    attr_value = group.attrs[attr_name]
    if isinstance(attr_value, np.ndarray):
        return int(np.asarray(attr_value).item())
    if isinstance(attr_value, (int, np.integer)):
        return int(attr_value)
    raise TypeError(f"Unsupported frozen attribute type: {type(attr_value)}")


@dataclass(frozen=True, slots=True)
class HamInput:
    """ham inputs in the chosen orthonormal one particle basis"""

    h0: float
    h1: Array  # (norb, norb)
    chol: Array  # (nchol, norb, norb)
    nelec: Tuple[int, int]
    norb: int
    chol_cut: float
    frozen: int | NDArray
    source_kind: str  # "mf" or "cc"
    basis: HamBasis  # "restricted" or "generalized"


@dataclass(frozen=True, slots=True)
class TrialInput:
    """trial inputs used to construct an afqmc trial object"""

    kind: str  # "slater", "cisd", "ucisd"
    data: Mapping[str, Array]
    frozen: TrialFrozen
    source_kind: str  # "mf" or "cc"


@dataclass(frozen=True, slots=True)
class StagedInputs:
    ham: HamInput
    trial: TrialInput
    meta: Dict[str, Any]
    source_path: Path | None = field(default=None, repr=False, compare=False)
    prepared_modes: dict[str, PreparedCisdModes] = field(
        default_factory=dict, repr=False, compare=False
    )

    original_trial: TrialInput | None = field(default=None, repr=False, compare=False)

    def raw_trial(self) -> TrialInput:
        if "modes" not in self.trial.data:
            return self.trial
        if self.original_trial is not None:
            return self.original_trial
        if self.source_path is None:
            raise ValueError("This staged representation needs its original amplitude archive.")
        return load_trial(self.source_path)


@dataclass(frozen=True, slots=True)
class StagedCc:
    """Wrapper ensuring the validity of the CC object"""

    _delegate = {"t1", "t2", "_scf", "frozen"}
    kind: str  # "ccsd", "uccsd", "gccsd"
    cc: Any
    mf: Any
    trial_frozen: TrialFrozen
    afqmc_frozen: int | NDArray

    def __init__(self, cc: Any, frozen: int | ArrayLike | None):
        from pyscf.cc.ccsd import CCSD
        from pyscf.cc.gccsd import GCCSD
        from pyscf.cc.uccsd import UCCSD

        if not isinstance(cc, (CCSD, UCCSD, GCCSD)):
            raise TypeError(f"Unsupported object type: {type(cc)}")

        if not hasattr(cc, "_scf"):
            raise TypeError("CC-like object missing _scf reference to underlying scf object.")
        else:
            mf = _copy_scf_with_cc_mo_coeff(cc, cc._scf)

        if not hasattr(cc, "t1") or not hasattr(cc, "t2"):
            raise ValueError("CC amplitudes not found; did you run cc.kernel()?")

        if isinstance(cc, CCSD):
            kind = "ccsd"
        elif isinstance(cc, UCCSD):
            kind = "uccsd"
        elif isinstance(cc, GCCSD):
            kind = "gccsd"

        frozen = _stage_frozen(frozen)
        if kind == "uccsd" and isinstance(cc.frozen, (list, tuple, np.ndarray)):
            # PySCF accepts a shared index list or two (possibly ragged) spin lists.
            raw = cc.frozen
            separate = len(raw) == 2 and all(np.ndim(x) == 1 for x in raw)
            blocks = raw if separate else (raw, raw)
            cc_frozen = tuple(
                _normalize_frozen_list(block, nmo=_mo_coeff_nmo(mf.mo_coeff)) for block in blocks
            )
        else:
            cc_frozen = _stage_frozen(cc.frozen)

        if cc_frozen is None:
            if frozen is not None and not (isinstance(frozen, int) and frozen == 0):
                raise ValueError(
                    "Explicit AFQMC frozen orbitals are unsupported for CC objects without cc.frozen."
                )
            afqmc_frozen = 0
            trial_frozen = 0
        elif isinstance(cc_frozen, tuple):
            if frozen is not None and not isinstance(frozen, int):
                raise TypeError("UCCSD trial FNO requires an integer AFQMC frozen-core count.")
            afqmc_frozen = 0 if frozen is None else frozen
            if cc.t1 is None:
                raise ValueError("UCCSD singles amplitudes are required to stage frozen orbitals.")
            for spin, (indices, t1) in enumerate(zip(cc_frozen, cc.t1)):
                ncore_trial, _ = _infer_restricted_trial_freeze_from_cc(
                    cc_frozen=indices,
                    nmo_full=_mo_coeff_nmo(mf.mo_coeff),
                    nocc_full=int(mf.mol.nelec[spin]),
                    norb_frozen=afqmc_frozen,
                    t1_shape=np.shape(t1),
                )
                if ncore_trial:
                    raise NotImplementedError(
                        "UCCSD trial-only occupied freezing is unsupported; set "
                        "norb_frozen_core to the common occupied frozen-core count. "
                        "Virtual FNO freezing leaves the AFQMC virtual space unchanged."
                    )
            trial_frozen = cc_frozen
        elif isinstance(cc_frozen, np.ndarray):
            if kind != "ccsd":
                raise NotImplementedError(
                    "List-valued cc.frozen is currently supported only for restricted CCSD staging."
                )
            trial_frozen = _normalize_frozen_list(cc_frozen, nmo=_mo_coeff_nmo(mf.mo_coeff))
            if frozen is None:
                afqmc_frozen = 0
            elif isinstance(frozen, int):
                afqmc_frozen = frozen
            else:
                raise TypeError(
                    "List-valued cc.frozen requires an integer AFQMC frozen-core count."
                )
        else:
            if frozen is None:
                afqmc_frozen = int(cc_frozen)
            elif isinstance(frozen, int):
                if int(cc_frozen) != frozen:
                    raise ValueError("cc.frozen and staging frozen must be equal.")
                afqmc_frozen = frozen
            else:
                raise TypeError(
                    "Integer cc.frozen is incompatible with list-valued staging frozen."
                )
            trial_frozen = int(cc_frozen)

        if isinstance(trial_frozen, np.ndarray) and kind != "ccsd":
            raise NotImplementedError(
                "List-valued cc.frozen is currently supported only for restricted CCSD staging."
            )

        mf = StagedMf(mf, afqmc_frozen)

        object.__setattr__(self, "cc", cc)
        object.__setattr__(self, "mf", mf)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "afqmc_frozen", afqmc_frozen)
        object.__setattr__(self, "trial_frozen", trial_frozen)

    def __getattr__(self, name):
        if name in StagedCc._delegate:
            return getattr(self.cc, name)
        elif hasattr(self.cc, name):
            raise AttributeError(
                f"Attribute '{name}' exists in the CC object but not in this wrapper."
            )
        elif hasattr(self.mf, name):
            raise AttributeError(
                f"Attribute '{name}' exists in the SCF object but not in this wrapper."
            )
        else:
            raise AttributeError(
                f"Attribute '{name}' does not exist in the SCF and CC objects or in this wrapper."
            )


@dataclass(frozen=True, slots=True)
class StagedMf:
    """Wrapper ensuring the validity of the SCF object"""

    _delegate = {"mo_coeff", "mo_occ", "mol", "nelec", "get_ovlp", "energy_nuc", "get_hcore"}
    kind: str  # "rhf", "rohf", "uhf", ghf
    mf: Any  # Python SCF object
    trial_frozen: TrialFrozen
    afqmc_frozen: int | NDArray

    def __init__(self, mf: Any, frozen: int | ArrayLike | None):
        from pyscf.scf.ghf import GHF
        from pyscf.scf.hf import RHF
        from pyscf.scf.rohf import ROHF
        from pyscf.scf.uhf import UHF

        if not isinstance(mf, (RHF, ROHF, UHF, GHF)):
            raise TypeError(f"Unsupported object type: {type(mf)}")

        if not hasattr(mf, "mo_coeff"):
            raise ValueError("MO coefficients not found; did you run mf.kernel()?")

        if isinstance(mf, ROHF):
            kind = "rohf"
        elif isinstance(mf, RHF):
            kind = "rhf"
        elif isinstance(mf, UHF):
            kind = "uhf"
        elif isinstance(mf, GHF):
            kind = "ghf"

        frozen = _stage_frozen(frozen)
        nmo = _mo_coeff_nmo(mf.mo_coeff)

        if isinstance(frozen, np.ndarray):
            frozen_arr = _normalize_frozen_list(frozen, nmo=nmo)
            if frozen_arr.size > 0:
                assert frozen_arr.size < nmo
            frozen = frozen_arr
        elif isinstance(frozen, int):
            assert frozen < nmo
            assert frozen >= 0
        elif frozen is None:
            frozen = 0
        else:
            raise TypeError(
                f"Expected a type int | np.ndarray | None, but received '{type(frozen)}'."
            )

        object.__setattr__(self, "mf", mf)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "afqmc_frozen", frozen)
        object.__setattr__(self, "trial_frozen", 0)

    @property
    def norb(self) -> int:
        return _mo_coeff_nmo(self.mf.mo_coeff)

    def __getattr__(self, name: str):
        if name in StagedMf._delegate:
            return getattr(self.mf, name)
        elif hasattr(self.mf, name):
            raise AttributeError(
                f"Attribute '{name}' exists in the SCF object but not in this wrapper."
            )
        else:
            raise AttributeError(
                f"Attribute '{name}' does not exist in the SCF object or in this wrapper."
            )


@dataclass(frozen=True, slots=True)
class StagedMfOrCc:
    """Wrapper ensuring the validity of the SCF/CC object"""

    _delegate_mf = StagedMf._delegate
    _delegate_cc = StagedCc._delegate
    kind: str  # StageCc.kind or StagedMf.kind
    source: str  # "cc", "mf"
    mf_or_cc: Any  # StagedMf or StagedCc
    mf: StagedMf
    afqmc_frozen: int | NDArray
    trial_frozen: TrialFrozen

    def __init__(self, mf_or_cc: Any, frozen: int | ArrayLike | None):
        from pyscf.cc.ccsd import CCSD
        from pyscf.cc.gccsd import GCCSD
        from pyscf.cc.uccsd import UCCSD
        from pyscf.scf.ghf import GHF
        from pyscf.scf.hf import RHF
        from pyscf.scf.rohf import ROHF
        from pyscf.scf.uhf import UHF

        if isinstance(mf_or_cc, (CCSD, UCCSD, GCCSD)):
            mf_or_cc = StagedCc(mf_or_cc, frozen)
            mf = mf_or_cc.mf
            source = "cc"
        elif isinstance(mf_or_cc, (RHF, ROHF, UHF, GHF)):
            mf_or_cc = StagedMf(mf_or_cc, frozen)
            mf = mf_or_cc
            source = "mf"
        else:
            raise TypeError(f"Unreachable: '{type(mf_or_cc)}'")

        object.__setattr__(self, "mf_or_cc", mf_or_cc)
        object.__setattr__(self, "mf", mf)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "kind", mf_or_cc.kind)
        object.__setattr__(self, "afqmc_frozen", mf_or_cc.afqmc_frozen)
        object.__setattr__(self, "trial_frozen", mf_or_cc.trial_frozen)

    @property
    def norb(self) -> int:
        return _mo_coeff_nmo(self.mf.mo_coeff)

    def __getattr__(self, name: str):
        if name in StagedMfOrCc._delegate_cc:
            return getattr(self.mf_or_cc, name)
        elif name in StagedMfOrCc._delegate_mf:
            return getattr(self.mf, name)
        elif self.source == "cc" and hasattr(self.mf_or_cc.cc, name):
            raise AttributeError(
                f"Attribute '{name}' exists in the CC object but not in this wrapper."
            )
        elif hasattr(self.mf.mf, name):
            raise AttributeError(
                f"Attribute '{name}' exists in the SCF object but not in this wrapper."
            )
        else:
            raise AttributeError(
                f"Attribute '{name}' does not exist in the SCF and CC objects or in this wrapper."
            )


# public API
def stage(
    obj: Any,
    *,
    norb_frozen_core: int | None = None,
    norb_frozen: int | None = None,
    frozen_orbitals: ArrayLike | None = None,
    chol_cut: float = 1e-5,
    cache: Union[str, Path] | None = None,
    overwrite: bool = False,
    verbose: bool = False,
    ham: HamInput | None = None,
    trial: TrialInput | None = None,
    derived_trial_key: str | None = None,
    guide: str | None = None,
    guide_modes: CcModeConfig | None = None,
    estimator_modes: CcModeConfig | None = None,
    estimator: str = "ptccsd",
    compression: float | None = None,
    pair_sampling: bool | None = None,
) -> StagedInputs:
    """
    Stage inputs from a pyscf mf or cc object.

    Args:
        obj:
            pyscf mf object (RHF/ROHF/UHF) or cc object (CCSD/UCCSD).
        norb_frozen_core:
            Preferred name for the number of lowest occupied core orbitals removed from the
            AFQMC Hamiltonian.
        norb_frozen:
            Backward-compatible alias for ``norb_frozen_core``.
            For CC objects with integer ``cc.frozen``, this is inferred from ``cc.frozen``.
            For restricted CCSD objects with list-valued ``cc.frozen``, trial-space frozen
            occupied/virtual blocks are inferred from ``cc.frozen`` while
            ``norb_frozen_core``/``norb_frozen`` control the occupied core orbitals removed
            from the AFQMC Hamiltonian.
            UCCSD also accepts separate alpha/beta frozen lists with trailing virtual
            blocks (trial FNO). Occupied frozen prefixes must both equal the explicit
            AFQMC frozen-core count. Full MO coefficient matrices are required, ordered
            [core | occupied | retained virtual | discarded virtual] in each spin.
        frozen_orbitals:
            Explicit orbital list for LNO-style staging. Generic AFQMC/FNO staging should use
            ``norb_frozen_core`` instead.
        chol_cut:
            Cholesky decomposition cutoff.
        cache:
            Optional path to write on disk. If it exists and overwrite=False,
            loads it. Otherwise computes and writes it.
        overwrite:
            If True and cache is provided, recompute and overwrite cache.
        verbose:
            Print timing/info.
        ham:
            Optionally provide HamInput. If None, will be staged from obj.
        trial:
            Optionally provide TrialInput. If None, will be staged from obj.
        derived_trial_key:
            Optional derived representation to load when an existing cache is
            reused. Fresh staging always retains the original amplitudes.
        guide:
            Guide to be constructed by the job. A cached HF guide needs only its orbitals.
        guide_modes, estimator_modes:
            Independent, optional CISD guide and estimator mode selections. Prepared
            representations share the archive with the connected CC amplitudes.
        estimator:
            Family to factor for estimator_modes ("ptccsd" or "cisd").
        compression:
            Common relative discarded-norm tolerance for eligible CC roles. Positive
            values enable tuned pair sampling by default. Zero selects dense amplitudes.
        pair_sampling:
            Override pair sampling independently. The archive records this choice
            and the compression settings for later runs.

    Returns:
        StagedInputs containing HamInput, TrialInput, and metadata.
    """
    cache_path = Path(cache).expanduser().resolve() if cache is not None else None
    selections: _ModeRequests = {
        "guide": guide,
        "guide_modes": guide_modes,
        "estimator_modes": estimator_modes,
        "estimator": estimator,
        "compression": compression,
        "pair_sampling": pair_sampling,
    }
    if cache_path is not None and cache_path.exists() and not overwrite:
        return _load_selected(cache_path, derived_trial_key, **selections, persist=True)
    if isinstance(obj, (str, Path)):
        source = Path(obj).expanduser().resolve()
        if cache_path is None or cache_path == source:
            return _load_selected(source, derived_trial_key, **selections, persist=True)
        staged = _load_selected(source, derived_trial_key, **selections, persist=False)
        dump(staged, cache_path)
        return replace(staged, source_path=cache_path)
    if isinstance(obj, StagedInputs):
        staged = _prepare_stage_modes(
            obj,
            **selections,
            verbose=verbose,
            persist=cache_path is None or obj.source_path == cache_path,
        )
        if cache_path is not None:
            dump(staged, cache_path)
            staged = replace(staged, source_path=cache_path)
        return staged

    t0 = time.time()

    resolved_frozen = _resolve_stage_frozen_arg(norb_frozen_core, norb_frozen, frozen_orbitals)
    obj = StagedMfOrCc(obj, resolved_frozen)
    mol = obj.mol

    if ham is None:
        t_ham = _stage_begin("building Hamiltonian")
        ham = _stage_ham_input(
            obj,
            chol_cut=chol_cut,
            verbose=verbose,
        )
        _stage_end(
            t_ham,
            "Hamiltonian ready",
            details=f"norb={ham.norb} nchol={ham.chol.shape[0]}",
        )

    if trial is None:
        t_trial = _stage_begin("building trial input")
        trial = _stage_trial_input(obj)
        _stage_end(t_trial, "trial input ready", details=f"kind={trial.kind}")

    meta: Dict[str, Any] = {
        "format_version": STAGE_FORMAT_VERSION,
        "timestamp_unix": time.time(),
        "source_kind": obj.source,
        "frozen": _freeze_meta_value(obj.afqmc_frozen),
        "chol_cut": ham.chol_cut if ham is not None else chol_cut,
        "mol": {
            "nao": int(mol.nao),
            "nelectron": int(mol.nelectron),
            "spin": int(mol.spin),
            "charge": int(mol.charge),
            "basis": getattr(mol, "basis", None),
        },
    }

    staged = StagedInputs(ham=ham, trial=trial, meta=meta)
    staged = _prepare_stage_modes(staged, **selections, verbose=verbose)

    if cache_path is not None:
        dump(staged, cache_path)
        staged = replace(staged, source_path=cache_path)

    if verbose:
        dt = time.time() - t0
        print(f"[stage] done in {dt:.2f}s | norb={ham.norb} nchol={ham.chol.shape[0]}")

    return staged


def _saved_cc_options(source):
    if isinstance(source, StagedInputs):
        return source.meta.get("cc_options")
    if isinstance(source, (str, Path)):
        with h5py.File(Path(source).expanduser(), "r") as handle:
            return json.loads(_to_json_str(handle.attrs["meta_json"])).get("cc_options")
    return None


def _write_cc_options(path, options):
    """Update the run defaults after all requested mode records are available."""
    with h5py.File(path, "r+") as handle:
        meta = json.loads(_to_json_str(handle.attrs["meta_json"]))
        meta["cc_options"] = options
        handle.attrs["meta_json"] = json.dumps(meta)


def _with_cc_options(staged, policy, *, persist):
    defaults = policy.metadata()
    if defaults is None:
        return staged
    if (
        persist
        and staged.source_path is not None
        and defaults != _saved_cc_options(staged.source_path)
    ):
        _write_cc_options(staged.source_path, defaults)
    if defaults == staged.meta.get("cc_options"):
        return staged
    return replace(staged, meta=dict(staged.meta, cc_options=defaults))


def _prepare_stage_modes(staged, *, guide, estimator, verbose, persist=True, **options):
    from .cisd_workflow import _CcOptions, selected_modes

    policy = _CcOptions.resolve(
        _saved_cc_options(staged), guide=guide, estimator=estimator, **options
    )
    selections = policy.selections(guide, estimator)
    if selections["guide_modes"] is not None or selections["estimator_modes"] is not None:
        selected = selected_modes(staged, **selections, verbose=verbose, persist=persist)
        staged = replace(
            staged,
            prepared_modes={**staged.prepared_modes, **{m.cache_key: m for m in selected.values()}},
        )
    return _with_cc_options(staged, policy, persist=persist)


def dump(staged: StagedInputs, path: Union[str, Path]) -> None:
    """
    Save staged inputs to a single h5 file.

    Args:
        staged: StagedInputs to serialize
        path: output file path
    """
    p = Path(path).expanduser().resolve()
    t_dump = _stage_begin(f"writing staged inputs to {p}")
    temporary = p.with_name(f".{p.name}.{uuid.uuid4().hex}.tmp")
    try:
        _dump_h5(staged, temporary)
        temporary.replace(p)
    finally:
        temporary.unlink(missing_ok=True)
    _stage_end(t_dump, "staged inputs written")


def load(
    path: Union[str, Path],
    *,
    derived_trial_key: str | None = None,
    guide: str | None = None,
    guide_modes: CcModeConfig | None = None,
    estimator_modes: CcModeConfig | None = None,
    estimator: str = "ptccsd",
    compression: float | None = None,
    pair_sampling: bool | None = None,
) -> StagedInputs:
    """
    Load staged inputs from a single file written by dump().

    Args:
        path: input file path
        derived_trial_key:
            Optional key below ``trial/derived``.  When supplied, load that
            complete derived trial representation without reading the raw
            amplitude datasets in ``trial/data``.

    Returns:
        StagedInputs
    """
    p = Path(path).expanduser().resolve()
    return _load_selected(
        p,
        derived_trial_key,
        guide=guide,
        guide_modes=guide_modes,
        estimator_modes=estimator_modes,
        estimator=estimator,
        compression=compression,
        pair_sampling=pair_sampling,
        persist=False,
    )


def _load_selected(p, derived_trial_key, *, guide, estimator, persist, **options):
    from .cisd_workflow import _CcOptions, selected_modes

    t_load = _stage_begin(f"loading staged inputs from {p}")
    saved = _saved_cc_options(p)
    policy = _CcOptions.resolve(
        saved if derived_trial_key is None else None, guide=guide, estimator=estimator, **options
    )
    selections = policy.selections(guide, estimator)
    guide_modes, estimator_modes = selections["guide_modes"], selections["estimator_modes"]
    prepared = {}
    if guide_modes is not None or estimator_modes is not None:
        selected = selected_modes(p, **selections, persist=persist)
        prepared = {m.cache_key: m for m in selected.values()}
        if derived_trial_key is None and guide_modes is not None:
            derived_trial_key = selected["cisd", guide_modes].cache_key
        elif derived_trial_key is None and guide == "hf" and estimator_modes is not None:
            # Both PT and CISD mode records carry the orbitals required for HF.
            derived_trial_key = selected[estimator, estimator_modes].cache_key
    staged = _load_h5(p, derived_trial_key=derived_trial_key, prepared_modes=prepared)
    staged = _with_cc_options(staged, policy, persist=persist)
    _stage_end(
        t_load,
        "staged inputs loaded",
        details=(
            f"norb={staged.ham.norb} nchol={staged.ham.chol.shape[0]} "
            f"trial={staged.trial.kind} "
            f"representation={derived_trial_key or 'raw'}"
        ),
    )
    return staged


def _is_cc_like(obj: Any) -> bool:
    return hasattr(obj, "t1") and hasattr(obj, "t2")


def _stage_ham_input(obj: StagedMfOrCc, *, chol_cut: float, verbose: bool) -> HamInput:
    """
    Produce h0/h1/chol in a single orthonormal basis.
    For UHF, we use the alpha MO basis for integrals.
    """
    mol = obj.mol
    scf_obj = obj.mf

    match scf_obj.kind:
        case "rhf" | "rohf" | "ghf":
            basis_coeff = np.asarray(scf_obj.mo_coeff)
        case "uhf":
            basis_coeff = np.asarray(scf_obj.mo_coeff[0])
        case _:
            raise ValueError(f"Unreachable: '{scf_obj.kind}'.")

    match scf_obj.kind:
        case "rhf" | "rohf" | "uhf":
            ham_basis = "restricted"
        case "ghf":
            ham_basis = "generalized"
        case _:
            raise ValueError(f"Unreachable: '{scf_obj.kind}'.")

    # nuclear energy (without frozen core correction)
    h0 = float(scf_obj.energy_nuc())

    # one body
    hcore = scf_obj.get_hcore()
    h1 = basis_coeff.T.conj() @ hcore @ basis_coeff
    h1 = np.asarray(h1)

    # ao cholesky
    t0 = time.time()
    chol_vec = chunked_cholesky(mol, max_error=chol_cut, verbose=verbose)
    if verbose:
        print(f"[stage] AO cholesky: nchol={chol_vec.shape[0]} in {time.time() - t0:.2f}s")

    # full space electron count
    nelec: Tuple[int, int] = (int(mol.nelec[0]), int(mol.nelec[1]))
    norb_frozen = scf_obj.afqmc_frozen

    assert isinstance(norb_frozen, int)

    # mo Cholesky
    C = np.asarray(basis_coeff)
    if scf_obj.kind != "ghf":
        norb = int(basis_coeff.shape[1])
        chol = _rotate_chol_to_mo(chol_vec, C)
    else:
        norb = basis_coeff.shape[1] // 2
        chol = _rotate_chol_to_ghf_mo(chol_vec, C)

    # freeze core
    if norb_frozen > 0 and scf_obj.kind != "ghf":

        if norb_frozen > min(nelec):
            raise ValueError(f"norb_frozen={norb_frozen} exceeds min(nelec)={min(nelec)}")

        ncas = basis_coeff.shape[1] - norb_frozen
        nelec_active = (nelec[0] - norb_frozen, nelec[1] - norb_frozen)
        if min(nelec_active) < 0 or sum(nelec_active) <= 0 or ncas <= 0:
            raise ValueError("Frozen core left no active electrons/orbitals.")

        h0, h1, chol, nelec = _freeze_core_from_mo_cholesky(
            h0=h0,
            h1=h1,
            chol=chol,
            norb_frozen=norb_frozen,
            nelec=nelec,
        )
        norb = int(ncas)
    elif norb_frozen > 0 and scf_obj.kind == "ghf":
        raise NotImplementedError(
            "Frozen core approximation not available for generalised integrals."
        )

    return HamInput(
        h0=h0,
        h1=np.asarray(h1),
        chol=np.asarray(chol),
        nelec=nelec,
        norb=norb,
        chol_cut=float(chol_cut),
        frozen=norb_frozen,
        source_kind=obj.source,
        basis=ham_basis,
    )


def _load_fcidump_context(fcidump: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(fcidump, dict):
        ctx: Dict[str, Any] = dict(fcidump)
    elif isinstance(fcidump, (str, Path)):
        from pyscf.tools import fcidump as pyscf_fcidump

        ctx = pyscf_fcidump.read(str(Path(fcidump).expanduser()))
    else:
        raise TypeError(f"fcidump must be dict | str | Path, but received '{type(fcidump)}'.")

    required_keys = ("H1", "H2", "NORB", "NELEC")
    missing = [k for k in required_keys if k not in ctx]
    if missing:
        raise ValueError(f"fcidump is missing required keys: {missing}")
    return ctx


def _stage_ham_input_from_fcidump(
    obj: StagedMfOrCc,
    *,
    fcidump: Union[str, Path, Dict[str, Any]],
    chol_cut: float,
    verbose: bool,
) -> HamInput:
    """
    Build HamInput from FCIDUMP integrals while preserving the trial MO basis convention.
    """
    from pyscf import ao2mo

    scf_obj = obj.mf
    if scf_obj.kind == "ghf":
        raise NotImplementedError("FCIDUMP staging for stage_from_ccpy does not support GHF.")

    match scf_obj.kind:
        case "rhf" | "rohf":
            basis_coeff = np.asarray(scf_obj.mo_coeff)
        case "uhf":
            basis_coeff = np.asarray(scf_obj.mo_coeff[0])
        case _:
            raise ValueError(f"Unreachable: '{scf_obj.kind}'.")

    ctx = _load_fcidump_context(fcidump)
    norb = int(ctx["NORB"])
    if basis_coeff.shape[1] != norb:
        raise ValueError(
            "FCIDUMP NORB does not match mf orbital count: " f"{norb} != {basis_coeff.shape[1]}."
        )

    h0 = float(ctx.get("ECORE", 0.0))
    h1_ao = np.asarray(ctx["H1"])
    if h1_ao.shape != (norb, norb):
        raise ValueError(f"FCIDUMP H1 must have shape ({norb}, {norb}), got {h1_ao.shape}.")
    h1_ao = 0.5 * (h1_ao + h1_ao.T.conj())
    h1 = basis_coeff.T.conj() @ h1_ao @ basis_coeff
    h1 = np.asarray(h1)

    h2_raw = np.asarray(ctx["H2"])
    eri_ao = ao2mo.restore(1, h2_raw, norb)
    eri_mo = np.einsum(
        "pi,qj,rk,sl,pqrs->ijkl",
        basis_coeff.conj(),
        basis_coeff.conj(),
        basis_coeff,
        basis_coeff,
        eri_ao,
        optimize=True,
    )

    nelec_tot = int(ctx["NELEC"])
    ms2 = int(ctx.get("MS2", 0))
    if (nelec_tot + ms2) % 2 != 0 or (nelec_tot - ms2) % 2 != 0:
        raise ValueError(f"Inconsistent FCIDUMP NELEC/MS2 pair: NELEC={nelec_tot}, MS2={ms2}.")
    nelec: Tuple[int, int] = ((nelec_tot + ms2) // 2, (nelec_tot - ms2) // 2)

    norb_frozen = scf_obj.afqmc_frozen
    assert isinstance(norb_frozen, int)
    if norb_frozen < 0:
        raise ValueError(f"norb_frozen must be non-negative, got {norb_frozen}.")
    if norb_frozen > min(nelec):
        raise ValueError(f"norb_frozen={norb_frozen} exceeds min(nelec)={min(nelec)}")
    if norb_frozen >= norb:
        raise ValueError(f"norb_frozen={norb_frozen} leaves no active orbitals (norb={norb}).")
    if norb_frozen > 0:
        raise NotImplementedError(
            "FCIDUMP staging currently supports only norb_frozen=0. "
            "Use stage_from_ccpy(..., fcidump=...) which falls back to the existing MF frozen-core path."
        )

    t0 = time.time()
    eri_s4 = ao2mo.restore(4, np.asarray(eri_mo), norb)
    chol = modified_cholesky(eri_s4, max_error=chol_cut)
    if verbose:
        print(f"[stage] FCIDUMP cholesky: nchol={chol.shape[0]} in {time.time() - t0:.2f}s")

    return HamInput(
        h0=float(h0),
        h1=np.asarray(h1),
        chol=np.asarray(chol),
        nelec=nelec,
        norb=norb,
        chol_cut=float(chol_cut),
        frozen=norb_frozen,
        source_kind=obj.source,
        basis="restricted",
    )


def _stage_trial_input(obj: StagedMfOrCc) -> TrialInput:
    """
    Produce TrialInput consistent with the Hamiltonian basis and frozen core choice
    """

    match obj.kind:
        case "rhf" | "rohf" | "uhf" | "ghf":
            stage_tr_fun = _stage_mf_input
        case "ccsd":
            stage_tr_fun = _stage_cisd_input
        case "uccsd":
            stage_tr_fun = _stage_ucisd_input
        case "gccsd":
            stage_tr_fun = _stage_gcisd_input
        case _:
            raise ValueError(f"Unreachable: '{obj.kind}'.")

    return stage_tr_fun(obj)


def _active_orbital_indices(norb: int, frozen: int | NDArray) -> NDArray:
    if isinstance(frozen, int):
        return np.arange(frozen, norb, dtype=np.int64)
    if isinstance(frozen, np.ndarray):
        return np.delete(np.arange(norb, dtype=np.int64), frozen)
    raise TypeError(f"frozen must be an integer or a np.ndarray, but received '{type(frozen)}'.")


def _apply_frozen_mask(vec: NDArray, frozen: int | NDArray) -> NDArray:
    return vec[_active_orbital_indices(vec.shape[0], frozen)]


def _stage_mf_input(obj: StagedMfOrCc) -> TrialInput:

    mol = obj.mol
    S = obj.get_ovlp(mol)
    frozen = obj.afqmc_frozen

    match obj.mf.kind:
        case "rhf" | "ghf":
            Ca = np.asarray(obj.mo_coeff)
            mo = _mf_coeff_helper(Ca, Ca, S, frozen)
            data = {"mo": np.asarray(mo)}

        case "rohf":
            Ca = np.asarray(obj.mo_coeff)
            mo = _mf_coeff_helper(Ca, Ca, S, frozen)
            mo_occ = _apply_frozen_mask(np.asarray(obj.mf.mo_occ), frozen)
            data = {
                "mo_a": np.asarray(mo[:, mo_occ > 0.0]),
                "mo_b": np.asarray(mo[:, mo_occ > 1.0]),
            }

        case "uhf":
            Ca = np.asarray(obj.mo_coeff[0])
            Cb = np.asarray(obj.mo_coeff[1])

            # basis is alpha MOs, represent alpha and beta orbitals in this basis
            moa = _mf_coeff_helper(Ca, Ca, S, frozen)
            mob = _mf_coeff_helper(Ca, Cb, S, frozen)
            data = {"mo_a": np.asarray(moa), "mo_b": np.asarray(mob)}
        case _:
            raise ValueError(f"Unreachable: '{obj.kind}'.")

    return TrialInput(
        kind=obj.kind,
        data=data,
        frozen=frozen,
        source_kind=obj.source,
    )


def _mf_coeff_helper(
    Ca: NDArray,
    Cb: NDArray,
    S: NDArray,
    frozen: int | NDArray,
) -> NDArray:
    q, r = np.linalg.qr(Ca.T @ S @ Cb)
    sgn = np.sign(np.diag(r))
    q = q * sgn[None, :]
    idx = _active_orbital_indices(len(q), frozen)
    return q[np.ix_(idx, idx)]


def _stage_cisd_input(obj: StagedMfOrCc) -> TrialInput:
    if obj.kind != "ccsd":
        raise ValueError(f"Unreachable: '{obj.kind}'.")

    t1_arr = np.asarray(obj.t1)
    t2_arr = np.asarray(obj.t2)
    nocc_t_core = 0
    nvir_t_outer = 0

    if isinstance(obj.trial_frozen, (np.ndarray)):
        if obj.mol.nelec[0] != obj.mol.nelec[1]:
            raise ValueError(
                "List-valued cc.frozen is currently supported only for closed-shell restricted CCSD."
            )

        assert isinstance(obj.afqmc_frozen, int)

        nocc_t_core, nvir_t_outer = _infer_restricted_trial_freeze_from_cc(
            cc_frozen=obj.trial_frozen,
            nmo_full=_mo_coeff_nmo(obj.mf.mo_coeff),
            nocc_full=int(obj.mol.nelectron // 2),
            norb_frozen=int(obj.afqmc_frozen),
            t1_shape=(int(t1_arr.shape[0]), int(t1_arr.shape[1])),
        )

    data = CcAmplitudes(
        {
            "t1": t1_arr,
            "t2": t2_arr.transpose(0, 2, 1, 3),
            "nocc_t_core": np.array(nocc_t_core, dtype=np.int64),
            "nvir_t_outer": np.array(nvir_t_outer, dtype=np.int64),
        }
    )
    return TrialInput(
        kind="cisd",
        data=data,
        frozen=obj.trial_frozen,
        source_kind=obj.source,
    )


def _stage_ucisd_input(obj: StagedMfOrCc) -> TrialInput:
    if obj.kind != "uccsd":
        raise ValueError(f"Unreachable: '{obj.kind}'.")

    t1a, t1b = obj.t1
    t2aa, t2ab, t2bb = obj.t2

    orbitals = _stage_mf_input(obj).data
    data = CcAmplitudes(
        {
            "mo_coeff_a": orbitals["mo_a"],
            "mo_coeff_b": orbitals["mo_b"],
            "t1a": np.asarray(t1a),
            "t1b": np.asarray(t1b),
            "t2aa": np.asarray(t2aa).transpose(0, 2, 1, 3),
            "t2ab": np.asarray(t2ab).transpose(0, 2, 1, 3),
            "t2bb": np.asarray(t2bb).transpose(0, 2, 1, 3),
        }
    )
    return TrialInput(
        kind="ucisd",
        data=data,
        frozen=obj.trial_frozen,
        source_kind=obj.source,
    )


def _stage_gcisd_input(obj: StagedMfOrCc) -> TrialInput:
    if obj.kind != "gccsd":
        raise ValueError(f"Unreachable: '{obj.kind}'.")

    t1 = obj.t1
    t2 = obj.t2

    ci2 = (
        np.einsum("ijab->iajb", t2)
        + np.einsum("ia,jb->iajb", t1, t1)
        - np.einsum("ib,ja->iajb", t1, t1)
    )
    ci1 = np.asarray(t1)

    _ghf_input = _stage_mf_input(obj)
    mo = _ghf_input.data["mo"]

    data = {"mo_coeff": mo, "ci1": ci1, "ci2": ci2}

    return TrialInput(
        kind="gcisd",
        data=data,
        frozen=obj.trial_frozen,
        source_kind=obj.source,
    )


def _stage_pt2ccsd_input(obj: StagedMfOrCc) -> TrialInput:
    """Compatibility input for the low-level restricted PT2 kernels."""
    trial = _stage_cisd_input(obj)
    cc = connected_amplitudes(trial)
    mo_t = thouless_reference(cc["t1"], int(cc["nocc_t_core"]), int(cc["nvir_t_outer"]))
    return replace(trial, kind="pt2ccsd", data={"mo_t": mo_t, "t2": cc["t2"]})


def _stage_pt2uccsd_input(obj: StagedMfOrCc) -> TrialInput:
    """Compatibility input for PT2-UCCSD callers expecting PySCF doubles order."""
    trial = _stage_ucisd_input(obj)
    cc = connected_amplitudes(trial)
    data = {key: cc[key] for key in ("t1a", "t1b", "mo_coeff_b")}
    for block in ("aa", "ab", "bb"):
        name = "t2" + block
        data[name] = cc[name].transpose(0, 2, 1, 3)
    return replace(trial, kind="pt2uccsd", data=data)


# ---------------------------------------------------------------------------
# ccpy interface helpers
# ---------------------------------------------------------------------------


def _ccpy_t_to_c_amplitudes(driver: Any, order: int, order_cc: int) -> dict:
    from .staging_ccpy import _ccpy_t_to_c_amplitudes as _impl

    return _impl(driver, order=order, order_cc=order_cc)


def stage_from_ccpy(
    driver: Any,
    mf: Any,
    *,
    order: int = -1,
    norb_frozen_core: int | None = None,
    norb_frozen: int | None = None,
    chol_cut: float = 1e-5,
    fcidump: Union[str, Path, Dict[str, Any], None] = None,
    cache: Union[str, Path] | None = None,
    overwrite: bool = False,
    verbose: bool = False,
) -> StagedInputs:
    from .staging_ccpy import stage_from_ccpy as _impl

    return _impl(
        driver,
        mf,
        order=order,
        norb_frozen_core=norb_frozen_core,
        norb_frozen=norb_frozen,
        chol_cut=chol_cut,
        fcidump=fcidump,
        cache=cache,
        overwrite=overwrite,
        verbose=verbose,
    )


def _dump_h5(staged: StagedInputs, path: Path) -> None:
    trial = staged.raw_trial()
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        meta = {k: v for k, v in staged.meta.items() if k != "trial_representation"}
        if isinstance(meta.get("frozen"), np.ndarray):
            meta["frozen"] = _freeze_meta_value(meta["frozen"])
        f.attrs["meta_json"] = json.dumps(meta)

        gham = f.create_group("ham")
        gham.create_dataset("h0", data=np.array(staged.ham.h0))
        gham.create_dataset("h1", data=staged.ham.h1)
        gham.create_dataset("chol", data=staged.ham.chol)
        gham.create_dataset("nelec", data=np.array(staged.ham.nelec, dtype=np.int64))
        gham.attrs["norb"] = staged.ham.norb
        gham.attrs["chol_cut"] = staged.ham.chol_cut
        _dump_frozen(gham, staged.ham.frozen)
        gham.attrs["source_kind"] = staged.ham.source_kind
        gham.attrs["basis"] = staged.ham.basis

        gtr = f.create_group("trial")
        gtr.attrs["kind"] = trial.kind
        _dump_frozen(gtr, trial.frozen)
        gtr.attrs["source_kind"] = trial.source_kind
        gdata = gtr.create_group("data")
        data = trial.data
        if isinstance(data, CcAmplitudes):
            gtr.attrs["amplitudes"] = "connected_iajb"
            data = data.connected
        for k, v in data.items():
            gdata.create_dataset(k, data=np.asarray(v))
        if staged.prepared_modes:
            from .cisd_workflow import _write_mode_group

            derived = gtr.create_group("derived")
            for key, prepared in staged.prepared_modes.items():
                _write_mode_group(derived.create_group(key), prepared)


def _to_json_str(x: Any) -> str:
    # np scalar -> python scalar
    if isinstance(x, np.ndarray):
        x = x.item()
    # bytes like -> decode
    if isinstance(x, (bytes, bytearray, np.bytes_)):
        return bytes(x).decode("utf-8")
    return str(x)


def _load_h5(
    path: Path,
    *,
    derived_trial_key: str | None = None,
    prepared_modes: dict | None = None,
) -> StagedInputs:
    with h5py.File(path, "r") as f:
        meta = json.loads(_to_json_str(f.attrs["meta_json"]))
        if "frozen" in meta:
            meta["frozen"] = _freeze_from_meta_value(meta["frozen"])

        t_ham = _stage_begin("reading Hamiltonian from cache")
        gham: Any = f["ham"]
        na, nb = gham["nelec"][:]
        ham = HamInput(
            h0=float(np.array(gham["h0"]).item()),
            h1=np.array(gham["h1"]),
            chol=np.array(gham["chol"]),
            nelec=(int(na), int(nb)),
            norb=int(gham.attrs["norb"]),
            chol_cut=float(gham.attrs["chol_cut"]),
            frozen=cast(int | NDArray, _load_frozen(gham)),
            source_kind=str(gham.attrs["source_kind"]),
            basis=cast(HamBasis, str(gham.attrs["basis"])),
        )
        _stage_end(
            t_ham, "Hamiltonian loaded", details=f"norb={ham.norb} nchol={ham.chol.shape[0]}"
        )

        t_trial = _stage_begin("reading trial input from cache")
        selected = (prepared_modes or {}).get(derived_trial_key)
        trial, representation = _read_trial(f["trial"], derived_trial_key, prepared=selected)
        if representation is not None:
            meta["trial_representation"] = representation
        _stage_end(t_trial, "trial input loaded", details=f"kind={trial.kind}")

        return StagedInputs(ham, trial, meta, source_path=path, prepared_modes=prepared_modes or {})


def _read_trial(group, key=None, *, prepared=None, orbitals_only=False):
    representation = None
    if prepared is not None:
        data, representation = prepared.data, prepared.metadata
    else:
        if key is None:
            datasets = group["data"]
        else:
            derived = group[f"derived/{key}"]
            datasets = derived["data"]
            representation = json.loads(_to_json_str(derived.attrs["metadata_json"]))
        data = {
            name: np.asarray(value)
            for name, value in datasets.items()
            if not orbitals_only or name.startswith("mo")
        }
        if key is None and group.attrs.get("amplitudes") == "connected_iajb":
            data = CcAmplitudes(data)
    return (
        TrialInput(
            kind=str(group.attrs["kind"]),
            data=data,
            frozen=_load_frozen(group),
            source_kind=str(group.attrs["source_kind"]),
        ),
        representation,
    )


def load_trial(path: str | Path) -> TrialInput:
    """Read the original amplitudes and orbital rotations without loading the Hamiltonian."""
    with h5py.File(path, "r") as handle:
        return _read_trial(handle["trial"])[0]


def build_ham_lno(
    obj: Any,
    *,
    frozen_orbitals: ArrayLike,
    chol_cut: float,
) -> HamInput:
    from pyscf import ao2mo, mcscf

    obj = StagedMfOrCc(obj, 0)
    mf = obj.mf.mf
    mol = mf.mol

    norb = obj.norb
    frozen = _normalize_frozen_list(frozen_orbitals, nmo=norb)
    basis_coeff = mf.mo_coeff

    nelec_frozen = 2 * np.sum(frozen < mol.nelec[0])
    nact = basis_coeff.shape[1] - frozen.size
    nelec_act = mol.nelectron - nelec_frozen
    mc = mcscf.CASSCF(mf, nact, nelec_act)
    mc.frozen = frozen  # type: ignore
    nelec = mc.nelecas  # type: ignore
    h1, h0 = mc.get_h1eff()  # type: ignore
    act = _active_orbital_indices(norb, frozen)
    e = np.asarray(ao2mo.kernel(mf.mol, mf.mo_coeff[:, act]))  # , compact=False)
    chol = modified_cholesky(e, max_error=chol_cut)
    chol = chol.reshape((-1, nact, nact))

    ham = HamInput(
        h0=float(h0),
        h1=np.asarray(h1),
        chol=np.asarray(chol),
        nelec=nelec,
        norb=nact,
        chol_cut=float(chol_cut),
        frozen=frozen,
        source_kind=obj.source,
        basis="restricted",
    )

    return ham
