"""CC amplitudes in occupied–virtual pair order and their CISD coefficients."""

from collections.abc import Iterator, Mapping

import numpy as np


def thouless_reference(t1, core=0, outer=0):
    """Occupied columns of exp(T1)|HF> in the full AFQMC orbital space."""
    nocc, nvir = t1.shape
    nocc_full = core + nocc
    mo_t = np.eye(nocc_full + nvir + outer, nocc_full, dtype=t1.dtype)
    mo_t[nocc_full : nocc_full + nvir, core:] = t1.T
    return mo_t


def _singles_product(data, block):
    if not block:
        return np.einsum("ia,jb->iajb", data["t1"], data["t1"])
    left, right = (data["t1" + spin] for spin in block)
    product = np.einsum("ia,jb->iajb", left, right)
    if block[0] == block[1]:
        product -= np.einsum("ib,ja->iajb", left, right)
    return product


class CcAmplitudes(Mapping):
    """Expose CISD coefficients to trial builders while retaining only connected T."""

    def __init__(self, connected):
        self.connected = connected
        self._keys = {("ci" + k[1:] if k.startswith(("t1", "t2")) else k): k for k in connected}

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self):
        return len(self._keys)

    def __contains__(self, key):
        return key in self._keys

    def __getitem__(self, key):
        name = self._keys[key]
        value = self.connected[name]
        if name.startswith("t2"):
            return value + _singles_product(self.connected, name[2:])
        return value


def connected_amplitudes(trial):
    """Recover T from an untruncated legacy CC-derived CISD trial, if needed."""
    if trial.kind not in ("cisd", "ucisd") or trial.source_kind != "cc":
        raise ValueError("PT-CCSD needs a CCSD or UCCSD amplitude source.")
    if isinstance(trial.data, CcAmplitudes):
        return trial.data.connected
    if "modes" in trial.data:
        raise ValueError("Recovering connected T2 requires the original untruncated amplitudes.")
    data = {("t" + k[2:] if k.startswith(("ci1", "ci2")) else k): v for k, v in trial.data.items()}
    for block in ("",) if trial.kind == "cisd" else ("aa", "ab", "bb"):
        name = "t2" + block
        data[name] = data[name] - _singles_product(data, block)
    return data
