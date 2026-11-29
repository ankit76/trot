from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import tree_util

from ..core.system import System


@tree_util.register_pytree_node_class
@dataclass(frozen=True)
class PtccsdTrial:
    """Dense restricted PT-CCSD estimator with singles in the Thouless reference.

    ``mo_t`` holds the occupied reference orbitals in the full AFQMC space.
    ``t2`` holds connected doubles in active occupied–virtual pair order.
    """

    mo_t: jax.Array  # (norb, nocc)
    t2: jax.Array  # (nocc_active, nvir_active, nocc_active, nvir_active)

    @property
    def nocc(self) -> int:
        return int(self.mo_t.shape[1])

    @property
    def nvir(self) -> int:
        return int(self.t2.shape[1])

    @property
    def norb(self) -> int:
        return int(self.mo_t.shape[0])

    def tree_flatten(self):
        children = (self.mo_t, self.t2)
        aux = None
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        mo_t, t2 = children
        return cls(
            mo_t=mo_t,
            t2=t2,
        )


def overlap_r(walker: jax.Array, trial_data: PtccsdTrial) -> jax.Array:
    # <exp(T1)HF|walker>
    return jnp.linalg.det(trial_data.mo_t.T.conj() @ walker) ** 2


def make_ptccsd_trial_data(data: dict, sys: System) -> PtccsdTrial:
    mo_t = jnp.asarray(data["mo_t"])[:, : sys.nup]
    t2 = jnp.asarray(data["t2"])
    return PtccsdTrial(mo_t=mo_t, t2=t2)


# Names used by drivers importing pt2ccsd.
Pt2ccsdTrial = PtccsdTrial
make_pt2ccsd_trial_data = make_ptccsd_trial_data
