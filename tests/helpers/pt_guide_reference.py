"""Small dense references for the exponential PT guide tests."""

import jax
import jax.numpy as jnp

from trot.trial.ptuccsd import reference_overlap_u, theta_t2_u


def exponential_overlap(walker, trial):
    bra = trial.mo_t.conj().T
    overlap = bra @ walker
    green = bra.T @ jnp.linalg.solve(overlap.T, walker.T)
    ov = green[: trial.nocc, trial.nocc :]
    direct = jnp.einsum("iajb,ia,jb->", trial.t2, ov, ov)
    exchange = jnp.einsum("iajb,ib,ja->", trial.t2, ov, ov)
    return jnp.linalg.det(overlap) ** 2 * jnp.exp(2 * direct - exchange)


def force_bias(walker, chol, trial):
    """Differentiate log overlap along each one-body Cholesky field."""
    _, derivative = jax.linearize(lambda w: jnp.log(exponential_overlap(w, trial)), walker)
    return jax.vmap(derivative)(chol @ walker)


def ucc_exponential_overlap(walker, trial):
    """Dense exponential UCC guide reference for testing the factorized guide."""
    if not isinstance(walker, tuple):
        noa, nob = trial.nocc
        walker = (walker[:, :noa], walker[:, :nob])
    return reference_overlap_u(walker, trial) * jnp.exp(theta_t2_u(walker, trial))


def ucc_force_bias(walker, chol, trial):
    _, derivative = jax.linearize(lambda w: jnp.log(ucc_exponential_overlap(w, trial)), walker)
    fields = jax.tree.map(lambda w: chol @ w, walker)
    return jax.vmap(derivative)(fields)
