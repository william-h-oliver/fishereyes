# Standard imports
from typing import Tuple

# Third-party imports
import pytest
import jax
import jax.numpy as jnp

# Local imports
from fishereyes.models.mlp import MLP
from fishereyes.losses.registry import LOSS_REGISTRY


@pytest.mark.parametrize("loss_name", LOSS_REGISTRY.keys())
def test_loss_instantiation(loss_name):
    loss_cls = LOSS_REGISTRY[loss_name]
    loss_fn = loss_cls()
    assert loss_fn is not None, f"Failed to instantiate loss function: {loss_name}"


def test_ssi_kl_loss_computation(
    dummy_data: Tuple[jax.Array, jax.Array],
    key: jax.random.key,
) -> None:
    # Dummy data
    y0, sigma0 = dummy_data
    eigvals0, eigvecs0 = jnp.linalg.eigh(sigma0)

    # Dummy model
    model = MLP(input_dim=y0.shape[-1],
                output_dim=y0.shape[-1],
                hidden_dims=[16],
                key=key)
    params = model.parameters()

    # Instiantiate loss function class object
    loss_cls = LOSS_REGISTRY["ssiKLdiv"]
    loss_fn = loss_cls()

    # Compute Jacobians of model output w.r.t. inputs for each sample
    def single_jacobian(y):
        return jax.jacrev(lambda x: model(x, params))(y)  # shape (D, D)

    J = jax.vmap(single_jacobian)(y0)  # shape (N, D, D)

    # Compute loss
    loss = loss_fn(J, eigvals0, eigvecs0)
    assert isinstance(loss, jax.Array) and loss.shape == (), "Loss should be a scalar"
    assert loss >= 0, "Loss should be non-negative"


def test_ssi_kl_matches_explicit_pushforward_trace() -> None:
    """Verify forward and inverse traces against explicit J @ Sigma0 @ J^T on anisotropic matrices."""
    k1, k2 = jax.random.split(jax.random.key(123))
    N, D = 8, 3
    A = jax.random.normal(k1, (N, D, D))
    sigma0 = jnp.einsum("nij,nkj->nik", A, A) + 0.5 * jnp.eye(D)
    J = jax.random.normal(k2, (N, D, D)) + 2.0 * jnp.eye(D)

    eigvals0, eigvecs0 = jnp.linalg.eigh(sigma0)
    loss_fn = LOSS_REGISTRY["ssiKLdiv"](alpha=1.7)
    loss_fast = loss_fn(J, eigvals0, eigvecs0)

    sigma1 = jnp.einsum("nid,ndk,njk->nij", J, sigma0, J)
    tr_C = jnp.sum(jnp.trace(sigma1, axis1=-2, axis2=-1))
    tr_Cinv = jnp.sum(jnp.trace(jnp.linalg.inv(sigma1), axis1=-2, axis2=-1))
    loss_explicit = 0.5 * (tr_C / 1.7 + tr_Cinv * 1.7) / N - D
    assert jnp.allclose(loss_fast, loss_explicit, rtol=1e-4, atol=1e-4)
