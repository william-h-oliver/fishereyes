# Third-party imports
import pytest
import jax
import jax.numpy as jnp

# Local imports
from fishereyes.models.mlp import MLP


def test_mlp_forward_shape(key: jax.random.key) -> None:
    model = MLP(input_dim=3, output_dim=2, hidden_dims=[4], key=key)
    x = jnp.ones((5, 3))
    params = model.parameters()
    y = model(x, params)
    assert y.shape == (5, 2), f"Expected shape (5, 2), got {y.shape}"


def test_mlp_integer_key_init() -> None:
    model = MLP(input_dim=3, output_dim=2, hidden_dims=[4], key=0)
    x = jnp.ones((4, 3))
    y = model(x, model.parameters())
    assert y.shape == (4, 2)


def test_neuralode_rk4_matches_odeint() -> None:
    from fishereyes.models.neuralode import NeuralODE

    vf = MLP(input_dim=3, output_dim=2, hidden_dims=[8], key=1)
    node_odeint = NeuralODE(input_dim=2, output_dim=2, vector_field=vf, time_steps=10, solver="odeint")
    node_rk4 = NeuralODE(input_dim=2, output_dim=2, vector_field=vf, time_steps=10, solver="rk4")
    x = jnp.linspace(-1.0, 1.0, 12).reshape(6, 2)
    params = vf.parameters()
    y_odeint = node_odeint(x, params)
    y_rk4 = node_rk4(x, params)
    assert y_rk4.shape == y_odeint.shape
    assert jnp.allclose(y_rk4, y_odeint, rtol=1e-4, atol=1e-4)
