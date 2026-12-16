# Standard imports
from functools import partial
from typing import List, Optional, Union, Dict, Any

# Third-party imports
import jax
import jax.numpy as jnp

# Local imports
from fishereyes.models.basemodel import ConfigurableModel
from fishereyes.utils.key_utils import create_key


class MLP(ConfigurableModel):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: List[int],
        activation: str = "tanh",
        output_activation: Optional[str] = None,
        key: Optional[Union[jax.random.key, int]] = None,
    ) -> None:
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dims = hidden_dims
        self.activation = activation
        self.output_activation = output_activation
        self.key = create_key(key)

        if hasattr(jnp, activation): self.activation_fn = getattr(jnp, activation)
        elif hasattr(jax.nn, activation): self.activation_fn = getattr(jax.nn, activation)
        else: raise ValueError(f"Activation function '{activation}' not found in jax.numpy or jax.nn modules.")

        if output_activation is None:
            self.output_activation_fn = None
        elif hasattr(jnp, output_activation):
            self.output_activation_fn = getattr(jnp, output_activation)
        elif hasattr(jax.nn, output_activation):
            self.output_activation_fn = getattr(jax.nn, output_activation)
        else:
            raise ValueError(f"Output activation '{output_activation}' not found in jax.numpy or jax.nn modules.")

        # Initialize parameters given dims and jax.random.key
        layers = []
        dims = [input_dim] + self.hidden_dims + [output_dim]
        init_key = self.key

        for i in range(len(dims) - 1):
            subkey, init_key = jax.random.split(init_key)
            w = jax.random.normal(subkey, (dims[i], dims[i + 1])) * 0.01
            b = jnp.zeros((dims[i + 1],))
            layers.append({'w': w, 'b': b})

        self._params = {'layers': layers}

    def __call__(
        self,
        x: jax.Array,
        params: Dict[str, Any],
    ) -> jax.Array:
        return self._forward(x, params, self.activation_fn, self.output_activation_fn)
    
    @staticmethod
    @partial(jax.jit, static_argnames=["activation_fn", "output_activation_fn"])
    def _forward(
        x: jax.Array,
        params: Dict[str, Any],
        activation_fn: Any,
        output_activation_fn: Any = None,
    ) -> jax.Array:
        # Hidden layers with nonlinearity; final layer linear unless output_activation is set
        for layer in params['layers'][:-1]:
            x = activation_fn(jnp.dot(x, layer['w']) + layer['b'])
        last = params['layers'][-1]
        x = jnp.dot(x, last['w']) + last['b']
        if output_activation_fn is not None:
            x = output_activation_fn(x)
        return x

    def parameters(self) -> Dict[str, Any]:
        return self._params

    def set_parameters(self, params: Dict[str, Any]) -> None:
        self._params = params

