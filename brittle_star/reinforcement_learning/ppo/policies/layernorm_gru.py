import jax
from flax.linen import Module, Dense, LayerNorm
from flax.linen.recurrent import RNNCellBase
from typing import Callable, Any
import jax.numpy as jnp
from functools import partial
import flax.linen as nn


class LayerNormGRUCell(RNNCellBase):
    features: int
    gate_fn: Callable[..., Any] = jax.nn.sigmoid
    activation_fn: Callable[..., Any] = jax.nn.tanh
    kernel_init: Callable = nn.initializers.lecun_normal()
    recurrent_kernel_init: Callable = nn.initializers.orthogonal()
    bias_init: Callable = nn.initializers.zeros_init()
    dtype: Any = None
    param_dtype: Any = jnp.float32
    carry_init: Callable = nn.initializers.zeros_init()

    @nn.compact
    def __call__(self, carry, inputs):
        h = carry
        hidden_features = self.features

        dense_h = partial(
            Dense,
            features=hidden_features,
            use_bias=False,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=self.recurrent_kernel_init,
            bias_init=self.bias_init,
        )
        dense_i = partial(
            Dense,
            features=hidden_features,
            use_bias=True,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
            bias_init=self.bias_init,
        )

        # Reset gate
        r_preact = dense_i(name="ir")(inputs) + dense_h(name="hr")(h)
        r = self.gate_fn(LayerNorm(name="ln_r")(r_preact))

        # Update gate
        z_preact = dense_i(name="iz")(inputs) + dense_h(name="hz")(h)
        z = self.gate_fn(LayerNorm(name="ln_z")(z_preact))

        # Candidate activation
        n_input = dense_i(name="in")(inputs)
        n_input = LayerNorm(name="ln_n_in")(n_input)
        n_hidden = dense_h(name="hn", use_bias=True)(h)
        n_hidden = LayerNorm(name="ln_nh")(n_hidden)
        n_preact = n_input + r * n_hidden
        n = self.activation_fn(n_preact)

        new_h = (1.0 - z) * n + z * h
        return new_h, new_h

    @nn.nowrap
    def initialize_carry(self, rng, input_shape):
        batch_dims = input_shape[:-1]
        mem_shape = batch_dims + (self.features,)
        return self.carry_init(rng, mem_shape, self.param_dtype)

    @property
    def num_feature_axes(self) -> int:
        return 1
