import abc
from typing import Tuple

import chex
import flax.struct
import jax
from distrax import Distribution
from flax import linen as nn


@flax.struct.dataclass
class NetworkState:
    pass


class Critic(abc.ABC, nn.Module):
    def get_value(
        self,
        parameters: jax.Array,
        observations: jax.Array,
        network_state: NetworkState,
        state_multiplier: float | jax.Array = 1.0,
    ) -> Tuple[jax.Array, NetworkState]:
        raise NotImplementedError

    def reset(self) -> NetworkState:
        return NetworkState()


class Actor(abc.ABC, nn.Module):
    def get_log_prob_of_action(
        self, dist: Distribution, action: jax.Array
    ) -> jax.Array:
        raise NotImplementedError

    def get_dist(
        self,
        parameters: jax.Array,
        observations: jax.Array,
        network_state: NetworkState,
        state_multiplier: float | jax.Array = 1.0,
    ) -> Tuple[Distribution, NetworkState]:
        raise NotImplementedError

    def get_entropy(self, dist: Distribution) -> jax.Array:
        raise NotImplementedError

    def get_action(
        self,
        rng: chex.PRNGKey,
        parameters: jax.Array,
        observations: jax.Array,
        network_state: NetworkState,
        deterministic: bool = False,
        state_multiplier: float | jax.Array = 1.0,
    ) -> Tuple[jax.Array, jax.Array, NetworkState]:
        raise NotImplementedError

    def reset(self) -> NetworkState:
        return NetworkState()


@flax.struct.dataclass
class AgentParams:
    actor_params: flax.core.FrozenDict
    critic_params: flax.core.FrozenDict
