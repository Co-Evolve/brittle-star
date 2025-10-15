from __future__ import annotations

import flax
import jax.numpy as jnp

from brittle_star.reinforcement_learning.ppo.networks import NetworkState


@flax.struct.dataclass
class Storage:
    obs: jnp.array
    actions: jnp.array
    log_probs: jnp.array
    rewards: jnp.array
    dones: jnp.array

    returns: jnp.array
    advantages: jnp.array
    values: jnp.array


@flax.struct.dataclass
class SequenceStorage(Storage):
    initial_actor_network_state: NetworkState
    initial_critic_network_state: NetworkState

    @staticmethod
    def from_storage(
        storage: Storage,
        initial_actor_network_state: NetworkState,
        initial_critic_network_state,
    ) -> SequenceStorage:
        return SequenceStorage(
            obs=storage.obs,
            actions=storage.actions,
            log_probs=storage.log_probs,
            rewards=storage.rewards,
            returns=storage.returns,
            advantages=storage.advantages,
            values=storage.values,
            dones=storage.dones,
            initial_actor_network_state=initial_actor_network_state,
            initial_critic_network_state=initial_critic_network_state,
        )


@flax.struct.dataclass
class LossMetrics:
    loss: jnp.array
    pg_loss: jnp.array
    v_loss: jnp.array
    entropy_loss: jnp.array
    approx_kl: jnp.array
    explained_var: jnp.array
