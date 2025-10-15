from typing import Any, Dict, Sequence, Tuple

import chex
import distrax
import flax
import jax
import jax.numpy as jnp
from flax import linen as nn
from moojoco.environment.mjx_spaces import Box

from brittle_star.reinforcement_learning.ppo.networks import Actor, Critic, NetworkState
from brittle_star.reinforcement_learning.ppo.policies.layernorm_gru import (
    LayerNormGRUCell,
)


@flax.struct.dataclass
class DecentralizedNetworkState(NetworkState):
    ganglion_states: jax.Array


class NerveRingNetwork(nn.Module):
    message_embedding_hidden_dimensions: Sequence[int]
    gru_hidden_dimension: int
    num_message_passing_iterations: int
    gradient_cutoff: bool

    def setup(self) -> None:
        message_embedding = []
        for hidden_dimension in self.message_embedding_hidden_dimensions:
            message_embedding.append(
                nn.Dense(
                    features=hidden_dimension,
                    kernel_init=nn.initializers.orthogonal(scale=jnp.sqrt(2)),
                    bias_init=nn.initializers.constant(value=0.0),
                )
            )
            message_embedding.append(nn.LayerNorm())
            message_embedding.append(nn.tanh)

        # noinspection PyAttributeOutsideInit
        self.message_embedding = nn.Sequential(message_embedding)
        # noinspection PyAttributeOutsideInit
        self.gru = LayerNormGRUCell(
            features=self.gru_hidden_dimension,
            kernel_init=nn.initializers.orthogonal(scale=jnp.sqrt(2)),
            bias_init=nn.initializers.constant(value=0.0),
        )

    def get_neighbour_messages(self, ganglion_states: jax.Array) -> jax.Array:
        if self.gradient_cutoff:
            ganglion_states = jax.lax.stop_gradient(ganglion_states)

        left_ganglion_states = jnp.roll(ganglion_states, shift=1, axis=-2)
        right_ganglion_states = jnp.roll(ganglion_states, shift=-1, axis=-2)
        neighbour_messages = jnp.concatenate(
            (left_ganglion_states, right_ganglion_states), axis=-1
        )

        neighbour_messages = self.message_embedding(neighbour_messages)

        return neighbour_messages

    def nerve_ring_message_passing(
        self, ganglion_states: jax.Array, xs: jax.Array
    ) -> Tuple[DecentralizedNetworkState, jax.Array]:
        final_radial_up, state_multiplier = xs

        ganglion_states = ganglion_states * state_multiplier

        neighbour_messages = self.get_neighbour_messages(
            ganglion_states=ganglion_states
        )
        x = jnp.concatenate((final_radial_up, neighbour_messages), axis=-1)
        ganglion_states, _ = self.gru(carry=ganglion_states, inputs=x)

        return ganglion_states, ganglion_states

    def __call__(
        self,
        final_radial_up: jax.Array,
        network_state: DecentralizedNetworkState,
        state_multiplier: float | jax.Array,
    ) -> Tuple[jax.Array, DecentralizedNetworkState]:
        is_sequence = final_radial_up.ndim == 3

        if is_sequence:
            # Expected dimensions: (time_steps, num_arms, features)
            ganglion_states, x = jax.lax.scan(
                f=self.nerve_ring_message_passing,
                init=network_state.ganglion_states,
                xs=(final_radial_up, state_multiplier),
            )
        else:
            ganglion_states, x = self.nerve_ring_message_passing(
                ganglion_states=network_state.ganglion_states,
                xs=(final_radial_up, state_multiplier),
            )

        # noinspection PyUnresolvedReferences
        network_state = network_state.replace(ganglion_states=ganglion_states)

        return x, network_state


class RadialNerveEncoderNetwork(nn.Module):
    observation_embedding_hidden_dimensions: Sequence[int]
    gru_hidden_dimension: int

    def radial_nerve_up(self, embedded_observations: jax.Array) -> jax.Array:
        # Either (time, batch, num arms, num segments, num features) or (batch, num_arms, num_segments, num_features)
        # Swap to (num_segments, ...)
        embedded_observations = jnp.moveaxis(embedded_observations, -2, 0)

        carry, _ = nn.RNN(
            LayerNormGRUCell(
                features=self.gru_hidden_dimension,
                kernel_init=nn.initializers.orthogonal(scale=jnp.sqrt(2)),
                bias_init=nn.initializers.constant(value=0.0),
            ),
            time_major=True,
            return_carry=True,
            reverse=True,
        )(inputs=embedded_observations)

        return carry

    @nn.compact
    def __call__(self, observations: jax.Array) -> Tuple[jax.Array, jax.Array]:
        # Embed observations in parallel
        for hidden_dimension in self.observation_embedding_hidden_dimensions:
            observations = nn.tanh(
                nn.Dense(
                    features=hidden_dimension,
                    kernel_init=nn.initializers.orthogonal(scale=jnp.sqrt(2)),
                    bias_init=nn.initializers.constant(value=0.0),
                )(observations)
            )

        observations = nn.LayerNorm()(observations)
        final_hidden_state = self.radial_nerve_up(embedded_observations=observations)
        return observations, final_hidden_state


class RadialNerveDecoderNetwork(nn.Module):
    gru_hidden_dimension: int
    num_outputs: int

    def radial_nerve_down(
        self, embedded_observations: jax.Array, ganglion_outputs: jax.Array
    ) -> jax.Array:
        # Either (time, batch, num arms, num segments, num features) or (batch, num_arms, num_segments, num_features)
        # Swap to (num_segments, ...)
        embedded_observations = jnp.moveaxis(embedded_observations, -2, 0)

        ganglion_outputs = nn.tanh(
            nn.Dense(
                features=self.gru_hidden_dimension,
                kernel_init=nn.initializers.orthogonal(scale=jnp.sqrt(2)),
                bias_init=nn.initializers.constant(value=0.0),
            )(ganglion_outputs)
        )

        outputs = nn.RNN(
            LayerNormGRUCell(
                features=self.gru_hidden_dimension,
                kernel_init=nn.initializers.orthogonal(scale=jnp.sqrt(2)),
                bias_init=nn.initializers.constant(value=0.0),
            ),
            time_major=True,
        )(inputs=embedded_observations, initial_carry=ganglion_outputs)

        outputs = jnp.moveaxis(outputs, 0, -2)
        return outputs

    @nn.compact
    def __call__(
        self, embedded_observations: jax.Array, ganglion_outputs: jax.Array
    ) -> Tuple[jax.Array, jax.Array]:
        outputs = self.radial_nerve_down(
            embedded_observations=embedded_observations,
            ganglion_outputs=ganglion_outputs,
        )

        outputs = nn.Dense(
            self.num_outputs,
            kernel_init=nn.initializers.orthogonal(scale=0.01),
            bias_init=nn.initializers.constant(value=0.0),
        )(outputs)

        return outputs


class DecentralizedSpatialCritic(Critic):
    num_arms: int

    observation_embedding_hidden_dimensions: Sequence[int]
    radial_nerve_gru_hidden_dimension: int
    ganglion_message_embedding_hidden_dimensions: Sequence[int]
    ganglion_gru_hidden_dimension: int
    num_message_passing_iterations: int
    gradient_cutoff: bool

    @nn.compact
    def __call__(
        self,
        observations: jax.Array,
        network_state: DecentralizedNetworkState,
        state_multiplier: float | jax.Array = 1.0,
    ) -> Tuple[jax.Array, DecentralizedNetworkState]:
        _, final_radial_up = RadialNerveEncoderNetwork(
            observation_embedding_hidden_dimensions=self.observation_embedding_hidden_dimensions,
            gru_hidden_dimension=self.radial_nerve_gru_hidden_dimension,
        )(observations=observations)
        ganglion_outputs, network_state = NerveRingNetwork(
            message_embedding_hidden_dimensions=self.ganglion_message_embedding_hidden_dimensions,
            gru_hidden_dimension=self.ganglion_gru_hidden_dimension,
            num_message_passing_iterations=self.num_message_passing_iterations,
            gradient_cutoff=self.gradient_cutoff,
        )(
            final_radial_up=final_radial_up,
            network_state=network_state,
            state_multiplier=state_multiplier,
        )
        value_per_arm = nn.Dense(
            features=1,
            kernel_init=nn.initializers.normal(stddev=1.0),
            bias_init=nn.initializers.constant(value=0.0),
        )(ganglion_outputs)
        value = value_per_arm.squeeze(axis=-1).mean(axis=-1)

        return value, network_state

    def get_value(
        self,
        parameters: jax.Array,
        observations: jax.Array,
        network_state: DecentralizedNetworkState,
        state_multiplier: float | jax.Array = 1.0,
    ) -> Tuple[jax.Array, DecentralizedNetworkState]:
        # noinspection PyUnresolvedReferences
        return self.apply(parameters, observations, network_state, state_multiplier)

    def reset(self) -> DecentralizedNetworkState:
        # noinspection PyArgumentList
        return DecentralizedNetworkState(
            ganglion_states=jnp.zeros(
                (self.num_arms, self.ganglion_gru_hidden_dimension)
            )
        )


class DecentralizedSpatialActor(Actor):
    num_arms: int
    num_actions: int

    observation_embedding_hidden_dimensions: Sequence[int]
    radial_nerve_gru_hidden_dimension: int
    ganglion_message_embedding_hidden_dimensions: Sequence[int]
    ganglion_gru_hidden_dimension: int

    num_bins_per_action_dimension: int

    num_message_passing_iterations: int
    gradient_cutoff: bool

    def __hash__(self):
        return id(self)

    @nn.compact
    def __call__(
        self,
        observations: jax.Array,
        network_state: DecentralizedNetworkState,
        state_multiplier: float | jax.Array = 1.0,
    ) -> Tuple[jax.Array, DecentralizedNetworkState]:
        embedded_observations, final_radial_up = RadialNerveEncoderNetwork(
            observation_embedding_hidden_dimensions=self.observation_embedding_hidden_dimensions,
            gru_hidden_dimension=self.radial_nerve_gru_hidden_dimension,
        )(observations=observations)

        ganglion_outputs, network_state = NerveRingNetwork(
            message_embedding_hidden_dimensions=self.ganglion_message_embedding_hidden_dimensions,
            gru_hidden_dimension=self.ganglion_gru_hidden_dimension,
            num_message_passing_iterations=self.num_message_passing_iterations,
            gradient_cutoff=self.gradient_cutoff,
        )(
            final_radial_up=final_radial_up,
            network_state=network_state,
            state_multiplier=state_multiplier,
        )

        outputs = RadialNerveDecoderNetwork(
            gru_hidden_dimension=self.radial_nerve_gru_hidden_dimension,
            num_outputs=self.num_actions * self.num_bins_per_action_dimension,
        )(
            embedded_observations=embedded_observations,
            ganglion_outputs=ganglion_outputs,
        )

        return outputs, network_state

    def get_dist(
        self,
        parameters: jax.Array,
        observations: jax.Array,
        network_state: DecentralizedNetworkState,
        state_multiplier: float | jax.Array = 1.0,
    ) -> Tuple[distrax.Distribution, DecentralizedNetworkState]:
        logits, network_state = self.apply(
            parameters, observations, network_state, state_multiplier
        )

        logits_per_action_dimension = logits.reshape(
            logits.shape[:-1] + (self.num_actions, self.num_bins_per_action_dimension)
        )
        sigmoid_logits = nn.sigmoid(logits_per_action_dimension).clip(1e-6, 1 - 1e-6)
        log_sigmoid = jnp.log(sigmoid_logits)
        log_one_minus_sigmoid = jnp.log1p(-sigmoid_logits)

        cumsum_log_sigmoid = jnp.cumsum(log_sigmoid, axis=-1)
        total_log_one_minus_sigmoid = jnp.sum(
            log_one_minus_sigmoid, axis=-1, keepdims=True
        )
        cumsum_log_one_minus_sigmoid = jnp.cumsum(log_one_minus_sigmoid, axis=-1)

        # Compute stick-breaking logits
        ordinal_logits = cumsum_log_sigmoid + (
            total_log_one_minus_sigmoid - cumsum_log_one_minus_sigmoid
        )

        probabilities = nn.softmax(ordinal_logits, axis=-1)

        dist = distrax.Categorical(probs=probabilities)
        return dist, network_state

    def get_log_prob_of_action(
        self, dist: distrax.Distribution, action: jax.Array
    ) -> jax.Array:
        log_prob = dist.log_prob(value=action).sum(axis=-1)
        return log_prob

    def get_entropy(self, dist: distrax.Distribution) -> jax.Array:
        entropy = dist.entropy().sum(axis=-1)
        return entropy

    def get_action(
        self,
        rng: chex.PRNGKey,
        parameters: jax.Array,
        observations: jax.Array,
        network_state: DecentralizedNetworkState,
        deterministic: bool = False,
        state_multiplier: int = 1,
    ) -> Tuple[jax.Array, jax.Array, DecentralizedNetworkState]:
        dist, network_state = self.get_dist(
            parameters=parameters,
            observations=observations,
            network_state=network_state,
            state_multiplier=state_multiplier,
        )
        action = jnp.where(deterministic, dist.mode(), dist.sample(seed=rng))

        log_prob = self.get_log_prob_of_action(dist=dist, action=action)

        return action, log_prob, network_state

    def reset(self) -> DecentralizedNetworkState:
        # noinspection PyArgumentList
        return DecentralizedNetworkState(
            ganglion_states=jnp.zeros(
                (self.num_arms, self.ganglion_gru_hidden_dimension)
            )
        )


def create_decentralized_spatial_actor_and_critic(
    config: Dict[str, Any], action_space: Box
) -> Tuple[DecentralizedSpatialActor, DecentralizedNetworkState]:
    num_arms = action_space.shape[-3]
    num_actions = action_space.shape[-1]
    actor = DecentralizedSpatialActor(
        num_arms=num_arms, num_actions=num_actions, **config["controller"]["actor"]
    )
    qf = DecentralizedSpatialCritic(num_arms=num_arms, **config["controller"]["critic"])

    return actor, qf
