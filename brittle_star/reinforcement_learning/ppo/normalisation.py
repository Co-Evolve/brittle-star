from typing import Tuple

import jax
import jax.numpy as jnp
from moojoco.environment.mjx_env import MJXEnvState

from brittle_star.reinforcement_learning.ppo.storage import SequenceStorage
from brittle_star.reinforcement_learning.state import (
    AgentState,
    NormalizationStatistics,
)


def update_normalization_statistics_from_moments(
    statistics: NormalizationStatistics, batch: jax.Array
) -> NormalizationStatistics:
    """Updates the mean, var and count using the previous mean, var, count and batch values."""

    batch_mean = jnp.mean(batch, axis=0)
    batch_var = jnp.var(batch, axis=0)
    batch_count = batch.shape[0]

    delta = batch_mean - statistics.mean
    tot_count = statistics.count + batch_count

    new_mean = statistics.mean + delta * batch_count / tot_count
    m_a = statistics.var * statistics.count
    m_b = batch_var * batch_count
    m2 = m_a + m_b + jnp.square(delta) * statistics.count * batch_count / tot_count
    new_var = m2 / tot_count
    new_count = tot_count

    # noinspection PyUnresolvedReferences
    statistics = statistics.replace(
        mean=new_mean,
        var=new_var,
        count=jnp.where(new_count < 20_000_000, new_count, 20_000_000),
    )

    return statistics


@jax.jit
def normalize_observations(
    env_state: MJXEnvState, observation_statistics: NormalizationStatistics
) -> MJXEnvState:
    observations = env_state.observations

    # normalize
    normalised_observations = (observations - observation_statistics.mean) / jnp.sqrt(
        observation_statistics.var + 1e-6
    )

    # noinspection PyUnresolvedReferences
    env_state = env_state.replace(observations=normalised_observations)

    return env_state


@jax.jit
def normalize_observations_and_update_statistics(
    agent_state: AgentState, env_state: MJXEnvState
) -> Tuple[AgentState, MJXEnvState]:
    # Update statistics
    observations: jax.Array = env_state.observations
    observation_statistics = agent_state.observation_statistics

    batch_obs = observations.reshape((-1, observations.shape[-1]))

    observation_statistics = update_normalization_statistics_from_moments(
        statistics=observation_statistics, batch=batch_obs
    )
    # noinspection PyUnresolvedReferences
    agent_state = agent_state.replace(observation_statistics=observation_statistics)

    env_state = normalize_observations(
        env_state=env_state, observation_statistics=observation_statistics
    )

    return agent_state, env_state


def update_statistics(agent_state: AgentState, env_state: MJXEnvState) -> AgentState:
    batch_returns = env_state.info["discounted_return"]
    return_statistics = agent_state.return_statistics

    return_statistics = update_normalization_statistics_from_moments(
        statistics=return_statistics, batch=batch_returns
    )
    # noinspection PyUnresolvedReferences
    agent_state = agent_state.replace(return_statistics=return_statistics)

    return agent_state


def get_reward_coef(agent_state: AgentState) -> float:
    reward_coef = 1 / jnp.sqrt(agent_state.return_statistics.var + 1e-6)
    return reward_coef


def normalize_rewards(
    agent_state: AgentState, sequence_storage: SequenceStorage
) -> SequenceStorage:
    reward_coef = get_reward_coef(agent_state=agent_state)
    normalised_rewards = sequence_storage.rewards * reward_coef
    normalised_rewards = jnp.clip(normalised_rewards, -10.0, 10.0)

    # noinspection PyUnresolvedReferences
    sequence_storage = sequence_storage.replace(rewards=normalised_rewards)

    return sequence_storage
