from typing import List

import chex
import jax
import jax.numpy as jnp
import numpy as np
from moojoco.environment.base import BaseEnvState, BaseEnvironment, SpaceType
from moojoco.environment.mjx_spaces import Box
from moojoco.environment.wrapper import EnvironmentWrapper


class ArmAndSegmentSplitterEnvWrapper(EnvironmentWrapper):
    def __init__(self, env: BaseEnvironment, num_segments_per_arm: List[int]) -> None:
        super().__init__(env=env)
        self._num_segments_per_arm = num_segments_per_arm
        self._max_num_segments_per_arm = max(num_segments_per_arm)
        self._total_num_segments = sum(num_segments_per_arm)
        self._num_arms = len(num_segments_per_arm)
        self._existing_segment_indices = self.get_existing_segment_indices()
        self._num_obs_per_segment = self._env.observation_space.num_spaces
        self._num_actions_per_segment = (
            np.prod(self._env.action_space.shape) // self._total_num_segments
        )

    def get_existing_segment_indices(self) -> jax.Array:
        existing_segment_indices = []
        for arm_index, num_segments in enumerate(self._num_segments_per_arm):
            for segment_index in range(num_segments):
                existing_segment_indices.append(
                    arm_index * self._max_num_segments_per_arm + segment_index
                )
        return jnp.array(existing_segment_indices)

    @property
    def observation_space(self) -> SpaceType:
        if self._observation_space is None:
            self._observation_space = Box(
                low=-jnp.ones(
                    (
                        self._num_arms,
                        self._max_num_segments_per_arm,
                        self._num_obs_per_segment,
                    )
                ),
                high=jnp.ones(
                    (
                        self._num_arms,
                        self._max_num_segments_per_arm,
                        self._num_obs_per_segment,
                    )
                ),
                shape=(
                    self._num_arms,
                    self._max_num_segments_per_arm,
                    self._num_obs_per_segment,
                ),
            )
        return self._observation_space

    @property
    def action_space(self) -> SpaceType:
        if self._action_space is None:
            self._action_space = Box(
                low=-jnp.ones(
                    (
                        self._num_arms,
                        self._max_num_segments_per_arm,
                        self._num_actions_per_segment,
                    )
                ),
                high=jnp.ones(
                    (
                        self._num_arms,
                        self._max_num_segments_per_arm,
                        self._num_actions_per_segment,
                    )
                ),
                shape=(
                    self._num_arms,
                    self._max_num_segments_per_arm,
                    self._num_actions_per_segment,
                ),
            )
        return self._action_space

    def _transform_observations(self, state: BaseEnvState) -> BaseEnvState:
        new_observations = jnp.zeros(
            (self._num_arms * self._max_num_segments_per_arm, self._num_obs_per_segment)
        )

        observations_per_segment = jnp.array(
            [obs for obs in state.observations.values()]
        ).T

        new_observations = new_observations.at[self._existing_segment_indices].set(
            observations_per_segment
        )
        new_observations = new_observations.reshape(
            (self._num_arms, self._max_num_segments_per_arm, self._num_obs_per_segment)
        )
        # noinspection PyUnresolvedReferences
        return state.replace(observations=new_observations)

    def _transform_action(self, action: chex.Array) -> BaseEnvState:
        actions_per_segment = action.reshape(
            (
                self._num_arms * self._max_num_segments_per_arm,
                self._num_actions_per_segment,
            )
        )
        actions_of_existing_segments = actions_per_segment[
            self._existing_segment_indices
        ]
        action = actions_of_existing_segments.flatten()

        return action

    def step(
        self, state: BaseEnvState, action: chex.Array, *args, **kwargs
    ) -> BaseEnvState:
        action = self._transform_action(action=action)
        state = self._env.step(state=state, action=action)
        state = self._transform_observations(state=state)
        return state

    def reset(
        self, rng: np.random.RandomState | chex.PRNGKey, *args, **kwargs
    ) -> BaseEnvState:
        state = self._env.reset(rng=rng, *args, **kwargs)
        state = self._transform_observations(state=state)
        return state
