from typing import List

import chex
import jax.numpy as jnp
import numpy as np
from moojoco.environment.base import BaseEnvState, BaseEnvironment, SpaceType
from moojoco.environment.mjx_spaces import Box
from moojoco.environment.wrapper import EnvironmentWrapper


class ArmSplitterEnvWrapper(EnvironmentWrapper):
    def __init__(
            self,
            env: BaseEnvironment,
            num_arms: int,
            global_observations: List[str]
            ) -> None:
        super().__init__(env=env)
        self._num_arms = num_arms
        self._global_observations = global_observations

    @property
    def observation_space(
            self
            ) -> SpaceType:
        if self._observation_space is None:
            total_num_arm_specific_obs = sum(
                    [s.low.shape[0] for label, s in self._env.observation_space.spaces.items() if
                     label not in self._global_observations]
                    )
            total_num_global_obs = sum(
                    [s.low.shape[0] for label, s in self._env.observation_space.spaces.items() if
                     label in self._global_observations]
                    )
            num_obs_per_arm = total_num_arm_specific_obs // self._num_arms + total_num_global_obs

            self._observation_space = Box(
                    low=-jnp.ones((self._num_arms, num_obs_per_arm)),
                    high=jnp.ones((self._num_arms, num_obs_per_arm)),
                    shape=(self._num_arms, num_obs_per_arm)
                    )
        return self._observation_space

    @property
    def action_space(
            self
            ) -> SpaceType:
        if self._action_space is None:
            self._action_space = Box(
                    low=self._env.action_space.low.reshape(self._num_arms, -1),
                    high=self._env.action_space.high.reshape(self._num_arms, -1),
                    shape=self._env.action_space.high.reshape(self._num_arms, -1).shape
                    )
        return self._action_space

    def _transform_observations(
            self,
            state: BaseEnvState
            ) -> BaseEnvState:
        observations = jnp.concatenate(
                [obs.reshape(self._num_arms, -1) for label, obs in state.observations.items() if
                 label not in self._global_observations], axis=-1
                )
        if self._global_observations:
            global_observations = jnp.concatenate(
                    [state.observations[label] for label in self._global_observations], axis=-1
                    )
            global_observations = jnp.tile(global_observations, (self._num_arms, 1))

            observations = jnp.concatenate((observations, global_observations), axis=-1)

        # noinspection PyUnresolvedReferences
        return state.replace(observations=observations)

    def _transform_action(
            self,
            action: chex.Array
            ) -> BaseEnvState:
        action = action.flatten()
        return action

    def step(
            self,
            state: BaseEnvState,
            action: chex.Array,
            *args,
            **kwargs
            ) -> BaseEnvState:
        action = self._transform_action(action=action)
        state = self._env.step(state=state, action=action)
        state = self._transform_observations(state=state)
        return state

    def reset(
            self,
            rng: np.random.RandomState | chex.PRNGKey,
            *args,
            **kwargs
            ) -> BaseEnvState:
        state = self._env.reset(rng=rng)
        state = self._transform_observations(state=state)
        return state
