from typing import Any, Dict

import chex
import numpy as np
from moojoco.environment.base import BaseEnvState, BaseEnvironment
from moojoco.environment.mjx_env import MJXEnvState
from moojoco.environment.wrapper import EnvironmentWrapper

class XAxisLocomotionRewardEnvWrapper(EnvironmentWrapper):
    def __init__(self, env: BaseEnvironment) -> None:
        super().__init__(env)

    def _shape_reward(self, state: MJXEnvState) -> MJXEnvState:
        state = state.replace(reward=state.observations["disk_linear_velocity"][0])
        return state

    def step(
        self, state: BaseEnvState, action: chex.Array, *args, **kwargs
    ) -> BaseEnvState:
        state = self._env.step(state=state, action=action, *args, **kwargs)
        state = self._shape_reward(state=state)

        return state

    def reset(
        self, rng: np.random.RandomState | chex.PRNGKey, *args, **kwargs
    ) -> BaseEnvState:
        state = self._env.reset(rng=rng, *args, **kwargs)
        state = self._shape_reward(state=state)

        return state
