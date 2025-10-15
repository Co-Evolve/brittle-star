from typing import List

import chex
import numpy as np
from moojoco.environment.base import BaseEnvState, BaseEnvironment
from moojoco.environment.wrapper import EnvironmentWrapper


class DiscountedReturnMonitorEnvWrapper(EnvironmentWrapper):
    def __init__(self, env: BaseEnvironment, gamma: float) -> None:
        super().__init__(env)
        self._gamma = gamma

    def step(
        self, state: BaseEnvState, action: chex.Array, *args, **kwargs
    ) -> BaseEnvState:
        state = self._env.step(state=state, action=action, *args, **kwargs)
        return state

    def reset(
        self, rng: np.random.RandomState | chex.PRNGKey, *args, **kwargs
    ) -> BaseEnvState:
        state = self._env.reset(rng=rng, *args, **kwargs)
        state.info["discounted_return"] = 0.0
        return state
