from typing import Any, Dict

import chex
import numpy as np
from moojoco.environment.base import BaseEnvState, BaseEnvironment
from moojoco.environment.mjx_env import MJXEnvState
from moojoco.environment.wrapper import EnvironmentWrapper

from brittle_star.environment.wrappers.utils import linear_schedule


class RewardShapingEnvWrapper(EnvironmentWrapper):
    def __init__(
        self,
        env: BaseEnvironment,
        reward_term_shapes: Dict[str, Any],
        timesteps_per_weight_update: int,
    ) -> None:
        super().__init__(env)
        self.reward_term_shapes = reward_term_shapes
        self.timesteps_per_weight_update = timesteps_per_weight_update

    def _shape_reward(self, state: MJXEnvState, timestep: int) -> MJXEnvState:
        state.info["task_reward"] = state.reward

        def get_weight(reward_term_shape: Dict[str, Any]) -> float:
            if reward_term_shape["schedule"] == "constant":
                return reward_term_shape["weight"] * (
                    timestep >= reward_term_shape.get("start", 0.0)
                )
            elif reward_term_shape["schedule"] == "linear":
                return linear_schedule(
                    timestep=timestep,
                    target_weight=reward_term_shape["target_weight"],
                    timestep_limit=reward_term_shape["timestep_limit"],
                    timesteps_per_update=self.timesteps_per_weight_update,
                )
            else:
                raise NotImplementedError

        weights = {k: get_weight(v) for k, v in self.reward_term_shapes.items()}

        shaped_nominator = 0.0
        shaped_denominator = 0.0
        shaped_extra = 0.0

        for term, weight in weights.items():
            weighted_term = state.info[term] * weight

            if self.reward_term_shapes[term]["place"] == "nominator":
                shaped_nominator += weighted_term
            elif self.reward_term_shapes[term]["place"] == "one_plus_nominator":
                shaped_nominator += 1 + weighted_term
            elif self.reward_term_shapes[term]["place"] == "denominator":
                shaped_denominator += weighted_term
            elif self.reward_term_shapes[term]["place"] == "penalty_multiplicator":
                shaped_nominator *= 1 - weighted_term
            else:
                shaped_extra += weighted_term

            state.info[f"{term}_weighted"] = weighted_term
            state.info[f"{term}_weight"] = weight

        shaped_reward = shaped_nominator / (1 + shaped_denominator) + shaped_extra

        # noinspection PyUnresolvedReferences
        state = state.replace(reward=shaped_reward)
        return state

    def step(
        self, state: BaseEnvState, action: chex.Array, *args, **kwargs
    ) -> BaseEnvState:
        state = self._env.step(state=state, action=action, *args, **kwargs)
        state = self._shape_reward(state=state, timestep=kwargs["timestep"])

        return state

    def reset(
        self, rng: np.random.RandomState | chex.PRNGKey, *args, **kwargs
    ) -> BaseEnvState:
        state = self._env.reset(rng=rng, *args, **kwargs)
        state = self._shape_reward(state=state, timestep=kwargs["timestep"])

        return state
