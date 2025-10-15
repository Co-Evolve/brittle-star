from typing import Any, Dict

from moojoco.environment.mjx_env import MJXEnvState

from brittle_star.environment.wrappers.utils import linear_schedule


class RewardShaper:
    def __init__(
        self,
        scale: float,
        shapes: Dict[str, Any],
    ) -> None:
        self.scale = scale
        self.reward_term_shapes = shapes

    def shape_reward(self, state: MJXEnvState, timestep: int) -> MJXEnvState:
        state.info["task_reward"] = state.reward

        def get_weight(reward_term_shape: Dict[str, Any]) -> float:
            if reward_term_shape["schedule"] == "constant":
                return reward_term_shape["weight"]
            elif reward_term_shape["schedule"] == "linear":
                return linear_schedule(
                    timestep=timestep,
                    target_weight=reward_term_shape["target_weight"],
                    timestep_limit=reward_term_shape["timestep_limit"],
                )
            else:
                raise NotImplementedError

        weights = {k: get_weight(v) for k, v in self.reward_term_shapes.items()}

        shaped_reward = 0.0

        for term, weight in weights.items():
            weighted_term = state.info[term] * weight

            shaped_reward += weighted_term

            state.info[f"{term}_weighted"] = weighted_term

        state.info["shaped_reward"] = self.scale * shaped_reward
        # noinspection PyUnresolvedReferences
        state = state.replace(reward=shaped_reward)
        return state
