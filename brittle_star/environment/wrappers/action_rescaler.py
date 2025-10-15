from typing import Tuple

import chex
import jax.numpy as jnp
from moojoco.environment.base import BaseEnvState, BaseEnvironment, SpaceType
from moojoco.environment.mjx_spaces import Box
from moojoco.environment.wrapper import TransformActionEnvWrapper

from brittle_star.environment.wrappers.utils import clip_and_rescale


class ActionRescalerEnvWrapper(TransformActionEnvWrapper):
    def __init__(
            self,
            env: BaseEnvironment,
            low: float = -1.0,
            high: float = 1.0
            ) -> None:
        super().__init__(env)
        self._action_space: SpaceType | None = None
        self._low = low
        self._high = high

    @property
    def action_space(
            self
            ) -> SpaceType:
        if self._action_space is None:
            self._action_space = Box(
                    low=self._low * jnp.ones(self._env.action_space.shape),
                    high=self._high * jnp.ones(self._env.action_space.shape),
                    shape=self._env.action_space.shape
                    )
        return self._action_space

    def _transform_action(
            self,
            action: chex.Array,
            state: BaseEnvState
            ) -> Tuple[chex.Array, BaseEnvState]:
        clipped_and_rescaled_action = clip_and_rescale(
                values=action,
                original_low=self.action_space.low,
                original_high=self.action_space.high,
                new_low=self._env.action_space.low,
                new_high=self._env.action_space.high
                )

        return clipped_and_rescaled_action, state
