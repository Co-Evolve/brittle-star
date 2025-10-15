import copy
from typing import List

import jax
import jax.numpy as jnp
from moojoco.environment.base import BaseEnvState, BaseEnvironment, SpaceType
from moojoco.environment.mjx_spaces import Box
from moojoco.environment.wrapper import TransformObservationEnvWrapper


class SegmentPositionObservationEnvWrapper(TransformObservationEnvWrapper):
    def __init__(
            self,
            env: BaseEnvironment,
            num_segments_per_arm: List[int]
            ) -> None:
        super().__init__(env)
        self._num_segments_per_arm = num_segments_per_arm
        self._max_segments_per_arm = max(num_segments_per_arm)
        self._total_num_segments = sum(num_segments_per_arm)
        self._segment_positions = self._get_segment_positions()

    @property
    def observation_space(
            self
            ) -> SpaceType:
        if self._observation_space is None:
            self._observation_space = copy.deepcopy(self._env.observation_space.spaces)
            self._observation_space["segment_position"] = Box(
                    low=-jnp.ones(self._total_num_segments),
                    high=jnp.ones(self._total_num_segments),
                    shape=(self._total_num_segments,)
                    )
            self._observation_space = type(self._env.observation_space)(self._observation_space)
        return self._observation_space

    def _get_segment_positions(
            self
            ) -> jax.Array:
        segment_positions = []
        for arm_index, num_segments in enumerate(self._num_segments_per_arm):
            positions = jnp.arange(0, num_segments) / (self._max_segments_per_arm - 1)
            positions = 2 * positions - 1
            segment_positions.append(positions)

        return jnp.concatenate(segment_positions)

    def _transform_observations(
            self,
            state: BaseEnvState
            ) -> BaseEnvState:
        state.observations["segment_position"] = self._segment_positions
        return state
