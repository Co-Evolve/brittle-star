import copy
from typing import List

from moojoco.environment.base import BaseEnvState, BaseEnvironment, SpaceType
from moojoco.environment.mjx_spaces import Box
from moojoco.environment.wrapper import TransformObservationEnvWrapper


class ObservationSplitterEnvWrapper(TransformObservationEnvWrapper):
    def __init__(
            self,
            env: BaseEnvironment,
            total_num_segments: int,
            labels: List[str]
            ) -> None:
        super().__init__(env)
        self._total_num_segments = total_num_segments
        self._labels = labels

    @property
    def observation_space(
            self
            ) -> SpaceType:
        if self._observation_space is None:
            self._observation_space = copy.deepcopy(self._env.observation_space.spaces)
            for label in self._labels:
                original_num_observations = self._observation_space[label].shape[0]
                num_observations_per_segment = original_num_observations // self._total_num_segments

                del self._observation_space[label]
                for split_index in range(num_observations_per_segment):
                    self._observation_space[f"{label}_{split_index}"] = Box(
                            low=self._env.observation_space.spaces[label].low[
                                split_index::num_observations_per_segment],
                            high=self._env.observation_space.spaces[label].high[
                                 split_index::num_observations_per_segment],
                            shape=(self._total_num_segments,)
                            )
            self._observation_space = type(self._env.observation_space)(self._observation_space)
        return self._observation_space

    def _transform_observations(
            self,
            state: BaseEnvState
            ) -> BaseEnvState:
        new_observations = {label: state.observations[label] for label in state.observations if
                            label not in self._labels}

        for label in self._labels:
            original_num_observations = state.observations[label].shape[0]
            num_observations_per_segment = original_num_observations // self._total_num_segments

            for split_index in range(num_observations_per_segment):
                new_observations[f"{label}_{split_index}"] = state.observations[label][
                                                             split_index::num_observations_per_segment]

        # noinspection PyUnresolvedReferences
        state = state.replace(observations=new_observations)
        return state
