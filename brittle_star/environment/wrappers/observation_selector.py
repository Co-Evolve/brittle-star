from typing import List

from moojoco.environment.base import BaseEnvState, BaseEnvironment, SpaceType
from moojoco.environment.wrapper import TransformObservationEnvWrapper


class ObservationSelectorEnvWrapper(TransformObservationEnvWrapper):
    def __init__(
            self,
            env: BaseEnvironment,
            labels: List[str]
            ) -> None:
        super().__init__(env)
        self._labels = labels

    @property
    def observation_space(
            self
            ) -> SpaceType:
        if self._observation_space is None:
            self._observation_space = {label: self._env.observation_space.spaces[label] for label in self._labels}
            self._observation_space = type(self._env.observation_space)(self._observation_space)
        return self._observation_space

    def _transform_observations(
            self,
            state: BaseEnvState
            ) -> BaseEnvState:
        new_observations = {label: state.observations[label] for label in self._labels}
        state.info["original_observations"] = state.observations

        # noinspection PyUnresolvedReferences
        state = state.replace(
                observations=new_observations
                )

        return state
