import copy

import jax.numpy as jnp
from moojoco.environment.base import BaseEnvState, BaseEnvironment, SpaceType
from moojoco.environment.wrapper import TransformObservationEnvWrapper


class ObservationClipperEnvWrapper(TransformObservationEnvWrapper):
    def __init__(
            self,
            env: BaseEnvironment,
            limits: dict[str, list[int]]
            ) -> None:
        super().__init__(env)
        self._limits = limits

    @property
    def observation_space(
            self
            ) -> SpaceType:
        if self._observation_space is None:
            self._observation_space = copy.deepcopy(self._env.observation_space)
            for label, limits in self._limits.items():
                self._observation_space.spaces[label].low = jnp.ones_like(self._observation_space.spaces[label].low) * \
                                                            limits[0]
                self._observation_space.spaces[label].high = jnp.ones_like(self._observation_space.spaces[
                                                                               label].high) * \
                                                             limits[1]

        return self._observation_space

    def _transform_observations(
            self,
            state: BaseEnvState
            ) -> BaseEnvState:
        new_observations = state.observations

        for label, limits in self._limits.items():
            new_observations[label] = state.observations[label].clip(limits[0], limits[1])

        # noinspection PyUnresolvedReferences
        state = state.replace(observations=new_observations)
        return state
