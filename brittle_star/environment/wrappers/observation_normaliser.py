import jax.numpy as jnp
from jax import tree_util
from moojoco.environment.base import BaseEnvState, BaseEnvironment, SpaceType
from moojoco.environment.wrapper import TransformObservationEnvWrapper

from brittle_star.environment.wrappers.utils import clip_and_rescale


class ObservationNormaliserEnvWrapper(TransformObservationEnvWrapper):
    def __init__(
            self,
            env: BaseEnvironment
            ) -> None:
        super().__init__(env)
        self._observation_space: SpaceType | None = None

    @property
    def observation_space(
            self
            ) -> SpaceType:
        if self._observation_space is None:
            self._observation_space = {}
            for label, space in self._env.observation_space.spaces.items():
                self._observation_space[label] = type(space)(
                        low=-jnp.ones_like(space.low),
                        high=jnp.ones_like(space.high),
                        dtype=space.dtype,
                        shape=space.shape
                        )
            self._observation_space = type(self._env.observation_space)(self._observation_space)
        return self._observation_space

    def _transform_observations(
            self,
            state: BaseEnvState
            ) -> BaseEnvState:
        new_observations = tree_util.tree_map(
                lambda
                    x,
                    s: clip_and_rescale(values=x, original_low=s.low, original_high=s.high, new_low=-1, new_high=1),
                state.observations,
                self._env.observation_space.spaces
                )
        # noinspection PyUnresolvedReferences
        state = state.replace(observations=new_observations)
        return state
