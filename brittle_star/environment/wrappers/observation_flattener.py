import jax.numpy as jnp
from jax import tree_util
from moojoco.environment.base import BaseEnvState, BaseEnvironment
from moojoco.environment.mjx_spaces import Box
from moojoco.environment.wrapper import TransformObservationEnvWrapper


class ObservationFlattenerEnvWrapper(TransformObservationEnvWrapper):
    def __init__(
            self,
            env: BaseEnvironment
            ) -> None:
        super().__init__(env)
        self._observation_space: Box | None = None

    @property
    def observation_space(
            self
            ) -> Box:
        if self._observation_space is None:
            low = tree_util.tree_map(
                    lambda
                        s: s.low, self._env.observation_space.spaces
                    )
            low = jnp.concatenate(tree_util.tree_flatten(low)[0])
            high = tree_util.tree_map(
                    lambda
                        s: s.high, self._env.observation_space.spaces
                    )
            high = jnp.concatenate(tree_util.tree_flatten(high)[0])
            self._observation_space = Box(
                    low=low, high=high, shape=low.shape
                    )
        return self._observation_space

    def _transform_observations(
            self,
            state: BaseEnvState
            ) -> BaseEnvState:
        new_observations = jnp.concatenate(tree_util.tree_flatten(state.observations)[0])

        # noinspection PyUnresolvedReferences
        return state.replace(observations=new_observations)
