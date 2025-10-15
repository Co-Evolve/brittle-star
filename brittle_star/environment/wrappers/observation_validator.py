import jax
import jax.numpy as jnp
from moojoco.environment.base import BaseEnvState, BaseEnvironment, SpaceType
from moojoco.environment.wrapper import TransformObservationEnvWrapper


class ObservationValidatorEnvWrapper(TransformObservationEnvWrapper):
    def __init__(self, env: BaseEnvironment) -> None:
        super().__init__(env)

    @property
    def observation_space(self) -> SpaceType:
        return self._env.observation_space

    def _transform_observations(self, state: BaseEnvState) -> BaseEnvState:
        # noinspection PyUnresolvedReferences
        new_observations = jax.tree.map(
            lambda x: jnp.nan_to_num(x, posinf=0.0, neginf=0.0), state.observations
        )
        state = state.replace(observations=new_observations)

        return state
