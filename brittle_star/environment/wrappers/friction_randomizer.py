from typing import List

import chex
import jax
import jax.numpy as jnp
from moojoco.environment.base import BaseEnvState, BaseEnvironment
from moojoco.environment.wrapper import EnvironmentWrapper


class GroundFrictionRandomizerEnvWrapper(EnvironmentWrapper):

    def __init__(
            self,
            env: BaseEnvironment,
            min_friction: List[float],
            max_friction: List[float]
            ) -> None:
        super().__init__(env)
        self._minimum_friction = jnp.array(min_friction)
        self._maximum_friction = jnp.array(max_friction)

    def _randomize_ground_friction(
            self,
            state: BaseEnvState,
            rng: chex.PRNGKey
            ) -> BaseEnvState:
        new_friction = jax.random.uniform(
                key=rng, shape=(3,), minval=self._minimum_friction, maxval=self._maximum_friction
                )

        new_friction = state.mjx_model.geom_friction.at[:].set(new_friction)
        state = state.replace(
                mjx_model=state.mjx_model.replace(
                        geom_friction=new_friction,
                        )
                )
        return state

    def reset(
            self,
            rng: chex.PRNGKey,
            *args,
            **kwargs
            ) -> BaseEnvState:
        rng, friction_rng = jax.random.split(key=rng, num=2)
        state = self._env.reset(rng=rng, *args, **kwargs)
        state = self._randomize_ground_friction(state=state, rng=friction_rng)
        return state
