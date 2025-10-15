import chex
import jax.numpy as jnp
import numpy as np
from moojoco.environment.base import BaseEnvState, BaseEnvironment
from moojoco.environment.mjx_env import MJXEnvState
from moojoco.environment.wrapper import EnvironmentWrapper


class DiskMonitorEnvWrapper(EnvironmentWrapper):
    def __init__(self, env: BaseEnvironment) -> None:
        super().__init__(env)

    @staticmethod
    def _monitor_disk_angular_velocity(state: MJXEnvState) -> BaseEnvState:
        state.info["disk_angular_velocity"] = jnp.clip(
            jnp.linalg.norm(state.observations["disk_angular_velocity"]) / 2, 0.0, 1.0
        )
        angvels = jnp.abs(state.observations["disk_angular_velocity"])
        state.info["disk_x_angular_velocity"] = angvels[0]
        state.info["disk_y_angular_velocity"] = angvels[1]
        state.info["disk_z_angular_velocity"] = angvels[2]

        if "disk_in_aversive_spot" in state.observations:
            state.info["disk_in_aversive_spot"] = state.observations[
                "disk_in_aversive_spot"
            ]

        return state

    def step(
        self, state: BaseEnvState, action: chex.Array, *args, **kwargs
    ) -> BaseEnvState:
        state = self._env.step(state=state, action=action, *args, **kwargs)
        state = self._monitor_disk_angular_velocity(state=state)

        return state

    def reset(
        self, rng: np.random.RandomState | chex.PRNGKey, *args, **kwargs
    ) -> BaseEnvState:
        state = self._env.reset(rng=rng, *args, **kwargs)
        state = self._monitor_disk_angular_velocity(state=state)

        return state
