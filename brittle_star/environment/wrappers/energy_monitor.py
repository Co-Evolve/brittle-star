import chex
import jax.numpy as jnp
import numpy as np
from biorobot.brittle_star.mjcf.morphology.morphology import MJCFBrittleStarMorphology
from moojoco.environment.base import BaseEnvState, BaseEnvironment
from moojoco.environment.wrapper import EnvironmentWrapper


class EnergyMonitorEnvWrapper(EnvironmentWrapper):
    def __init__(
        self,
        env: BaseEnvironment,
        morphology: MJCFBrittleStarMorphology,
        max_joint_velocity: float,
    ) -> None:
        super().__init__(env)
        self._max_energy = sum(
            [
                max(abs(actuator.forcerange)) * max_joint_velocity
                for actuator in morphology.actuators
            ]
        )
        self._max_joint_velocity = max_joint_velocity

    def _monitor_energy(self, state: BaseEnvState) -> BaseEnvState:
        actuator_forces = state.observations["actuator_force"]
        joint_velocities = jnp.clip(
            state.observations["joint_velocity"],
            -self._max_joint_velocity,
            self._max_joint_velocity,
        )

        energy = jnp.sum(jnp.abs(actuator_forces * joint_velocities))
        energy = energy / self._max_energy
        state.info["energy"] = energy
        return state

    def step(
        self, state: BaseEnvState, action: chex.Array, *args, **kwargs
    ) -> BaseEnvState:
        state = self._env.step(state=state, action=action, *args, **kwargs)
        state = self._monitor_energy(state=state)
        return state

    def reset(
        self, rng: np.random.RandomState | chex.PRNGKey, *args, **kwargs
    ) -> BaseEnvState:
        state = self._env.reset(rng=rng, *args, **kwargs)
        state = self._monitor_energy(state=state)
        return state
