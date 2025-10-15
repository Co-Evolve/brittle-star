import chex
import jax
import jax.numpy as jnp
from moojoco.environment.base import BaseEnvState, BaseEnvironment
from moojoco.environment.wrapper import EnvironmentWrapper


class JointRandomizerEnvWrapper(EnvironmentWrapper):
    def __init__(
        self,
        env: BaseEnvironment,
        damping_range: tuple[float, float],
        armature_range: tuple[float, float],
        stiffness_range: tuple[float, float],
    ) -> None:
        super().__init__(env)
        self._damping_range = damping_range
        self._armature_range = armature_range
        self._stiffness_range = stiffness_range

    def _randomize_joint_values(
        self, state: BaseEnvState, rng: chex.PRNGKey
    ) -> BaseEnvState:
        damping_rng, stiffness_rng, armature_rng = jax.random.split(key=rng, num=3)

        new_damping = jax.random.uniform(
            key=damping_rng,
            shape=(),
            minval=self._damping_range[0],
            maxval=self._damping_range[1],
        )
        new_stiffness = jax.random.uniform(
            key=stiffness_rng,
            shape=(),
            minval=self._stiffness_range[0],
            maxval=self._stiffness_range[1],
        )
        new_armature = jax.random.uniform(
            key=armature_rng,
            shape=(),
            minval=self._armature_range[0],
            maxval=self._armature_range[1],
        )

        joints = [
            state.mj_model.joint(joint_id)
            for joint_id in range(state.mj_model.njnt)
            if "arm" in state.mj_model.joint(joint_id).name
        ]
        dof_ids = jnp.array([joint.dofadr[0] for joint in joints])
        joint_ids = jnp.array([joint.jntid[0] for joint in joints])

        new_mjx_model = state.mjx_model.replace(
            dof_damping=state.mjx_model.dof_damping.at[dof_ids].set(new_damping),
            dof_armature=state.mjx_model.dof_armature.at[dof_ids].set(new_armature),
            jnt_stiffness=state.mjx_model.jnt_stiffness.at[joint_ids].set(
                new_stiffness
            ),
        )

        state = state.replace(mjx_model=new_mjx_model)
        return state

    def reset(self, rng: chex.PRNGKey, *args, **kwargs) -> BaseEnvState:
        rng, joint_rng = jax.random.split(key=rng, num=2)
        state = self._env.reset(rng=rng, *args, **kwargs)
        state = self._randomize_joint_values(state=state, rng=joint_rng)
        return state
