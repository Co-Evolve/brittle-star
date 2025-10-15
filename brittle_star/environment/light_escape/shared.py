import abc
from typing import List, Union

import chex
import jax.numpy as jnp
import mujoco
import numpy as np
from biorobot.brittle_star.environment.shared.base import (
    BrittleStarEnvironmentBase,
    BrittleStarEnvironmentBaseConfiguration,
)
from biorobot.utils import colors
from moojoco.environment.base import BaseEnvState
from moojoco.environment.renderer import MujocoRenderer

from brittle_star.environment.light_escape.utils import map_coords_to_world_coords


class BrittleStarLightEscapeEnvironmentConfiguration(
    BrittleStarEnvironmentBaseConfiguration
):
    def __init__(
        self,
        light_perlin_noise_scale: int = 0,
        joint_randomization_noise_scale: float = 0.0,
        random_initial_rotation: bool = False,
        initial_rotation: float = 0.0,
        color_contacts: bool = False,
        num_aversive_spots: int = 0,
        aversive_spot_min_world_radius: float = 0.01,
        aversive_spot_max_world_radius: float = 0.15,
        *args,
        **kwargs,
    ) -> None:
        assert light_perlin_noise_scale == 0 or 200 % light_perlin_noise_scale == 0, (
            "Please only provide integer factors of 200 for the "
            "'light_perlin_noise_scale' parameter."
        )
        super().__init__(
            joint_randomization_noise_scale=joint_randomization_noise_scale,
            color_contacts=color_contacts,
            *args,
            **kwargs,
        )
        self.light_perlin_noise_scale = int(light_perlin_noise_scale)
        self.random_initial_rotation = random_initial_rotation
        self.initial_rotation = initial_rotation
        self.num_aversive_spots = num_aversive_spots
        self.aversive_spot_min_world_radius = aversive_spot_min_world_radius
        self.aversive_spot_max_world_radius = aversive_spot_max_world_radius


class BrittleStarLightEscapeEnvironmentBase(BrittleStarEnvironmentBase):
    def __init__(self) -> None:
        super().__init__()

        self._segment_capsule_areas: chex.Array | None = None
        self._disk_area: float | None = None

    def _update_reward(
        self, state: BaseEnvState, previous_state: BaseEnvState
    ) -> BaseEnvState:
        previous_light_income = self._get_disk_light_income(state=previous_state)
        current_light_income = self._get_disk_light_income(state=state)
        # reward = 2500.0 * (previous_light_income - current_light_income)

        reward = 500.0 * (previous_light_income - current_light_income)
        reward = jnp.clip(reward, -1, 1)

        reward -= 20.0 * self._failure_check(state=state)

        # noinspection PyUnresolvedReferences
        return state.replace(reward=reward)

    def _update_info(self, state: BaseEnvState) -> BaseEnvState:
        info = state.info
        info.update(
            {
                "time": self._get_time(state=state),
                "success": state.info["success"] | self._success_check(state=state),
                "failure": state.info["failure"] | self._failure_check(state=state),
            }
        )
        # noinspection PyUnresolvedReferences
        return state.replace(info=info)

    def _update_terminated(self, state: BaseEnvState) -> BaseEnvState:
        # noinspection PyUnresolvedReferences
        terminated = (
            state.terminated
            | self._success_check(state=state)
            | self._failure_check(state=state)
        )
        return state.replace(terminated=terminated)

    def _update_truncated(self, state: BaseEnvState) -> BaseEnvState:
        time_limit = (
            self._get_time(state=state) > self.environment_configuration.simulation_time
        )

        truncated = state.truncated | time_limit

        # noinspection PyUnresolvedReferences
        return state.replace(truncated=truncated)

    def _update_mj_models_tex_data(
        self, mj_models: List[mujoco.MjModel], state: BaseEnvState
    ) -> None:
        if np.any(state.info["_ground_texture_changed"]):
            ground_texture = state.mj_model.texture("groundplane")
            h, w, adr = (
                ground_texture.height[0],
                ground_texture.width[0],
                ground_texture.adr[0],
            )
            size = h * w * 3

            # Update textures in mj models
            light_maps = self._get_light_map(state=state)
            aversive_maps = self._get_aversive_map(state=state)

            if len(mj_models) == 1:
                light_maps = [light_maps]
                aversive_maps = [aversive_maps]

            for mj_model, light_map, aversive_map in zip(
                mj_models, light_maps, aversive_maps
            ):
                coloured_ground = 0.3 + 0.7 * np.array(light_map)
                coloured_ground = np.stack((coloured_ground,) * 3, axis=-1)
                coloured_ground = coloured_ground * colors.rgba_sand[:3]
                coloured_ground[aversive_map > 0] = colors.rgba_red[:3]

                mj_model.tex_data[adr : adr + size] = coloured_ground.flatten() * 255

    def _update_renderer_context(
        self,
        mj_model: mujoco.MjModel,
        state: BaseEnvState,
        renderer: Union[MujocoRenderer, mujoco.Renderer],
    ) -> None:
        if np.any(state.info["_ground_texture_changed"]):
            ground_texture = mj_model.texture("groundplane")
            try:
                renderer._gl_context.make_current()
            except AttributeError:
                pass
            context = self.get_renderer_context(renderer=renderer)
            mujoco.mjr_uploadTexture(m=mj_model, con=context, texid=ground_texture.id)

    def _get_x_start_position(self, mj_model: mujoco.MjModel) -> float:
        arena_size = mj_model.geom("groundplane").size[0]
        return -0.75 * arena_size

    @property
    @abc.abstractmethod
    def environment_configuration(
        self,
    ) -> BrittleStarLightEscapeEnvironmentConfiguration:
        raise NotImplementedError

    @staticmethod
    @abc.abstractmethod
    def _get_time(state: BaseEnvState) -> float:
        raise NotImplementedError

    @abc.abstractmethod
    def _success_check(self, state: BaseEnvState) -> bool:
        raise NotImplementedError

    @abc.abstractmethod
    def _failure_check(self, state: BaseEnvState) -> bool:
        raise NotImplementedError

    @abc.abstractmethod
    def _get_light_per_segment(self, state: BaseEnvState) -> chex.Array:
        raise NotImplementedError

    @abc.abstractmethod
    def _get_disk_light_income(self, state: BaseEnvState) -> float:
        raise NotImplementedError

    @abc.abstractmethod
    def get_renderer_context(
        self, renderer: Union[MujocoRenderer, mujoco.Renderer]
    ) -> mujoco.MjrContext:
        raise NotImplementedError

    @abc.abstractmethod
    def _get_light_map(self, state: BaseEnvState) -> chex.Array:
        raise NotImplementedError

    @abc.abstractmethod
    def _get_aversive_map(self, state: BaseEnvState) -> chex.Array:
        raise NotImplementedError
