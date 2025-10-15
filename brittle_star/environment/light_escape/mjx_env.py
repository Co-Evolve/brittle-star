from __future__ import annotations

from typing import Any, Dict, List, Tuple, Union

import chex
import jax.random
import mujoco
import numpy as np
from biorobot.brittle_star.environment.shared.observables import (
    get_base_brittle_star_observables,
)
from biorobot.brittle_star.mjcf.morphology.morphology import MJCFBrittleStarMorphology
from gymnasium.core import RenderFrame
from jax import numpy as jnp
from jax.scipy.spatial.transform import Rotation
from moojoco.environment.base import BaseEnvState
from moojoco.environment.mjx_env import MJXEnv, MJXEnvState, MJXObservable
from moojoco.environment.renderer import MujocoRenderer
from mujoco import mjx

from brittle_star.environment.arena.aquarium import MJCFAquariumArena
from brittle_star.environment.light_escape.shared import (
    BrittleStarLightEscapeEnvironmentBase,
    BrittleStarLightEscapeEnvironmentConfiguration,
)
from brittle_star.environment.light_escape.utils import (
    map_coords_to_world_coords,
)


class BrittleStarLightEscapeMJXEnvironment(
    BrittleStarLightEscapeEnvironmentBase, MJXEnv
):
    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        mjcf_str: str,
        mjcf_assets: Dict[str, Any],
        configuration: BrittleStarLightEscapeEnvironmentConfiguration,
    ) -> None:
        BrittleStarLightEscapeEnvironmentBase.__init__(self)
        MJXEnv.__init__(
            self,
            mjcf_str=mjcf_str,
            mjcf_assets=mjcf_assets,
            configuration=configuration,
        )
        self._cache_references(mj_model=self.frozen_mj_model)
        segment_capsule_geoms = [
            self.frozen_mj_model.geom(geom_id)
            for geom_id in self._get_segment_capsule_geom_ids(
                mj_model=self.frozen_mj_model
            )
        ]
        self._segment_capsule_areas = jnp.array(
            [
                (jnp.pi * geom.size[0] ** 2) + (2 * geom.size[0] * 2 * geom.size[1])
                for geom in segment_capsule_geoms
            ]
        )
        self._disk_area = (
            jnp.pi
            * self.frozen_mj_model.geom(
                "BrittleStarMorphology/central_disk_pentagon_collider"
            ).size[0]
            ** 2
        )
        self._start_position = jnp.array(
            [self._get_x_start_position(self.frozen_mj_model), 0.0, 0.03]
        )
        self.arena_size = self.frozen_mj_model.geom("groundplane").size[:2]

    @property
    def environment_configuration(
        self,
    ) -> BrittleStarLightEscapeEnvironmentConfiguration:
        return super(MJXEnv, self).environment_configuration

    @classmethod
    def from_morphology_and_arena(
        cls,
        morphology: MJCFBrittleStarMorphology,
        arena: MJCFAquariumArena,
        configuration: BrittleStarLightEscapeEnvironmentConfiguration,
    ) -> BrittleStarLightEscapeMJXEnvironment:
        assert arena.arena_configuration.sand_ground_color, (
            "This environment requires the 'sand_ground_color' "
            "parameter of the AquariumArenaConfiguration to be "
            "set to 'True'."
        )
        return super().from_morphology_and_arena(
            morphology=morphology, arena=arena, configuration=configuration
        )

    def _get_light_per_segment(self, state: MJXEnvState) -> jnp.ndarray:
        segment_xy_positions = state.mjx_data.geom_xpos[
            self._get_segment_capsule_geom_ids(mj_model=state.mj_model), :2
        ]
        values = jax.vmap(self._get_object_light_income, in_axes=(0, None))(
            segment_xy_positions, state
        )
        return values

    def _get_aversive_per_segment(self, state: MJXEnvState) -> jnp.ndarray:
        segment_xy_positions = state.mjx_data.geom_xpos[
            self._get_segment_capsule_geom_ids(mj_model=state.mj_model), :2
        ]

        values = jax.vmap(self._is_object_in_aversive_spot, in_axes=(0, None, None))(
            segment_xy_positions, 0.0, state
        )
        return values

    def _get_disk_light_income(self, state: MJXEnvState) -> float:
        disk_xy_position = state.mjx_data.xpos[
            state.mj_model.body("BrittleStarMorphology/central_disk").id
        ][:2]
        value = self._get_object_light_income(xy=disk_xy_position, state=state)
        return value

    @staticmethod
    def _get_object_light_income(xy: jax.Array, state: MJXEnvState) -> float:
        light_income = (
            jnp.linalg.norm(xy - state.info["_target_location"])
            / state.info["_max_distance_to_target"]
        )
        return light_income

    @staticmethod
    def _is_object_in_aversive_spot(
        xy: jax.Array, object_radius: float, state: MJXEnvState
    ) -> float:
        distances = jnp.linalg.norm(
            state.info["_aversive_stimuli_arena_coords"] - xy, axis=-1
        )

        intersection_with_spots = distances < (
            object_radius + state.info["_aversive_stimuli_radi"]
        )
        is_in_spot = 1.0 * jnp.any(intersection_with_spots)
        return is_in_spot

    def _get_disk_in_aversive_spot(self, state: MJXEnvState) -> float:
        disk_xy_position = state.mjx_data.xpos[
            state.mj_model.body("BrittleStarMorphology/central_disk").id
        ][:2]
        disk_radius = state.mj_model.geom(
            "BrittleStarMorphology/central_disk_pentagon_collider"
        ).size[0]

        disk_in_aversive_spot = self._is_object_in_aversive_spot(
            xy=disk_xy_position, object_radius=disk_radius, state=state
        )

        return disk_in_aversive_spot

    def _create_observables(self) -> List[MJXObservable]:
        base_observables = get_base_brittle_star_observables(
            mj_model=self.frozen_mj_model, backend="mjx"
        )

        num_segments = len(
            self._get_segment_capsule_geom_ids(mj_model=self.frozen_mj_model)
        )

        segment_position_sensors = [
            self.frozen_mj_model.sensor(i)
            for i in range(self.frozen_mj_model.nsensor)
            if self.frozen_mj_model.sensor(i).type[0]
            == mujoco.mjtSensor.mjSENS_FRAMEPOS
            and "segment" in self.frozen_mj_model.sensor(i).name
        ]
        segment_position_observable = MJXObservable(
            name="segment_position",
            low=-np.inf * np.ones(3 * len(segment_position_sensors)),
            high=np.inf * np.ones(3 * len(segment_position_sensors)),
            retriever=lambda state: jnp.array(
                [
                    state.mjx_data.sensordata[
                        sensor.adr[0] : sensor.adr[0] + sensor.dim[0]
                    ]
                    for sensor in segment_position_sensors
                ]
            ).flatten(),
        )

        segment_light_intake_observable = MJXObservable(
            name="segment_light_intake",
            low=np.zeros(num_segments),
            high=np.ones(num_segments),
            retriever=lambda state: self._get_light_per_segment(state=state),
        )
        disk_light_intake_observable = MJXObservable(
            name="disk_light_intake",
            low=np.zeros(1),
            high=np.ones(1),
            retriever=lambda state: self._get_disk_light_income(state=state),
        )

        observables = base_observables + [
            segment_position_observable,
            segment_light_intake_observable,
            disk_light_intake_observable,
        ]

        disk_in_aversive_spot_observable = MJXObservable(
            name="disk_in_aversive_spot",
            low=np.zeros(1),
            high=np.ones(1),
            retriever=lambda state: self._get_disk_in_aversive_spot(state=state),
        )
        segment_aversive_intake_observable = MJXObservable(
            name="segment_aversive_intake",
            low=np.zeros(num_segments),
            high=np.ones(num_segments),
            retriever=lambda state: self._get_aversive_per_segment(state=state),
        )

        observables += [
            segment_aversive_intake_observable,
            disk_in_aversive_spot_observable,
        ]

        return observables

    @staticmethod
    def _get_time(state: MJXEnvState) -> float:
        return state.mjx_data.time

    def _success_check(self, state: BaseEnvState) -> bool:
        disk_xy_position = state.mjx_data.xpos[
            state.mj_model.body("BrittleStarMorphology/central_disk").id
        ][:2]
        disk_radius = state.mj_model.geom(
            "BrittleStarMorphology/central_disk_pentagon_collider"
        ).size[0]

        distance_to_dark = jnp.linalg.norm(
            disk_xy_position - state.info["_target_location"]
        )

        reached_dark = distance_to_dark < disk_radius

        return reached_dark

    def _failure_check(self, state: BaseEnvState) -> bool:
        disk_xy_position = jnp.abs(
            state.mjx_data.xpos[
                state.mj_model.body("BrittleStarMorphology/central_disk").id
            ][:2]
        )
        outside_of_arena = jnp.any(disk_xy_position > jnp.array(self.arena_size))

        return outside_of_arena

    def _get_mj_models_and_datas_to_render(
        self, state: MJXEnvState
    ) -> Tuple[List[mujoco.MjModel], List[mujoco.MjData]]:
        mj_models, mj_datas = super()._get_mj_models_and_datas_to_render(state=state)
        self._update_mj_models_tex_data(mj_models=mj_models, state=state)
        if self.environment_configuration.color_contacts:
            self._color_segment_capsule_contacts(
                mj_models=mj_models, contacts=state.observations["segment_contact"]
            )
        return mj_models, mj_datas

    def get_renderer(
        self,
        identifier: int,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        state: MJXEnvState,
    ) -> Union[MujocoRenderer, mujoco.Renderer]:
        renderer = super().get_renderer(
            identifier=identifier, model=model, data=data, state=state
        )
        renderer._model = model
        self._update_renderer_context(mj_model=model, state=state, renderer=renderer)
        return renderer

    def get_renderer_context(
        self, renderer: Union[MujocoRenderer, mujoco.Renderer]
    ) -> mujoco.MjrContext:
        return super(MJXEnv, self).get_renderer_context(renderer)

    def render(self, state: MJXEnvState) -> list[RenderFrame] | None:
        render_output = super().render(state=state)
        state.info["_ground_texture_changed"] = (
            state.info["_ground_texture_changed"] * False
        )
        return render_output

    def _get_light_map(self, state: MJXEnvState) -> jax.Array:
        def _get_map(_state: MJXEnvState) -> jax.Array:
            ground_texture = _state.mj_model.texture("groundplane")
            h, w = ground_texture.height[0], ground_texture.width[0]
            map_size = jnp.array([h, w])
            light_map = jnp.zeros((h, w))

            def _set_light_value(i, j):
                world_coords = map_coords_to_world_coords(
                    map_coords=jnp.array([i, j]),
                    world_size=jnp.array(self.arena_size),
                    map_size=map_size,
                )
                return (
                    jnp.linalg.norm(_state.info["_target_location"] - world_coords)
                    / _state.info["_max_distance_to_target"]
                )

            light_map = jnp.fromfunction(_set_light_value, light_map.shape, dtype=float)

            light_map = (light_map - jnp.min(light_map)) / (
                jnp.max(light_map) - jnp.min(light_map)
            )

            return light_map

        batch_size = self._get_batch_size(state)
        if batch_size == 1:
            return _get_map(state)
        else:
            return jax.vmap(_get_map)(state)

    def _get_aversive_map(self, state: MJXEnvState) -> jax.Array:
        def _get_map(_state: MJXEnvState) -> jax.Array:
            ground_texture = _state.mj_model.texture("groundplane")
            h, w = ground_texture.height[0], ground_texture.width[0]
            map_size = jnp.array([h, w])
            aversive_map = jnp.zeros((h, w))

            def _set_aversive_value(i, j):
                world_coords = map_coords_to_world_coords(
                    map_coords=jnp.array([i, j]),
                    world_size=jnp.array(self.arena_size),
                    map_size=map_size,
                )
                # check if is in circle
                value = self._is_object_in_aversive_spot(
                    xy=world_coords, object_radius=0.0, state=_state
                )
                return value

            aversive_map = jnp.fromfunction(
                _set_aversive_value, aversive_map.shape, dtype=float
            )
            return aversive_map

        batch_size = self._get_batch_size(state)
        if batch_size == 1:
            return _get_map(state)
        else:
            return jax.vmap(_get_map)(state)

    def _update_light_target(self, state: MJXEnvState) -> MJXEnvState:
        target_location = jnp.array([0.5 * self.arena_size[0], 0.0])

        state.info["_target_location"] = target_location
        corners = jnp.array(
            [
                [-self.arena_size[0], -self.arena_size[1]],  # Bottom-left
                [-self.arena_size[0], self.arena_size[1]],  # Top-left
                [self.arena_size[0], self.arena_size[1]],  # Top-right
                [self.arena_size[0], -self.arena_size[1]],  # Bottom-right
            ]
        )
        state.info["_max_distance_to_target"] = jnp.max(
            jnp.linalg.norm(corners - target_location, axis=-1)
        )

        state.info["_ground_texture_changed"] = True

        # noinspection PyUnresolvedReferences
        return state

    def _update_aversive_spots(self, state: MJXEnvState) -> MJXEnvState:
        num_aversive_spots = self.environment_configuration.num_aversive_spots
        rng, sample_rng, escape_rng, radius_rng = jax.random.split(key=state.rng, num=4)

        # Generate xy samples, setting all coords too close to the starting position to some random escape coord
        samples = jax.random.uniform(
            key=sample_rng, shape=(num_aversive_spots, 2), minval=-1.0, maxval=1.0
        )
        arena_coords = samples * jnp.array(self.arena_size)

        escape_sample = jax.random.uniform(
            key=escape_rng, shape=(2,), minval=0.0, maxval=1.0
        )
        escape_coord = escape_sample * jnp.array(self.arena_size)

        def maybe_escape(coord):
            dist_to_start = jnp.linalg.norm(coord - self._start_position[:2]) < 1.0
            dist_to_target = (
                jnp.linalg.norm(coord - state.info["_target_location"]) < 0.5
            )
            return jnp.where(dist_to_start | dist_to_target, escape_coord, coord)

        arena_coords = jax.vmap(maybe_escape)(arena_coords)

        spot_radi = jax.random.uniform(
            key=radius_rng,
            shape=(num_aversive_spots,),
            minval=self.environment_configuration.aversive_spot_min_world_radius,
            maxval=self.environment_configuration.aversive_spot_max_world_radius,
        )

        state.info["_aversive_stimuli_arena_coords"] = arena_coords
        state.info["_aversive_stimuli_radi"] = spot_radi

        state.info["_ground_texture_changed"] = True
        # noinspection PyUnresolvedReferences
        state = state.replace(rng=rng)

        return state

    def _finish_reset(
        self,
        models_and_datas: Tuple[
            Tuple[mujoco.MjModel, mujoco.MjData], Tuple[mjx.Model, mjx.Data]
        ],
        rng: np.random.RandomState,
    ) -> MJXEnvState:
        (mj_model, mj_data), (mjx_model, mjx_data) = models_and_datas
        mjx_data = mjx.forward(m=mjx_model, d=mjx_data)
        # noinspection PyArgumentList
        state = MJXEnvState(
            mj_model=mj_model,
            mj_data=mj_data,
            mjx_model=mjx_model,
            mjx_data=mjx_data,
            observations={},
            reward=0.0,
            terminated=False,
            truncated=False,
            info={"time": 0.0, "success": False, "failure": False},
            rng=rng,
        )
        state = self._update_light_target(state=state)
        state = self._update_aversive_spots(state=state)
        state = self._update_observations(state=state)
        state = self._update_info(state=state)
        return state

    def reset(self, rng: chex.PRNGKey, *args, **kwargs) -> MJXEnvState:
        (mj_model, mj_data), (mjx_model, mjx_data) = self._prepare_reset()

        rng, qpos_rng, qvel_rng = jax.random.split(key=rng, num=3)

        qpos = jnp.copy(mjx_model.qpos0)
        qvel = jnp.zeros(mjx_model.nv)

        # Set morphology position
        morphology_qpos_adr = mj_model.joint(
            "BrittleStarMorphology/freejoint/"
        ).qposadr[0]

        qpos = qpos.at[morphology_qpos_adr : morphology_qpos_adr + 3].set(
            self._start_position
        )

        z_axis_rotation = self.environment_configuration.initial_rotation

        if self.environment_configuration.random_initial_rotation:
            rng, rotation_rng = jax.random.split(key=rng, num=2)
            z_axis_rotation = jax.random.uniform(
                key=rotation_rng, shape=(), minval=-jnp.pi, maxval=jnp.pi
            )

        quat = Rotation.from_euler(
            seq="xyz", angles=jnp.array([0, 0, z_axis_rotation]), degrees=False
        ).as_quat()
        qpos = qpos.at[morphology_qpos_adr + 3 : morphology_qpos_adr + 7].set(
            jnp.roll(quat, shift=1)
        )

        # Add noise to initial qpos and qvel of segment joints
        joint_qpos_adrs = self._get_segment_joints_qpos_adrs(mj_model=mj_model)
        joint_qvel_adrs = self._get_segment_joints_qvel_adrs(mj_model=mj_model)
        num_segment_joints = len(joint_qpos_adrs)

        qpos = qpos.at[joint_qpos_adrs].set(
            qpos[joint_qpos_adrs]
            + jax.random.uniform(
                key=qpos_rng,
                shape=(num_segment_joints,),
                minval=-self.environment_configuration.joint_randomization_noise_scale,
                maxval=self.environment_configuration.joint_randomization_noise_scale,
            )
        )
        qvel = qvel.at[joint_qvel_adrs].set(
            jax.random.uniform(
                key=qvel_rng,
                shape=(num_segment_joints,),
                minval=-self.environment_configuration.joint_randomization_noise_scale,
                maxval=self.environment_configuration.joint_randomization_noise_scale,
            )
        )

        mjx_data = mjx_data.replace(qpos=qpos, qvel=qvel)

        state = self._finish_reset(
            models_and_datas=((mj_model, mj_data), (mjx_model, mjx_data)), rng=rng
        )

        return state
