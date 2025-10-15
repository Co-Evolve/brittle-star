import numpy as np
from fprs.parameters import FixedParameter
from moojoco.environment.mjx_env import MJXEnv

from brittle_star.environment.arena.aquarium import (
    AquariumArenaConfiguration,
    MJCFAquariumArena,
)
from brittle_star.environment.light_escape.dual import (
    BrittleStarLightEscapeEnvironment,
)
from brittle_star.environment.light_escape.shared import (
    BrittleStarLightEscapeEnvironmentConfiguration,
)
from brittle_star.environment.morphology.morphology import MJCFBrittleStarMorphology
from brittle_star.environment.morphology.specification.default import (
    default_brittle_star_morphology_specification,
)
from brittle_star.environment.wrappers.action_rescaler import ActionRescalerEnvWrapper
from brittle_star.environment.wrappers.arm_and_segment_splitting import (
    ArmAndSegmentSplitterEnvWrapper,
)
from brittle_star.environment.wrappers.arm_splitting import ArmSplitterEnvWrapper
from brittle_star.environment.wrappers.discounted_return_monitor import (
    DiscountedReturnMonitorEnvWrapper,
)
from brittle_star.environment.wrappers.discrete2continous_action import (
    Discrete2ContinuousActionEnvWrapper,
)
from brittle_star.environment.wrappers.disk_rotation_monitor import (
    DiskMonitorEnvWrapper,
)
from brittle_star.environment.wrappers.energy_monitor import EnergyMonitorEnvWrapper
from brittle_star.environment.wrappers.friction_randomizer import (
    GroundFrictionRandomizerEnvWrapper,
)
from brittle_star.environment.wrappers.joint_randomizer import JointRandomizerEnvWrapper
from brittle_star.environment.wrappers.observation_clipper import (
    ObservationClipperEnvWrapper,
)
from brittle_star.environment.wrappers.observation_flattener import (
    ObservationFlattenerEnvWrapper,
)
from brittle_star.environment.wrappers.observation_normaliser import (
    ObservationNormaliserEnvWrapper,
)
from brittle_star.environment.wrappers.observation_selector import (
    ObservationSelectorEnvWrapper,
)
from brittle_star.environment.wrappers.observation_splitter import (
    ObservationSplitterEnvWrapper,
)
from brittle_star.environment.wrappers.observation_validator import (
    ObservationValidatorEnvWrapper,
)
from brittle_star.environment.wrappers.segment_position import (
    SegmentPositionObservationEnvWrapper,
)

environment_type_to_configuration_and_class_factories = {
    "light_escape": (
        BrittleStarLightEscapeEnvironmentConfiguration,
        BrittleStarLightEscapeEnvironment,
    ),
}


def create_brittle_star_morphology(config: dict) -> MJCFBrittleStarMorphology:
    replace_joint_damping = "joint_damping" in config["morphology"]
    replace_joint_armature = "joint_armature" in config["morphology"]
    replace_joint_rom = "joint_roms" in config["morphology"]
    replace_joint_stiffness = "joint_stiffness" in config["morphology"]

    if replace_joint_damping:
        joint_damping = config["morphology"].pop("joint_damping")
    if replace_joint_armature:
        joint_armature = config["morphology"].pop("joint_armature")
    if replace_joint_rom:
        joint_roms = config["morphology"].pop("joint_roms")
    if replace_joint_stiffness:
        joint_stiffness = config["morphology"].pop("joint_stiffness")

    morphology_specification = default_brittle_star_morphology_specification(
        **config["morphology"]
    )

    if (
        replace_joint_damping
        or replace_joint_armature
        or replace_joint_rom
        or replace_joint_stiffness
    ):
        for arm_spec in morphology_specification.arm_specifications:
            for segment_spec in arm_spec.segment_specifications:
                if replace_joint_damping:
                    # noinspection PyUnboundLocalVariable
                    segment_spec.in_plane_joint_specification.damping = FixedParameter(
                        joint_damping
                    )
                    segment_spec.out_of_plane_joint_specification.damping = (
                        FixedParameter(joint_damping)
                    )

                if replace_joint_armature:
                    # noinspection PyUnboundLocalVariable
                    segment_spec.in_plane_joint_specification.armature = FixedParameter(
                        joint_armature
                    )
                    segment_spec.out_of_plane_joint_specification.armature = (
                        FixedParameter(joint_armature)
                    )

                if replace_joint_rom:
                    # noinspection PyUnboundLocalVariable
                    segment_spec.in_plane_joint_specification.range = FixedParameter(
                        joint_roms[0] / 180 * np.pi
                    )
                    segment_spec.out_of_plane_joint_specification.range = (
                        FixedParameter(joint_roms[1] / 180 * np.pi)
                    )

                if replace_joint_stiffness:
                    segment_spec.in_plane_joint_specification.stiffness = (
                        FixedParameter(value=joint_stiffness)
                    )
                    segment_spec.out_of_plane_joint_specification.stiffness = (
                        FixedParameter(value=joint_stiffness)
                    )

        if replace_joint_damping:
            config["morphology"]["joint_damping"] = joint_damping
        if replace_joint_armature:
            config["morphology"]["joint_armature"] = joint_armature
        if replace_joint_rom:
            config["morphology"]["joint_roms"] = joint_roms
        if replace_joint_stiffness:
            config["morphology"]["joint_stiffness"] = joint_stiffness

    morphology = MJCFBrittleStarMorphology(specification=morphology_specification)
    return morphology


def create_aquarium_arena(config: dict) -> MJCFAquariumArena:
    arena_configuration = AquariumArenaConfiguration(**config["arena"])
    arena = MJCFAquariumArena(configuration=arena_configuration)
    arena.mjcf_model.find("camera", "top_camera").pos[2] = 11
    return arena


def wrap_environment(
    config: dict,
    env: MJXEnv,
    morphology: MJCFBrittleStarMorphology,
    arena: MJCFAquariumArena,
) -> MJXEnv:
    env = ObservationValidatorEnvWrapper(env=env)
    if "joint_randomization" in config["environment"]["wrappers"]:
        env = JointRandomizerEnvWrapper(
            env=env,
            **config["environment"]["wrappers"]["joint_randomization"],
        )
    if "ground_friction_randomization" in config["environment"]["wrappers"]:
        env = GroundFrictionRandomizerEnvWrapper(
            env=env,
            **config["environment"]["wrappers"]["ground_friction_randomization"],
        )

    env = DiskMonitorEnvWrapper(env=env)

    env = ActionRescalerEnvWrapper(env=env)
    env = EnergyMonitorEnvWrapper(
        env=env, morphology=morphology, max_joint_velocity=6.0
    )

    env = ObservationSelectorEnvWrapper(
        env=env, **config["environment"]["wrappers"]["observation_selector"]
    )
    if config["environment"]["wrappers"]["observation_clipper"] is not None:
        env = ObservationClipperEnvWrapper(
            env=env, limits=config["environment"]["wrappers"]["observation_clipper"]
        )
    env = ObservationNormaliserEnvWrapper(env=env)

    if "observation_splitter" in config["environment"]["wrappers"]:
        env = ObservationSplitterEnvWrapper(
            env=env,
            total_num_segments=morphology.morphology_specification.total_number_of_segments,
            **config["environment"]["wrappers"]["observation_splitter"],
        )

    if "controller" in config:
        if config["controller"]["type"].startswith("central"):
            env = ObservationFlattenerEnvWrapper(env=env)
        elif config["controller"]["type"] == "decentralized":
            env = ArmSplitterEnvWrapper(
                env=env,
                num_arms=config["morphology"]["num_arms"],
                **config["environment"]["wrappers"]["arm_splitter"],
            )
        elif config["controller"]["type"] == "decentralized_spatial":
            env = SegmentPositionObservationEnvWrapper(
                env=env,
                num_segments_per_arm=morphology.morphology_specification.number_of_segments_per_arm,
            )
            env = ArmAndSegmentSplitterEnvWrapper(
                env=env,
                num_segments_per_arm=morphology.morphology_specification.number_of_segments_per_arm,
            )

    if "ppo" in config:
        env = DiscountedReturnMonitorEnvWrapper(env=env, gamma=config["ppo"]["gamma"])

        env = Discrete2ContinuousActionEnvWrapper(
            env=env,
            num_bins=config["controller"]["actor"]["num_bins_per_action_dimension"],
        )

    return env


def create_environment(config: dict, wrap: bool = True) -> MJXEnv:
    morphology = create_brittle_star_morphology(config=config)
    arena = create_aquarium_arena(config=config)

    friction_cone = config["environment"]["simulation"].pop("friction_cone")
    integrator = config["environment"]["simulation"].pop("integrator")
    morphology.mjcf_model.option.cone = friction_cone
    morphology.mjcf_model.option.integrator = integrator

    environment_configuration_factory, environment_class_factory = (
        environment_type_to_configuration_and_class_factories[
            config["environment"]["type"]
        ]
    )
    environment_configuration = environment_configuration_factory(
        **config["environment"]["render"],
        **config["environment"]["simulation"],
        **config["environment"]["task"],
    )
    env = environment_class_factory.from_morphology_and_arena(
        morphology=morphology,
        arena=arena,
        configuration=environment_configuration,
        backend="MJX",
    )

    config["environment"]["simulation"]["friction_cone"] = friction_cone
    config["environment"]["simulation"]["integrator"] = integrator

    if wrap:
        env = wrap_environment(
            config=config, env=env, morphology=morphology, arena=arena
        )
    return env
