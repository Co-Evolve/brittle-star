import pickle
import re
from pathlib import Path

import imageio
import jax
import yaml
from moojoco.environment.mjx_env import MJXEnvState
from tqdm import tqdm

from brittle_star.environment.environment import (
    create_environment,
)
from brittle_star.reinforcement_learning.ppo.policies.factory import (
    create_actor_and_critic,
)
from brittle_star.reinforcement_learning.ppo.utils import post_render

imgio_kargs = {
    "quality": 10,
    "macro_block_size": None,
    "codec": "h264",
    "ffmpeg_params": ["-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2"],
}

MAX_JOINT_VELOCITY = 6.0


import mujoco
import numpy as np
from mujoco import mjx


def save_npz(data: dict, path: str):
    # Only arrays & small JSON-like metadata recommended
    arrays = {
        k: np.asarray(v)
        for k, v in data.items()
        if isinstance(v, (np.ndarray, list, tuple))
    }
    np.savez_compressed(path, **arrays)


def extract_contact_forces_from_env_state(
    num_arms: int, num_segments_per_arm: int, env_state: MJXEnvState
) -> np.ndarray:
    """
    Extract contact force vectors per segment from a mjx env_state.

    Returns:
        contact_forces_per_segment: Dict mapping segment IDs to accumulated force vectors.
    """
    # Load classic model and data
    model = env_state.mj_model
    data = mjx.get_data(m=model, d=env_state.mjx_data)

    # Prepare force accumulator
    contact_forces_per_segment = np.zeros((num_arms, num_segments_per_arm, 3))

    for i in range(data.ncon):
        contact = data.contact[i]

        # iterate over the two geoms, with the correct sign
        for geom, sign in (
            (model.geom(contact.geom2), +1),  # force on geom2
            (model.geom(contact.geom1), -1),
        ):  # force on geom1 = −force on geom2
            match = re.search(r"arm_(\d+)_segment_(\d+)", geom.name)
            if match:
                # force in contact frame (acting on geom2)
                fc = np.zeros(6)
                mujoco.mj_contactForce(model, data, i, fc)
                force_vec = fc[:3]

                # world-frame rotation
                frame_mat = contact.frame.reshape(3, 3)  # rows = axes in world
                R = frame_mat.T  # columns = axes

                world_force = sign * (R @ force_vec)

                arm_index = int(match.group(1))
                segment_index = int(match.group(2))
                contact_forces_per_segment[arm_index, segment_index] += world_force

    return contact_forces_per_segment


def simulate_and_record(
    run_path: Path,
    simulation_time: int,
    random_initial_rotation: bool = False,
    aversive_spots: bool = False,
) -> None:
    run_path = Path(run_path)

    video_path = run_path / "video.mp4"
    data_path = run_path / "data.npz"

    with open(run_path / "checkpoint.pkl", "rb") as f:
        checkpoint = pickle.load(f)

    with open(run_path / "config.yaml", "r") as f:
        config = yaml.safe_load(f)

    config["environment"]["simulation"]["simulation_time"] = simulation_time
    config["environment"]["render"]["render_mode"] = "rgb_array"
    config["environment"]["task"]["random_initial_rotation"] = random_initial_rotation
    if not aversive_spots:
        config["environment"]["task"]["num_aversive_spots"] = 0

    actor_params = checkpoint["actor_params"]

    rng = jax.random.PRNGKey(seed=42)
    env = create_environment(config=config)
    actor, _ = create_actor_and_critic(config=config, env=env)

    env_reset_fn = jax.jit(env.reset)
    env_step_fn = jax.jit(env.step)
    actor_get_action_fn = jax.jit(actor.get_action)

    rng, reset_rng = jax.random.split(key=rng, num=2)
    env_state = env_reset_fn(reset_rng)
    actor_state = actor.reset()

    frames = []
    data = []
    step = 0

    while not (env_state.terminated | env_state.truncated):
        record = {
            "time": np.array(env_state.info["time"]),
            "step": step,
            "joint_position": np.array(
                env_state.info["original_observations"]["joint_position"]
            ),
            "joint_velocity": np.array(
                env_state.info["original_observations"]["joint_velocity"]
            ),
            "actuator_force": np.array(
                env_state.info["original_observations"]["actuator_force"]
            ),
            "disk_position": np.array(
                env_state.info["original_observations"]["disk_position"]
            ),
            "disk_rotation": np.array(
                env_state.info["original_observations"]["disk_rotation"]
            ),
            "disk_angular_velocity": np.array(
                env_state.info["original_observations"]["disk_angular_velocity"]
            ),
            "disk_linear_velocity": np.array(
                env_state.info["original_observations"]["disk_linear_velocity"]
            ),
            "segment_position": np.array(
                env_state.info["original_observations"]["segment_position"]
            ),
            "segment_light_intake": np.array(
                env_state.info["original_observations"]["segment_light_intake"]
            ),
            "segment_contact": np.array(
                env_state.info["original_observations"]["segment_contact"]
            ),
            "segment_contact_vector": extract_contact_forces_from_env_state(
                num_arms=config["morphology"]["num_arms"],
                num_segments_per_arm=config["morphology"]["num_segments_per_arm"],
                env_state=env_state,
            ),
            "segment_aversive_intake": np.array(
                env_state.info["original_observations"].get(
                    "segment_aversive_intake",
                    np.zeros_like(
                        env_state.info["original_observations"]["segment_light_intake"]
                    ),
                )
            ),
            "energy": np.array(env_state.info["energy"]),
            "ganglion_states": np.array(actor_state.ganglion_states),
        }
        data.append(record)

        orig_obs_env_state = env_state.replace(
            observations=env_state.info["original_observations"]
        )
        frame = post_render(
            render_output=env.render(state=orig_obs_env_state),
            environment_configuration=env.environment_configuration,
        )
        frames.append(frame)

        rng, action_rng = jax.random.split(key=rng, num=2)

        action, _, actor_state = actor_get_action_fn(
            action_rng,
            actor_params,
            env_state.observations,
            actor_state,
            True,
        )

        env_state = env_step_fn(env_state, action)
        step += 1

    run_data = {
        key: np.stack([data[t][key] for t in range(len(data))])
        for key in data[0].keys()
    }

    # Write data
    save_npz(data=run_data, path=data_path)

    # Make video
    imgio_kargs["fps"] = int(1 / env.environment_configuration.control_timestep)

    writer = imageio.get_writer(video_path, **imgio_kargs)
    for frame in frames:
        writer.append_data(frame)
    writer.close()

    env.close()
