import inspect
from functools import partial, wraps
import os
from pathlib import Path
import pickle
from typing import Any, Callable, Dict, List, Tuple

import chex
import distrax
import imageio
import jax
import jax.numpy as jnp
import numpy as np
from moojoco.environment.base import MuJoCoEnvironmentConfiguration
from moojoco.environment.mjx_env import MJXEnv, MJXEnvState
import wandb
from wandb.apis.public import Run

from brittle_star.reinforcement_learning.ppo.networks import Actor
from brittle_star.reinforcement_learning.state import AgentState


def jit_vmap(fn: Callable) -> Callable:
    """Decorator to apply both vmap and jit to a class method."""

    @wraps(fn)
    def wrapper(self, x):
        # Bind self and apply vmap first, then jit
        vectorized_fn = jax.jit(jax.vmap(partial(fn, self)))
        return vectorized_fn(x)

    return wrapper


def k_partial(func, **kwargs):
    argument_keys = list(inspect.signature(func).parameters.keys())
    pre_supplied_kwargs = kwargs
    pre_supplied_keys = set(kwargs.keys())

    non_supplied_kwargs = [key for key in argument_keys if key not in pre_supplied_keys]

    def wrapped_func(*args, **kwargs):
        # Combine saved kwargs with new keyword args, allowing overrides
        all_kwargs = {**pre_supplied_kwargs, **kwargs}

        # turn positional arguments into keyword arguments
        all_kwargs = {
            **all_kwargs,
            **{kwarg: value for kwarg, value in zip(non_supplied_kwargs, args)},
        }

        return func(**all_kwargs)

    return wrapped_func


def post_render(
    render_output: List[np.ndarray],
    environment_configuration: MuJoCoEnvironmentConfiguration,
) -> np.ndarray:
    if render_output is None:
        return
    num_cameras = len(environment_configuration.camera_ids)
    num_envs = len(render_output) // num_cameras

    if num_cameras > 1:
        # Horizontally stack frames of the same environment
        frames_per_env = np.array_split(render_output, num_envs)
        render_output = [
            np.concatenate(env_frames, axis=1) for env_frames in frames_per_env
        ]

    # Vertically stack frames of different environments
    render_output = np.concatenate(render_output, axis=0)

    return render_output[:, :, ::-1]  # RGB to BGR


def maybe_step_env_fn(
    env: MJXEnv, env_state: MJXEnvState, timestep: int, action: jax.Array
) -> MJXEnvState:
    return jax.lax.cond(
        env_state.truncated | env_state.terminated,
        lambda: env_state,
        lambda: env.step(state=env_state, action=action, timestep=timestep),
    )


def render_episode_and_save_video(
    rng: chex.PRNGKey,
    env: MJXEnv,
    num_episodes: int,
    actor: Actor,
    agent_state: AgentState,
    video_path: str,
    return_env_states: bool = False,
) -> Tuple[int, List[MJXEnvState]]:
    rng, *sub_rng = jax.random.split(key=rng, num=num_episodes + 1)
    env_state = jax.jit(
        jax.vmap(k_partial(func=env.reset, timestep=agent_state.total_num_timesteps))
    )(jnp.array(sub_rng))

    actor_network_state = jax.tree.map(
        lambda x: jnp.broadcast_to(x, (num_episodes,) + x.shape), actor.reset()
    )

    actor_get_action_fn = jax.jit(
        jax.vmap(actor.get_action, in_axes=(0, None, 0, 0, None))
    )

    env_step_fn = jax.jit(
        jax.vmap(
            k_partial(
                maybe_step_env_fn, env=env, timestep=agent_state.total_num_timesteps
            )
        )
    )

    frames = []
    env_states = [env_state] if return_env_states else []
    for step in range(env.environment_configuration.total_num_control_steps):
        rng, *sub_rng = jax.random.split(key=rng, num=num_episodes + 1)

        action, _, actor_network_state = actor_get_action_fn(
            jnp.array(sub_rng),
            agent_state.params["actor_params"],
            env_state.observations,
            actor_network_state,
            False,
        )

        env_state = env_step_fn(env_state, action)

        orig_obs_env_state = env_state.replace(
            observations=env_state.info["original_observations"]
        )
        frame = post_render(
            render_output=env.render(state=orig_obs_env_state),
            environment_configuration=env.environment_configuration,
        )
        frames.append(frame)
        if return_env_states:
            env_states.append(env_state)

    fps = int(len(frames) / env.environment_configuration.simulation_time)
    imgio_kargs = {
        "fps": fps,
        "quality": 10,
        "macro_block_size": None,
        "codec": "h264",
        "ffmpeg_params": ["-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2"],
    }
    writer = imageio.get_writer(video_path, **imgio_kargs)
    for frame in frames:
        writer.append_data(frame)
    writer.close()

    return fps, env_states


def flush_wandb_log_data(wandb_run: Run, log_data: Dict[str, Any], step: int) -> Dict:
    wandb_run.log(log_data, step=step)
    return {}


def get_first_done_indices(dones: jax.Array, sequence_length: int) -> jax.Array:
    # For each sample in the batch, find the cut-off index (i.e., first place where done is 1)
    dones = jnp.squeeze(dones)
    first_done_indices = jnp.argmax(dones, axis=-1)
    # Check for samples without dones
    no_done = dones.sum(axis=-1) == 0
    first_done_indices = jnp.where(no_done, sequence_length - 1, first_done_indices)

    return first_done_indices


def extract_first_n_envs(env_state: MJXEnvState, num_envs: int) -> MJXEnvState:
    new_mjx_data = jax.tree.map(lambda x: x[:num_envs], env_state.mjx_data)
    new_reward = env_state.reward[:num_envs]

    # noinspection PyUnresolvedReferences
    return env_state.replace(mjx_data=new_mjx_data, reward=new_reward)


class Countdown:
    def __init__(self, frequency: int) -> None:
        self._frequency = frequency
        self._value = frequency

    def tick(self, ticks: int) -> bool:
        if self._frequency < 0:
            return False

        self._value -= ticks
        done = self._value <= 0
        if done:
            self._reset()
        return done

    def _reset(self) -> None:
        self._value = self._frequency


def check_if_episode_is_done(env_state: MJXEnvState) -> jax.Array:
    return (env_state.terminated | env_state.truncated).astype(int)


# SAC-N networks
class TanhNormal(distrax.Transformed):
    def __init__(self, loc: jax.Array, scale: jax.Array) -> None:
        normal_dist = distrax.Normal(loc, scale)
        tanh_bijector = distrax.Tanh()
        super().__init__(distribution=normal_dist, bijector=tanh_bijector)

    def mean(self) -> jax.Array:
        return self.bijector.forward(self.distribution.mean())


def checkpoint(
    wandb_run: wandb.apis.public.Run, agent_state: AgentState, final: bool = False
) -> None:
    base_path = Path(os.path.abspath(wandb_run.dir)) / "checkpoints"
    base_path.mkdir(parents=True, exist_ok=True)
    checkpoint_name = f"checkpoint_timestep_{agent_state.total_num_timesteps}.pkl"
    if final:
        checkpoint_name = "final_" + checkpoint_name
    checkpoint_path = str(base_path / checkpoint_name)

    checkpoint = {
        "actor_params": agent_state.params["actor_params"],
        "critic_params": agent_state.params["critic_params"],
        "learning_rate": agent_state.opt_state[1].hyperparams["learning_rate"].item(),
        "return_normalisation_statistics": agent_state.return_statistics.__dict__,
    }
    with open(checkpoint_path, "wb") as f:
        pickle.dump(obj=checkpoint, file=f, protocol=pickle.HIGHEST_PROTOCOL)

    # noinspection PyArgumentList
    wandb_run.save(checkpoint_path)


def visual_evaluation(
    num_episodes: int,
    env: MJXEnv,
    wandb_run: wandb.apis.public.Run,
    actor: Actor,
    agent_state: AgentState,
    rng: chex.PRNGKey,
) -> wandb.Video:
    env.environment_configuration.render_mode = "rgb_array"
    video_path = f"{wandb_run.dir}/timestep_{agent_state.total_num_timesteps}.mp4"

    rng, sub_rng = jax.random.split(key=rng, num=2)
    fps, _ = render_episode_and_save_video(
        rng=sub_rng,
        env=env,
        num_episodes=num_episodes,
        actor=actor,
        agent_state=agent_state,
        video_path=video_path,
    )
    return wandb.Video(video_path, fps=fps, format="mp4")


@jax.jit
def mean_with_mask(values: jax.Array, mask: jax.Array) -> jax.Array:
    masked_sum = jnp.sum(values * mask)
    count = jnp.maximum(jnp.sum(mask), 1)

    return masked_sum / count


@jax.jit
def z_score_normalisation_with_mask(values: jax.Array, mask: jax.Array) -> jax.Array:
    masked_sum = jnp.sum(values * mask)
    count = jnp.maximum(jnp.sum(mask), 1)

    mean = masked_sum / count

    masked_var = jnp.sum(mask * (values - mean) ** 2) / count
    std = jnp.sqrt(masked_var + 1e-8)

    normalized = (values - mean) / std
    return normalized
