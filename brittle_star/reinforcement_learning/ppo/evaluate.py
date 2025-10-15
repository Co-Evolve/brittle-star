from functools import partial
from typing import Tuple

import chex
import jax
import jax.numpy as jnp
from moojoco.environment.mjx_env import MJXEnv, MJXEnvState

from brittle_star.environment.reward_shaper import RewardShaper
from brittle_star.reinforcement_learning.ppo.networks import Actor, NetworkState
from brittle_star.reinforcement_learning.state import AgentState


@partial(jax.jit, static_argnums=(0, 2, 4, 5, 6))
def evaluate_agent(
    actor: Actor,
    agent_state: AgentState,
    env: MJXEnv,
    rng: chex.PRNGKey,
    num_eval_episodes: int,
    reward_shaper: RewardShaper,
    metric_keys: tuple[str],
) -> Tuple[float, dict]:
    rng, *sub_rng = jax.random.split(key=rng, num=num_eval_episodes + 1)

    env_state = jax.vmap(env.reset)(jnp.array(sub_rng))
    env_state = reward_shaper.shape_reward(
        state=env_state, timestep=agent_state.total_num_timesteps
    )

    metrics = {k: 0.0 for k in metric_keys}
    metrics["num_steps_taken"] = 0

    actor_network_state = jax.tree.map(
        lambda x: jnp.broadcast_to(x, (num_eval_episodes,) + x.shape), actor.reset()
    )

    actor_get_action_fn = jax.vmap(actor.get_action, in_axes=(0, None, 0, 0, None))

    def maybe_step_env_fn(env_state: MJXEnvState, action: jax.Array) -> MJXEnvState:
        return jax.lax.cond(
            env_state.truncated | env_state.terminated,
            lambda: env_state,
            lambda: env.step(state=env_state, action=action),
        )

    env_step_fn = jax.vmap(maybe_step_env_fn)

    def step_env(carry: Tuple[chex.PRNGKey, MJXEnvState, NetworkState, dict], _):
        rng, env_state, actor_network_state, metrics = carry
        rng, *sub_rng = jax.random.split(key=rng, num=num_eval_episodes + 1)

        action, _, actor_network_state = actor_get_action_fn(
            jnp.array(sub_rng),
            agent_state.params["actor_params"],
            env_state.observations,
            actor_network_state,
            False,
        )
        dones = env_state.terminated | env_state.truncated

        next_env_state = env_step_fn(env_state, action)
        next_env_state = reward_shaper.shape_reward(
            state=next_env_state, timestep=agent_state.total_num_timesteps
        )

        for k in metric_keys:
            metrics[k] += jnp.sum(next_env_state.info[k] * (1 - dones))
        metrics["num_steps_taken"] += jnp.sum(1 - dones)

        return (
            rng,
            next_env_state,
            actor_network_state,
            metrics,
        ), None

    (_, final_env_state, _, metrics), _ = jax.lax.scan(
        f=step_env,
        init=(rng, env_state, actor_network_state, metrics),
        length=env.environment_configuration.total_num_control_steps,
    )

    n = metrics.pop("num_steps_taken")
    metrics = {k: metrics[k] / n for k in metric_keys}
    metrics["success_rate"] = (
        jnp.sum(final_env_state.info["success"]) / num_eval_episodes
    )
    metrics["failure_rate"] = (
        jnp.sum(final_env_state.info["failure"]) / num_eval_episodes
    )
    metrics["truncation_rate"] = 1 - metrics["success_rate"] - metrics["failure_rate"]

    return metrics["shaped_reward"], metrics
