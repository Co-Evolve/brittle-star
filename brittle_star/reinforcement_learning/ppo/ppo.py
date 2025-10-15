import random
import time
from functools import partial
from typing import Dict, Tuple

import chex
import flax.core
import jax
import jax.numpy as jnp
import optax
import optuna
import wandb
from moojoco.environment.mjx_env import MJXEnvState
from tqdm import tqdm

from brittle_star.analysis.utils import load_wandb_checkpoint_and_config
from brittle_star.environment.environment import create_environment
from brittle_star.environment.reward_shaper import RewardShaper
from brittle_star.reinforcement_learning.ppo.config import (
    initialise_ppo_config,
)
from brittle_star.reinforcement_learning.ppo.evaluate import evaluate_agent
from brittle_star.reinforcement_learning.ppo.networks import AgentParams, NetworkState
from brittle_star.reinforcement_learning.ppo.normalisation import (
    get_reward_coef,
    normalize_rewards,
    update_statistics,
)
from brittle_star.reinforcement_learning.ppo.policies.factory import (
    create_actor_and_critic,
)
from brittle_star.reinforcement_learning.ppo.schedulers import (
    cosine_lr,
)
from brittle_star.reinforcement_learning.ppo.storage import (
    LossMetrics,
    SequenceStorage,
    Storage,
)
from brittle_star.reinforcement_learning.ppo.utils import (
    Countdown,
    checkpoint,
    flush_wandb_log_data,
    visual_evaluation,
)
from brittle_star.reinforcement_learning.state import (
    AgentState,
    NormalizationStatistics,
)
from brittle_star.utils.config import get_tmp_path


class RecurrentPPO:
    def __init__(self, config: Dict) -> None:
        self.config = config

        self.env = create_environment(config=self.config)
        self.ppo_config = initialise_ppo_config(config=self.config)

        self.actor, self.critic = create_actor_and_critic(
            config=self.config, env=self.env
        )

        self.wandb_run = wandb.init(
            config=self.config,
            dir=get_tmp_path(config=self.config),
            **config["experiment"]["wandb"],
        )

        self.checkpoint_countdown = Countdown(
            frequency=self.ppo_config.checkpoint_frequency
        )
        self.evaluation_countdown = Countdown(
            frequency=self.ppo_config.evaluation_frequency
        )
        self.logging_countdown = Countdown(frequency=self.ppo_config.log_frequency)
        self.steps_since_last_log = 0

        self._initial_env_states: MJXEnvState = None

        self._reward_shaper = RewardShaper(**self.config["reward_shaping"])

    def initialise_agent_state(self, rng: chex.PRNGKey) -> AgentState:
        linear_schedule_fn = lambda count: cosine_lr(
            config=self.ppo_config, count=count
        )

        if "continue_from" in self.config["experiment"]:
            checkpoint, _ = load_wandb_checkpoint_and_config(
                wandb_run=self.config["experiment"]["continue_from"]
            )
            actor_params = checkpoint["actor_params"]
            critic_params = checkpoint["critic_params"]
        else:
            actor_params = self.actor.init(
                rngs=rng,
                observations=self.env.observation_space.sample(rng),
                network_state=self.actor.reset(),
            )
            critic_params = self.critic.init(
                rngs=rng,
                observations=self.env.observation_space.sample(rng),
                network_state=self.critic.reset(),
            )

        # noinspection PyArgumentList
        agent_state = AgentState.create(
            apply_fn=None,
            params=AgentParams(
                actor_params=actor_params, critic_params=critic_params
            ).__dict__,
            tx=optax.chain(
                optax.clip_by_global_norm(self.ppo_config.max_grad_norm),
                optax.inject_hyperparams(optax.adamw)(
                    learning_rate=(
                        linear_schedule_fn
                        if self.ppo_config.anneal_lr
                        else self.ppo_config.learning_rate
                    ),
                    eps=1e-5,
                ),
            ),
            total_num_timesteps=0,
            return_statistics=NormalizationStatistics(
                mean=jnp.zeros(()), var=jnp.ones(()), count=1e-6
            ),
        )

        return agent_state

    def reset_env_state_and_networks(
        self, rng: chex.PRNGKey, timestep: int
    ) -> Tuple[MJXEnvState, NetworkState, NetworkState]:
        env_state = self.env.reset(rng=rng)
        env_state = self._reward_shaper.shape_reward(
            state=env_state,
            timestep=timestep,
        )
        actor_network_state = self.actor.reset()
        critic_network_state = self.critic.reset()

        return env_state, actor_network_state, critic_network_state

    def rollout_step(
        self,
        carry: tuple[
            AgentState, MJXEnvState, NetworkState, NetworkState, dict, chex.PRNGKey
        ],
        _: None,
    ) -> tuple[
        tuple[AgentState, MJXEnvState, NetworkState, NetworkState, dict, chex.PRNGKey],
        Storage,
    ]:
        (
            agent_state,
            env_state,
            actor_network_state,
            critic_network_state,
            episodic_metrics,
            rng,
        ) = carry
        dones = env_state.truncated | env_state.terminated

        for k in self.config["log_metrics"]:
            episodic_metrics[k] += jnp.sum(env_state.info[k])

        env_state = jax.vmap(self.maybe_reset_env)(
            self._initial_env_states,
            env_state,
            dones,
        )

        rng, *action_rng = jax.random.split(key=rng, num=self.ppo_config.num_envs + 1)
        action, log_prob, next_actor_network_state = jax.vmap(
            self.actor.get_action, in_axes=(0, None, 0, 0, None, 0)
        )(
            jnp.array(action_rng),
            agent_state.params["actor_params"],
            env_state.observations,
            actor_network_state,
            False,
            1.0 - dones,
        )

        value, next_critic_network_state = jax.vmap(
            self.critic.get_value, in_axes=(None, 0, 0, 0)
        )(
            agent_state.params["critic_params"],
            env_state.observations,
            critic_network_state,
            1.0 - dones,
        )
        next_env_state = jax.vmap(self.env.step)(env_state, action)

        # reward shaping
        next_env_state = self._reward_shaper.shape_reward(
            state=next_env_state, timestep=agent_state.total_num_timesteps
        )
        next_env_state.info["discounted_return"] = (
            env_state.info["discounted_return"] * self.ppo_config.gamma
            + next_env_state.reward
        )

        if self.ppo_config.reward_normalisation:
            agent_state = update_statistics(
                agent_state=agent_state, env_state=next_env_state
            )

        # noinspection PyArgumentList
        storage = Storage(
            obs=env_state.observations.astype(jnp.bfloat16),
            actions=action.astype(jnp.int32),
            log_probs=log_prob,
            rewards=next_env_state.reward.astype(jnp.bfloat16),
            returns=jnp.zeros_like(next_env_state.reward, dtype=jnp.bfloat16),
            advantages=jnp.zeros_like(next_env_state.reward, dtype=jnp.bfloat16),
            values=value.astype(jnp.bfloat16),
            dones=dones,
        )

        new_carry = (
            agent_state,
            next_env_state,
            next_actor_network_state,
            next_critic_network_state,
            episodic_metrics,
            rng,
        )

        return new_carry, storage

    @staticmethod
    def maybe_reset_env(
        initial_env_state: MJXEnvState,
        env_state: MJXEnvState,
        done: bool,
    ) -> MJXEnvState:
        return jax.lax.cond(
            done,
            lambda: initial_env_state,
            lambda: env_state,
        )

    def rollout_sequence(
        self,
        carry: Tuple[
            AgentState,
            MJXEnvState,
            NetworkState,
            NetworkState,
            dict,
            chex.PRNGKey,
        ],
        _: None,
    ) -> Tuple[
        Tuple[
            AgentState,
            MJXEnvState,
            NetworkState,
            NetworkState,
            dict,
            chex.PRNGKey,
        ],
        SequenceStorage,
    ]:
        (
            agent_state,
            env_state,
            actor_network_state,
            critic_network_state,
            episodic_metrics,
            rng,
        ) = carry
        rng, sequence_rng = jax.random.split(key=rng, num=2)

        sequence_carry = (
            agent_state,
            env_state,
            actor_network_state,
            critic_network_state,
            episodic_metrics,
            sequence_rng,
        )
        (
            next_agent_state,
            next_env_state,
            next_actor_network_state,
            next_critic_network_state,
            next_episodic_metrics,
            _,
        ), storage = jax.lax.scan(
            f=self.rollout_step,
            init=sequence_carry,
            length=self.ppo_config.sequence_length,
        )

        # noinspection PyArgumentList
        sequence_storage = SequenceStorage.from_storage(
            storage=storage,
            initial_actor_network_state=actor_network_state,
            initial_critic_network_state=critic_network_state,
        )

        new_carry = (
            next_agent_state,
            next_env_state,
            next_actor_network_state,
            next_critic_network_state,
            next_episodic_metrics,
            rng,
        )
        return new_carry, sequence_storage

    def rollout(
        self,
        agent_state: AgentState,
        env_state: MJXEnvState,
        actor_network_state: NetworkState,
        critic_network_state: NetworkState,
        episodic_metrics: dict,
        rng: chex.PRNGKey,
    ) -> Tuple[
        AgentState, MJXEnvState, NetworkState, NetworkState, dict, SequenceStorage
    ]:
        sequence_carry = (
            agent_state,
            env_state,
            actor_network_state,
            critic_network_state,
            episodic_metrics,
            rng,
        )

        (
            next_agent_state,
            next_env_state,
            next_actor_network_state,
            next_critic_network_state,
            episodic_metrics,
            _,
        ), sequence_storage = jax.lax.scan(
            f=self.rollout_sequence,
            init=sequence_carry,
            length=self.ppo_config.num_sequences_per_rollout,
        )

        if self.ppo_config.reward_normalisation:
            sequence_storage = normalize_rewards(
                agent_state=next_agent_state, sequence_storage=sequence_storage
            )

        sequence_storage = self.compute_gae(
            agent_state=next_agent_state,
            sequence_storage=sequence_storage,
            next_observations=next_env_state.observations,
            next_done=next_env_state.terminated | next_env_state.truncated,
            next_critic_network_state=next_critic_network_state,
        )

        return (
            next_agent_state,
            next_env_state,
            next_actor_network_state,
            next_critic_network_state,
            episodic_metrics,
            sequence_storage,
        )

    def compute_gae_once(
        self, carry: jax.Array, inp: Tuple[jax.Array, jax.Array, jax.Array, jax.Array]
    ) -> Tuple[jax.Array, jax.Array]:
        advantages = carry
        next_values, current_values, reward, next_non_terminal = inp
        delta = (
            reward
            + self.ppo_config.gamma * next_values * next_non_terminal
            - current_values
        )
        advantages = (
            delta
            + self.ppo_config.gamma
            * self.ppo_config.gae_lambda
            * next_non_terminal
            * advantages
        )
        return advantages, advantages

    def compute_gae(
        self,
        agent_state: AgentState,
        sequence_storage: SequenceStorage,
        next_done: jax.Array,
        next_observations: jax.Array,
        next_critic_network_state: NetworkState,
    ) -> SequenceStorage:

        next_value, _ = jax.vmap(self.critic.get_value, in_axes=(None, 0, 0))(
            agent_state.params["critic_params"],
            next_observations,
            next_critic_network_state,
        )

        values = sequence_storage.values.reshape((-1, self.ppo_config.num_envs))
        rewards = sequence_storage.rewards.reshape((-1, self.ppo_config.num_envs))
        dones = sequence_storage.dones.reshape((-1, self.ppo_config.num_envs))

        all_values = jnp.concatenate([values, next_value[None, ...]], axis=0)
        all_dones = jnp.concatenate([dones, next_done[None, ...]], axis=0)

        advantages = jnp.zeros(self.ppo_config.num_envs)
        _, advantages = jax.lax.scan(
            f=self.compute_gae_once,
            init=advantages,  # next value, current value, reward, next_non_terminal
            xs=(all_values[1:], all_values[:-1], rewards, 1 - all_dones[1:]),
            reverse=True,
        )

        # noinspection PyUnresolvedReferences
        sequence_storage = sequence_storage.replace(
            returns=(advantages + values).reshape(sequence_storage.rewards.shape),
            advantages=advantages.reshape(sequence_storage.rewards.shape),
        )

        return sequence_storage

    def get_log_probs_of_actions_and_entropy(
        self,
        actor_params: flax.core.FrozenDict,
        observations: jax.Array,
        actions: jax.Array,
        actor_network_state: NetworkState,
        dones: jax.Array,
    ) -> Tuple[jax.Array, jax.Array]:
        dist, actor_network_state = jax.vmap(
            self.actor.get_dist, in_axes=(None, 0, 0, 0)
        )(
            actor_params,
            observations,
            actor_network_state,
            1.0 - dones,
        )
        log_probs = self.actor.get_log_prob_of_action(dist=dist, action=actions)
        entropy = self.actor.get_entropy(dist=dist)

        return log_probs, entropy

    def ppo_loss(
        self, params: flax.core.FrozenDict, chunk: SequenceStorage
    ) -> Tuple[jax.Array, LossMetrics]:
        new_log_probs, entropy = self.get_log_probs_of_actions_and_entropy(
            actor_params=params["actor_params"],
            observations=chunk.obs,
            actions=chunk.actions,
            actor_network_state=chunk.initial_actor_network_state,
            dones=chunk.dones,
        )

        aggregation_axes = (
            (-1, -2)
            if self.config["controller"]["type"] == "decentralized_spatial"
            else (-1,)
        )

        # Sum log probs over arms and flatten
        new_log_probs = new_log_probs.sum(axis=aggregation_axes).flatten()
        old_log_probs = chunk.log_probs.sum(axis=aggregation_axes).flatten()

        log_ratio = new_log_probs - old_log_probs
        ratio = jnp.exp(log_ratio)
        approx_kl = (ratio - 1) - log_ratio

        mb_advantages = chunk.advantages.flatten()

        # Policy loss
        pg_loss1 = -mb_advantages * ratio
        pg_loss2 = -mb_advantages * jnp.clip(
            ratio, 1 - self.ppo_config.clip_coef, 1 + self.ppo_config.clip_coef
        )
        pg_loss = jnp.maximum(pg_loss1, pg_loss2)

        # Value loss
        new_values, _ = jax.vmap(self.critic.get_value, in_axes=(None, 0, 0, 0))(
            params["critic_params"],
            chunk.obs,
            chunk.initial_critic_network_state,
            1.0 - chunk.dones,
        )

        new_values = new_values.flatten()
        returns = chunk.returns.flatten()

        if self.ppo_config.clip_vloss:
            v_loss_unclipped = (new_values - returns) ** 2
            old_values = chunk.values.flatten()

            v_clipped = old_values + jnp.clip(
                new_values - old_values,
                -self.ppo_config.clip_coef,
                self.ppo_config.clip_coef,
            )
            v_loss_clipped = (v_clipped - returns) ** 2
            v_loss_max = jnp.maximum(v_loss_unclipped, v_loss_clipped)
            v_loss = 0.5 * v_loss_max
        else:
            v_loss = 0.5 * ((new_values - returns) ** 2)
        v_loss = v_loss * self.ppo_config.vf_coef

        # Entropy loss
        # Mean over arms/segments and take mean over batch
        entropy = entropy.mean(axis=aggregation_axes).flatten()
        entropy_loss = entropy * self.ppo_config.ent_coef

        loss = (pg_loss - entropy_loss + v_loss).mean()

        # noinspection PyArgumentList
        loss_metrics = LossMetrics(
            loss=loss,
            pg_loss=pg_loss.mean(),
            v_loss=v_loss.mean(),
            entropy_loss=entropy_loss.mean(),
            approx_kl=jax.lax.stop_gradient(approx_kl.mean()),
            explained_var=0.0,
        )

        return loss, loss_metrics

    def update_minibatch(
        self, agent_state: AgentState, minibatch: SequenceStorage
    ) -> Tuple[AgentState, LossMetrics]:

        if self.ppo_config.norm_adv:
            mb_advantages = minibatch.advantages
            mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                mb_advantages.std() + 1e-8
            )
            # noinspection PyUnresolvedReferences
            minibatch = minibatch.replace(advantages=mb_advantages)

        (
            loss,
            loss_metrics,
        ), grads = jax.value_and_grad(
            fun=self.ppo_loss, has_aux=True
        )(agent_state.params, minibatch)
        agent_state = agent_state.apply_gradients(grads=grads)

        return agent_state, loss_metrics

    def update_epoch(
        self,
        carry: Tuple[AgentState, chex.PRNGKey, SequenceStorage],
        _: None,
    ) -> Tuple[Tuple[AgentState, chex.PRNGKey], LossMetrics]:
        agent_state, rng, sequence_storage = carry

        # sequence_storage fields are of shape [num_sequences, ...]
        # minibatch into n random subsets

        # Create randomly sorted minibatches from environments
        rng, permute_rng = jax.random.split(key=rng, num=2)
        permutation = jax.random.permutation(
            key=permute_rng, x=self.ppo_config.batch_size
        )

        def storage_permutation_fn(
            x: jax.Array,
        ) -> jax.Array:
            # Randomly permute the sequence dimension
            x = x[permutation]

            x = x.reshape(
                (self.ppo_config.num_minibatches, self.ppo_config.minibatch_size)
                + x.shape[1:]
            )
            return x

        shuffled_minibatches = jax.tree.map(
            f=storage_permutation_fn, tree=sequence_storage
        )

        agent_state, loss_metrics = jax.lax.scan(
            f=self.update_minibatch, init=agent_state, xs=shuffled_minibatches
        )

        # Calculate explained variance
        v_pred, v_true = sequence_storage.values.reshape(
            -1
        ), sequence_storage.returns.reshape(-1)
        true_var = jnp.var(v_true)
        explained_var = (1 - jnp.var(v_true - v_pred) / true_var).squeeze()

        # Average log metrics over minibatches
        loss_metrics = jax.tree.map(lambda x: x.mean(), loss_metrics)
        loss_metrics = loss_metrics.replace(explained_var=explained_var)

        return (agent_state, rng, sequence_storage), loss_metrics

    def update(
        self,
        sequence_storage: SequenceStorage,
        rng: chex.PRNGKey,
        agent_state: AgentState,
    ) -> Tuple[AgentState, LossMetrics]:
        """
        Should return the actor and critic network states at the end of the update -> use this for the next rollout
        """

        # Make all sequences (order of sequences doesn't matter)
        #   First move environment axis to front
        sequence_storage = jax.tree.map(
            f=lambda x: jnp.moveaxis(x, x.shape.index(self.ppo_config.num_envs), 0),
            tree=sequence_storage,
        )
        #   Then flatten with num_sequences axis (which is always the second now)
        sequence_storage = jax.tree.map(
            f=lambda x: x.reshape((-1,) + x.shape[2:]), tree=sequence_storage
        )

        (agent_state, _, _), loss_metrics = jax.lax.scan(
            f=self.update_epoch,
            init=(agent_state, rng, sequence_storage),
            length=self.ppo_config.update_epochs,
        )

        # Take loss metrics of last epoch
        loss_metrics = jax.tree.map(lambda x: x[-1], loss_metrics)

        # noinspection PyUnresolvedReferences
        agent_state = agent_state.replace(
            total_num_timesteps=agent_state.total_num_timesteps
            + self.ppo_config.num_steps_per_iteration
        )

        return agent_state, loss_metrics

    @partial(jax.jit, static_argnums=(0,))
    def rollout_and_update(
        self,
        agent_state: AgentState,
        env_state: MJXEnvState,
        actor_network_state: NetworkState,
        critic_network_state: NetworkState,
        episodic_metrics: dict,
        rng: chex.PRNGKey,
    ) -> tuple[AgentState, MJXEnvState, NetworkState, NetworkState, dict, LossMetrics]:
        rng, rollout_rng, update_rng = jax.random.split(key=rng, num=3)

        (
            next_agent_state,
            next_env_state,
            next_actor_network_state,
            next_critic_network_state,
            episodic_metrics,
            sequence_storage,
        ) = self.rollout(
            agent_state=agent_state,
            env_state=env_state,
            actor_network_state=actor_network_state,
            critic_network_state=critic_network_state,
            episodic_metrics=episodic_metrics,
            rng=rollout_rng,
        )

        next_agent_state, loss_metrics = self.update(
            sequence_storage=sequence_storage,
            rng=update_rng,
            agent_state=next_agent_state,
        )

        return (
            next_agent_state,
            next_env_state,
            next_actor_network_state,
            next_critic_network_state,
            episodic_metrics,
            loss_metrics,
        )

    def learn(self, trial: optuna.Trial | None = None) -> float:
        if "seed" in self.config["experiment"]:
            seed = self.config["experiment"]["seed"]
        else:
            seed = random.randint(0, 1e6)
        rng = jax.random.PRNGKey(seed=seed)

        rng, agent_state_rng = jax.random.split(key=rng, num=2)

        agent_state = self.initialise_agent_state(rng=agent_state_rng)

        rng, *reset_rngs = jax.random.split(key=rng, num=self.ppo_config.num_envs + 1)
        env_state, actor_network_state, critic_network_state = jax.vmap(
            self.reset_env_state_and_networks, in_axes=(0, None)
        )(jnp.array(reset_rngs), agent_state.total_num_timesteps)

        self._initial_env_states = env_state

        training_metrics = {k: 0.0 for k in self.config["log_metrics"]}

        pbar = tqdm(total=self.ppo_config.total_timesteps, desc="Timesteps: ")
        for iteration in range(self.ppo_config.num_iterations):
            rng, iteration_rng = jax.random.split(key=rng, num=2)

            iteration_start_time = time.time()
            (
                agent_state,
                env_state,
                actor_network_state,
                critic_network_state,
                training_metrics,
                loss_metrics,
            ) = self.rollout_and_update(
                agent_state=agent_state,
                env_state=env_state,
                actor_network_state=actor_network_state,
                critic_network_state=critic_network_state,
                rng=iteration_rng,
                episodic_metrics=training_metrics,
            )
            iteration_time = time.time() - iteration_start_time
            SPS = self.ppo_config.num_steps_per_iteration / iteration_time

            wandb_log_data = {
                "losses/loss": loss_metrics.loss.item(),
                "losses/policy_loss": loss_metrics.pg_loss.item(),
                "losses/value_loss": loss_metrics.v_loss.item(),
                "losses/entropy_loss": loss_metrics.entropy_loss.item(),
                "losses/approx_kl": loss_metrics.approx_kl.item(),
                "losses/explained_variance": loss_metrics.explained_var.item(),
                "parameters/learning_rate": agent_state.opt_state[1]
                .hyperparams["learning_rate"]
                .item(),
                "parameters/reward_rescale_coef": get_reward_coef(agent_state).item(),
                "info/time_steps": agent_state.total_num_timesteps,
                "info/SPS": SPS,
            }

            self.steps_since_last_log += self.ppo_config.num_steps_per_iteration
            if self.logging_countdown.tick(
                ticks=self.ppo_config.num_steps_per_iteration
            ):
                for k, v in training_metrics.items():
                    wandb_log_data[f"training/average_{k}"] = (
                        v / self.steps_since_last_log
                    )
                training_metrics = {k: 0.0 for k in self.config["log_metrics"]}

                self.steps_since_last_log = 0

            if self.evaluation_countdown.tick(
                ticks=self.ppo_config.num_steps_per_iteration
            ):
                video = visual_evaluation(
                    num_episodes=4,
                    env=self.env,
                    wandb_run=self.wandb_run,
                    actor=self.actor,
                    agent_state=agent_state,
                    rng=iteration_rng,
                )

                score, evaluation_metrics = evaluate_agent(
                    actor=self.actor,
                    agent_state=agent_state,
                    env=self.env,
                    rng=rng,
                    num_eval_episodes=self.ppo_config.evaluation_num_episodes,
                    reward_shaper=self._reward_shaper,
                    metric_keys=tuple(self.config["log_metrics"]),
                )
                for k, v in evaluation_metrics.items():
                    wandb_log_data[f"evaluation/average_{k}"] = v

                if trial is not None:
                    trial.report(value=score, step=agent_state.total_num_timesteps)

                wandb_log_data["evaluation/video"] = video
                wandb_log_data["evaluation/score"] = score

                if (
                    agent_state.total_num_timesteps > 50_000_000
                    and evaluation_metrics["task_reward"] < 0.1
                ):
                    flush_wandb_log_data(
                        wandb_run=self.wandb_run,
                        log_data=wandb_log_data,
                        step=agent_state.total_num_timesteps,
                    )
                    self.finish()
                    raise optuna.TrialPruned()

            if self.checkpoint_countdown.tick(
                ticks=self.ppo_config.num_steps_per_iteration
            ):
                checkpoint(wandb_run=self.wandb_run, agent_state=agent_state)

            flush_wandb_log_data(
                wandb_run=self.wandb_run,
                log_data=wandb_log_data,
                step=agent_state.total_num_timesteps,
            )
            if trial is not None and trial.should_prune():
                break

            pbar.update(n=self.ppo_config.num_steps_per_iteration)

        pbar.close()

        if trial is not None and trial.should_prune():
            self.finish()
            raise optuna.TrialPruned()

        checkpoint(wandb_run=self.wandb_run, agent_state=agent_state, final=True)

        self.finish()

    def finish(self) -> None:
        self.wandb_run.finish()
        self.env.close()
        jax.clear_caches()
