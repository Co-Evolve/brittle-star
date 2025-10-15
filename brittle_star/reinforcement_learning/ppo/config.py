from dataclasses import dataclass
from typing import Dict


@dataclass
class PPOConfig:
    total_timesteps: int = 10_000_000
    """total timesteps of the experiments"""
    learning_rate: float = 2.5e-4
    """the learning rate of the optimizer"""
    end_learning_rate: float = 2.5e-5
    num_envs: int = 8
    """the number of parallel simulation environments"""
    rollout_length: int = 0
    """number of environment steps per rollout (computed at runtime)"""
    sequence_length: int = 25
    """the number of steps per TBTT chunk"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 4
    """the number of mini-batches"""
    update_epochs: int = 4
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.1
    """the surrogate clipping coefficient"""
    clip_vloss: bool = False
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.01
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float = None
    """the target KL divergence threshold"""
    checkpoint_frequency: int = -1
    """frequency in global steps at which to take a checkpoint"""
    log_frequency: int = -1
    """frequency in global steps at which to log metrics"""
    evaluation_frequency: int = -1
    """frequency in global steps at which to do a visual evaluation"""
    evaluation_num_episodes: int = 1
    """number of episodes per evaluation"""
    visual_evaluations: bool = True
    """whether to apply normalization to rewards"""
    reward_normalisation: bool = False

    num_sequences_per_rollout: int = 0
    """the number of sequences per rollout (computed at runtime)"""
    batch_size: int = 0
    """the batch size (computed at runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed at runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed at runtime)"""
    num_steps_per_iteration: int = 0
    """number of environment steps per iteration (computed at runtime)"""


def initialise_ppo_config(config: Dict) -> PPOConfig:
    ppo_config = PPOConfig(**config["ppo"])

    assert ppo_config.rollout_length % ppo_config.sequence_length == 0, (
        f"The number of steps per rollout ({ppo_config.rollout_length}) should be a multiple of "
        f"the number of steps per sequence ({ppo_config.sequence_length})."
    )

    ppo_config.num_sequences_per_rollout = int(
        ppo_config.rollout_length // ppo_config.sequence_length
    )

    ppo_config.batch_size = ppo_config.num_envs * ppo_config.num_sequences_per_rollout

    assert ppo_config.batch_size % ppo_config.num_minibatches == 0, (
        f"The batch_size ({ppo_config.batch_size}) should be a multiple of the number of "
        f"mini-batches ({ppo_config.num_minibatches})."
    )

    ppo_config.minibatch_size = int(ppo_config.batch_size // ppo_config.num_minibatches)

    ppo_config.num_steps_per_iteration = int(
        ppo_config.num_envs * ppo_config.rollout_length
    )
    ppo_config.num_iterations = (
        ppo_config.total_timesteps // ppo_config.num_steps_per_iteration
    )

    return ppo_config
