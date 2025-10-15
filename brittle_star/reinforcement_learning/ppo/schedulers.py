import jax.numpy as jnp
import matplotlib.pyplot as plt

from brittle_star.reinforcement_learning.ppo.config import (
    PPOConfig,
    initialise_ppo_config,
)
from brittle_star.utils.config import parse_config


def lr_linear_schedule(config: PPOConfig, count: int) -> float:
    total_num_updates = (
        config.num_iterations * config.update_epochs * config.num_minibatches
    )
    frac = 1.0 - (count / total_num_updates)
    return jnp.clip(
        config.learning_rate * frac,
        min=config.end_learning_rate,
        max=config.learning_rate,
    )


def cosine_lr(config: PPOConfig, count: int):
    total_num_updates = (
        config.num_iterations * config.update_epochs * config.num_minibatches
    )
    progress = count / total_num_updates

    lr_min = config.end_learning_rate
    lr_max = config.learning_rate

    return lr_min + 0.5 * (lr_max - lr_min) * (1 + jnp.cos(jnp.pi * progress))


def ent_linear_schedule(config: PPOConfig, count: int) -> float:
    total_num_updates = (
        config.num_iterations
        * config.num_rollouts_per_env_reset
        * config.update_epochs
        * config.num_minibatches
    )
    frac = 1.0 - (count / total_num_updates)

    return jnp.clip(
        config.ent_coef * frac, min=config.end_ent_coef, max=config.ent_coef
    )


if __name__ == "__main__":
    config = parse_config(
        "/Users/driesmarzougui/phd/experiments/brittle-star/brittle_star/configs/ppo/early_termination.yaml"
    )
    ppo_config = initialise_ppo_config(config=config)

    x = jnp.arange(
        0,
        ppo_config.num_iterations
        * ppo_config.update_epochs
        * ppo_config.num_minibatches,
    )
    y = cosine_lr(config=ppo_config, count=x)

    plt.plot(x, y)
    plt.show()
    plt.close()
