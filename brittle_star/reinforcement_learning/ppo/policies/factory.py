from typing import Any, Dict, Tuple

from moojoco.environment.mjx_env import MJXEnv

from brittle_star.reinforcement_learning.ppo.networks import Actor, Critic
from brittle_star.reinforcement_learning.ppo.policies.decentralized_spatial import (
    create_decentralized_spatial_actor_and_critic,
)


def create_actor_and_critic(
    config: Dict[str, Any], env: MJXEnv
) -> Tuple[Actor, Critic]:
    if config["controller"]["type"] == "decentralized_spatial":
        return create_decentralized_spatial_actor_and_critic(
            config=config, action_space=env.action_space
        )
    else:
        raise AssertionError(
            f"Unknown controller type in config: {config['controller']['type']}"
        )
