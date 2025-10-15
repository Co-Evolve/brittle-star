import argparse

from brittle_star.reinforcement_learning.ppo.ppo import RecurrentPPO
from brittle_star.utils.config import parse_config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RL training")
    parser.add_argument(
        "--config-path",
        type=str,
        help="The path to the yaml configuration file.",
        required=True,
    )
    args = parser.parse_args()

    config = parse_config(path=args.config_path)

    if "ppo" in config:
        ppo = RecurrentPPO(config=config)
        ppo.learn()
