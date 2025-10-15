import pickle
from pathlib import Path

import jax
import numpy as np
import yaml
from tqdm import tqdm

from brittle_star.analysis.data import RunData
from brittle_star.analysis.neural.embedding import umato_embedding
from brittle_star.analysis.neural.plots import plot_2d_umato
from brittle_star.environment.environment import create_environment
from brittle_star.reinforcement_learning.ppo.policies.factory import (
    create_actor_and_critic,
)

import plotly.graph_objects as go


def simulate_and_plot_constant_drive_umato_embedding(
    data: RunData, observations: jax.Array
) -> go.Figure:
    NUM_STEPS = 250
    NUM_PLOT_STEPS = 50

    run_path = Path(data.meta_data["path"])

    with open(run_path / "checkpoint.pkl", "rb") as f:
        checkpoint = pickle.load(f)

    with open(run_path / "config.yaml", "r") as f:
        config = yaml.safe_load(f)

    env = create_environment(config=config)

    rng = jax.random.PRNGKey(seed=42)

    actor_params = checkpoint["actor_params"]
    actor, _ = create_actor_and_critic(config=config, env=env)
    actor_get_action_fn = jax.jit(actor.get_action)

    ganglion_states = []
    actor_state = actor.reset()
    for i in range(NUM_STEPS):
        rng, action_rng = jax.random.split(key=rng, num=2)
        action, _, actor_state = actor_get_action_fn(
            action_rng,
            actor_params,
            observations,
            actor_state,
            True,
        )
        ganglion_states.append(np.array(actor_state.ganglion_states))

    ganglion_states = np.array(ganglion_states)
    embedding = umato_embedding(ganglion_states=ganglion_states).reshape((-1, 5, 2))
    embedding = embedding[-NUM_PLOT_STEPS:]
    fig = plot_2d_umato(embedding=embedding, lines=True)

    return fig
