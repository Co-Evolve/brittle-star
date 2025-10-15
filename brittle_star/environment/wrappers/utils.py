import jax
import jax.numpy as jnp


def clip_and_rescale(
    values: jax.Array,
    original_low: jax.Array,
    original_high: jax.Array,
    new_low: jax.Array,
    new_high: jax.Array,
) -> jax.Array:
    clipped = jnp.clip(values, original_low, original_high)
    # Normalizing to 0-1
    normalized = (clipped - original_low) / (original_high - original_low)

    # Scaling to new range
    scaled = normalized * (new_high - new_low) + new_low

    return scaled


def linear_schedule(
    timestep: int,
    target_weight: float,
    timestep_limit: int,
) -> float:
    progress = jnp.clip(timestep / timestep_limit, 0.0, 1.0)
    return progress * target_weight


def exponential_schedule(
    timestep: int,
    target_weight: float,
    timestep_limit: int,
    timesteps_per_update: int,
    alpha: float,
) -> float:
    current_timestep = jnp.floor(timestep / timesteps_per_update) * timesteps_per_update
    progress = jnp.clip(current_timestep / timestep_limit, 0.0, 1.0)
    return target_weight * (1 - jnp.exp(-alpha * progress))


def sigmoid_schedule(
    timestep: int,
    target_weight: float,
    timestep_limit: int,
    timesteps_per_update: int,
    beta: float,
) -> float:
    current_timestep = jnp.floor(timestep / timesteps_per_update) * timesteps_per_update
    progress = jnp.clip(current_timestep / timestep_limit, 0.0, 1.0)
    return target_weight / (1 + jnp.exp(-beta * (progress - 0.5)))
