import chex
import jax
import jax.numpy as jnp


def world_coords_to_map_coords(
    world_coords: chex.Array, world_size: chex.Array, map_size: chex.Array
) -> jax.Array:
    coords = (world_coords + world_size) / (2 * world_size)
    coords = coords.at[1].set(1 - coords[1])
    coords = coords[::-1]

    map_coords = jnp.clip(jnp.round(coords * map_size), 0, map_size).astype(int)

    return map_coords


def map_coords_to_world_coords(
    map_coords: chex.Array, world_size: chex.Array, map_size: chex.Array
) -> chex.Array:
    coords = map_coords / map_size  # Normalize to [0,1]
    coords = coords[::-1]  # Switch from [row, col] to [x, y]
    coords = coords.at[1].set(1 - coords[1])  # Flip y-axis
    world_coords = coords * (2 * world_size) - world_size
    return world_coords
