import jax
import jax.numpy as jnp


def get_statistics(
        name: str,
        values: jax.Array
        ) -> dict:
    return {
            f"{name}_max": jnp.max(values), f"{name}_min": jnp.min(values), f"{name}_mean": jnp.mean(values),
            f"{name}_std": jnp.std(values)}
