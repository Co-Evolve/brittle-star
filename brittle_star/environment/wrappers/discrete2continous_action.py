from typing import Sequence, Tuple

import chex
import jax
import jax.numpy as jnp
from moojoco.environment.base import BaseEnvState, BaseEnvironment, SpaceType
from moojoco.environment.mjx_spaces import Space, _short_repr
from moojoco.environment.wrapper import TransformActionEnvWrapper

from brittle_star.environment.wrappers.utils import clip_and_rescale


class MultiDiscrete(Space):
    """
    Minimal jittable class for MultiDiscrete gymnax spaces.
    """

    def __init__(self, num_categories_per_dim: Sequence[int]) -> None:
        self.num_categories_per_dim = num_categories_per_dim
        self.shape = jnp.array(num_categories_per_dim).shape
        self.dtype = jnp.int32

    def sample(self, rng: chex.PRNGKey) -> chex.Array:
        """Sample random action uniformly from set of categorical choices."""
        return jax.random.randint(
            rng,
            shape=self.shape,
            minval=jnp.zeros(self.shape),
            maxval=self.num_categories_per_dim,
        ).astype(self.dtype)

    def __repr__(self) -> str:
        """A string representation of this space.

        The representation will include bounds, shape and dtype.
        
        Returns:
            A representation of the space
        """
        return f"MultiDiscrete({(_short_repr(self.num_categories_per_dim))}, {self.shape}, {self.dtype})"


class Discrete2ContinuousActionEnvWrapper(TransformActionEnvWrapper):
    def __init__(self, env: BaseEnvironment, num_bins: int) -> None:
        super().__init__(env)
        self._action_space: SpaceType | None = None
        self._num_bins = num_bins

    @property
    def action_space(self) -> SpaceType:
        if self._action_space is None:
            self._action_space = MultiDiscrete(
                num_categories_per_dim=self._num_bins
                * jnp.ones(self._env.action_space.shape)
            )
        return self._action_space

    def _transform_action(
        self, action: chex.Array, state: BaseEnvState
    ) -> Tuple[chex.Array, BaseEnvState]:

        continuous_actions = jnp.linspace(
            self._env.action_space.low,
            self._env.action_space.high,
            self._num_bins,
        )
        indices_expanded = action[None, ...]

        action = jnp.take_along_axis(
            continuous_actions, indices_expanded, axis=0
        ).squeeze(axis=0)

        return action, state
