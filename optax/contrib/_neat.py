# Copyright 2026 DeepMind Technologies Limited. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""NEAT conflict-aware gradient transformation."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from optax import tree
from optax._src import base
from optax._src import combine
from optax._src import transform


class ScaleByNeatState(NamedTuple):
  """Momentum and correction diagnostics for NEAT."""

  momentum: base.Updates
  conflict: jax.Array
  correction_ratio: jax.Array


def _tree_unit_and_norm_scale(
    values: base.Updates,
) -> tuple[base.Updates, jax.Array, jax.Array]:
  """Return a unit tree and separate factors of its L2 norm."""
  leaves = jax.tree.leaves(values)
  if not leaves:
    return values, jnp.asarray(1.0), jnp.asarray(0.0)
  largest = jnp.max(
      jnp.stack([jnp.max(jnp.abs(leaf), initial=0) for leaf in leaves])
  )
  scale = jnp.where(largest == 0, 1, largest)
  scaled = jax.tree.map(lambda leaf: leaf / scale, values)
  scaled_norm = tree.norm(scaled)
  unit = jax.tree.map(
      lambda leaf: leaf / jnp.where(scaled_norm == 0, 1, scaled_norm), scaled
  )
  return unit, scale, scaled_norm


def scale_by_neat(
    alpha: float = 0.25,
    beta: float = 0.9,
    eps: float = 1e-8,
    nce_clip_ratio: float = 1.0,
) -> base.GradientTransformation:
  r"""Apply NEAT's momentum-opposed gradient correction.

  The opponent is the previous momentum. For gradient :math:`g` and opponent
  :math:`o`, the correction is :math:`-\alpha\max(0,-\cos(g,o))\,
  \operatorname{proj}_o(g)`. Its norm is capped at ``nce_clip_ratio`` times
  the gradient norm. The corrected gradient is accumulated with EMA momentum.
  With zero opponent or non-conflicting gradients, no correction is applied.

  Args:
    alpha: Strength of the conflict correction.
    beta: Decay rate of the momentum EMA.
    eps: Positive constant guarding zero norms and projections.
    nce_clip_ratio: Maximum correction norm relative to the gradient norm.

  Returns:
    A gradient transformation whose updates are the new momentum. Its state
    exposes the latest conflict cosine and correction-to-gradient norm ratio.

  References:
    `NEAT conflict-aware gradient transformation
    <https://github.com/google-deepmind/optax/issues/1770>`_.
  """

  def init_fn(params):
    return ScaleByNeatState(
        momentum=tree.zeros_like(params),
        conflict=jnp.zeros([], jnp.float32),
        correction_ratio=jnp.zeros([], jnp.float32),
    )

  def update_fn(updates, state, params=None):
    del params
    work_dtype = jnp.result_type(
        tree.dtype(updates, mixed_dtype_handler='promote'), jnp.float32
    )
    gradient = tree.cast(updates, work_dtype)
    opponent = tree.cast(state.momentum, work_dtype)
    gradient_unit, gradient_scale, gradient_scaled_norm = (
        _tree_unit_and_norm_scale(gradient)
    )
    opponent_unit, opponent_scale, opponent_scaled_norm = (
        _tree_unit_and_norm_scale(opponent)
    )
    alignment = tree.vdot(opponent_unit, gradient_unit)
    conflict = jnp.maximum(-jnp.real(alignment), 0)
    opponent_norm = opponent_scale * opponent_scaled_norm
    projection_factor = 1 / (1 + eps / (opponent_norm**2))
    correction_factor = -alpha * conflict * alignment * projection_factor
    clip_scale = jnp.minimum(
        1.0,
        nce_clip_ratio
        / jnp.maximum(jnp.abs(correction_factor), jnp.finfo(jnp.float32).tiny),
    )
    correction_factor = correction_factor * clip_scale
    weighted_correction = jax.tree.map(
        lambda leaf: gradient_scale
        * ((1 - beta) * correction_factor * gradient_scaled_norm * leaf),
        opponent_unit,
    )
    momentum = jax.tree.map(
        lambda m, g, c: beta * m + (1 - beta) * g + c,
        opponent,
        gradient,
        weighted_correction,
    )
    momentum = tree.cast_like(momentum, state.momentum)
    conflict = jnp.asarray(conflict, dtype=state.conflict.dtype)
    correction_ratio = jnp.asarray(
        jnp.abs(correction_factor),
        dtype=state.correction_ratio.dtype,
    )
    return momentum, ScaleByNeatState(momentum, conflict, correction_ratio)

  return base.GradientTransformation(init_fn, update_fn)


def neat(
    learning_rate: base.ScalarOrSchedule,
    alpha: float = 0.25,
    beta: float = 0.9,
    eps: float = 1e-8,
    nce_clip_ratio: float = 1.0,
) -> base.GradientTransformation:
  """NEAT optimizer with conflict-aware EMA momentum.

  Examples:
    >>> import jax.numpy as jnp
    >>> import optax
    >>> params = jnp.array([1., -1.])
    >>> optimizer = optax.contrib.neat(learning_rate=0.1)
    >>> state = optimizer.init(params)
    >>> updates, state = optimizer.update(jnp.array([1., -1.]), state)
    >>> jnp.all(jnp.isfinite(optax.apply_updates(params, updates)))
    Array(True, dtype=bool)

  Args:
    learning_rate: Fixed learning rate or schedule.
    alpha: Strength of the conflict correction.
    beta: Decay rate of the momentum EMA.
    eps: Positive constant guarding zero norms and projections.
    nce_clip_ratio: Maximum correction norm relative to the gradient norm.

  Returns:
    A :class:`optax.GradientTransformation` object.
  """
  return combine.chain(
      scale_by_neat(alpha, beta, eps, nce_clip_ratio),
      transform.scale_by_learning_rate(learning_rate),
  )
