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
"""Aggregated Momentum (AggMo) optimizer."""

from typing import NamedTuple, Sequence

import jax

from optax import tree
from optax._src import base
from optax._src import combine
from optax._src import transform


class ScaleByAggMoState(NamedTuple):
  """State for the AggMo transform: one velocity buffer per damping rate."""

  velocities: tuple[base.Updates, ...]


def scale_by_aggmo(
    betas: Sequence[float] = (0.0, 0.9, 0.99),
) -> base.GradientTransformation:
  r"""Aggregate several momentum velocities with different damping rates.

  AggMo maintains one velocity vector per damping coefficient
  :math:`\beta^{(i)}` and uses their average as the update. In the notation
  of Lucas et al. (2019), each velocity follows
  :math:`v^{(i)}_t = \beta^{(i)} v^{(i)}_{t-1} - g_t` and the parameters are
  updated with the mean velocity :math:`\frac{1}{K}\sum_i v^{(i)}_t`. This
  implementation stores the negated velocities (traces)
  :math:`\mu^{(i)}_t = \beta^{(i)} \mu^{(i)}_{t-1} + g_t`, exactly as in
  :func:`optax.trace`, and returns their mean, so chaining with
  :func:`optax.scale_by_learning_rate` reproduces the paper's update.

  Small damping coefficients react quickly to changes in the gradient while
  large ones build up velocity along low-curvature directions; averaging
  them passively dampens the oscillations that any single aggressive
  coefficient would produce. With a single coefficient, ``betas=(beta,)``,
  the transform reduces exactly to classical momentum, and ``betas=(0.0,)``
  reduces to (unscaled) gradient descent.

  Args:
    betas: The damping coefficients, one velocity buffer per coefficient.
      Each coefficient must lie in ``[0, 1)``. The paper's default set
      ``(0.0, 0.9, 0.99)`` is used by default.

  Returns:
    A :class:`optax.GradientTransformation` object.

  References:
    Lucas et al, `Aggregated Momentum: Stability Through Passive Damping
    <https://arxiv.org/abs/1804.00325>`_, 2019.
  """
  betas = tuple(float(beta) for beta in betas)
  if not betas:
    raise ValueError('`betas` must contain at least one damping coefficient.')
  for beta in betas:
    if not 0.0 <= beta < 1.0:
      raise ValueError(
          f'Each damping coefficient must lie in [0, 1), got {beta}.'
      )

  def init_fn(params):
    return ScaleByAggMoState(
        velocities=tuple(tree.zeros_like(params) for _ in betas)
    )

  def update_fn(updates, state, params=None):
    del params
    velocities = tuple(
        jax.tree.map(lambda v, g, beta=beta: beta * v + g, velocity, updates)
        for beta, velocity in zip(betas, state.velocities)
    )
    new_updates = jax.tree.map(lambda *vs: sum(vs) / len(vs), *velocities)
    return new_updates, ScaleByAggMoState(velocities=velocities)

  return base.GradientTransformation(init_fn, update_fn)


def aggmo(
    learning_rate: base.ScalarOrSchedule,
    betas: Sequence[float] = (0.0, 0.9, 0.99),
) -> base.GradientTransformation:
  """AggMo optimizer: SGD with aggregated momentum velocities.

  Examples:
    >>> import jax.numpy as jnp
    >>> import optax
    >>> params = jnp.array([1., -1.])
    >>> optimizer = optax.contrib.aggmo(learning_rate=0.1)
    >>> state = optimizer.init(params)
    >>> updates, state = optimizer.update(jnp.array([1., -1.]), state)
    >>> jnp.all(jnp.isfinite(optax.apply_updates(params, updates)))
    Array(True, dtype=bool)

  Args:
    learning_rate: A global scaling factor, either fixed or evolving along
      iterations with a scheduler.
    betas: The damping coefficients passed to :func:`scale_by_aggmo`.

  Returns:
    The corresponding :class:`optax.GradientTransformation`.

  References:
    Lucas et al, `Aggregated Momentum: Stability Through Passive Damping
    <https://arxiv.org/abs/1804.00325>`_, 2019.
  """
  return combine.chain(
      scale_by_aggmo(betas),
      transform.scale_by_learning_rate(learning_rate),
  )
