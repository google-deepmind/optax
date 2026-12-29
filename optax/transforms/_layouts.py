# Copyright 2019 DeepMind Technologies Limited. All Rights Reserved.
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
"""Wrappers changing the layouts of the tensors that transforms operate on."""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from optax._src import base


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=['inner_state'],
    meta_fields=['groups'],
)
class _DtypeState(NamedTuple):
  """Keep the parameter layout static, even if gradients have wider dtypes."""

  inner_state: base.OptState
  groups: tuple[tuple[int, ...], ...]


def flatten(
    inner: base.GradientTransformation,
    *,
    by_dtype: bool = False,
) -> base.GradientTransformationExtraArgs:
  """Flattens parameters and gradients for init and update of inner transform.

  This can reduce the overhead of performing many calculations on lots of small
  variables, at the cost of slightly increased memory usage.

  Args:
    inner: Inner transformation to flatten inputs for.
    by_dtype: By default, a single vector promotes all leaves to a common
      dtype. If True, pass a tuple of vectors to ``inner``, one per parameter
      dtype at initialization. This avoids widening low-precision parameters
      and their optimizer state just because another parameter is float32.
      The transform still runs once, so global operations such as gradient
      clipping see all groups. Updates are grouped like the parameters and
      retain the output dtype chosen by ``inner`` for each group.

  Returns:
    New :class:`optax.GradientTransformationExtraArgs`
  """

  inner = base.with_extra_args_support(inner)

  def _flatten(params):
    """Flattens and concatenates all tensors in params to a single vector."""
    params, _ = jax.tree.flatten(params)
    if not params:
      return jnp.zeros((0,))
    return jnp.concatenate([jnp.reshape(param, [-1]) for param in params])

  def _unflatten(updates, flat):
    """Extracts tensors from flat, using the structure and shapes of params."""
    updates_flat, treedef = jax.tree.flatten(updates)
    if not updates_flat:
      return updates
    offsets = []
    for update in updates_flat:
      size = np.size(update)
      if offsets:
        offsets.append(size + offsets[-1])
      else:
        offsets.append(size)
    del offsets[-1]
    flat_split = jnp.split(flat, offsets)
    reshaped = [
        jnp.reshape(flat_update, update.shape)
        for flat_update, update in zip(flat_split, updates_flat)
    ]
    return jax.tree.unflatten(treedef, reshaped)

  def _group(tree, groups):
    leaves = jax.tree.leaves(tree)
    if len(leaves) != sum(map(len, groups)):
      raise ValueError(
          'Expected the same number of leaves as at initialization.'
      )
    return tuple([jnp.asarray(leaves[i]) for i in group] for group in groups)

  def init_fn(params):
    if by_dtype:
      indices = {}
      for i, param in enumerate(jax.tree.leaves(params)):
        indices.setdefault(jnp.result_type(param), []).append(i)
      # Keep one empty vector for fully masked trees, as in the default path.
      groups = tuple(map(tuple, indices.values())) or ((),)
      flat = tuple(map(_flatten, _group(params, groups)))
      return _DtypeState(inner.init(flat), groups)
    flat = _flatten(params)
    return inner.init(flat)

  def update_fn(updates, state, params=None, **extra_args):
    if by_dtype:
      groups = state.groups
      grouped = _group(updates, groups)
      if params is not None:
        params = tuple(map(_flatten, _group(params, groups)))
      flat, inner_state = inner.update(
          tuple(map(_flatten, grouped)), state.inner_state, params, **extra_args
      )
      leaves, treedef = jax.tree.flatten(updates)
      vectors = jax.tree.leaves(flat)
      for indices, group, vector in zip(groups, grouped, vectors, strict=True):
        for i, value in zip(indices, _unflatten(group, vector), strict=True):
          leaves[i] = value
      return treedef.unflatten(leaves), _DtypeState(inner_state, groups)
    if params is not None:
      params = _flatten(params)
    updates_flat, state = inner.update(
        _flatten(updates), state, params, **extra_args
    )
    updates = _unflatten(updates, updates_flat)
    return updates, state

  return base.GradientTransformationExtraArgs(init_fn, update_fn)
