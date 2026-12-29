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
"""Tests for methods in `optax.transforms._layouts.py`."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from optax._src import alias
from optax._src import test_utils
from optax._src import update
from optax.schedules import _schedule
from optax.transforms import _clipping
from optax.transforms import _combining
from optax.transforms import _layouts
from optax.transforms import _masking


class LayoutsTest(parameterized.TestCase):

  @parameterized.parameters(False, True)
  def test_flatten_by_dtype_adamw(self, use_jit):
    params = (
        jnp.array([1.0, -2.0], jnp.bfloat16),
        {'bias': jnp.array(3.0, jnp.float32)},
        jnp.array([[4.0], [5.0]], jnp.bfloat16),
    )
    inner = alias.adamw(0.01)
    tx = _layouts.flatten(inner, by_dtype=True)
    init_fn = jax.jit(tx.init) if use_jit else tx.init
    update_fn = jax.jit(tx.update) if use_jit else tx.update
    state = init_fn(params)
    reference = inner.init(params)

    def state_bytes(s):
      return sum(x.nbytes for x in jax.tree.leaves(s))

    promoted = _layouts.flatten(inner).init(params)
    self.assertGreater(state_bytes(promoted), state_bytes(reference))
    self.assertEqual(state_bytes(state), state_bytes(reference))
    self.assertEqual([m.shape for m in state.inner_state[0].mu], [(4,), (1,)])
    for _ in range(3):
      grads = jax.tree.map(jnp.sin, params)
      actual, state = update_fn(grads, state, params)
      expected, reference = inner.update(grads, reference, params)
      test_utils.assert_trees_all_equal_dtypes(actual, expected)
      test_utils.assert_trees_all_close(actual, expected, rtol=1e-5)
      self.assertEqual(state_bytes(state), state_bytes(reference))
      params = update.apply_updates(params, actual)

  def test_flatten_by_dtype_clips_once_across_groups(self):
    grads = (jnp.array([3.0], jnp.bfloat16), jnp.array(4.0, jnp.float32))
    inner = _clipping.clip_by_global_norm(1.0)
    tx = _layouts.flatten(inner, by_dtype=True)
    actual, _ = jax.jit(tx.update)(grads, tx.init(grads))
    expected, _ = inner.update(grads, inner.init(grads))
    test_utils.assert_trees_all_equal(actual, expected)

  def test_flatten_by_dtype_uses_initial_layout_for_wider_gradients(self):
    params = (jnp.zeros(2, jnp.bfloat16), jnp.zeros(1, jnp.float32))
    grads = (jnp.array([1.0, -2.0]), jnp.array([3.0]))
    inner = alias.sgd(0.1, momentum=0.9)
    tx = _layouts.flatten(inner, by_dtype=True)
    actual, _ = jax.jit(tx.update)(grads, tx.init(params))
    expected, _ = inner.update(grads, inner.init(params))
    test_utils.assert_trees_all_equal(actual, expected)

  def test_flatten_by_dtype_rejects_extra_leaves(self):
    tx = _layouts.flatten(alias.sgd(0.1), by_dtype=True)
    state = tx.init([jnp.ones(2)])
    with self.assertRaisesRegex(ValueError, 'same number of leaves'):
      tx.update([jnp.ones(2), jnp.ones(1)], state)

  def test_flatten(self):
    def init_params():
      return (jnp.array(2.0), jnp.array([1.0, 2.0]), jnp.array([3.0, 4.0]))

    per_step_updates = (
        jnp.array(1.0),
        jnp.array([500.0, 5.0]),
        jnp.array([300.0, 3.0]),
    )

    # First calculate new params without flattening
    optax_sgd_params = init_params()
    sgd = alias.sgd(1e-2, 0.0)
    state_sgd = sgd.init(optax_sgd_params)
    updates_sgd, _ = sgd.update(per_step_updates, state_sgd)
    sgd_params_no_flatten = update.apply_updates(optax_sgd_params, updates_sgd)

    # And now calculate new params with flattening
    optax_sgd_params = init_params()
    sgd = _layouts.flatten(sgd)

    state_sgd = sgd.init(optax_sgd_params)
    updates_sgd, _ = sgd.update(per_step_updates, state_sgd)
    sgd_params_flatten = update.apply_updates(optax_sgd_params, updates_sgd)

    # Test that both give the same result
    test_utils.assert_trees_all_close(
        sgd_params_no_flatten, sgd_params_flatten, atol=1e-7, rtol=1e-7
    )

  @parameterized.product(
      params=({}, [], (None, {}), {'w': _masking.MaskedNode()}),
      use_jit=(False, True),
      by_dtype=(False, True),
  )
  def test_flatten_empty_tree(self, params, use_jit, by_dtype):
    inner = alias.sgd(_schedule.linear_schedule(0.1, 0.0, 4), momentum=0.9)
    tx = _layouts.flatten(inner, by_dtype=by_dtype)
    init_fn = jax.jit(tx.init) if use_jit else tx.init
    update_fn = jax.jit(tx.update) if use_jit else tx.update
    state = init_fn(params)
    flat_updates = jnp.zeros((0,))
    if by_dtype:
      flat_updates = (flat_updates,)
    expected_state = inner.init(flat_updates)

    for _ in range(3):
      updates, state = update_fn(params, state, params)
      _, expected_state = inner.update(flat_updates, expected_state)
      self.assertEqual(jax.tree.structure(updates), jax.tree.structure(params))
      self.assertEmpty(jax.tree.leaves(updates))
      test_utils.assert_trees_all_equal(
          state.inner_state if by_dtype else state, expected_state
      )

  @parameterized.product(
      mask=({'w': False, 'b': False}, {'w': True, 'b': False}, True),
      use_jit=(False, True),
  )
  def test_flatten_masked(self, mask, use_jit):
    params = {'w': jnp.array([1.0, 2.0]), 'b': jnp.array(3.0)}
    grads = jax.tree.map(jnp.ones_like, params)
    inner = alias.sgd(_schedule.linear_schedule(0.1, 0.0, 4), momentum=0.9)
    tx = _masking.masked(_layouts.flatten(inner), mask)
    reference = _masking.masked(inner, mask)
    init_fn = jax.jit(tx.init) if use_jit else tx.init
    update_fn = jax.jit(tx.update) if use_jit else tx.update
    state = init_fn(params)
    reference_state = reference.init(params)

    for _ in range(3):
      updates, state = update_fn(grads, state)
      expected, reference_state = reference.update(grads, reference_state)
      test_utils.assert_trees_all_close(updates, expected)

  @parameterized.parameters(False, True)
  def test_flatten_unused_partition(self, use_jit):
    params = {'w': jnp.array([1.0, 2.0])}
    grads = {'w': jnp.array([2.0, -1.0])}
    active = alias.sgd(0.1, momentum=0.9)
    tx = _combining.partition(
        {'active': active, 'unused': _layouts.flatten(alias.adam(0.01))},
        {'w': 'active'},
    )
    init_fn = jax.jit(tx.init) if use_jit else tx.init
    update_fn = jax.jit(tx.update) if use_jit else tx.update
    state = init_fn(params)
    reference_state = active.init(params)

    for _ in range(3):
      updates, state = update_fn(grads, state, params)
      expected, reference_state = active.update(grads, reference_state, params)
      test_utils.assert_trees_all_close(updates, expected)


if __name__ == '__main__':
  absltest.main()
