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
"""Tests for the NEAT optimizer."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from optax import contrib


class NeatTest(parameterized.TestCase):

  def test_conflicting_gradients(self):
    tx = contrib.scale_by_neat(alpha=0.5, beta=0.5)
    state = tx.init(jnp.zeros(2))
    _, state = tx.update(jnp.array([2.0, 0.0]), state)
    updates, state = tx.update(jnp.array([-2.0, 0.0]), state)
    # Previous momentum is [1, 0]. Conflict and projection are both maximal.
    np.testing.assert_allclose(updates, [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(state.conflict, 1.0, atol=1e-6)
    np.testing.assert_allclose(state.correction_ratio, 0.5, atol=1e-6)

  def test_aligned_gradients_have_no_correction(self):
    tx = contrib.scale_by_neat(beta=0.5)
    state = tx.init(jnp.zeros(2))
    _, state = tx.update(jnp.array([2.0, 0.0]), state)
    updates, state = tx.update(jnp.array([2.0, 0.0]), state)
    np.testing.assert_allclose(updates, [1.5, 0.0], atol=1e-6)
    self.assertEqual(state.conflict, 0.0)
    self.assertEqual(state.correction_ratio, 0.0)

  @parameterized.parameters(jnp.float16, jnp.float32, jnp.bfloat16)
  def test_zero_norms_are_finite(self, dtype):
    tx = contrib.scale_by_neat()
    state = tx.init(jnp.zeros(2, dtype))
    for gradient in ([0.0, 0.0], [1.0, -1.0], [0.0, 0.0]):
      updates, state = jax.jit(tx.update)(jnp.asarray(gradient, dtype), state)
      self.assertTrue(jnp.all(jnp.isfinite(updates)))
      self.assertTrue(jnp.isfinite(state.conflict))
      self.assertTrue(jnp.isfinite(state.correction_ratio))

  def test_mixed_dtype_state_is_scan_stable(self):
    params = {
        'low': jnp.zeros(2, jnp.bfloat16),
        'high': jnp.zeros(2, jnp.float32),
    }
    gradients = {
        'low': jnp.array([[1.0, -1.0], [-1.0, 1.0]], jnp.bfloat16),
        'high': jnp.array([[1.0, 1.0], [-1.0, -1.0]], jnp.float32),
    }
    tx = contrib.scale_by_neat()

    def step(state, gradient):
      _, state = tx.update(gradient, state)
      return state, None

    state, _ = jax.lax.scan(step, tx.init(params), gradients)
    self.assertEqual(state.momentum['low'].dtype, jnp.bfloat16)
    self.assertEqual(state.momentum['high'].dtype, jnp.float32)

  def test_float16_correction_does_not_overflow_before_ema(self):
    tx = contrib.scale_by_neat()
    state = tx.init(jnp.zeros(2, jnp.float16))
    _, state = tx.update(jnp.array([10.0, 100.0], jnp.float16), state)
    updates, state = tx.update(
        jnp.array([65504.0, -65504.0], jnp.float16), state
    )
    self.assertTrue(jnp.all(jnp.isfinite(updates)))
    self.assertEqual(state.momentum.dtype, jnp.float16)

  def test_large_gradient_with_zero_opponent(self):
    tx = contrib.scale_by_neat()
    state = tx.init(jnp.zeros(1))
    updates, state = tx.update(jnp.array([1e20]), state)
    np.testing.assert_allclose(updates, [1e19], rtol=1e-6)
    self.assertEqual(state.conflict, 0.0)
    self.assertEqual(state.correction_ratio, 0.0)

  def test_overflowing_norm_with_zero_opponent(self):
    tx = contrib.scale_by_neat()
    state = tx.init(jnp.zeros(2))
    updates, state = tx.update(jnp.array([3e38, 3e38]), state)
    np.testing.assert_allclose(updates, [3e37, 3e37], rtol=1e-6)
    self.assertEqual(state.conflict, 0.0)

  def test_ema_weights_large_gradient_before_addition(self):
    tx = contrib.scale_by_neat()
    state = tx.init(jnp.zeros(1))
    _, state = tx.update(jnp.array([10.0]), state)
    updates, state = tx.update(jnp.array([-3e38]), state)
    np.testing.assert_allclose(updates, [-2.25e37], rtol=1e-6)

  def test_overflowing_gradient_norm_still_corrects(self):
    tx = contrib.scale_by_neat()
    state = tx.init(jnp.zeros(2))
    _, state = tx.update(jnp.array([10.0, 10.0]), state)
    updates, state = tx.update(jnp.array([-3e38, -3e38]), state)
    np.testing.assert_allclose(updates, [-2.25e37, -2.25e37], rtol=1e-6)
    np.testing.assert_allclose(state.conflict, 1.0, atol=1e-6)

  def test_large_correction_magnitude_stays_factored(self):
    tx = contrib.scale_by_neat(alpha=1.5, nce_clip_ratio=1.5)
    state = tx.init(jnp.zeros(2))
    _, state = tx.update(jnp.array([10.0, 10.0]), state)
    updates, state = tx.update(jnp.array([-2e38, -2e38]), state)
    np.testing.assert_allclose(updates, [1e37, 1e37], rtol=1e-6)

  def test_correction_is_clipped(self):
    tx = contrib.scale_by_neat(alpha=2.0, beta=0.5, nce_clip_ratio=0.25)
    state = tx.init(jnp.zeros(2))
    _, state = tx.update(jnp.array([2.0, 0.0]), state)
    _, state = tx.update(jnp.array([-2.0, 0.0]), state)
    np.testing.assert_allclose(state.correction_ratio, 0.25, atol=1e-6)

  def test_pytree_and_jit(self):
    params = {'a': jnp.zeros(2), 'b': jnp.zeros((2, 2))}
    gradient = {'a': jnp.array([1.0, -1.0]), 'b': jnp.ones((2, 2))}
    tx = contrib.neat(learning_rate=0.1)
    state = tx.init(params)
    updates, state = jax.jit(tx.update)(gradient, state, params)
    self.assertEqual(jax.tree.structure(updates), jax.tree.structure(params))
    self.assertTrue(
        all(jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(updates))
    )

  def test_alpha_zero_matches_ema_momentum(self):
    tx = contrib.scale_by_neat(alpha=0.0, beta=0.5)
    state = tx.init(jnp.zeros(2))
    for gradient, expected in [
        ([2.0, 0.0], [1.0, 0.0]),
        ([-2.0, 0.0], [-0.5, 0.0]),
    ]:
      updates, state = tx.update(jnp.asarray(gradient), state)
      np.testing.assert_allclose(updates, expected, atol=1e-6)


if __name__ == '__main__':
  absltest.main()
