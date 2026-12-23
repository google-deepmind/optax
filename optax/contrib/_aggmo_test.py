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
"""Tests for the AggMo optimizer."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from optax import contrib


class AggMoTest(parameterized.TestCase):

  def test_hand_computed_updates(self):
    tx = contrib.scale_by_aggmo(betas=(0.0, 0.5))
    state = tx.init(jnp.zeros(2))
    # Step 1, g = [2, 0]: traces are [2, 0] and [2, 0], mean [2, 0].
    updates, state = tx.update(jnp.array([2.0, 0.0]), state)
    np.testing.assert_allclose(updates, [2.0, 0.0], atol=1e-6)
    # Step 2, g = [2, 0]: traces are [2, 0] and 0.5*[2, 0]+[2, 0] = [3, 0],
    # mean [2.5, 0].
    updates, state = tx.update(jnp.array([2.0, 0.0]), state)
    np.testing.assert_allclose(updates, [2.5, 0.0], atol=1e-6)
    np.testing.assert_allclose(state.velocities[0], [2.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(state.velocities[1], [3.0, 0.0], atol=1e-6)
    # Step 3, g = [0, 0]: traces decay to [0, 0] and [1.5, 0], mean [0.75, 0].
    updates, state = tx.update(jnp.array([0.0, 0.0]), state)
    np.testing.assert_allclose(updates, [0.75, 0.0], atol=1e-6)

  def test_single_beta_matches_classical_momentum(self):
    rng = np.random.RandomState(0)
    grads = [rng.randn(3, 2).astype(np.float32) for _ in range(5)]
    tx = contrib.scale_by_aggmo(betas=(0.9,))
    state = tx.init(jnp.zeros((3, 2)))
    trace = np.zeros((3, 2), dtype=np.float32)
    for grad in grads:
      updates, state = tx.update(jnp.asarray(grad), state)
      trace = 0.9 * trace + grad  # Classical momentum (optax.trace).
      np.testing.assert_allclose(updates, trace, atol=1e-6)

  def test_zero_beta_is_identity(self):
    tx = contrib.scale_by_aggmo(betas=(0.0,))
    state = tx.init(jnp.zeros(2))
    for grad in ([1.0, -2.0], [3.5, 0.25]):
      updates, state = tx.update(jnp.array(grad), state)
      np.testing.assert_allclose(updates, grad, atol=1e-6)

  def test_one_velocity_per_beta(self):
    tx = contrib.scale_by_aggmo(betas=(0.0, 0.9, 0.99, 0.999))
    state = tx.init({'a': jnp.zeros(2), 'b': jnp.zeros((2, 2))})
    self.assertLen(state.velocities, 4)
    for velocity in state.velocities:
      self.assertEqual(
          jax.tree.structure(velocity), jax.tree.structure({'a': 0, 'b': 0})
      )

  def test_zero_gradients_are_finite(self):
    tx = contrib.scale_by_aggmo()
    state = tx.init(jnp.zeros(2))
    for _ in range(3):
      updates, state = jax.jit(tx.update)(jnp.zeros(2), state)
      self.assertTrue(jnp.all(jnp.isfinite(updates)))
      np.testing.assert_allclose(updates, [0.0, 0.0], atol=1e-6)

  def test_pytree_and_jit(self):
    params = {'a': jnp.zeros(2), 'b': jnp.zeros((2, 2))}
    gradient = {'a': jnp.array([1.0, -1.0]), 'b': jnp.ones((2, 2))}
    tx = contrib.aggmo(learning_rate=0.1)
    state = tx.init(params)
    updates, state = jax.jit(tx.update)(gradient, state, params)
    self.assertEqual(jax.tree.structure(updates), jax.tree.structure(params))
    self.assertTrue(
        all(jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(updates))
    )

  def test_dtype_preservation(self):
    params = {
        'low': jnp.zeros(2, jnp.bfloat16),
        'high': jnp.zeros(2, jnp.float32),
    }
    gradient = {
        'low': jnp.array([1.0, -1.0], jnp.bfloat16),
        'high': jnp.array([1.0, -1.0], jnp.float32),
    }
    tx = contrib.scale_by_aggmo()
    state = tx.init(params)
    _, state = jax.jit(tx.update)(gradient, state)
    for velocity in state.velocities:
      self.assertEqual(velocity['low'].dtype, jnp.bfloat16)
      self.assertEqual(velocity['high'].dtype, jnp.float32)

  @parameterized.parameters(([],), ([1.0],), ([-0.5],), ([0.9, 1.5],))
  def test_invalid_betas_raise(self, betas):
    with self.assertRaises(ValueError):
      contrib.scale_by_aggmo(betas=betas)

  def test_quadratic_training_reduces_loss(self):
    # Ill-conditioned quadratic f(x) = 0.5 * sum(a * (x - c)^2).
    a = jnp.array([1.0, 10.0, 100.0])
    c = jnp.array([1.0, -2.0, 0.5])
    params = jnp.zeros(3)
    tx = contrib.aggmo(learning_rate=0.01)

    def step(params, state):
      grad = a * (params - c)
      updates, state = tx.update(grad, state, params)
      return jax.tree.map(lambda p, u: p + u, params, updates), state

    state = tx.init(params)
    initial_loss = 0.5 * jnp.sum(a * (params - c) ** 2)
    step = jax.jit(step)
    for _ in range(300):
      params, state = step(params, state)
    final_loss = 0.5 * jnp.sum(a * (params - c) ** 2)
    self.assertTrue(jnp.isfinite(final_loss))
    self.assertLess(float(final_loss), 0.01 * float(initial_loss))


if __name__ == '__main__':
  absltest.main()
