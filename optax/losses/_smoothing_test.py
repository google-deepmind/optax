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
"""Tests for smoothing functions in `optax.losses._smoothing.py`."""

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np
from optax.losses import _smoothing


class SmoothLabelsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.ts = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    # compute expected outputs in numpy.
    self.exp_alpha_zero = self.ts
    self.exp_alpha_zero_point_one = 0.9 * self.ts + 0.1 / self.ts.shape[-1]
    self.exp_alpha_one = jnp.ones_like(self.ts) / self.ts.shape[-1]

  def test_scalar(self):
    """Tests for a full batch."""
    np.testing.assert_allclose(
        jax.jit(_smoothing.smooth_labels)(self.ts[0], 0.0),
        self.exp_alpha_zero[0],
        atol=1e-4,
    )
    np.testing.assert_allclose(
        jax.jit(_smoothing.smooth_labels)(self.ts[0], 0.1),
        self.exp_alpha_zero_point_one[0],
        atol=1e-4,
    )
    np.testing.assert_allclose(
        jax.jit(_smoothing.smooth_labels)(self.ts[0], 1.0),
        self.exp_alpha_one[0],
        atol=1e-4,
    )

  def test_large_vocabulary_float16(self):
    # The vocabulary size overflows float16, but 0.125 / 2**17 is exact.
    size = 2**17
    labels = jax.nn.one_hot(0, size, dtype=jnp.float16)
    alpha = jnp.float16(0.125)
    for mask in (None, jnp.ones_like(labels, dtype=bool)):
      with self.subTest(masked=mask is not None):
        smoothed = jax.jit(_smoothing.smooth_labels)(labels, alpha, where=mask)
        self.assertEqual(smoothed.dtype, labels.dtype)
        np.testing.assert_array_equal(smoothed[1:], 2.0**-20)
        mass = smoothed.sum(dtype=jnp.float32)
        np.testing.assert_allclose(mass, 1, atol=1e-6)

  def test_large_vocabulary_alpha_gradient(self):
    labels = jax.nn.one_hot(0, 2**17, dtype=jnp.float16)

    def total_mass(alpha):
      return _smoothing.smooth_labels(labels, alpha).sum(dtype=jnp.float32)

    # Redistributing probability mass should not change the total.
    grad = jax.jit(jax.grad(total_mass))(jnp.float16(0.125))
    np.testing.assert_allclose(grad, 0.0, atol=1e-6)

  def test_batched(self):
    """Tests for a full batch."""
    np.testing.assert_allclose(
        jax.jit(_smoothing.smooth_labels)(self.ts, 0.0),
        self.exp_alpha_zero,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        jax.jit(_smoothing.smooth_labels)(self.ts, 0.1),
        self.exp_alpha_zero_point_one,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        jax.jit(_smoothing.smooth_labels)(self.ts, 1.0),
        self.exp_alpha_one,
        atol=1e-4,
    )


if __name__ == '__main__':
  absltest.main()
