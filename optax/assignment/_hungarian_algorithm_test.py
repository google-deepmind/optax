# Copyright 2024 DeepMind Technologies Limited. All Rights Reserved.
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
"""Tests for the Hungarian algorithm."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import jax.random as jrd
import numpy as np
from optax import assignment
import scipy


class HungarianAlgorithmTest(parameterized.TestCase):

  @parameterized.product(
      fn=[assignment.hungarian_algorithm, assignment.base_hungarian_algorithm],
      n=[0, 1, 2, 4, 8, 16],
      m=[0, 1, 2, 4, 8, 16],
  )
  def test_hungarian_algorithm(self, fn, n, m):
    key = jrd.key(0)
    costs = jrd.normal(key, (n, m))

    i, j = fn(costs)

    r = min(costs.shape)

    with self.subTest('i has correct shape'):
      assert i.shape == (r,)

    with self.subTest('j has correct shape'):
      assert j.shape == (r,)

    with self.subTest('i has correct dtype'):
      assert jnp.issubdtype(i.dtype, jnp.integer)

    with self.subTest('j has correct dtype'):
      assert jnp.issubdtype(j.dtype, jnp.integer)

    with self.subTest('each element of i is non-negative'):
      assert jnp.all(0 <= i)

    with self.subTest('each element of j is non-negative'):
      assert jnp.all(0 <= j)

    with self.subTest('each element of i is less than the number of rows'):
      assert (i < costs.shape[0]).all()

    with self.subTest('each element of j is less than the number of columns'):
      assert (j < costs.shape[1]).all()

    x = jnp.zeros(costs.shape[0], int).at[i].add(1)

    with self.subTest('all elements of i lie in the valid range'):
      assert x.sum() == r

    with self.subTest('no two elements of i are equal'):
      assert (x <= 1).all()

    y = jnp.zeros(costs.shape[1], int).at[j].add(1)

    with self.subTest('all elements of j lie in the valid range'):
      assert y.sum() == r

    with self.subTest('no two elements of j are equal'):
      assert (y <= 1).all()

    cost_optax = costs[i, j].sum()

    i_scipy, j_scipy = scipy.optimize.linear_sum_assignment(costs)
    cost_scipy = costs[i_scipy, j_scipy].sum()

    with self.subTest('cost matches that obtained by scipy'):
      assert jnp.isclose(cost_optax, cost_scipy)

  @parameterized.product(
      fn=[assignment.hungarian_algorithm, assignment.base_hungarian_algorithm],
      transpose=[False, True],
  )
  def test_integer_row_offsets(self, fn, transpose):
    # Both offsets hide the unit differences when converted to float32.
    costs = jnp.array([[1, 0, 3], [0, 1, 4]], dtype=jnp.int32)
    costs += jnp.array([[100_000_000], [200_000_000]], dtype=jnp.int32)
    if transpose:
      costs = costs.T
    i, j = fn(costs)
    assert costs[i, j].sum() == 300_000_000

  @parameterized.product(
      fn=[assignment.hungarian_algorithm, assignment.base_hungarian_algorithm],
      dtype=[np.int64, np.uint64],
  )
  def test_wide_integer_costs(self, fn, dtype):
    # Narrowing the row differences to uint32 makes the diagonal look free.
    costs = np.array([[2**32, 10, 0], [10, 2**32, 0]], dtype=dtype)
    i, j = fn(costs)
    self.assertEqual(costs[i, j].sum(), 10)

    # A JAX array can outlive the precision setting used to create it.
    self.addCleanup(jax.config.update, 'jax_enable_x64', jax.config.x64_enabled)
    jax.config.update('jax_enable_x64', True)
    device_costs = jnp.asarray(costs)
    jax.config.update('jax_enable_x64', False)
    i, j = fn(device_costs)
    self.assertEqual(costs[i, j].sum(), 10)

  @parameterized.product(
      fn=[assignment.hungarian_algorithm, assignment.base_hungarian_algorithm],
  )
  def test_integer_costs_across_signed_range(self, fn):
    limits = jnp.iinfo(jnp.int32)
    costs = jnp.array([[limits.max, limits.min], [0, 0]], dtype=jnp.int32)
    i, j = fn(costs)
    assert costs[i, j].sum() == limits.min

  @parameterized.product(
      fn=[assignment.hungarian_algorithm, assignment.base_hungarian_algorithm],
      k=[0, 1, 2, 4],
      n=[0, 1, 2, 4],
      m=[0, 1, 2, 4],
  )
  def test_hungarian_algorithm_vmap(self, fn, k, n, m):
    key = jrd.key(0)
    costs = jrd.normal(key, (k, n, m))

    with self.subTest('works under vmap'):
      i, j = jax.vmap(fn)(costs)

    r = min(costs.shape[1:])

    with self.subTest('batch i has correct shape'):
      assert i.shape == (k, r)

    with self.subTest('batch j has correct shape'):
      assert j.shape == (k, r)

  @parameterized.product(
      fn=[assignment.hungarian_algorithm, assignment.base_hungarian_algorithm],
  )
  def test_hungarian_algorithm_jit(self, fn):
    key = jrd.key(0)
    costs = jrd.normal(key, (20, 30))

    with self.subTest('works under jit'):
      i, j = jax.jit(fn)(costs)

    r = min(costs.shape)

    with self.subTest('i has correct shape'):
      assert i.shape == (r,)

    with self.subTest('j has correct shape'):
      assert j.shape == (r,)


if __name__ == '__main__':
  absltest.main()
