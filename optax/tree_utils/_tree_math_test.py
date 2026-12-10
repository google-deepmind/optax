# Copyright 2021 DeepMind Technologies Limited. All Rights Reserved.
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
"""Tests for methods in `optax.tree_utils._tree_math.py`."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import flatten_util
import jax.numpy as jnp
import numpy as np
from optax import tree_utils as tu
from optax._src import test_utils


def _contract_tree(values):
  return {'a': values[:2], 'b': (values[2], None)}


def _contract_array(tree):
  return jnp.concatenate((tree['a'], tree['b'][0][None]))


def _check_tree_jacobians(function, arguments, expected, use_jit, forward):
  differentiate = jax.jacfwd if forward else jax.jacrev
  derivative = differentiate(function, argnums=tuple(range(len(arguments))))
  if use_jit:
    derivative = jax.jit(derivative)
  actual = derivative(*[jnp.asarray(x) for x in arguments])
  for got, want in zip(actual, expected):
    np.testing.assert_allclose(got, want, atol=2e-6, rtol=2e-6)


class TreeUtilsTest(parameterized.TestCase):

  @parameterized.product(use_jit=(False, True), forward=(False, True))
  def test_complex_vdot_analytical_derivatives(
      self, use_jit, forward
  ):
    # Real coordinates make the conjugate-linear first operand explicit.
    x = np.array([1., -2., 3.])
    y = np.array([2., 1., -1.])
    a = np.array([0.5, 2., -1.])
    b = np.array([-1., 0.5, 2.])

    def function(xr, xi, yr, yi):
      value = tu.tree_vdot(_contract_tree(xr + 1j * xi),
                           _contract_tree(yr + 1j * yi))
      return jnp.array([value.real, value.imag])

    _check_tree_jacobians(
        function, (x, y, a, b),
        (np.stack([a, b]), np.stack([b, -a]),
         np.stack([x, -y]), np.stack([y, x])), use_jit, forward,
    )

  @parameterized.product(use_jit=(False, True), forward=(False, True))
  def test_bias_correction_analytical_derivatives(
      self, use_jit, forward
  ):
    moments = np.array([0.5, -2., 1.])
    decay = 0.7
    for count in (1, 5, 20):
      with self.subTest(count=count):
        def function(m, d, count=count):
          return _contract_array(tu.tree_bias_correction(
              _contract_tree(m), d, jnp.asarray(count)
          ))

        denominator = 1 - decay ** count
        _check_tree_jacobians(
            function, (moments, decay),
            (np.eye(3) / denominator,
             moments * count * decay ** (count - 1) / denominator ** 2),
            use_jit, forward,
        )

  @parameterized.product(use_jit=(False, True), forward=(False, True))
  def test_complex_moment_per_elem_norm_analytical_derivatives(
      self, use_jit, forward
  ):
    real = np.array([1., -2., 3.])
    imag = np.array([2., 1., -1.])
    moments = np.array([0.5, 2., 1.])
    decay = 0.7
    for order in (1, 2, 3, 4):
      with self.subTest(order=order):
        def function(r, i, m, d, order=order):
          return _contract_array(tu.tree_update_moment_per_elem_norm(
              _contract_tree(r + 1j * i), _contract_tree(m), d, order
          ))

        magnitude = np.hypot(real, imag)
        factor = (1 - decay) * order * magnitude ** (order - 2)
        _check_tree_jacobians(
            function, (real, imag, moments, decay),
            (np.diag(factor * real), np.diag(factor * imag),
             decay * np.eye(3), moments - magnitude ** order),
            use_jit, forward,
        )

  @parameterized.product(use_jit=(False, True), forward=(False, True))
  def test_update_infinity_moment_analytical_derivatives(
      self, use_jit, forward
  ):
    updates = np.array([-3., 0.1, 2.])
    moments = np.array([1., 4., 1.])
    # abs(g)+eps wins for entries 0 and 2; decay*m wins for entry 1.

    def function(g, m, d, epsilon):
      return _contract_array(tu.tree_update_infinity_moment(
          _contract_tree(g), _contract_tree(m), d, epsilon
      ))

    _check_tree_jacobians(
        function, (updates, moments, 0.5, 0.2),
        (np.diag([-1., 0., 1.]), np.diag([0., 0.5, 0.]),
         np.array([0., 4., 0.]), np.array([1., 0., 1.])),
        use_jit, forward,
    )

  @parameterized.product(use_jit=(False, True), forward=(False, True))
  def test_update_moment_analytical_derivatives(self, use_jit, forward):
    updates = np.array([1., -2., 3.])
    moments = np.array([0.5, 2., 1.])
    decay = 0.7
    for order in (1, 2, 3):
      with self.subTest(order=order):
        def function(g, m, d, order=order):
          return _contract_array(tu.tree_update_moment(
              _contract_tree(g), _contract_tree(m), d, order
          ))

        expected = (
            np.diag((1 - decay) * order * updates ** (order - 1)),
            decay * np.eye(3), moments - updates ** order,
        )
        _check_tree_jacobians(
            function, (updates, moments, decay), expected, use_jit, forward
        )

  @parameterized.product(use_jit=(False, True), forward=(False, True))
  def test_linf_norm_analytical_derivatives(self, use_jit, forward):
    # The unique maximum is in a different leaf from the other entries.
    x = np.array([1., -2., -3.])
    _check_tree_jacobians(
        lambda v: tu.tree_norm(_contract_tree(v), ord='inf'),
        (x,), (np.array([0., 0., -1.]),), use_jit, forward,
    )

  @parameterized.product(use_jit=(False, True), forward=(False, True))
  def test_l1_norm_analytical_derivatives(self, use_jit, forward):
    # Stay away from zero, where the L1 norm is not differentiable.
    x = np.array([1., -2., 3.])
    _check_tree_jacobians(
        lambda v: tu.tree_norm(_contract_tree(v), ord=1),
        (x,), (np.array([1., -1., 1.]),), use_jit, forward,
    )

  @parameterized.product(use_jit=(False, True), forward=(False, True))
  def test_l2_norm_analytical_derivatives(self, use_jit, forward):
    x = jnp.array([1., -2., 2.])
    for squared in (False, True):
      with self.subTest(squared=squared):
        def objective(values, squared=squared):
          return tu.tree_norm(_contract_tree(values), squared=squared)

        gradient = jax.grad(objective)
        hessian = (jax.jacfwd if forward else jax.jacrev)(gradient)
        if use_jit:
          gradient, hessian = jax.jit(gradient), jax.jit(hessian)
        expected_gradient = 2 * np.asarray(x) if squared else np.asarray(x) / 3
        expected_hessian = (
            2 * np.eye(3) if squared
            else (np.eye(3) - np.outer(x, x) / 9) / 3
        )
        np.testing.assert_allclose(gradient(x), expected_gradient, atol=2e-6)
        np.testing.assert_allclose(hessian(x), expected_hessian, atol=2e-6)

  def setUp(self):
    super().setUp()
    rng = np.random.RandomState(0)

    self.rng_jax = jax.random.key(0)

    self.tree_a = (rng.randn(20, 10) + 1j * rng.randn(20, 10), rng.randn(20))
    self.tree_b = (rng.randn(20, 10), rng.randn(20))

    self.tree_a_dict = (1.0, {'k1': 1.0, 'k2': (1.0, 1.0)}, 1.0)
    self.tree_b_dict = (1.0, {'k1': 2.0, 'k2': (3.0, 4.0)}, 5.0)

    self.array_a = rng.randn(20) + 1j * rng.randn(20)
    self.array_b = rng.randn(20)

    self.tree_a_dict_jax = jax.tree.map(jnp.array, self.tree_a_dict)
    self.tree_b_dict_jax = jax.tree.map(jnp.array, self.tree_b_dict)

    self.data = {
        'tree_a': self.tree_a,
        'tree_b': self.tree_b,
        'tree_a_dict': self.tree_a_dict,
        'tree_b_dict': self.tree_b_dict,
        'array_a': self.array_a,
        'array_b': self.array_b,
    }

  def test_tree_add(self):
    expected = self.array_a + self.array_b
    got = tu.tree_add(self.array_a, self.array_b)
    np.testing.assert_array_almost_equal(expected, got)

    expected = (
        self.tree_a[0] + self.tree_b[0],
        self.tree_a[1] + self.tree_b[1],
    )
    got = tu.tree_add(self.tree_a, self.tree_b)
    test_utils.assert_trees_all_close(expected, got)

  def test_tree_sub(self):
    expected = self.array_a - self.array_b
    got = tu.tree_sub(self.array_a, self.array_b)
    np.testing.assert_array_almost_equal(expected, got)

    expected = (
        self.tree_a[0] - self.tree_b[0],
        self.tree_a[1] - self.tree_b[1],
    )
    got = tu.tree_sub(self.tree_a, self.tree_b)
    test_utils.assert_trees_all_close(expected, got)

  def test_tree_mul(self):
    expected = self.array_a * self.array_b
    got = tu.tree_mul(self.array_a, self.array_b)
    np.testing.assert_array_almost_equal(expected, got)

    expected = (
        self.tree_a[0] * self.tree_b[0],
        self.tree_a[1] * self.tree_b[1],
    )
    got = tu.tree_mul(self.tree_a, self.tree_b)
    test_utils.assert_trees_all_close(expected, got)

  def test_tree_div(self):
    expected = self.array_a / self.array_b
    got = tu.tree_div(self.array_a, self.array_b)
    np.testing.assert_array_almost_equal(expected, got)

    expected = (
        self.tree_a[0] / self.tree_b[0],
        self.tree_a[1] / self.tree_b[1],
    )
    got = tu.tree_div(self.tree_a, self.tree_b)
    test_utils.assert_trees_all_close(expected, got)

  def test_tree_scale(self):
    expected = 0.5 * self.array_a
    got = tu.tree_scale(0.5, self.array_a)
    np.testing.assert_array_almost_equal(expected, got)

    expected = (0.5 * self.tree_a[0], 0.5 * self.tree_a[1])
    got = tu.tree_scale(0.5, self.tree_a)
    test_utils.assert_trees_all_close(expected, got)

  def test_tree_add_scale(self):
    expected = (
        self.tree_a[0] + 0.5 * self.tree_b[0],
        self.tree_a[1] + 0.5 * self.tree_b[1],
    )
    got = tu.tree_add_scale(self.tree_a, 0.5, self.tree_b)
    test_utils.assert_trees_all_close(expected, got)

  def test_tree_add_scale_dtype(self):
    got = tu.tree_add_scale(3, 0.1, 2)
    expected = 3 + 0.1 * 2
    test_utils.assert_trees_all_close(expected, got)

  def test_tree_vdot(self):
    expected = jnp.vdot(self.array_a, self.array_b)
    got = tu.tree_vdot(self.array_a, self.array_b)
    np.testing.assert_allclose(expected, got, rtol=1e-6)

    expected = 15.0
    got = tu.tree_vdot(self.tree_a_dict, self.tree_b_dict)
    np.testing.assert_allclose(expected, got, rtol=1e-6)

    expected = jnp.vdot(self.tree_a[0], self.tree_b[0]) + jnp.vdot(
        self.tree_a[1], self.tree_b[1]
    )
    got = tu.tree_vdot(self.tree_a, self.tree_b)
    test_utils.assert_trees_all_close(expected, got, rtol=1e-6)

  def test_tree_sum(self):
    expected = jnp.sum(self.array_a)
    got = tu.tree_sum(self.array_a)
    np.testing.assert_allclose(expected, got)

    expected = jnp.sum(self.tree_a[0]) + jnp.sum(self.tree_a[1])
    got = tu.tree_sum(self.tree_a)
    np.testing.assert_allclose(expected, got)

    # Test that associative version matches regular version
    if hasattr(jax.tree, 'reduce_associative'):
      with self.subTest('associative_version_matches_regular'):
        regular_result = tu.tree_sum(self.tree_a)
        associative_result = tu.tree_sum(
            self.tree_a, associative_reduction=True
        )
        np.testing.assert_allclose(regular_result, associative_result)

  @parameterized.parameters(
      'array_a', 'tree_a', 'tree_a_dict', 'tree_b', 'tree_b_dict'
  )
  def test_tree_max(self, key):
    tree = self.data[key]
    values, _ = flatten_util.ravel_pytree(tree)
    expected = jnp.max(values)
    got = tu.tree_max(tree)
    np.testing.assert_allclose(expected, got)

  @parameterized.parameters(
      'array_a', 'tree_a', 'tree_a_dict', 'tree_b', 'tree_b_dict'
  )
  def test_tree_min(self, key):
    tree = self.data[key]
    values, _ = flatten_util.ravel_pytree(tree)
    expected = jnp.min(values)
    got = tu.tree_min(tree)
    np.testing.assert_allclose(expected, got)

  def test_tree_min_empty(self):
    tree = [jnp.ones([2, 3]), jnp.zeros([4, 0, 5])]
    got = tu.tree_min(tree)
    expected = 1.0
    assert expected == got

  @parameterized.product(
      expected=(0, 10000, -10000, float('inf'), -float('inf')),
      dtype=('int8', 'uint8', 'float32'),
      which=(tu.tree_min, tu.tree_max),
  )
  def test_tree_max_min_empty_dtype(self, expected, dtype, which):
    tree = [expected, jnp.zeros(0, dtype)]
    got = which(tree)
    assert expected == got

  @parameterized.product(
      dtype=('int8', 'uint8', 'int32'),
      which=(tu.tree_min, tu.tree_max),
  )
  def test_tree_max_min_keep_integer_dtype(self, dtype, which):
    tree = {'a': jnp.array([3, 7], dtype), 'b': jnp.zeros(0, dtype)}
    got = jax.jit(which)(tree)
    self.assertEqual(got.dtype, jnp.dtype(dtype))
    self.assertEqual(got, 3 if which is tu.tree_min else 7)

  @parameterized.parameters(tu.tree_min, tu.tree_max)
  def test_tree_max_min_exact_above_float32_precision(self, which):
    # 2**24 + 1 is the smallest positive integer float32 cannot represent.
    value = 2**24 + 1
    got = which({'a': jnp.array([value], jnp.int32)})
    self.assertEqual(int(got), value)

  @parameterized.parameters(
      'array_a', 'tree_a', 'tree_a_dict', 'tree_b', 'tree_b_dict'
  )
  def test_tree_size(self, key):
    tree = self.data[key]
    values, _ = flatten_util.ravel_pytree(tree)
    expected = jnp.size(values)
    got = tu.tree_size(tree)
    np.testing.assert_allclose(expected, got)

  def test_tree_allclose(self):
    assert tu.tree_allclose(1, 1)
    assert tu.tree_allclose(1, 1 + 1e-7)
    assert not tu.tree_allclose(1, 2)

  def test_tree_conj(self):
    expected = jnp.conj(self.array_a)
    got = tu.tree_conj(self.array_a)
    np.testing.assert_array_almost_equal(expected, got)

    expected = (jnp.conj(self.tree_a[0]), jnp.conj(self.tree_a[1]))
    got = tu.tree_conj(self.tree_a)
    test_utils.assert_trees_all_close(expected, got)

  def test_tree_real(self):
    expected = jnp.real(self.array_a)
    got = tu.tree_real(self.array_a)
    np.testing.assert_array_almost_equal(expected, got)

    expected = (jnp.real(self.tree_a[0]), jnp.real(self.tree_a[1]))
    got = tu.tree_real(self.tree_a)
    test_utils.assert_trees_all_close(expected, got)

  def test_tree_l2_norm(self):
    expected = jnp.sqrt(jnp.vdot(self.array_a, self.array_a).real)
    got = tu.tree_norm(self.array_a)
    np.testing.assert_allclose(expected, got)

    expected = jnp.sqrt(
        jnp.vdot(self.tree_a[0], self.tree_a[0]).real
        + jnp.vdot(self.tree_a[1], self.tree_a[1]).real
    )
    got = tu.tree_norm(self.tree_a)
    np.testing.assert_allclose(expected, got)

  @parameterized.parameters(
      'tree_a', 'tree_a_dict', 'tree_b', 'array_a', 'array_b', 'tree_b_dict'
  )
  def test_tree_l1_norm(self, key):
    tree = self.data[key]
    values, _ = flatten_util.ravel_pytree(tree)
    expected = jnp.sum(jnp.abs(values))
    got = tu.tree_norm(tree, ord=1)
    np.testing.assert_allclose(expected, got, atol=1e-4)

  @parameterized.parameters(
      'tree_a', 'tree_a_dict', 'tree_b', 'array_a', 'array_b', 'tree_b_dict'
  )
  def test_tree_linf_norm(self, key):
    tree = self.data[key]
    values, _ = flatten_util.ravel_pytree(tree)
    expected = jnp.max(jnp.abs(values))
    got = tu.tree_norm(tree, ord=jnp.inf)
    np.testing.assert_allclose(expected, got, atol=1e-4)

  @parameterized.parameters(False, True)
  def test_tree_linf_norm_empty(self, squared):
    # Matches ord=1 and ord=2, which give 0 for a tree without elements.
    empty_trees = ({}, [jnp.zeros(0)], {'a': jnp.zeros((2, 0)), 'b': None})
    for tree in empty_trees:
      with self.subTest(tree=tree):
        got = tu.tree_norm(tree, ord=jnp.inf, squared=squared)
        self.assertEqual(got, 0.0)

  def test_tree_linf_norm_nan(self):
    got = tu.tree_norm([jnp.array([1.0, jnp.nan])], ord=jnp.inf)
    self.assertTrue(jnp.isnan(got))

  def test_tree_zeros_like(self):
    expected = jnp.zeros_like(self.array_a)
    got = tu.tree_zeros_like(self.array_a)
    np.testing.assert_array_almost_equal(expected, got)

    expected = (jnp.zeros_like(self.tree_a[0]), jnp.zeros_like(self.tree_a[1]))
    got = tu.tree_zeros_like(self.tree_a)
    test_utils.assert_trees_all_close(expected, got)

  def test_tree_ones_like(self):
    expected = jnp.ones_like(self.array_a)
    got = tu.tree_ones_like(self.array_a)
    np.testing.assert_array_almost_equal(expected, got)

    expected = (jnp.ones_like(self.tree_a[0]), jnp.ones_like(self.tree_a[1]))
    got = tu.tree_ones_like(self.tree_a)
    test_utils.assert_trees_all_close(expected, got)

  def test_add_multiple_trees(self):
    """Test adding more than 2 trees with tree_add."""
    trees = [self.tree_a_dict_jax, self.tree_a_dict_jax, self.tree_a_dict_jax]
    expected = tu.tree_scale(3.0, self.tree_a_dict_jax)
    got = tu.tree_add(*trees)
    test_utils.assert_trees_all_close(expected, got)

  def test_tree_clip(self):
    """Clip the tree to range [min_value, max_value]."""
    expected = tu.tree_scale(0.5, self.tree_a_dict_jax)
    got = tu.tree_clip(self.tree_a_dict_jax, min_value=0, max_value=0.5)
    test_utils.assert_trees_all_close(expected, got)
    expected = tu.tree_scale(0.5, self.tree_a_dict_jax)
    got = tu.tree_clip(self.tree_a_dict_jax, min_value=None, max_value=0.5)
    test_utils.assert_trees_all_close(expected, got)
    expected = tu.tree_scale(2.0, self.tree_a_dict_jax)
    got = tu.tree_clip(self.tree_a_dict_jax, min_value=2.0, max_value=None)
    test_utils.assert_trees_all_close(expected, got)

  def test_update_infinity_moment(self):
    values = jnp.array([5.0, 7.0])
    decay = 0.9
    d = decay

    transform_fn = tu.tree_update_infinity_moment

    # identity if updating with itself (and positive decay)
    np.testing.assert_allclose(
        transform_fn(values, values, decay=d, eps=0.0), values, atol=1e-4
    )
    # return (decayed) max when updating with zeros
    np.testing.assert_allclose(
        transform_fn(jnp.zeros_like(values), values, decay=d, eps=0.0),
        d * values,
        atol=1e-4,
    )
    # infinity norm takes absolute values
    np.testing.assert_allclose(
        transform_fn(-values, jnp.zeros_like(values), decay=d, eps=0.0),
        values,
        atol=1e-4,
    )
    # return at least `eps`
    np.testing.assert_allclose(
        transform_fn(
            jnp.zeros_like(values), jnp.zeros_like(values), decay=d, eps=1e-2
        ),
        jnp.ones_like(values) * 1e-2,
        atol=1e-4,
    )

  def test_bias_correction_bf16(self):
    m = jnp.logspace(-10, 10, num=21, dtype=jnp.bfloat16)  # 1e-10 ... 1e10
    for decay in (0.9, 0.99, 0.999, 0.9995):
      for count in (1, 10, 100, 1000):
        test_utils.assert_tree_all_finite(
            tu.tree_bias_correction(m, decay, count),
            err_msg=f'failed with decay={decay}, count={count}',
        )

  def test_empty_tree_reduce(self):
    for tree in [{}, (), [], None, {'key': [None, [None]]}]:
      self.assertEqual(tu.tree_sum(tree), 0)
      self.assertEqual(tu.tree_vdot(tree, tree), 0)

  @parameterized.named_parameters(
      {
          'testcase_name': 'tree_add_scale',
          'operation': lambda m: tu.tree_add_scale(None, 1, m),
      },
      {
          'testcase_name': 'tree_update_moment',
          'operation': lambda m: tu.tree_update_moment(None, m, 1, 1),
      },
      {
          'testcase_name': 'tree_update_infinity_moment',
          'operation': lambda m: tu.tree_update_infinity_moment(None, m, 1, 1),
      },
      {
          'testcase_name': 'tree_update_moment_per_elem_norm',
          'operation': lambda m: tu.tree_update_moment_per_elem_norm(
              None, m, 1, 1
          ),
      },
  )
  def test_none_arguments(self, operation):
    m = jnp.array([1.0, 2.0, 3.0])
    operation(m)


if __name__ == '__main__':
  absltest.main()
