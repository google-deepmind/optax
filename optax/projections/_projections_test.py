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

"""Tests for methods in `optax.projections.py`."""

from functools import partial  # pylint: disable=g-importing-member

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from optax import projections as proj
from optax._src import test_utils
import optax.tree


def projection_simplex_jacobian(projection):
  """Theoretical expression for the Jacobian of projection_simplex."""
  support = (projection > 0).astype(jnp.int32)
  cardinality = jnp.count_nonzero(support)
  return jnp.diag(support) - jnp.outer(support, support) / cardinality


class ProjectionsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    array_1d = jnp.array([0.5, 2.1, -3.5])
    array_2d = jnp.array([[0.5, 2.1, -3.5], [1.0, 2.0, 3.0]])
    tree = (array_1d, array_1d)
    self.data = {
        'array_1d': array_1d,
        'array_2d': array_2d,
        'tree': tree,
    }
    self.fns = {
        'l1': (proj.projection_l1_ball, partial(optax.tree.norm, ord=1)),
        'l2': (proj.projection_l2_ball, optax.tree.norm),
        'linf': (proj.projection_linf_ball,
                 partial(optax.tree.norm, ord='inf')),
    }

  def test_projection_non_negative(self):
    with self.subTest('with an array'):
      x = jnp.array([-1.0, 2.0, 3.0])
      expected = jnp.array([0, 2.0, 3.0])
      np.testing.assert_array_equal(proj.projection_non_negative(x), expected)

    with self.subTest('with a tuple'):
      np.testing.assert_array_equal(
          proj.projection_non_negative((x, x)), (expected, expected)
      )

    with self.subTest('with nested pytree'):
      tree_x = (-1.0, {'k1': 1.0, 'k2': (1.0, 1.0)}, 1.0)
      tree_expected = (0.0, {'k1': 1.0, 'k2': (1.0, 1.0)}, 1.0)
      test_utils.assert_trees_all_equal(
          proj.projection_non_negative(tree_x), tree_expected
      )

  def test_projection_box(self):
    with self.subTest('lower and upper are scalars'):
      lower, upper = 0.0, 2.0
      x = jnp.array([-1.0, 2.0, 3.0])
      expected = jnp.array([0, 2.0, 2.0])
      np.testing.assert_array_equal(
          proj.projection_box(x, lower, upper), expected
      )

    with self.subTest('lower and upper values are arrays'):
      lower_arr = jnp.ones(len(x)) * lower
      upper_arr = jnp.ones(len(x)) * upper
      np.testing.assert_array_equal(
          proj.projection_box(x, lower_arr, upper_arr), expected
      )

    with self.subTest('lower and upper are tuples of arrays'):
      lower_tuple = (lower, lower)
      upper_tuple = (upper, upper)
      test_utils.assert_trees_all_equal(
          proj.projection_box((x, x), lower_tuple, upper_tuple),
          (expected, expected),
      )

    with self.subTest('lower and upper are pytrees'):
      tree = (-1.0, {'k1': 2.0, 'k2': (2.0, 3.0)}, 3.0)
      expected = (0.0, {'k1': 2.0, 'k2': (2.0, 2.0)}, 2.0)
      lower_tree = (0.0, {'k1': 0.0, 'k2': (0.0, 0.0)}, 0.0)
      upper_tree = (2.0, {'k1': 2.0, 'k2': (2.0, 2.0)}, 2.0)
      test_utils.assert_trees_all_equal(
          proj.projection_box(tree, lower_tree, upper_tree), expected
      )

  def test_projection_hypercube(self):
    x = jnp.array([-1.0, 2.0, 0.5])

    with self.subTest('with default scale'):
      expected = jnp.array([0, 1.0, 0.5])
      np.testing.assert_array_equal(proj.projection_hypercube(x), expected)

    with self.subTest('with scalar scale'):
      expected = jnp.array([0, 0.8, 0.5])
      np.testing.assert_array_equal(proj.projection_hypercube(x, 0.8), expected)

    with self.subTest('with array scales'):
      scales = jnp.ones(len(x)) * 0.8
      np.testing.assert_array_equal(
          proj.projection_hypercube(x, scales), expected
      )

  @parameterized.product(
      dtype=[jnp.float16, jnp.bfloat16, jnp.float32],
      jit=[False, True],
      values=[[2.0, -1.0, 3.0], [0.0, 0.0, 0.0]],
  )
  def test_projection_simplex_zero_scale(self, dtype, jit, values):
    x = jnp.asarray(values, dtype=dtype)
    project = (
        jax.jit(proj.projection_simplex) if jit else proj.projection_simplex
    )
    actual = project(x, jnp.asarray(0.0, dtype=dtype))
    np.testing.assert_array_equal(actual, jnp.zeros_like(x))
    positive_scale = jnp.asarray(1.0, dtype=dtype)
    self.assertEqual(
        actual.dtype, proj.projection_simplex(x, positive_scale).dtype
    )

  @parameterized.product(jit=[False, True], large=[False, True])
  def test_projection_simplex_zero_scale_derivatives(self, jit, large):
    value = jnp.finfo(jnp.float32).max if large else 2.0
    x = jnp.array([value, -value, 0.0], dtype=jnp.float32)

    def project(x):
      return proj.projection_simplex(x, scale=jnp.array(0.0))

    if jit:
      project = jax.jit(project)
    np.testing.assert_array_equal(project(x), jnp.zeros_like(x))
    np.testing.assert_array_equal(jax.jacfwd(project)(x), jnp.zeros((3, 3)))
    np.testing.assert_array_equal(jax.jacrev(project)(x), jnp.zeros((3, 3)))

  @parameterized.parameters(False, True)
  def test_projection_simplex_zero_scale_vmap(self, jit):
    x = jnp.tile(jnp.array([0.25, 0.0, -4.0]), (4, 1))
    scales = jnp.array([0.0, 1.0, 0.0, 2.0])
    project = jax.vmap(proj.projection_simplex)
    if jit:
      project = jax.jit(project)
    expected = jnp.array(
        [
            [0.0, 0.0, 0.0],
            [0.625, 0.375, 0.0],
            [0.0, 0.0, 0.0],
            [1.125, 0.875, 0.0],
        ]
    )
    np.testing.assert_array_equal(project(x, scales), expected)
    tangent = jnp.tile(jnp.array([1.0, 2.0, 3.0]), (4, 1))
    expected_derivative = jnp.array(
        [
            [0.0, 0.0, 0.0],
            [-0.5, 0.5, 0.0],
            [0.0, 0.0, 0.0],
            [-0.5, 0.5, 0.0],
        ]
    )
    np.testing.assert_array_equal(
        jax.jvp(lambda x: project(x, scales), (x,), (tangent,))[1],
        expected_derivative,
    )
    np.testing.assert_array_equal(
        jax.vjp(lambda x: project(x, scales), x)[1](tangent)[0],
        expected_derivative,
    )

  @parameterized.product(
      jit=[False, True],
      project_fn=[
          proj.projection_simplex,
          proj.projection_l1_sphere,
          proj.projection_l1_ball,
      ],
  )
  def test_projection_zero_scale_pytree(self, jit, project_fn):
    x = {'w': jnp.array([-2.5, 3.2]), 'b': (jnp.array(0.5),)}
    project = jax.jit(project_fn) if jit else project_fn
    test_utils.assert_trees_all_equal(
        project(x, jnp.array(0.0)), jax.tree.map(jnp.zeros_like, x)
    )

  @parameterized.parameters(1.0, 0.8)
  def test_projection_simplex_array(self, scale):
    rng = np.random.RandomState(0)
    x = rng.randn(50).astype(np.float32)
    p = proj.projection_simplex(x, scale)

    np.testing.assert_almost_equal(jnp.sum(p), scale, decimal=4)
    self.assertTrue(jnp.all(0 <= p))
    self.assertTrue(jnp.all(p <= scale))

  @parameterized.parameters(1.0, 0.8)
  def test_projection_simplex_pytree(self, scale):
    pytree = {'w': jnp.array([2.5, 3.2]), 'b': 0.5}
    new_pytree = proj.projection_simplex(pytree, scale)
    np.testing.assert_almost_equal(optax.tree.sum(new_pytree), scale, decimal=4)

  @parameterized.parameters(1.0, 0.8)
  def test_projection_simplex_edge_case(self, scale):
    p = proj.projection_simplex(jnp.array([0.0, 0.0, -jnp.inf]), scale)
    np.testing.assert_array_almost_equal(
        p, jnp.array([scale / 2, scale / 2, 0.0])
    )

  def test_projection_simplex_jacobian(self):
    rng = np.random.RandomState(0)

    x = rng.rand(5).astype(np.float32)
    v = rng.randn(5).astype(np.float32)

    jac_rev = jax.jacrev(proj.projection_simplex)(x)
    jac_fwd = jax.jacfwd(proj.projection_simplex)(x)

    with self.subTest('Check against theoretical expression'):
      p = proj.projection_simplex(x)
      jac_true = projection_simplex_jacobian(p)

      np.testing.assert_array_almost_equal(jac_true, jac_fwd)
      np.testing.assert_array_almost_equal(jac_true, jac_rev)

    with self.subTest('Check against finite difference'):
      jvp = jax.jvp(proj.projection_simplex, (x,), (v,))[1]
      eps = 1e-4
      jvp_finite_diff = (
          proj.projection_simplex(x + eps * v)
          - proj.projection_simplex(x - eps * v)
      ) / (2 * eps)
      np.testing.assert_array_almost_equal(jvp, jvp_finite_diff, decimal=3)

    with self.subTest('Check vector-Jacobian product'):
      (vjp,) = jax.vjp(proj.projection_simplex, x)[1](v)
      np.testing.assert_array_almost_equal(vjp, jnp.dot(v, jac_true))

    with self.subTest('Check Jacobian-vector product'):
      jvp = jax.jvp(proj.projection_simplex, (x,), (v,))[1]
      np.testing.assert_array_almost_equal(jvp, jnp.dot(jac_true, v))

  @parameterized.parameters(1.0, 0.8)
  def test_projection_simplex_vmap(self, scale):
    rng = np.random.RandomState(0)
    x = rng.randn(3, 50).astype(np.float32)
    scales = jnp.full(len(x), scale)

    p = jax.vmap(proj.projection_simplex)(x, scales)
    np.testing.assert_array_almost_equal(jnp.sum(p, axis=1), scales)
    np.testing.assert_array_equal(True, 0 <= p)
    np.testing.assert_array_equal(True, p <= scale)

  @parameterized.product(
      data_key=['array_1d', 'array_2d', 'tree'], scale=[1.0, 3.21]
  )
  def test_projection_l1_sphere(self, data_key, scale):
    x = self.data[data_key]
    p = proj.projection_l1_sphere(x, scale)
    np.testing.assert_almost_equal(optax.tree.norm(p, ord=1), scale, decimal=4)

  @parameterized.product(
      data_key=['array_1d', 'array_2d', 'tree'], scale=[1.0, 3.21]
  )
  def test_projection_l2_sphere(self, data_key, scale):
    x = self.data[data_key]
    p = proj.projection_l2_sphere(x, scale)
    np.testing.assert_almost_equal(optax.tree.norm(p), scale, decimal=4)

  @parameterized.product(
      data_key=['array_1d', 'array_2d', 'tree'],
      norm=['l1', 'l2', 'linf'],
  )
  def test_projection_ball(self, data_key, norm):
    """Check correctness of the projection onto a ball."""
    proj_fun, norm_fun = self.fns[norm]
    x = self.data[data_key]

    norm_value = norm_fun(x)

    with self.subTest('Check when input is already in the ball'):
      big_radius = norm_value * 2
      p = proj_fun(x, big_radius)
      np.testing.assert_array_almost_equal(x, p)

    with self.subTest('Check when input is on the boundary of the ball'):
      p = proj_fun(x, norm_value)
      np.testing.assert_array_almost_equal(x, p)

    with self.subTest('Check when input is outside the ball'):
      small_radius = norm_value / 2
      p = proj_fun(x, small_radius)
      np.testing.assert_almost_equal(norm_fun(p), small_radius, decimal=4)

  def test_projection_l2_ball_grad_at_zero(self):
    grad = jax.grad(proj.projection_l2_ball)(0.0)
    assert not jnp.isnan(grad)
    assert grad == 1.0

  def test_projection_l1_ball_grad_at_zero(self):
    grad = jax.grad(proj.projection_l1_ball)(0.0)
    assert not jnp.isnan(grad)
    assert grad == 1.0

  def test_projection_vector(self):
    x = (1.0, 2.0)
    a = (3.0, 4.0)
    y_actual = proj.projection_vector(x, a)
    y_expected = (33 / 25, 44 / 25)
    assert optax.tree.allclose(y_actual, y_expected)

  def test_projection_hyperplane(self):
    x = (1.0, 2.0)
    a = (3.0, 4.0)
    b = 5.0
    y_actual = proj.projection_hyperplane(x, a, b)
    y_expected = (7 / 25, 26 / 25)
    assert optax.tree.allclose(y_actual, y_expected)

  def test_projection_halfspace_1(self):
    x = (1.0, 2.0)
    a = (3.0, 4.0)
    b = 5.0
    y_actual = proj.projection_halfspace(x, a, b)
    y_expected = (7 / 25, 26 / 25)
    assert optax.tree.allclose(y_actual, y_expected)

  def test_projection_halfspace_2(self):
    x = (1.0, -2.0)
    a = (3.0, 4.0)
    b = 5.0
    y_actual = proj.projection_halfspace(x, a, b)
    y_expected = x
    assert optax.tree.allclose(y_actual, y_expected)

  @parameterized.product(
      project_fn=[proj.projection_hyperplane, proj.projection_halfspace],
      dtype=[jnp.float16, jnp.bfloat16, jnp.float32],
      jit=[False, True],
  )
  def test_projection_hyperplane_halfspace_scale_invariance(
      self, project_fn, dtype, jit
  ):
    x = jnp.array([2.0, 3.0], dtype=dtype)
    expected = jnp.array([1.0, 3.0], dtype=dtype)
    fn = jax.jit(project_fn) if jit else project_fn
    scales = (1e-3, 1.0, 300.0, 1000.0)
    if dtype == jnp.float16:
      scales = (1e-6, *scales, 6e4)
    else:
      scales = (1e-37, 1e-20, *scales, 1e20, 1e38)

    for k in scales:
      a = jnp.array([k, 0.0], dtype=dtype)
      b = jnp.asarray(k, dtype=dtype)
      y = fn(x, a, b)
      self.assertEqual(y.dtype, dtype)
      self.assertTrue(jnp.all(jnp.isfinite(y)))
      np.testing.assert_allclose(y, expected, atol=1e-2, rtol=1e-2)

  @parameterized.product(
      project_fn=[proj.projection_hyperplane, proj.projection_halfspace],
      jit=[False, True],
  )
  def test_projection_hyperplane_halfspace_float64_scale_invariance(
      self, project_fn, jit
  ):
    with jax.enable_x64():
      x = jnp.array([2.0, 3.0], dtype=jnp.float64)
      expected = jnp.array([1.0, 3.0], dtype=jnp.float64)
      fn = jax.jit(project_fn) if jit else project_fn
      for k in (1e-307, 1e-200, 1.0, 1e200, 1e308):
        a = jnp.array([k, 0.0], dtype=jnp.float64)
        b = jnp.float64(k)
        y = fn(x, a, b)
        self.assertEqual(y.dtype, jnp.float64)
        self.assertTrue(jnp.all(jnp.isfinite(y)))
        np.testing.assert_allclose(y, expected, atol=1e-12, rtol=1e-12)

  @parameterized.parameters(
      proj.projection_hyperplane, proj.projection_halfspace
  )
  def test_projection_hyperplane_halfspace_float16_large_vector(
      self, project_fn
  ):
    # Length 70_000 exceeds float16 max (65_504), so unpromoted <a, a> overflows
    # even when ||a||_inf == 1.
    n = 70_000
    x = jnp.full((n,), 2.0, dtype=jnp.float16)
    a = jnp.ones((n,), dtype=jnp.float16)
    b = jnp.float16(0.0)
    y = jax.jit(project_fn)(x, a, b)
    self.assertEqual(y.dtype, jnp.float16)
    self.assertTrue(jnp.all(jnp.isfinite(y)))
    np.testing.assert_allclose(y, jnp.zeros_like(x), atol=1e-2)

  @parameterized.parameters(
      proj.projection_hyperplane, proj.projection_halfspace
  )
  def test_projection_hyperplane_halfspace_pytree_and_grad(self, project_fn):
    x = {'w': jnp.array([2.0, 3.0], dtype=jnp.float32), 'b': jnp.float32(1.0)}
    a_unit = {
        'w': jnp.array([1.0, 1.0], dtype=jnp.float32),
        'b': jnp.float32(0.0),
    }
    b_unit = jnp.float32(1.0)
    scale = jnp.float32(1e20)
    a_scaled = optax.tree.scale(scale, a_unit)
    b_scaled = b_unit * scale

    y_unit = project_fn(x, a_unit, b_unit)
    y_scaled = project_fn(x, a_scaled, b_scaled)
    test_utils.assert_trees_all_close(y_scaled, y_unit, atol=1e-5, rtol=1e-5)

    # Derivatives w.r.t. x, a, and b must match analytical rescaling.
    loss = lambda x_, a_, b_: optax.tree.sum(project_fn(x_, a_, b_))
    gx_u, ga_u, gb_u = jax.grad(loss, argnums=(0, 1, 2))(x, a_unit, b_unit)
    gx_s, ga_s, gb_s = jax.grad(loss, argnums=(0, 1, 2))(x, a_scaled, b_scaled)
    test_utils.assert_trees_all_close(gx_s, gx_u, atol=1e-5, rtol=1e-5)
    test_utils.assert_trees_all_close(
        optax.tree.scale(scale, ga_s), ga_u, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(gb_s * scale, gb_u, atol=1e-5, rtol=1e-5)

    hess_w = jax.hessian(
        lambda w_: loss(x, {'w': w_, 'b': jnp.float32(0.0)}, b_scaled)
    )(a_scaled['w'])
    self.assertTrue(jnp.all(jnp.isfinite(hess_w)))

  def test_projection_halfspace_feasible_extremes_and_derivatives(self):
    loss = lambda x_, a_, b_: jnp.sum(proj.projection_halfspace(x_, a_, b_))

    with self.subTest('large feasible x does not overflow numerator'):
      x = jnp.array([2e38, 2e38], dtype=jnp.float32)
      a = jnp.array([1e-20, 1e-20], dtype=jnp.float32)
      b = jnp.float32(1e20)
      np.testing.assert_array_equal(proj.projection_halfspace(x, a, b), x)
      gx, ga, gb = jax.grad(loss, argnums=(0, 1, 2))(x, a, b)
      np.testing.assert_array_equal(gx, jnp.ones_like(x))
      np.testing.assert_array_equal(ga, jnp.zeros_like(a))
      np.testing.assert_array_equal(gb, jnp.float32(0.0))

    with self.subTest('interior feasible with large b / ||a||_inf'):
      x = jnp.array([0.0, 0.0], dtype=jnp.float32)
      for a_val, b_val in ((1e-20, 1e20), (1e-37, 100.0), (1.0, jnp.inf)):
        a = jnp.array([a_val, 0.0], dtype=jnp.float32)
        b = jnp.float32(b_val)
        np.testing.assert_array_equal(proj.projection_halfspace(x, a, b), x)
        gx, ga, gb = jax.grad(loss, argnums=(0, 1, 2))(x, a, b)
        np.testing.assert_array_equal(gx, jnp.ones_like(x))
        np.testing.assert_array_equal(ga, jnp.zeros_like(a))
        np.testing.assert_array_equal(gb, jnp.float32(0.0))
        hess_a = jax.hessian(lambda a_, b_=b: loss(x, a_, b_))(a)
        np.testing.assert_array_equal(hess_a, jnp.zeros((2, 2)))

    with self.subTest('unconstrained large leaf keeps constrained leaf exact'):
      x_tree = {
          'c': jnp.array([2e-30], dtype=jnp.float32),
          'u': jnp.array([3e38], dtype=jnp.float32),
      }
      a_tree = {
          'c': jnp.array([1.0], dtype=jnp.float32),
          'u': jnp.array([0.0], dtype=jnp.float32),
      }
      for fn in (proj.projection_hyperplane, proj.projection_halfspace):
        y_tree = fn(x_tree, a_tree, jnp.float32(0.0))
        np.testing.assert_array_equal(
            y_tree['c'], jnp.array([0.0], dtype=jnp.float32)
        )
        np.testing.assert_array_equal(y_tree['u'], x_tree['u'])
        y_vec = fn(
            jnp.array([0.0, 3e38], dtype=jnp.float32),
            jnp.array([1.0, 0.0], dtype=jnp.float32),
            jnp.float32(-1e-30),
        )
        np.testing.assert_array_equal(
            y_vec, jnp.array([-1e-30, 3e38], dtype=jnp.float32)
        )

    with self.subTest('nan propagation and complex rejection in halfspace'):
      x = jnp.array([2.0, 3.0], dtype=jnp.float32)
      a = jnp.array([1.0, 0.0], dtype=jnp.float32)
      self.assertTrue(
          jnp.all(
              jnp.isnan(proj.projection_halfspace(x, a, jnp.float32(jnp.nan)))
          )
      )
      y_nan_a = proj.projection_halfspace(
          {'w1': jnp.array([2.0]), 'w2': jnp.array([3.0])},
          {'w1': jnp.array([1.0]), 'w2': jnp.array([jnp.nan])},
          1.0,
      )
      self.assertTrue(jnp.all(jnp.isnan(y_nan_a['w1'])))
      self.assertTrue(jnp.all(jnp.isnan(y_nan_a['w2'])))
      with self.assertRaises(ValueError):
        proj.projection_halfspace(
            jnp.array([1.0 + 1.0j]), jnp.array([1.0 + 0.0j]), 0.0
        )

    with self.subTest('zero normal halfspace'):
      x = jnp.array([2.0, 3.0], dtype=jnp.float32)
      a = jnp.zeros(2, dtype=jnp.float32)
      np.testing.assert_array_equal(
          proj.projection_halfspace(x, a, jnp.float32(1.0)), x
      )
      np.testing.assert_array_equal(
          proj.projection_halfspace(x, a, jnp.float32(0.0)), x
      )
      gx, ga, gb = jax.grad(loss, argnums=(0, 1, 2))(x, a, jnp.float32(1.0))
      np.testing.assert_array_equal(gx, jnp.ones_like(x))
      np.testing.assert_array_equal(ga, jnp.zeros_like(a))
      np.testing.assert_array_equal(gb, jnp.float32(0.0))
      self.assertTrue(
          jnp.all(jnp.isnan(proj.projection_halfspace(x, a, jnp.float32(-1.0))))
      )

  @parameterized.parameters(
      proj.projection_hyperplane, proj.projection_halfspace
  )
  def test_projection_hyperplane_halfspace_empty_and_mismatched_pytrees(
      self, project_fn
  ):
    self.assertEqual(project_fn({}, {}, 0.0), {})
    self.assertEqual(jax.jit(project_fn)({}, {}, 0.0), {})
    empty_arr = jnp.zeros((0,), dtype=jnp.float16)
    y_empty = project_fn(empty_arr, empty_arr, jnp.float16(0.0))
    self.assertEqual(y_empty.shape, (0,))
    self.assertEqual(y_empty.dtype, jnp.float16)
    with self.assertRaises(ValueError):
      project_fn({}, {'w': jnp.ones(1)}, 0.0)


if __name__ == '__main__':
  absltest.main()
