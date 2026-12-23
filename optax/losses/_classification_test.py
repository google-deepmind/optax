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
"""Tests for losses in `optax.losses._classification.py`."""

import functools
import itertools

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import jax.test_util as jaxtest
import numpy as np
from optax import projections
from optax._src import test_utils
from optax._src import utils
from optax.losses import _classification


class SoftmaxCrossEntropyTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.ys = np.array([[10.0, 1.0, -2.0], [1.0, 4.0, 0.2]], dtype=np.float32)
    self.ts = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    self.exp = np.array([9.00013, 3.0696733], dtype=np.float32)
    self.mask = np.array([True, False])
    self.per_logit_mask = np.array([[1, 0, 0], [0, 0, 0]]).astype(bool)

  def test_scalar(self):
    """Tests for a full batch."""
    np.testing.assert_allclose(
        jax.jit(_classification.softmax_cross_entropy)(
            self.ys[0], self.ts[0]
        ),
        self.exp[0],
        atol=1e-4,
    )

  def test_batched(self):
    """Tests for a full batch."""
    np.testing.assert_allclose(
        jax.jit(_classification.softmax_cross_entropy)(self.ys, self.ts),
        self.exp,
        atol=1e-4,
    )

  def test_per_logit_mask(self):
    """Tests for a full batch."""
    where = self.per_logit_mask
    out = _classification.softmax_cross_entropy(self.ys, self.ts, where=where)
    # Check that outputs where all logits are masked are 0.0.
    np.testing.assert_array_equal(jnp.where(jnp.any(where, -1), 0.0, out), 0)

  def test_gradient(self):
    """Tests gradient ok."""
    jaxtest.check_grads(
        _classification.softmax_cross_entropy,
        (self.ys[:2], self.ts[:2]),
        order=1,
    )
    # check if the gradients are finite when a mask is present
    loss_fn = lambda *args, **kw: jnp.sum(
        _classification.softmax_cross_entropy(*args, **kw))
    gs = jax.grad(loss_fn)(self.ys, labels=self.ts, where=self.mask)
    self.assertTrue(jnp.all(jnp.isfinite(gs)))

  @parameterized.parameters({'size': 5}, {'size': 10})
  def test_mask(self, size):
    preds = np.random.normal(size=size)
    targets = np.random.dirichlet(np.ones(size))
    mask = np.random.randint(2, size=size, dtype=bool)
    x = _classification.softmax_cross_entropy(preds[mask], targets[mask])
    y = _classification.softmax_cross_entropy(preds, targets, where=mask)
    np.testing.assert_allclose(x, y, atol=1e-4)

  @parameterized.parameters(
      {'axis': 0, 'shape': [4, 5, 6]},
      {'axis': 1, 'shape': [4, 5, 6]},
      {'axis': 2, 'shape': [4, 5, 6]},
  )
  def test_axis(self, shape, axis):
    preds = np.random.normal(size=shape)
    targets = np.random.dirichlet(np.ones(shape[-1]), size=shape[:-1])
    x = _classification.softmax_cross_entropy(preds, targets, axis=axis)
    y = _classification.softmax_cross_entropy(
        np.moveaxis(preds, axis, -1),
        np.moveaxis(targets, axis, -1),
    )
    np.testing.assert_allclose(x, y, atol=1e-4)


class SafeSoftmaxCrossEntropyTest(parameterized.TestCase):

  @parameterized.parameters(False, True)
  def test_weighted_logsoftmax_joint_directional_derivative(self, use_jit):
    logits = jnp.array([0.3, -0.7, 1.2])
    weights = jnp.array([0.0, 2.0, -1.0])
    logit_direction = jnp.array([0.4, -0.2, 0.7])
    weight_direction = jnp.array([0.1, -0.5, 0.3])
    probabilities = np.exp(np.asarray(logits))
    probabilities /= probabilities.sum()
    log_probabilities = np.log(probabilities)
    expected = np.asarray(weights) * (
        np.asarray(logit_direction)
        - np.dot(probabilities, np.asarray(logit_direction))
    ) + np.asarray(weight_direction) * log_probabilities

    def directional(values, coefficients):
      return jax.jvp(
          _classification.weighted_logsoftmax,
          (values, coefficients),
          (logit_direction, weight_direction),
      )[1]

    if use_jit:
      directional = jax.jit(directional)
    np.testing.assert_allclose(
        directional(logits, weights), expected, atol=2e-6
    )

  def setUp(self):
    super().setUp()
    self.ys = np.array(
        [
            [10.0, 1.0, -2.0],
            [1.0, 4.0, 0.2],
            [-np.inf, 0.0, 0.0],
            [-np.inf, 0.0, 0.0],
            [-np.inf, 0.0, -np.inf],
        ],
        dtype=np.float32,
    )
    self.ts = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.4, 0.3, 0.3],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    self.exp = np.array(
        [
            9.00013,
            3.0696733,
            0.693147,
            np.inf,
            0.0,
        ],
        dtype=np.float32,
    )

  def test_scalar(self):
    """Tests for a full batch."""
    np.testing.assert_allclose(
        jax.jit(_classification.safe_softmax_cross_entropy)(
            self.ys[0], self.ts[0]
        ),
        self.exp[0],
        atol=1e-4,
    )

  def test_batched(self):
    """Tests for a full batch."""
    np.testing.assert_allclose(
        jax.jit(_classification.safe_softmax_cross_entropy)(
            self.ys, self.ts
        ),
        self.exp,
        atol=1e-4,
    )

  def test_gradient(self):
    """Tests gradient ok."""
    jaxtest.check_grads(
        _classification.safe_softmax_cross_entropy,
        (self.ys[:2], self.ts[:2]),
        order=1,
    )

  def test_against_plain_implementation(self):
    """Tests against plain implementation which does not handle -inf."""

    plain_val_and_grad = jax.value_and_grad(
        _classification.softmax_cross_entropy
    )(self.ys[0], self.ts[0])
    val_and_grad = jax.value_and_grad(
        _classification.safe_softmax_cross_entropy
    )(self.ys[0], self.ts[0])
    test_utils.assert_trees_all_close(
        plain_val_and_grad, val_and_grad, atol=1e-4)


class SoftmaxCrossEntropyWithIntegerLabelsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.ys = np.array([[10.0, 1.0, -2.0], [1.0, 4.0, 0.2]], dtype=np.float32)
    self.ts = np.array([1, 0], dtype=np.int32)
    self.mask = np.array([True, False])
    self.per_logit_mask = np.array([[1, 0, 0], [0, 0, 0]]).astype(bool)

  def test_consistent_with_softmax_cross_entropy_scalar(self):
    """Tests for a scalar."""
    exp = _classification.softmax_cross_entropy(
        self.ys[0], jax.nn.one_hot(self.ts[0], 3)
    )
    np.testing.assert_allclose(
        jax.jit(_classification.softmax_cross_entropy_with_integer_labels)(
            self.ys[0], self.ts[0]
        ),
        exp,
        rtol=1e-6,
    )

  def test_consistent_with_softmax_cross_entropy_batched(self):
    """Tests for a full batch."""
    exp = _classification.softmax_cross_entropy(
        self.ys, jax.nn.one_hot(self.ts, 3)
    )
    np.testing.assert_allclose(
        jax.jit(_classification.softmax_cross_entropy_with_integer_labels)(
            self.ys, self.ts
        ),
        exp,
        rtol=1e-6,
    )

  def test_gradient(self):
    """Tests gradient ok."""
    jaxtest.check_grads(
        functools.partial(
            _classification.softmax_cross_entropy_with_integer_labels,
            labels=self.ts,
        ),
        (self.ys,),
        order=1,
    )
    # check if the gradients are finite when a mask is present
    loss_fn = lambda *args, **kw: jnp.sum(
        _classification.softmax_cross_entropy_with_integer_labels(*args, **kw))
    gs = jax.grad(loss_fn)(self.ys, labels=self.ts, where=self.mask)
    self.assertTrue(jnp.all(jnp.isfinite(gs)))

  def test_per_logit_mask(self):
    """Tests for a full batch."""
    where = self.per_logit_mask
    out = _classification.softmax_cross_entropy_with_integer_labels(
        self.ys, self.ts, where=where)
    # Check that outputs where all logits are masked are 0.0.
    np.testing.assert_array_equal(jnp.where(jnp.any(where, -1), 0.0, out), 0)

  @parameterized.parameters(
      {'axis': 0, 'shape': [4, 5, 6]},
      {'axis': 1, 'shape': [4, 5, 6]},
      {'axis': 2, 'shape': [4, 5, 6]},
  )
  def test_axis(self, shape, axis):
    preds = np.random.normal(size=shape)
    targets = np.random.randint(
        shape[axis], size=shape[:axis] + shape[axis + 1 :]
    )
    f = _classification.softmax_cross_entropy_with_integer_labels
    x = f(preds, targets, axis=axis)
    y = f(
        np.moveaxis(preds, axis, -1),
        targets,
    )
    np.testing.assert_allclose(x, y, atol=1e-4)

  @parameterized.parameters(
      {'axis': (1, 3), 'shape': (2, 3, 4, 5)},
      {'axis': (3, 2), 'shape': (2, 3, 4, 5)},
      {'axis': (2, 3), 'shape': (2, 3, 4, 5)},
      {'axis': (-3, -1), 'shape': (2, 3, 4, 5)},
      {'axis': (-1, -2), 'shape': (2, 3, 4, 5)},
      {'axis': (-2, -1), 'shape': (2, 3, 4, 5)},
      {'axis': (0, 1, 3), 'shape': (2, 3, 4, 5)},
      {'axis': (-4, -3, -1), 'shape': (2, 3, 4, 5)},
  )
  def test_axes(self, shape: tuple[int, ...], axis: tuple[int, ...]):
    # Canonicalize axis and calculate shapes.
    ndim = len(shape)
    logits_axis = tuple((x + ndim) % ndim for x in axis)
    labels_axis = tuple(x for x in range(ndim) if x not in logits_axis)
    # Obtain shapes of batch and logits subspaces.
    logits_shape = tuple(shape[x] for x in logits_axis)
    labels_shape = tuple(shape[x] for x in labels_axis)
    num_classes: float = np.prod(logits_shape).item()

    key = jax.random.key(42)
    keys = jax.random.split(key, 2)
    logits = jax.random.uniform(keys[0], labels_shape + (num_classes,))
    labels = jax.random.randint(keys[1], labels_shape, 0, num_classes - 1)

    fn = _classification.softmax_cross_entropy_with_integer_labels
    desired = fn(logits, labels)

    # Apply inverse axes permutation to obtain an array of `shape` shape.
    perm = labels_axis + logits_axis
    perm_inv = tuple(i for i, _ in sorted(enumerate(perm), key=lambda x: x[1]))
    logits = logits.reshape(labels_shape + logits_shape).transpose(perm_inv)
    assert logits.shape == shape
    actual = fn(logits, labels, axis)
    np.testing.assert_allclose(actual, desired)


class SigmoidCrossEntropyTest(parameterized.TestCase):

  @parameterized.parameters(False, True)
  def test_soft_label_gradient_and_curvature(self, use_jit):
    logits = jnp.array([-8.0, -1.5, 0.25, 3.0, 8.0])
    labels = jnp.array([0.1, 0.8, 0.4, 0.2, 0.9])
    probabilities = 1 / (1 + np.exp(-np.asarray(logits)))

    def objective(values):
      return _classification.sigmoid_binary_cross_entropy(values, labels).sum()

    gradient = jax.grad(objective)
    hessian = jax.hessian(objective)
    if use_jit:
      gradient, hessian = jax.jit(gradient), jax.jit(hessian)
    np.testing.assert_allclose(
        gradient(logits), probabilities - np.asarray(labels), atol=2e-6
    )
    np.testing.assert_allclose(
        hessian(logits),
        np.diag(probabilities * (1 - probabilities)),
        atol=2e-6,
    )

  @parameterized.parameters(
      {
          'preds': np.array([-1e09, -1e-09]),
          'labels': np.array([1.0, 0.0]),
          'expected': 5e08,
      },
      {
          'preds': np.array([-1e09, -1e-09]),
          'labels': np.array([0.0, 1.0]),
          'expected': 0.3465736,
      },
      {
          'preds': np.array([1e09, 1e-09]),
          'labels': np.array([1.0, 0.0]),
          'expected': 0.3465736,
      },
      {
          'preds': np.array([1e09, 1e-09]),
          'labels': np.array([0.0, 1.0]),
          'expected': 5e08,
      },
      {
          'preds': np.array([-1e09, 1e-09]),
          'labels': np.array([1.0, 0.0]),
          'expected': 5e08,
      },
      {
          'preds': np.array([-1e09, 1e-09]),
          'labels': np.array([0.0, 1.0]),
          'expected': 0.3465736,
      },
      {
          'preds': np.array([1e09, -1e-09]),
          'labels': np.array([1.0, 0.0]),
          'expected': 0.3465736,
      },
      {
          'preds': np.array([1e09, -1e-09]),
          'labels': np.array([0.0, 1.0]),
          'expected': 5e08,
      },
      {
          'preds': np.array([0.0, 0.0]),
          'labels': np.array([1.0, 0.0]),
          'expected': 0.6931472,
      },
      {
          'preds': np.array([0.0, 0.0]),
          'labels': np.array([0.0, 1.0]),
          'expected': 0.6931472,
      },
  )
  def test_sigmoid_cross_entropy(self, preds, labels, expected):
    tested = jnp.mean(
        _classification.sigmoid_binary_cross_entropy(preds, labels)
    )
    np.testing.assert_allclose(tested, expected, rtol=1e-6, atol=1e-6)


class PolyLossTest(parameterized.TestCase):

  @parameterized.product(use_jit=(False, True), epsilon=(-0.5, 3.0))
  def test_soft_label_gradient_identity(self, use_jit, epsilon):
    logits = jnp.array([[0.3, -0.7, 1.2], [1.5, 0.2, -0.4]])
    labels = jnp.array([[0.2, 0.5, 0.3], [0.6, 0.1, 0.3]])
    probabilities = np.exp(np.asarray(logits))
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    target_probability = (probabilities * np.asarray(labels)).sum(
        axis=-1, keepdims=True
    )
    expected = probabilities - np.asarray(labels)
    expected -= epsilon * probabilities * (
        np.asarray(labels) - target_probability
    )

    def objective(values):
      return _classification.poly_loss_cross_entropy(
          values, labels, epsilon=epsilon
      ).sum()

    gradient = jax.grad(objective)
    if use_jit:
      gradient = jax.jit(gradient)
    actual = gradient(logits)
    np.testing.assert_allclose(actual, expected, atol=2e-6)
    np.testing.assert_allclose(actual.sum(axis=-1), 0, atol=2e-6)

  def setUp(self):
    super().setUp()
    self.logits = np.array([0.14, 1.456, 2.356, -0.124, -2.47])
    self.labels = np.array([0.1, 0.15, 0.2, 0.25, 0.3])

    self.batched_logits = np.array([[4.0, 2.0, 1.0], [0.0, 5.0, 1.0]])
    self.batched_labels = np.array([[1.0, 0.0, 0.0], [0.0, 0.8, 0.2]])
    # all expected values are computed using tf version of `poly1_cross_entropy`
    # see page 10 here https://arxiv.org/pdf/2204.12511.pdf for more

  @parameterized.parameters(
      (jnp.float8_e5m2, 1.0),
      (jnp.bfloat16, 4.0),
      (jnp.bfloat16, 6.0),
      (jnp.float16, 4.25),
      (jnp.float32, 2.78125),
      (jnp.float32, 10.0),
      (jnp.float32, 20.0),
  )
  def test_confident_prediction_keeps_loss_and_gradient(self, dtype, margin):
    logits = jnp.array([margin, 0], dtype=dtype)
    labels = jnp.array([1, 0], dtype=dtype)
    loss = functools.partial(
        _classification.poly_loss_cross_entropy, labels=labels, epsilon=-1.0
    )
    value, grad = jax.jit(jax.value_and_grad(loss))(logits)
    q = 1 / (1 + np.exp(margin))
    expected_loss = np.log1p(np.exp(-margin)) - q
    min_rtol = 1e-5 if jax.default_backend() == 'tpu' else 2e-6
    rtol = max(2 * float(jnp.finfo(dtype).eps), min_rtol)
    self.assertEqual(value.dtype, dtype)
    np.testing.assert_allclose(value, expected_loss, rtol=rtol, atol=0)
    np.testing.assert_allclose(grad, [-q**2, q**2], rtol=rtol, atol=0)

  def test_masked_soft_labels_and_traced_epsilon(self):
    logits = jnp.array([[[7, 0], [-1, 80]], [[3, 2], [1, 0]]], jnp.bfloat16)
    labels = jnp.array(
        [[[0.999, 0.001], [0, 0]], [[0, 1], [0, 0]]], dtype=jnp.float32
    )
    mask = jnp.array([[[1, 1], [1, 0]], [[0, 0], [0, 0]]], dtype=bool)
    eps = jnp.array([-0.999, 0.5], dtype=jnp.float32)

    def loss(x, y, e):
      return _classification.poly_loss_cross_entropy(
          x, y, epsilon=e, axis=(1, 2), where=mask
      ).sum()

    value, (dx, dy, de) = jax.jit(jax.value_and_grad(loss, (0, 1, 2)))(
        logits, labels, eps
    )
    x = np.array([7., 0., -1.])
    y = np.asarray(labels[0], dtype=np.float64).ravel()[:3]
    p = np.exp(x) / np.sum(np.exp(x))
    e = float(eps[0])
    per_class = -np.log(p) + e * (1 - p)
    expected_dx = p * y.sum() - y + e * p * (p @ y - y)
    self.assertEqual(value.dtype, labels.dtype)
    np.testing.assert_allclose(value, y @ per_class, rtol=2e-6)
    np.testing.assert_allclose(dx[0].ravel()[:3], expected_dx, rtol=0.008)
    np.testing.assert_allclose(dy[0].ravel()[:3], per_class, rtol=2e-5)
    np.testing.assert_allclose(de, [y @ (1 - p), 0.], rtol=2e-6)
    for gradient in (dx, dy):
      np.testing.assert_array_equal(np.asarray(gradient)[~np.asarray(mask)], 0.)

  def test_where_broadcasts_over_classes(self):
    logits = jnp.array([[3., 1.], [2., 4.]])
    labels = jnp.array([[1., 0.], [1., 0.]])
    # Only the target class is visible in each row, so both losses are zero.
    result = _classification.poly_loss_cross_entropy(
        logits, labels, where=jnp.array([True, False])
    )
    np.testing.assert_array_equal(result, [0., 0.])

  @parameterized.parameters(2.0, -1.0, -2.0)
  def test_confident_prediction_float64(self, epsilon):
    margin = 3.0
    with utils.x64_precision(True):
      logits = jnp.array([margin, 0.0], dtype=jnp.float64)
      labels = jnp.array([1.0, 0.0], dtype=jnp.float64)
      value, grad = jax.value_and_grad(_classification.poly_loss_cross_entropy)(
          logits, labels, epsilon=epsilon
      )
      q = 1 / (1 + np.exp(margin))  # Probability of the second class.
      expected_loss = np.log1p(np.exp(-margin)) + epsilon * q
      expected_grad = q * (1 + epsilon * (1 - q))
      self.assertEqual(value.dtype, jnp.float64)
      np.testing.assert_allclose(value, expected_loss, rtol=1e-13, atol=0)
      np.testing.assert_allclose(
          grad, [-expected_grad, expected_grad], rtol=1e-13, atol=0
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='float32',
          dtype=jnp.float32,
          x64=False,
          value_rtol=2e-6,
          deriv_rtol=2e-6,
          tpu_rtol=1e-5,
      ),
      dict(
          testcase_name='float64',
          dtype=jnp.float64,
          x64=True,
          value_rtol=1e-13,
          deriv_rtol=1e-14,
          tpu_rtol=1e-13,
      ),
  )
  def test_confident_prediction_near_threshold_derivatives(
      self, dtype, x64, value_rtol, deriv_rtol, tpu_rtol
  ):
    # 89/32 = 2.78125 is exact in binary float and just above ln(16), placing
    # q = 1 / (1 + exp(margin)) ~= 0.0583 near the upper bound of the confident
    # branch (q < 1/17), where higher-order series terms affect accuracy.
    margin = 2.78125
    q = 1 / (1 + np.exp(margin))
    # For epsilon = -1 and logits [m, 0] with labels [1, 0]:
    #   L(m) = -log(1 - q) - q, dL/dm = -q**2, d^2L/dm^2 = 2 * q**2 * (1 - q).
    expected_loss = np.log1p(np.exp(-margin)) - q
    expected_grad = -(q**2)
    expected_second_deriv = 2 * (q**2) * (1 - q)

    def loss_fn(m):
      logits = jnp.stack([m, jnp.zeros_like(m)])
      labels = jnp.array([1.0, 0.0], dtype=dtype)
      return _classification.poly_loss_cross_entropy(
          logits, labels, epsilon=-1.0
      )

    with utils.x64_precision(x64):
      m = jnp.asarray(margin, dtype=dtype)
      value, grad = jax.jit(jax.value_and_grad(loss_fn))(m)
      second_deriv = jax.jit(jax.grad(jax.grad(loss_fn)))(m)

      is_tpu = jax.default_backend() == 'tpu'
      v_rtol = tpu_rtol if is_tpu else value_rtol
      d_rtol = tpu_rtol if is_tpu else deriv_rtol
      self.assertEqual(value.dtype, dtype)
      np.testing.assert_allclose(value, expected_loss, rtol=v_rtol, atol=0)
      np.testing.assert_allclose(grad, expected_grad, rtol=d_rtol, atol=0)
      np.testing.assert_allclose(
          second_deriv, expected_second_deriv, rtol=d_rtol, atol=0
      )

  @parameterized.parameters(
      {'eps': 2, 'expected': 4.5317},
      {'eps': 1, 'expected': 3.7153},
      {'eps': -1, 'expected': 2.0827},
      {'eps': 0, 'expected': 2.8990},
      {'eps': -0.5, 'expected': 2.4908},
      {'eps': 1.15, 'expected': 3.8378},
      {'eps': 1.214, 'expected': 3.8900},
      {'eps': 5.45, 'expected': 7.3480},
  )
  def test_scalar(self, eps, expected):
    np.testing.assert_allclose(
        jax.jit(_classification.poly_loss_cross_entropy)(
            self.logits, self.labels, epsilon=eps
        ),
        expected,
        atol=1e-4,
    )

  @parameterized.parameters(
      {'eps': 2, 'expected': np.array([0.4823, 1.2567])},
      {'eps': 1, 'expected': np.array([0.3261, 1.0407])},
      {'eps': 0, 'expected': np.array([0.1698, 0.8247])},
      {'eps': -0.5, 'expected': np.array([0.0917, 0.7168])},
      {'eps': 1.15, 'expected': np.array([0.3495, 1.0731])},
      {'eps': 1.214, 'expected': np.array([0.3595, 1.0870])},
      {'eps': 5.45, 'expected': np.array([1.0211, 2.0018])},
  )
  def test_batched(self, eps, expected):
    np.testing.assert_allclose(
        jax.jit(_classification.poly_loss_cross_entropy)(
            self.batched_logits, self.batched_labels, epsilon=eps
        ),
        expected,
        atol=1e-4,
    )

  @parameterized.parameters(
      {
          'logits': np.array(
              [[4.0, 2.0, 1.0], [0.0, 5.0, 1.0], [0.134, 1.234, 3.235]]
          ),
          'labels': np.array(
              [[1.0, 0.0, 0.0], [0.0, 0.8, 0.2], [0.34, 0.33, 0.33]]
          ),
      },
      {
          'logits': np.array([[4.0, 2.0, 1.0], [0.0, 5.0, 1.0]]),
          'labels': np.array([[1.0, 0.0, 0.0], [0.0, 0.8, 0.2]]),
      },
      {
          'logits': np.array(
              [[4.0, 2.0, 1.0, 0.134, 1.3515], [0.0, 5.0, 1.0, 0.5215, 5.616]]
          ),
          'labels': np.array(
              [[0.5, 0.0, 0.0, 0.0, 0.5], [0.0, 0.12, 0.2, 0.56, 0.12]]
          ),
      },
      {'logits': np.array([1.89, 2.39]), 'labels': np.array([0.34, 0.66])},
      {'logits': np.array([0.314]), 'labels': np.array([1.0])},
  )
  def test_equals_to_cross_entropy_when_eps0(self, logits, labels):
    np.testing.assert_allclose(
        jax.jit(_classification.poly_loss_cross_entropy)(
            logits, labels, epsilon=0.0
        ),
        jax.jit(_classification.softmax_cross_entropy)(logits, labels),
        atol=1e-4,
    )

  @parameterized.parameters({'size': 5}, {'size': 10})
  def test_mask(self, size):
    preds = np.random.normal(size=size)
    targets = np.random.dirichlet(np.ones(size))
    mask = np.random.randint(2, size=size, dtype=bool)
    x = _classification.poly_loss_cross_entropy(preds[mask], targets[mask])
    y = _classification.poly_loss_cross_entropy(preds, targets, where=mask)
    np.testing.assert_allclose(x, y, atol=1e-4)

  @parameterized.parameters(
      {'axis': 0, 'shape': [4, 5, 6]},
      {'axis': 1, 'shape': [4, 5, 6]},
      {'axis': 2, 'shape': [4, 5, 6]},
  )
  def test_axis(self, shape, axis):
    preds = np.random.normal(size=shape)
    targets = np.random.dirichlet(np.ones(shape[-1]), size=shape[:-1])
    x = _classification.poly_loss_cross_entropy(preds, targets, axis=axis)
    y = _classification.poly_loss_cross_entropy(
        np.moveaxis(preds, axis, -1),
        np.moveaxis(targets, axis, -1),
    )
    np.testing.assert_allclose(x, y, atol=1e-4)


class HingeTest(parameterized.TestCase):

  @parameterized.parameters(False, True)
  def test_multiclass_gradient_selects_violating_competitor(self, use_jit):
    scores = jnp.array([[0.2, 1.7, -0.5], [3.0, 0.3, -1.0],
                        [-2.0, 1.2, 0.5]])
    labels = jnp.array([0, 0, 2])

    def objective(values):
      return _classification.multiclass_hinge_loss(values, labels).sum()

    gradient = jax.grad(objective)
    if use_jit:
      gradient = jax.jit(gradient)
    np.testing.assert_array_equal(
        gradient(scores), [[-1, 1, 0], [0, 0, 0], [0, 1, -1]]
    )

  @parameterized.parameters(False, True)
  def test_binary_gradient_on_both_sides_of_margin(self, use_jit):
    scores = jnp.array([-2.0, -2.0, 0.25, 2.0, 2.0])
    targets = jnp.array([1.0, -1.0, 1.0, 1.0, -1.0])
    gradient = jax.grad(
        lambda values: _classification.hinge_loss(values, targets).sum()
    )
    if use_jit:
      gradient = jax.jit(gradient)
    np.testing.assert_array_equal(gradient(scores), [-1, 0, -1, 0, 1])

  def test_binary(self):
    label = jnp.array(1)
    signed_label = jnp.array(2.0 * label - 1.0)
    score = jnp.array(10.0)

    def reference_impl(label, logit):
      return jax.nn.relu(1 - logit * (2.0 * label - 1.0))

    expected = reference_impl(label, score)
    result = _classification.hinge_loss(score, signed_label)
    np.testing.assert_allclose(result, expected, atol=1e-4)

  def test_batched_binary(self):
    labels = jnp.array([1, 0])
    signed_labels = jnp.array(2.0 * labels - 1.0)
    scores = jnp.array([10.0, 20.0])

    def reference_impl(label, logit):
      return jax.nn.relu(1 - logit * (2.0 * label - 1.0))

    expected = jax.vmap(reference_impl)(labels, scores)
    # no need to vmap the optax loss. leading dimensions automatically handled.
    result = _classification.hinge_loss(scores, signed_labels)
    np.testing.assert_allclose(result, expected, atol=1e-4)

  def test_multi_class(self):
    label = jnp.array(1)
    scores = jnp.array([10.0, 3.0])

    def reference_impl(label, scores):
      one_hot_label = jax.nn.one_hot(label, scores.shape[-1])
      return jnp.max(scores + 1.0 - one_hot_label) - scores[label]

    expected = reference_impl(label, scores)
    result = _classification.multiclass_hinge_loss(scores, label)
    np.testing.assert_allclose(result, expected, atol=1e-4)

  def test_batched_multi_class(self):
    label = jnp.array([1, 0])
    scores = jnp.array([[10.0, 3.0], [11.0, -2.0]])

    def reference_impl(label, scores):
      one_hot_label = jax.nn.one_hot(label, scores.shape[-1])
      return jnp.max(scores + 1.0 - one_hot_label) - scores[label]

    expected = jax.vmap(reference_impl)(label, scores)
    # no need to vmap the optax loss. leading dimensions automatically handled.
    result = _classification.multiclass_hinge_loss(scores, label)
    np.testing.assert_allclose(result, expected, atol=1e-4)


class SparsemaxTest(parameterized.TestCase):

  @parameterized.parameters(False, True)
  def test_binary_gradient_and_curvature_across_support(self, use_jit):
    logits = jnp.array([-2.0, -0.4, 0.3, 2.0])
    labels = jnp.array([0, 1, 0, 1])

    def objective(values):
      return _classification.sparsemax_loss(values, labels).sum()

    gradient = jax.grad(objective)
    hessian = jax.hessian(objective)
    if use_jit:
      gradient, hessian = jax.jit(gradient), jax.jit(hessian)
    np.testing.assert_allclose(gradient(logits), [0, -0.7, 0.65, 0], atol=2e-6)
    np.testing.assert_allclose(
        hessian(logits), np.diag([0, 0.5, 0.5, 0]), atol=2e-6
    )

  def test_binary(self):
    label = 1
    score = 10.0

    def reference_impl(label, logit):
      scores = -(2 * label - 1) * logit
      if scores <= -1.0:
        return 0.0
      elif scores >= 1.0:
        return scores
      else:
        return (scores + 1.0) ** 2 / 4

    expected = reference_impl(label, score)
    result = _classification.sparsemax_loss(
        jnp.asarray(score), jnp.asarray(label)
    )
    np.testing.assert_allclose(result, expected, atol=1e-4)

  def test_batched_binary(self):
    labels = jnp.array([1, 0])
    scores = jnp.array([10.0, 20.0])

    def reference_impl(label, logit):
      scores = -(2 * label - 1) * logit
      if scores <= -1.0:
        return 0.0
      elif scores >= 1.0:
        return scores
      else:
        return (scores + 1.0) ** 2 / 4

    expected = jnp.asarray([
        reference_impl(labels[0], scores[0]),
        reference_impl(labels[1], scores[1]),
    ])
    # in the optax loss the leading dimensions are automatically handled.
    result = _classification.sparsemax_loss(scores, labels)
    np.testing.assert_allclose(result, expected, atol=1e-4)

  def test_multi_class_zero_loss(self):
    # Check that putting large scores on the correct class gives a zero loss.
    labels = jnp.array([1, 0, 2])
    scores = jnp.array([[0.0, 1e5, 0.0], [1e5, 0.0, 0.0], [0.0, 0.0, 1e5]])
    losses = _classification.multiclass_sparsemax_loss(scores, labels)
    np.testing.assert_allclose(losses, np.array([0.0, 0.0, 0.0]), atol=1e-4)

  def test_multi_class_gradient(self):
    # Check that the gradient is correct.
    def loss_mean(scores, labels):
      return jnp.mean(_classification.multiclass_sparsemax_loss(scores, labels))

    labels = jnp.array([1, 0, 2])
    scores = jnp.array([[0.0, 1e5, 0.0], [1e5, 0.0, 0.0], [0.0, 0.0, 1e5]])
    grad = jax.grad(loss_mean)(scores, labels)
    projection_vmap = jax.vmap(projections.projection_simplex)
    grad_expected = projection_vmap(scores) - jax.nn.one_hot(labels, 3)
    np.testing.assert_allclose(grad, grad_expected, atol=1e-4)


class GeneralizedKLDivergenceTest(parameterized.TestCase):

  @parameterized.parameters(False, True)
  def test_unnormalized_gradient_and_curvature(self, use_jit):
    log_predictions = jnp.array([-0.8, 0.4, 1.2])
    targets = jnp.array([0.2, 1.3, 2.5])

    def objective(values):
      return _classification.generalized_kl_divergence(values, targets)

    gradient = jax.grad(objective)
    hessian = jax.hessian(objective)
    if use_jit:
      gradient, hessian = jax.jit(gradient), jax.jit(hessian)
    probabilities = np.exp(np.asarray(log_predictions))
    np.testing.assert_allclose(
        gradient(log_predictions),
        probabilities - np.asarray(targets),
        atol=2e-6,
    )
    np.testing.assert_allclose(
        hessian(log_predictions), np.diag(probabilities), atol=2e-6
    )

  def setUp(self):
    super().setUp()
    self.log_ps = np.array([
        [-2.9957, -3.5066, -3.9120, -1.2040, -0.6931, -2.3026],
        [-1.6094, -1.6094, -1.6094, -2.3026, -1.8971, -1.8971],
    ])
    self.qs = np.array(
        [[0.2, 0.2, 0.2, 0.1, 0.15, 0.15], [0.05, 0.03, 0.02, 0.3, 0.5, 0.0]]
    )

    # Computed generalized kullback-leibler divergence of P from Q.
    self.exp = np.array([0.88757247, 0.859308])

  def test_scalar(self):
    np.testing.assert_allclose(
        jax.jit(_classification.generalized_kl_divergence)(
            self.log_ps[0], self.qs[0]
        ),
        self.exp[0],
        atol=1e-4,
    )

  def test_batched(self):
    np.testing.assert_allclose(
        jax.jit(_classification.generalized_kl_divergence)(
            self.log_ps, self.qs
        ),
        self.exp,
        atol=1e-4,
    )

  @parameterized.parameters({'size': 5}, {'size': 10})
  def test_mask(self, size):
    preds = np.random.normal(size=size)
    targets = np.random.dirichlet(np.ones(size))
    mask = np.random.randint(2, size=size, dtype=bool)
    x = _classification.generalized_kl_divergence(preds[mask], targets[mask])
    y = _classification.generalized_kl_divergence(preds, targets, where=mask)
    np.testing.assert_allclose(x, y, atol=1e-4)

  @parameterized.parameters(
      {'axis': 0, 'shape': [4, 5, 6]},
      {'axis': 1, 'shape': [4, 5, 6]},
      {'axis': 2, 'shape': [4, 5, 6]},
  )
  def test_axis(self, shape, axis):
    preds = np.random.normal(size=shape)
    targets = np.random.dirichlet(np.ones(shape[-1]), size=shape[:-1])
    x = _classification.generalized_kl_divergence(preds, targets, axis=axis)
    y = _classification.generalized_kl_divergence(
        np.moveaxis(preds, axis, -1),
        np.moveaxis(targets, axis, -1),
    )
    np.testing.assert_allclose(x, y, atol=1e-4)

  def test_deprecated_alias(self):
    with self.assertWarnsRegex(DeprecationWarning,
                               'use generalized_kl_divergence'):
      x = _classification.convex_kl_divergence(self.log_ps[0], self.qs[0])
    y = _classification.generalized_kl_divergence(self.log_ps[0], self.qs[0])
    np.testing.assert_allclose(x, y, atol=1e-4)

  def test_near_equality_nonnegative_and_accurate(self):
    targets = jnp.array([0.2, 0.3, 0.5], dtype=jnp.float32)
    delta = jnp.array([1e-4, -1e-4, 5e-5], dtype=jnp.float32)
    log_preds = jnp.log(targets) + delta
    val, (g_pred, g_tgt) = jax.jit(
        jax.value_and_grad(
            _classification.generalized_kl_divergence, argnums=(0, 1)
        )
    )(log_preds, targets)
    self.assertGreater(float(val), 0.0)
    t64 = np.asarray(targets, dtype=np.float64)
    d64 = np.asarray(log_preds - jnp.log(targets), dtype=np.float64)
    np.testing.assert_allclose(
        d64, np.asarray(delta, dtype=np.float64), rtol=1e-2
    )
    ref = np.sum(t64 * (np.expm1(d64) - d64))
    np.testing.assert_allclose(val, ref, rtol=1e-3, atol=0.0)
    np.testing.assert_allclose(g_pred, t64 * np.expm1(d64), rtol=1e-3, atol=0.0)
    np.testing.assert_allclose(g_tgt, -d64, rtol=1e-3, atol=0.0)

    # Second derivative stays finite and matches exp(log_preds).
    h_pred = jax.grad(
        lambda lp: jnp.sum(
            jax.grad(_classification.generalized_kl_divergence)(lp, targets)
        )
    )(log_preds)
    np.testing.assert_allclose(h_pred, np.exp(np.asarray(log_preds)), rtol=1e-3)

    # Large |d| >= 0.5 branch: verify value and both gradients.
    log_preds_far = jnp.array([0.5, -2.5, 0.2], dtype=jnp.float32)
    val_far, (g_pred_far, g_tgt_far) = jax.value_and_grad(
        _classification.generalized_kl_divergence, argnums=(0, 1)
    )(log_preds_far, targets)
    lp_far64 = np.asarray(log_preds_far, dtype=np.float64)
    ref_far = np.sum(t64 * (np.log(t64) - lp_far64) + np.exp(lp_far64) - t64)
    np.testing.assert_allclose(val_far, ref_far, rtol=1e-4, atol=0.0)
    np.testing.assert_allclose(
        g_pred_far, np.exp(lp_far64) - t64, rtol=1e-4, atol=0.0
    )
    np.testing.assert_allclose(
        g_tgt_far, np.log(t64) - lp_far64, rtol=1e-4, atol=0.0
    )

    # Zero targets (including log_predictions == -inf): exact values and grads.
    log_preds_z = jnp.array([-1.0, -2.0, -jnp.inf], dtype=jnp.float32)
    targets_z = jnp.array([0.5, 0.0, 0.0], dtype=jnp.float32)
    val_z, (g_pred_z, g_tgt_z) = jax.value_and_grad(
        _classification.generalized_kl_divergence, argnums=(0, 1)
    )(log_preds_z, targets_z)
    ref_z = 0.5 * (np.log(0.5) + 1.0) + np.exp(-1.0) - 0.5 + np.exp(-2.0)
    np.testing.assert_allclose(val_z, ref_z, rtol=1e-5, atol=0.0)
    np.testing.assert_allclose(
        g_pred_z, [np.exp(-1.0) - 0.5, np.exp(-2.0), 0.0], rtol=1e-5, atol=0.0
    )
    np.testing.assert_allclose(
        g_tgt_z, [np.log(0.5) + 1.0, 0.0, 0.0], rtol=1e-5, atol=0.0
    )

    # Low-precision dtypes stay non-negative and finite near equality.
    for dtype in (jnp.bfloat16, jnp.float16):
      t_low = targets.astype(dtype)
      lp_low = jnp.log(t_low) + jnp.array([1e-2, -1e-2, 5e-3], dtype=dtype)
      val_low = _classification.generalized_kl_divergence(lp_low, t_low)
      self.assertTrue(bool(jnp.isfinite(val_low)))
      self.assertGreaterEqual(float(val_low), 0.0)

    # Exact zero value and gradients (w.r.t. both inputs) at equality.
    exact_log_preds = jnp.log(targets)
    val_eq, (g_pred_eq, g_tgt_eq) = jax.value_and_grad(
        _classification.generalized_kl_divergence, argnums=(0, 1)
    )(exact_log_preds, targets)
    np.testing.assert_allclose(val_eq, 0.0, atol=0.0)
    np.testing.assert_allclose(g_pred_eq, 0.0, atol=0.0)
    np.testing.assert_allclose(g_tgt_eq, 0.0, atol=0.0)


class PerceptronTest(parameterized.TestCase):

  @parameterized.parameters(False, True)
  def test_multiclass_gradient_matches_perceptron_update(self, use_jit):
    scores = jnp.array([[0.2, 1.7, -0.5], [3.0, 0.3, -1.0],
                        [-2.0, 1.2, 0.5]])
    labels = jnp.array([0, 0, 2])

    def objective(values):
      return _classification.multiclass_perceptron_loss(values, labels).sum()

    gradient = jax.grad(objective)
    if use_jit:
      gradient = jax.jit(gradient)
    np.testing.assert_array_equal(
        gradient(scores), [[-1, 1, 0], [0, 0, 0], [0, 1, -1]]
    )

  @parameterized.parameters(False, True)
  def test_binary_gradient_updates_only_misclassified_scores(self, use_jit):
    scores = jnp.array([-2.0, 2.0, -0.25, 0.25])
    targets = jnp.array([1.0, 1.0, -1.0, -1.0])
    gradient = jax.grad(
        lambda values: _classification.perceptron_loss(values, targets).sum()
    )
    if use_jit:
      gradient = jax.jit(gradient)
    np.testing.assert_array_equal(gradient(scores), [-1, 0, 0, 1])

  def test_binary(self):
    label = jnp.array(1)
    signed_label = jnp.array(2.0 * label - 1.0)
    score = jnp.array(10.0)

    def reference_impl(label, logit):
      return jax.nn.relu(-logit * (2.0 * label - 1.0))

    expected = reference_impl(label, score)
    result = _classification.perceptron_loss(score, signed_label)
    np.testing.assert_allclose(result, expected, atol=1e-4)

  def test_batched_binary(self):
    labels = jnp.array([1, 0])
    signed_labels = jnp.array(2.0 * labels - 1.0)
    scores = jnp.array([10.0, 20.0])

    def reference_impl(label, logit):
      return jax.nn.relu(-logit * (2.0 * label - 1.0))

    expected = jax.vmap(reference_impl)(labels, scores)
    # no need to vmap the optax loss. leading dimensions automatically handled.
    result = _classification.perceptron_loss(scores, signed_labels)
    np.testing.assert_allclose(result, expected, atol=1e-4)

  def test_multi_class(self):
    label = jnp.array(1)
    scores = jnp.array([10.0, 3.0])

    def reference_impl(label, scores):
      return jnp.max(scores) - scores[label]

    expected = reference_impl(label, scores)
    result = _classification.multiclass_perceptron_loss(scores, label)
    np.testing.assert_allclose(result, expected, atol=1e-4)

  def test_batched_multi_class(self):
    label = jnp.array([1, 0])
    scores = jnp.array([[10.0, 3.0], [11.0, -2.0]])

    def reference_impl(label, scores):
      return jnp.max(scores) - scores[label]

    expected = jax.vmap(reference_impl)(label, scores)
    # no need to vmap the optax loss. leading dimensions automatically handled.
    result = _classification.multiclass_perceptron_loss(scores, label)
    np.testing.assert_allclose(result, expected, atol=1e-4)


class KLDivergenceTest(parameterized.TestCase):

  @parameterized.parameters(False, True)
  def test_gradients_in_log_prediction_and_target_coordinates(self, use_jit):
    log_predictions = jnp.array([-0.8, -1.4, -2.0])
    targets = jnp.array([0.2, 0.3, 0.5])
    gradient = jax.grad(_classification.kl_divergence, argnums=(0, 1))
    if use_jit:
      gradient = jax.jit(gradient)
    predicted_gradient, target_gradient = gradient(log_predictions, targets)
    np.testing.assert_allclose(predicted_gradient, -np.asarray(targets))
    np.testing.assert_allclose(
        target_gradient,
        np.log(np.asarray(targets)) - np.asarray(log_predictions) + 1,
        atol=2e-6,
    )

  def setUp(self):
    super().setUp()
    self.log_ps = np.array([
        [-2.9957, -3.5066, -3.9120, -1.2040, -0.6931, -2.3026],
        [-1.6094, -1.6094, -1.6094, -2.3026, -1.8971, -1.8971],
    ])
    self.qs = np.array(
        [[0.2, 0.2, 0.2, 0.1, 0.15, 0.15], [0.05, 0.03, 0.02, 0.3, 0.5, 0.0]]
    )
    # Computed kullback-leibler divergence of P from Q.
    self.exp = np.array([0.8875577, 0.7592807])

  def test_scalar(self):
    np.testing.assert_allclose(
        jax.jit(_classification.kl_divergence)(self.log_ps[0], self.qs[0]),
        self.exp[0],
        atol=1e-4,
    )

  def test_batched(self):
    np.testing.assert_allclose(
        jax.jit(_classification.kl_divergence)(self.log_ps, self.qs),
        self.exp,
        atol=1e-4,
    )

  @parameterized.parameters({'size': 5}, {'size': 10})
  def test_mask(self, size):
    preds = np.random.normal(size=size)
    targets = np.random.dirichlet(np.ones(size))
    mask = np.random.randint(2, size=size, dtype=bool)
    x = _classification.kl_divergence(preds[mask], targets[mask])
    y = _classification.kl_divergence(preds, targets, where=mask)
    np.testing.assert_allclose(x, y, atol=1e-4)

  @parameterized.parameters(
      {'axis': 0, 'shape': [4, 5, 6]},
      {'axis': 1, 'shape': [4, 5, 6]},
      {'axis': 2, 'shape': [4, 5, 6]},
  )
  def test_axis(self, shape, axis):
    preds = np.random.normal(size=shape)
    targets = np.random.dirichlet(np.ones(shape[-1]), size=shape[:-1])
    x = _classification.kl_divergence(preds, targets, axis=axis)
    y = _classification.kl_divergence(
        np.moveaxis(preds, axis, -1),
        np.moveaxis(targets, axis, -1),
    )
    np.testing.assert_allclose(x, y, atol=1e-4)

  def test_zero_target_no_nan(self):
    log_preds = jnp.array([-1.0, -2.0, -jnp.inf], dtype=jnp.float32)
    targets = jnp.array([0.5, 0.0, 0.0], dtype=jnp.float32)
    val, (g_pred, g_tgt) = jax.value_and_grad(
        _classification.kl_divergence, argnums=(0, 1)
    )(log_preds, targets)
    np.testing.assert_allclose(val, 0.5 * (np.log(0.5) + 1.0), rtol=1e-5)
    np.testing.assert_allclose(g_pred[0], -0.5, rtol=1e-5)
    np.testing.assert_allclose(g_tgt[0], np.log(0.5) + 2.0, rtol=1e-5)
    np.testing.assert_array_equal(g_pred[1:], 0.0)
    np.testing.assert_array_equal(g_tgt[1:], 0.0)


class KLDivergenceWithLogTargetsTest(parameterized.TestCase):

  @parameterized.parameters(False, True)
  def test_gradients_in_both_log_probability_arguments(self, use_jit):
    log_predictions = jnp.array([-0.8, -1.4, -2.0])
    log_targets = jnp.array([-1.6, -1.2, -0.7])
    gradient = jax.grad(
        _classification.kl_divergence_with_log_targets, argnums=(0, 1)
    )
    if use_jit:
      gradient = jax.jit(gradient)
    predicted_gradient, target_gradient = gradient(log_predictions, log_targets)
    probabilities = np.exp(np.asarray(log_targets))
    np.testing.assert_allclose(predicted_gradient, -probabilities, atol=2e-6)
    np.testing.assert_allclose(
        target_gradient,
        probabilities * (np.asarray(log_targets - log_predictions) + 1),
        atol=2e-6,
    )

  def setUp(self):
    super().setUp()
    self.log_ps = np.array([
        [-2.9957, -3.5066, -3.9120, -1.2040, -0.6931, -2.3026],
        [-1.6094, -1.6094, -1.6094, -2.3026, -1.8971, -1.8971],
    ])
    self.qs = np.array([
        [-1.6094, -1.6094, -1.6094, -2.3026, -1.8971, -1.8971],
        [-2.9957, -3.5066, -3.9120, -1.2040, -0.6931, -2.3026],
    ])
    # Computed kullback-leibler divergence of P from Q.
    self.exp = np.array([0.8875625, 0.7187435584901326])

  def test_scalar(self):
    np.testing.assert_allclose(
        jax.jit(_classification.kl_divergence_with_log_targets)(
            self.log_ps[0], self.qs[0]
        ),
        self.exp[0],
        atol=1e-4,
    )

  def test_batched(self):
    np.testing.assert_allclose(
        jax.jit(_classification.kl_divergence_with_log_targets)(
            self.log_ps, self.qs
        ),
        self.exp,
        atol=1e-4,
    )

  @parameterized.parameters({'size': 5}, {'size': 10})
  def test_mask(self, size):
    preds = np.random.normal(size=size)
    targets = np.log(np.random.dirichlet(np.ones(size)))
    mask = np.random.randint(2, size=size, dtype=bool)
    f = _classification.kl_divergence_with_log_targets
    x = f(preds[mask], targets[mask])
    y = f(preds, targets, where=mask)
    np.testing.assert_allclose(x, y, atol=1e-4)

  @parameterized.parameters(
      {'axis': 0, 'shape': [4, 5, 6]},
      {'axis': 1, 'shape': [4, 5, 6]},
      {'axis': 2, 'shape': [4, 5, 6]},
  )
  def test_axis(self, shape, axis):
    preds = np.random.normal(size=shape)
    targets = np.log(np.random.dirichlet(np.ones(shape[-1]), size=shape[:-1]))
    f = _classification.kl_divergence_with_log_targets
    x = f(preds, targets, axis=axis)
    y = f(
        np.moveaxis(preds, axis, -1),
        np.moveaxis(targets, axis, -1),
    )
    np.testing.assert_allclose(x, y, atol=1e-4)

  def test_zero_target_probability_no_nan(self):
    log_preds = jnp.array([-1.0, -2.0, -jnp.inf], dtype=jnp.float32)
    log_targets = jnp.array([-0.5, -jnp.inf, -jnp.inf], dtype=jnp.float32)
    val, (g_pred, g_tgt) = jax.value_and_grad(
        _classification.kl_divergence_with_log_targets, argnums=(0, 1)
    )(log_preds, log_targets)
    p0 = np.exp(-0.5)
    np.testing.assert_allclose(val, p0 * (-0.5 - (-1.0)), rtol=1e-5)
    np.testing.assert_allclose(g_pred[0], -p0, rtol=1e-5)
    np.testing.assert_allclose(
        g_tgt[0], p0 * ((-0.5 - (-1.0)) + 1.0), rtol=1e-5
    )
    np.testing.assert_array_equal(g_pred[1:], 0.0)
    np.testing.assert_array_equal(g_tgt[1:], 0.0)


class KLDivergenceWithLogitsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._vg_sum = jax.jit(
        jax.value_and_grad(
            lambda c, a: jnp.sum(
                _classification.kl_divergence_with_logits(c, a)
            ),
            argnums=(0, 1),
        )
    )
    self._vg = jax.jit(
        jax.value_and_grad(
            _classification.kl_divergence_with_logits, argnums=(0, 1)
        )
    )
    self._ref_vg = jax.jit(
        jax.value_and_grad(
            lambda c, a: _classification.kl_divergence_with_log_targets(
                jax.nn.log_softmax(c), jax.nn.log_softmax(a)
            ),
            argnums=(0, 1),
        )
    )

  def _assert_zero_loss_and_grads(self, logits, target_logits):
    val, (g_pred, g_tgt) = self._vg_sum(logits, target_logits)
    self.assertEqual(float(val), 0.0)
    np.testing.assert_array_equal(g_pred, np.zeros_like(g_pred))
    np.testing.assert_array_equal(g_tgt, np.zeros_like(g_tgt))

  def test_identical_and_shifted_logits_exact_zero(self):
    rng = np.random.default_rng(0)
    logits = jnp.asarray(rng.normal(size=(8, 1024)), dtype=jnp.float32)
    self._assert_zero_loss_and_grads(logits, logits)

    # Exact constant shifts (no rounding when adding shift) also yield exact 0.
    grid_logits = jnp.round(logits * 8.0) / 8.0
    for shift in (3.5, -12.0):
      self._assert_zero_loss_and_grads(grid_logits, grid_logits + shift)

  def test_close_distributions_nonnegative_and_accurate(self):
    rng = np.random.default_rng(42)
    logits = jnp.asarray(rng.normal(size=(16, 256)), dtype=jnp.float32)
    eps = jnp.asarray(rng.normal(size=(16, 256)) * 1e-4, dtype=jnp.float32)
    target_logits = logits + eps
    val = jax.jit(_classification.kl_divergence_with_logits)(
        logits, target_logits
    )
    self.assertTrue(bool(jnp.all(val >= 0.0)))
    c64 = np.asarray(logits, dtype=np.float64)
    a64 = np.asarray(target_logits, dtype=np.float64)
    c_shift = c64 - c64.max(-1, keepdims=True)
    a_shift = a64 - a64.max(-1, keepdims=True)
    log_q = c_shift - np.log(np.sum(np.exp(c_shift), -1, keepdims=True))
    log_p = a_shift - np.log(np.sum(np.exp(a_shift), -1, keepdims=True))
    ref = np.sum(np.exp(log_p) * (log_p - log_q), axis=-1)
    atol = 2e-9 if jax.default_backend() == 'tpu' else 0.0
    np.testing.assert_allclose(val, ref, rtol=1e-3, atol=atol)

    # Small non-max perturbation must not be rounded away by max-shifting.
    c_small = jnp.array([0.1, 16.0], dtype=jnp.float32)
    a_small = jnp.array([0.1 + 5e-7, 16.0], dtype=jnp.float32)
    kl_small, (g_pred_s, g_tgt_s) = self._vg(c_small, a_small)
    c64_s = np.asarray(c_small, dtype=np.float64)
    a64_s = np.asarray(a_small, dtype=np.float64)
    q0 = 1.0 / (1.0 + np.exp(c64_s[1] - c64_s[0]))
    delta_s = a64_s[0] - c64_s[0]
    ref_small = 0.5 * q0 * (1.0 - q0) * (delta_s**2)
    ref_g0 = q0 * (1.0 - q0) * delta_s
    self.assertGreater(float(kl_small), 0.0)
    np.testing.assert_allclose(kl_small, ref_small, rtol=1e-2, atol=0.0)
    np.testing.assert_allclose(
        g_pred_s, np.array([-ref_g0, ref_g0]), rtol=1e-2, atol=0.0
    )
    np.testing.assert_allclose(
        g_tgt_s, np.array([ref_g0, -ref_g0]), rtol=1e-2, atol=0.0
    )

  def test_bf16_and_f16_extreme_regimes(self):
    # Deterministic bf16 case where delta_max <= 1 and e_sum = -0.75 <= -0.5,
    # exercising the fallback away from log1p(e_sum).
    logits_bf16 = jnp.array([0.0, 0.0, 0.0, 0.0], dtype=jnp.bfloat16)
    target_bf16 = jnp.array([0.0, -20.0, -20.0, -20.0], dtype=jnp.bfloat16)
    kl_bf16, (g_pred_bf16, g_tgt_bf16) = self._vg(logits_bf16, target_bf16)
    np.testing.assert_allclose(kl_bf16, np.log(4.0), rtol=2e-2)
    np.testing.assert_allclose(
        g_pred_bf16, jnp.array([-0.75, 0.25, 0.25, 0.25]), rtol=2e-2, atol=1e-2
    )
    np.testing.assert_allclose(g_tgt_bf16, jnp.zeros(4), atol=2e-2)

    # Opposite large constant offsets in float16 must not overflow.
    base = jnp.array([0.0, 1.0], dtype=jnp.float16)
    self._assert_zero_loss_and_grads(
        base + jnp.float16(40000.0), base - jnp.float16(40000.0)
    )

    # Large opposite non-constant float16 logits: [0, -40000] vs [-40000, 0].
    c_opp = jnp.array([0.0, -40000.0], dtype=jnp.float16)
    a_opp = jnp.array([-40000.0, 0.0], dtype=jnp.float16)
    kl_opp, (g_pred_opp, g_tgt_opp) = self._vg(c_opp, a_opp)
    np.testing.assert_allclose(kl_opp, 40000.0, rtol=1e-2)
    np.testing.assert_allclose(
        g_pred_opp, jnp.array([1.0, -1.0]), rtol=1e-2, atol=1e-2
    )
    np.testing.assert_allclose(g_tgt_opp, jnp.zeros(2), atol=1e-2)

    # Finite float16 logits where logits - max overflows to -inf: KL = 0.
    self._assert_zero_loss_and_grads(
        jnp.array([-35000.0, 35000.0], dtype=jnp.float16),
        jnp.array([-30000.0, 30000.0], dtype=jnp.float16),
    )

  def test_extreme_logits_no_overflow_or_nan(self):
    logits = jnp.array([0.0, 100.0], dtype=jnp.float32)
    target_logits = jnp.array([100.0, 0.0], dtype=jnp.float32)
    val, (g_pred, g_tgt) = self._vg(logits, target_logits)
    np.testing.assert_allclose(val, 100.0, rtol=1e-4)
    np.testing.assert_allclose(
        g_pred, jnp.array([-1.0, 1.0]), rtol=1e-4, atol=1e-5
    )
    np.testing.assert_allclose(g_tgt, jnp.zeros(2), atol=1e-5)

    # Second-order derivatives must stay finite when use_expm1 is False.
    hess = jax.jit(
        jax.jacrev(
            jax.grad(_classification.kl_divergence_with_logits, argnums=(0, 1)),
            argnums=(0, 1),
        )
    )(logits, target_logits)
    for row in hess:
      for block in row:
        self.assertTrue(bool(jnp.all(jnp.isfinite(block))))

  def test_gradients_match_reference(self):
    # 1. Small log-ratio regime (|log_ratio| < 0.5) and large log-ratio regime.
    cases = [
        (
            jnp.array([0.4, -0.2, 0.9, -0.5], dtype=jnp.float32),
            jnp.array([0.3, -0.1, 0.7, -0.4], dtype=jnp.float32),
        ),
        (
            jnp.array([3.0, -2.0, 0.5, -1.5], dtype=jnp.float32),
            jnp.array([-1.0, 2.5, -0.5, 2.0], dtype=jnp.float32),
        ),
    ]
    for logits, target_logits in cases:
      _, (g_pred, g_tgt) = self._vg(logits, target_logits)
      _, (ref_g_pred, ref_g_tgt) = self._ref_vg(logits, target_logits)
      np.testing.assert_allclose(g_pred, ref_g_pred, rtol=1e-3, atol=1e-4)
      np.testing.assert_allclose(g_tgt, ref_g_tgt, rtol=1e-3, atol=1e-4)

    # 2. Multi-dimensional with tuple axis and where mask.
    rng = np.random.default_rng(3)
    c_nd = jnp.asarray(rng.normal(size=(2, 3, 4)), dtype=jnp.float32)
    a_nd = jnp.asarray(rng.normal(size=(2, 3, 4)), dtype=jnp.float32)
    mask = jnp.ones((2, 3, 4), dtype=jnp.bool_).at[0, :, 0].set(False)
    g_pred_nd, g_tgt_nd = jax.jit(
        jax.grad(
            lambda c, a: jnp.sum(
                _classification.kl_divergence_with_logits(
                    c, a, axis=(0, 2), where=mask
                )
            ),
            argnums=(0, 1),
        )
    )(c_nd, a_nd)
    ref_g_pred_nd, ref_g_tgt_nd = jax.jit(
        jax.grad(
            lambda c, a: jnp.sum(
                _classification.kl_divergence_with_log_targets(
                    jax.nn.log_softmax(c, axis=(0, 2), where=mask),
                    jax.nn.log_softmax(a, axis=(0, 2), where=mask),
                    axis=(0, 2),
                    where=mask,
                )
            ),
            argnums=(0, 1),
        )
    )(c_nd, a_nd)
    np.testing.assert_allclose(g_pred_nd, ref_g_pred_nd, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(g_tgt_nd, ref_g_tgt_nd, rtol=1e-3, atol=1e-4)
    np.testing.assert_array_equal(g_pred_nd[0, :, 0], 0.0)
    np.testing.assert_array_equal(g_tgt_nd[0, :, 0], 0.0)

  @parameterized.parameters({'size': 5}, {'size': 10})
  def test_mask(self, size):
    rng = np.random.default_rng(size)
    logits = rng.normal(size=size).astype(np.float32)
    target_logits = rng.normal(size=size).astype(np.float32)
    mask = np.ones(size, dtype=bool)
    mask[0] = False
    x = _classification.kl_divergence_with_logits(
        logits[mask], target_logits[mask]
    )
    y = _classification.kl_divergence_with_logits(
        logits, target_logits, where=mask
    )
    np.testing.assert_allclose(x, y, rtol=1e-3, atol=1e-4)

  @parameterized.parameters(
      {'axis': 0, 'shape': [4, 5, 6]},
      {'axis': 1, 'shape': [4, 5, 6]},
      {'axis': 2, 'shape': [4, 5, 6]},
      {'axis': (0, 2), 'shape': [4, 5, 6]},
      {'axis': None, 'shape': [4, 5, 6]},
  )
  def test_axis(self, shape, axis):
    rng = np.random.default_rng(1)
    logits = rng.normal(size=shape).astype(np.float32)
    target_logits = rng.normal(size=shape).astype(np.float32)
    x = _classification.kl_divergence_with_logits(
        logits, target_logits, axis=axis
    )
    expected = _classification.kl_divergence_with_log_targets(
        jax.nn.log_softmax(logits, axis=axis),
        jax.nn.log_softmax(target_logits, axis=axis),
        axis=axis,
    )
    np.testing.assert_allclose(x, expected, rtol=1e-3, atol=1e-4)

  def test_empty_axis(self):
    empty = jnp.zeros((2, 0), dtype=jnp.float32)
    val, (g_pred, g_tgt) = self._vg_sum(empty, empty)
    self.assertEqual(float(val), 0.0)
    self.assertEqual(g_pred.shape, (2, 0))
    self.assertEqual(g_tgt.shape, (2, 0))
    res = _classification.kl_divergence_with_logits(empty, empty, axis=-1)
    np.testing.assert_array_equal(res, jnp.zeros((2,), dtype=jnp.float32))

  def test_neg_inf_and_nan_logits(self):
    # Both logits and target_logits masked with -inf at index 0.
    logits = jnp.array([-jnp.inf, 0.5, -0.3], dtype=jnp.float32)
    target_logits = jnp.array([-jnp.inf, 0.2, 0.1], dtype=jnp.float32)
    kl, (g_pred, g_tgt) = self._vg(logits, target_logits)
    exp_kl, (exp_g_pred, exp_g_tgt) = self._vg(logits[1:], target_logits[1:])
    np.testing.assert_allclose(kl, exp_kl, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(g_pred[1:], exp_g_pred, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(g_tgt[1:], exp_g_tgt, rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(g_pred[0], 0.0)
    np.testing.assert_array_equal(g_tgt[0], 0.0)

    # Target logit is -inf while predicted logit is finite: finite KL & grads.
    logits_fin = jnp.array([0.1, 0.5, -0.3], dtype=jnp.float32)
    kl_z, (g_pred_z, g_tgt_z) = self._vg(logits_fin, target_logits)
    ref_z, (ref_gp_z, ref_gt_z) = self._ref_vg(logits_fin, target_logits)
    np.testing.assert_allclose(kl_z, ref_z, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(g_pred_z, ref_gp_z, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(g_tgt_z, ref_gt_z, rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(g_tgt_z[0], 0.0)

    # Predicted logit is -inf while target logit is finite: +inf KL, NaN grads.
    kl_inf, (g_pred_inf, g_tgt_inf) = self._vg(
        logits, jnp.array([0.1, 0.2, 0.1], dtype=jnp.float32)
    )
    self.assertTrue(bool(jnp.isposinf(kl_inf)))
    self.assertTrue(bool(jnp.all(jnp.isnan(g_pred_inf))))
    self.assertTrue(bool(jnp.all(jnp.isnan(g_tgt_inf))))

    # NaN inputs must propagate NaN even when another entry has -inf logits.
    kl_nan, _ = self._vg(
        jnp.array([-jnp.inf, 0.0], dtype=jnp.float32),
        jnp.array([0.0, jnp.nan], dtype=jnp.float32),
    )
    self.assertTrue(bool(jnp.isnan(kl_nan)))

    # All -inf pairs: both jax.jvp and jax.grad return NaN consistently.
    all_neginf = jnp.full((3,), -jnp.inf, dtype=jnp.float32)
    ones = jnp.ones((3,), dtype=jnp.float32)
    primal, tangent = jax.jit(
        lambda c, a, dc, da: jax.jvp(
            _classification.kl_divergence_with_logits, (c, a), (dc, da)
        )
    )(all_neginf, all_neginf, ones, ones)
    self.assertTrue(bool(jnp.isnan(primal)))
    self.assertTrue(bool(jnp.isnan(tangent)))
    _, (g_pred_ni, g_tgt_ni) = self._vg(all_neginf, all_neginf)
    self.assertTrue(bool(jnp.all(jnp.isnan(g_pred_ni))))
    self.assertTrue(bool(jnp.all(jnp.isnan(g_tgt_ni))))

    # Masked-out (where=False) entries must stay 0.0 even when bad_kl is True.
    mask = jnp.array([False, True, True])
    _, (g_pred_m, g_tgt_m) = jax.jit(
        jax.value_and_grad(
            lambda c, a: _classification.kl_divergence_with_logits(
                c, a, where=mask
            ),
            argnums=(0, 1),
        )
    )(
        jnp.array([0.5, -jnp.inf, 0.2], dtype=jnp.float32),
        jnp.array([0.1, 0.3, 0.2], dtype=jnp.float32),
    )
    np.testing.assert_array_equal(g_pred_m[0], 0.0)
    np.testing.assert_array_equal(g_tgt_m[0], 0.0)
    self.assertTrue(bool(jnp.all(jnp.isnan(g_pred_m[1:]))))
    self.assertTrue(bool(jnp.all(jnp.isnan(g_tgt_m[1:]))))

    # Pairing -inf with near-equal finite logits must keep use_expm1 active
    # (so small non-max perturbations are not lost to max-shift rounding).
    c_ni_close = jnp.array([-jnp.inf, 0.1, 16.0], dtype=jnp.float32)
    a_ni_close = jnp.array([-jnp.inf, 0.1 + 5e-7, 16.0], dtype=jnp.float32)
    kl_ni_close, (gp_nic, gt_nic) = self._vg(c_ni_close, a_ni_close)
    c64 = np.asarray(c_ni_close[1:], dtype=np.float64)
    a64 = np.asarray(a_ni_close[1:], dtype=np.float64)
    q0 = 1.0 / (1.0 + np.exp(c64[1] - c64[0]))
    delta_s = a64[0] - c64[0]
    ref_nic = 0.5 * q0 * (1.0 - q0) * (delta_s**2)
    self.assertGreater(float(kl_ni_close), 0.0)
    np.testing.assert_allclose(kl_ni_close, ref_nic, rtol=1e-2, atol=0.0)
    np.testing.assert_array_equal(gp_nic[0], 0.0)
    np.testing.assert_array_equal(gt_nic[0], 0.0)

  def test_float64_precision(self):
    old_x64 = jax.config.jax_enable_x64  # pyrefly: ignore[missing-attribute]
    jax.config.update('jax_enable_x64', True)
    try:
      vg64 = jax.jit(
          jax.value_and_grad(
              _classification.kl_divergence_with_logits, argnums=(0, 1)
          )
      )
      # Exact zero loss and gradients at equality in float64.
      c_eq = jnp.array([0.4, -1.2, 2.3, -0.7], dtype=jnp.float64)
      val_eq, (gp_eq, gt_eq) = vg64(c_eq, c_eq)
      self.assertEqual(val_eq.dtype, jnp.float64)
      self.assertEqual(float(val_eq), 0.0)
      np.testing.assert_array_equal(gp_eq, np.zeros(4, dtype=np.float64))
      np.testing.assert_array_equal(gt_eq, np.zeros(4, dtype=np.float64))

      # Near-equality in float64 (eps = 1e-8 -> KL ~ 1e-17, where naive
      # log_softmax cancels to ~0 or negative).
      c = jnp.array([0.3, -0.7, 1.1, -0.2], dtype=jnp.float64)
      eps = jnp.array([1e-8, -2e-8, 1.5e-8, -0.5e-8], dtype=jnp.float64)
      a = c + eps
      val, (g_pred, g_tgt) = vg64(c, a)
      q = jax.nn.softmax(c)
      eps_centered = eps - jnp.sum(q * eps)
      ref_kl = 0.5 * jnp.sum(q * (eps_centered**2))
      ref_gp = -q * eps_centered
      ref_gt = q * eps_centered
      self.assertGreater(float(val), 0.0)
      np.testing.assert_allclose(val, ref_kl, rtol=1e-6, atol=0.0)
      np.testing.assert_allclose(g_pred, ref_gp, rtol=1e-6, atol=0.0)
      np.testing.assert_allclose(g_tgt, ref_gt, rtol=1e-6, atol=0.0)
    finally:
      jax.config.update('jax_enable_x64', old_x64)

  def test_non_floating_inputs_raise(self):
    f32 = jnp.array([0.0, 1.0], dtype=jnp.float32)
    i32 = jnp.array([0, 1], dtype=jnp.int32)
    with self.assertRaises(TypeError):
      _classification.kl_divergence_with_logits(i32, f32)
    with self.assertRaises(TypeError):
      _classification.kl_divergence_with_logits(f32, i32)


def _lengths_to_paddings(
    lengths: jax.typing.ArrayLike, maxlength: int) -> np.ndarray:
  indices = jnp.arange(maxlength).reshape((1,) * lengths.ndim + (maxlength,))
  lengths = jnp.expand_dims(lengths, axis=-1)
  elem_valid = indices < lengths
  return np.logical_not(elem_valid).astype(np.float32)


def _average_ctc_loss(
    logprobs: jax.typing.ArrayLike,
    logprob_paddings: jax.typing.ArrayLike,
    labels: jax.typing.ArrayLike,
    label_paddings: jax.typing.ArrayLike,
) -> jax.Array:
  return jnp.average(
      _classification.ctc_loss(
          logprobs, logprob_paddings, labels, label_paddings
      )
  )


class CTCTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    np.random.seed(1234)
    self._rtol = 5e-3 if jax.default_backend() != 'cpu' else 1e-6

  @parameterized.product(
      dtype=(jnp.float32, jnp.float64),
      use_jit=(False, True),
      blank_id=(0, 3),
      mask=('none', 'unused', 'target', 'blank'),
  )
  def test_alignment_enumeration(
      self, dtype, use_jit, blank_id, mask
  ):
    # Enumerate alignments independently of the forward recurrence, including
    # repeated labels, an empty target, and different input/target paddings.
    targets = [(1,), (1, 1), (1, 2), ()]
    lengths = np.array([2, 4, 3, 2])
    labels = np.full((4, 2), blank_id, dtype=np.int32)
    for row, target in zip(labels, targets):
      row[:len(target)] = target
    label_paddings = _lengths_to_paddings(
        np.array([len(target) for target in targets]), 2
    )
    logit_paddings = _lengths_to_paddings(lengths, 4)
    logits = np.tile(
        [[0.3, -0.2, 0.7, 0.1], [-0.1, 0.5, 0.2, -0.3],
         [0.4, 0.1, -0.2, 0.3], [0.2, -0.3, 0.4, 0.5]], (4, 1, 1)
    )
    unused_class = 3 if blank_id == 0 else 0
    if mask != 'none':
      logits[:, :, unused_class] = -np.inf
    if mask == 'target':
      logits[:, 0, 1] = -np.inf
    elif mask == 'blank':
      logits[:3, 0, blank_id] = -np.inf
    expected_losses = []
    expected_grads = np.zeros_like(logits)
    for b, (target, length) in enumerate(zip(targets, lengths)):
      frame_logits = logits[b, :length]
      exp_logits = np.exp(
          frame_logits - frame_logits.max(axis=-1, keepdims=True)
      )
      probs = exp_logits / exp_logits.sum(axis=-1, keepdims=True)
      paths = [
          path for path in itertools.product(range(4), repeat=length)
          if tuple(k for k, _ in itertools.groupby(path) if k != blank_id)
          == target
      ]
      path_probs = np.array([
          np.prod(probs[np.arange(length), path]) for path in paths
      ])
      total_prob = path_probs.sum()
      self.assertGreater(total_prob, 0.0)
      expected_losses.append(-np.log(total_prob))
      expected_grads[b, :length] = probs
      for path, prob in zip(paths, path_probs):
        expected_grads[b, np.arange(length), path] -= prob / total_prob

    def loss_fn(x):
      losses = _classification.ctc_loss(
          x, logit_paddings, labels, label_paddings, blank_id=blank_id
      )
      return jnp.sum(losses), losses

    value_and_grad = jax.value_and_grad(loss_fn, has_aux=True)
    if use_jit:
      value_and_grad = jax.jit(value_and_grad)
    self.addCleanup(
        jax.config.update, 'jax_enable_x64', jax.config.jax_enable_x64
    )
    jax.config.update('jax_enable_x64', dtype == jnp.float64)
    (_, actual_losses), actual_grads = value_and_grad(
        jnp.asarray(logits, dtype=dtype)
    )
    self.assertEqual(actual_losses.dtype, dtype)
    self.assertEqual(actual_grads.dtype, dtype)
    np.testing.assert_allclose(actual_losses, expected_losses, rtol=self._rtol)
    np.testing.assert_allclose(
        actual_grads, expected_grads, rtol=self._rtol, atol=1e-7
    )

  @parameterized.product(padded_label=(-1, 0, 3, 4), use_jit=(False, True))
  def test_unused_masked_class_invariance(self, padded_label, use_jit):
    logits = jnp.array([[[0.3, -0.2, 0.7], [-0.1, 0.5, 0.2]]])

    def loss_fn(x, labels):
      return _classification.ctc_loss(
          x, jnp.zeros((1, 2)), labels, jnp.array([[0.0, 1.0]])
      ).sum()

    value_and_grad = jax.value_and_grad(loss_fn)
    if use_jit:
      value_and_grad = jax.jit(value_and_grad)
    expected_loss, expected_grad = value_and_grad(logits, jnp.array([[1, 0]]))
    masked_logits = jnp.pad(
        logits, ((0, 0), (0, 0), (0, 1)), constant_values=-jnp.inf
    )
    actual_loss, actual_grad = value_and_grad(
        masked_logits, jnp.array([[1, padded_label]])
    )
    np.testing.assert_allclose(actual_loss, expected_loss, rtol=self._rtol)
    np.testing.assert_allclose(
        actual_grad[..., :3], expected_grad, rtol=self._rtol, atol=1e-7
    )
    np.testing.assert_array_equal(actual_grad[..., 3], 0.0)

  @parameterized.product(
      label_dtype=(jnp.int8, jnp.int16),
      use_jit=(False, True),
      at_boundary=(False, True),
  )
  def test_narrow_padding_label_indices(
      self, label_dtype, use_jit, at_boundary
  ):
    # The out-of-bounds gather sentinel must not wrap to a valid class when
    # the vocabulary size exceeds the label dtype's positive range.
    num_classes = np.iinfo(label_dtype).max + int(at_boundary)
    logits = jnp.zeros((1, 2, num_classes))
    labels = jnp.array([[1, -1]], dtype=label_dtype)

    def forward(x, y):
      return _classification.ctc_loss_with_forward_probs(
          x, jnp.zeros((1, 2)), y, jnp.array([[0.0, 1.0]])
      )

    if use_jit:
      forward = jax.jit(forward)
    expected = forward(logits, labels.astype(jnp.int32))
    actual = forward(logits, labels)
    # Check the exposed forward states too: padded target states do not
    # necessarily affect the final loss, but must retain the same values.
    for actual_array, expected_array in zip(actual, expected):
      np.testing.assert_allclose(actual_array, expected_array, rtol=self._rtol)

  @parameterized.parameters(False, True)
  def test_all_masked_padded_frames(self, use_jit):
    logits = jnp.array([[[0.3, -0.2], [-0.1, 0.5]]])

    def loss_fn(x, paddings):
      return _classification.ctc_loss(
          x, paddings, jnp.array([[1]]), jnp.zeros((1, 1))
      ).sum()

    value_and_grad = jax.value_and_grad(loss_fn)
    if use_jit:
      value_and_grad = jax.jit(value_and_grad)
    expected_loss, expected_grad = value_and_grad(logits, jnp.zeros((1, 2)))
    padded_logits = jnp.pad(
        logits, ((0, 0), (1, 1), (0, 0)), constant_values=-jnp.inf
    )
    actual_loss, actual_grad = value_and_grad(
        padded_logits, jnp.array([[1.0, 0.0, 0.0, 1.0]])
    )
    np.testing.assert_allclose(actual_loss, expected_loss, rtol=self._rtol)
    np.testing.assert_allclose(
        actual_grad[:, 1:3], expected_grad, rtol=self._rtol, atol=1e-7
    )
    np.testing.assert_array_equal(actual_grad[:, [0, 3]], 0.0)

  def test_with_one_to_one_alignment(self):
    # when inputsteps and outputsteps are equal, no blank will be allowed.
    batchsize = 8
    steps = 50
    nclasses = 40
    logits = np.random.randn(batchsize, steps, nclasses)
    labels = np.random.uniform(1, nclasses, size=(batchsize, steps)).astype(
        np.int32
    )

    # This function only covers the cases without same-label repetition.
    # `test_repeat_with_one_to_one_alignment` below complements those cases.
    # So, redraw the samples for satisfying the non-repetition constraint.
    for n in range(labels.shape[0]):
      for t in range(1, labels.shape[1]):
        while labels[n, t] == labels[n, t - 1]:
          labels[n, t] = np.random.uniform(1, nclasses)

    results = jax.jit(_classification.ctc_loss_with_forward_probs)(
        logits, np.zeros(logits.shape[:2]), labels, np.zeros(labels.shape)
    )
    (per_seq_loss, logalpha_blank, logalpha_emit) = results

    logprobs = jax.nn.log_softmax(logits)
    for b in range(batchsize):
      p = 0.0
      for t in range(steps):
        p += logprobs[b, t, labels[b, t]]
      np.testing.assert_allclose(np.array(-p), per_seq_loss[b], rtol=self._rtol)

      # Check forward-probabilities.
      # 1. All-phi path: logalpha_blank[-1, b, 0] must be a probability of
      #   the path that outputs blank symbols for all the frames.
      np.testing.assert_allclose(
          logalpha_blank[-1, b, 0], np.sum(logprobs[b, :, 0]), rtol=self._rtol
      )

      # 2. After emitting all the labels
      #   the negated loss must be identical with the forward probability of
      #   paths after consuming all the labels (because one-to-one alignment
      #   doesn't allow extra blank symbols)
      np.testing.assert_allclose(
          logalpha_emit[-1, b, steps - 1], -per_seq_loss[b], rtol=self._rtol
      )
      #   and, this forward probability must be copied to the blank forward
      #   probability of the next step.
      np.testing.assert_allclose(
          logalpha_blank[-1, b, steps], -per_seq_loss[b], rtol=self._rtol
      )

  def test_with_one_to_one_alignment_and_paddings(self):
    batch_size = 5
    nclasses = 13
    steps = 7
    logits = np.random.normal(size=[batch_size, steps, nclasses])
    logprobs = jax.nn.log_softmax(logits)

    labels = []
    for _ in range(batch_size):
      row = list(range(1, nclasses))
      np.random.shuffle(row)
      labels.append(row[:steps])
    labels = np.array(labels)

    lengths = np.random.randint(3, 6, size=(batch_size,))
    paddings = _lengths_to_paddings(lengths, steps)

    actual_loss = jax.jit(_classification.ctc_loss)(
        logits, paddings, labels, paddings
    )

    value_and_grad = jax.jit(jax.value_and_grad(_average_ctc_loss))
    unused_avg_loss, actual_gradients = value_and_grad(
        logits, paddings, labels, paddings
    )

    for n in range(batch_size):
      expected_loss = -sum(
          logprobs[n, t, k] for t, k in enumerate(labels[n, : lengths[n]])
      )
      np.testing.assert_allclose(expected_loss, actual_loss[n], rtol=self._rtol)

      expected_gradients = np.array(jax.nn.softmax(logits[n]))
      expected_gradients[lengths[n] :] = 0.0
      for t, k in enumerate(labels[n, : lengths[n]]):
        expected_gradients[t, k] -= 1.0
      expected_gradients /= batch_size
      np.testing.assert_allclose(
          expected_gradients, actual_gradients[n], rtol=self._rtol
      )

  def test_repeat_with_one_to_one_alignment(self):
    # test if it can correctly handle the same-label repetition.
    nclasses = 5
    labels = np.array([
        [1, 2, 2, 3],
        [2, 3, 4, 4],
        [1, 1, 1, 1],
        [1, 1, 2, 3],
        [1, 1, 1, 2],
    ])
    expected_alignment = [  # expected minimal alignment
        [1, 2, 0, 2, 3],
        [2, 3, 4, 0, 4],
        [1, 0, 1, 0, 1, 0, 1],
        [1, 0, 1, 2, 3],
        [1, 0, 1, 0, 1, 2],
    ]
    batch_size = len(labels)
    label_lens = np.array([4] * batch_size)
    label_steps = 6
    # Designed to have two padding elements on the right.
    labels = np.pad(labels, [(0, 0), (0, label_steps - labels.shape[1])])
    label_paddings = _lengths_to_paddings(label_lens, label_steps)

    logit_lengths = np.array([len(seq) for seq in expected_alignment])
    logit_steps = max(logit_lengths)
    logits = np.random.randn(batch_size, logit_steps, nclasses)
    logit_paddings = _lengths_to_paddings(logit_lengths, logit_steps)

    per_seq_loss = jax.jit(_classification.ctc_loss)(
        logits, logit_paddings, labels, label_paddings
    )

    logprobs = jax.nn.log_softmax(logits)
    for n in range(batch_size):
      expected_loss = -sum(
          logprobs[n, t, k] for t, k in enumerate(expected_alignment[n])
      )
      np.testing.assert_allclose(
          jnp.array(expected_loss), per_seq_loss[n], rtol=self._rtol
      )

  def test_confident_alignment_nonnegative(self):
    # Tests that CTC loss and forward log-probabilities do not violate their
    # theoretical bounds due to float32 rounding for confident alignments.
    # See https://github.com/google-deepmind/optax/issues/1771
    logits = jnp.array([[[0.0, 17.0], [0.0, 17.0]]], dtype=jnp.float32)
    loss, logalpha_phi, logalpha_emit = jax.jit(
        _classification.ctc_loss_with_forward_probs,
        static_argnames=('blank_id',),
    )(
        logits=logits,
        logit_paddings=jnp.zeros((1, 2)),
        labels=jnp.array([[1]], dtype=jnp.int32),
        label_paddings=jnp.zeros((1, 1)),
        blank_id=0,
    )
    self.assertTrue(jnp.all(loss >= 0.0))
    self.assertTrue(jnp.all(logalpha_phi <= 0.0))
    self.assertTrue(jnp.all(logalpha_emit <= 0.0))

    loss_direct = jax.jit(
        _classification.ctc_loss,
        static_argnames=('blank_id',),
    )(
        logits=logits,
        logit_paddings=jnp.zeros((1, 2)),
        labels=jnp.array([[1]], dtype=jnp.int32),
        label_paddings=jnp.zeros((1, 1)),
        blank_id=0,
    )
    self.assertTrue(jnp.all(loss_direct >= 0.0))
    np.testing.assert_allclose(loss_direct, 0.0, atol=1e-6)


class SigmoidFocalLossTest(parameterized.TestCase):

  @parameterized.product(use_jit=(False, True), gamma=(0.5, 2.0))
  def test_gradient_matches_analytical_focal_weight(self, use_jit, gamma):
    logits = jnp.array([-3.0, -0.4, 0.7, 2.5])
    labels = jnp.array([0.0, 1.0, 0.0, 1.0])
    alpha = 0.3
    scores, truth = np.asarray(logits), np.asarray(labels)
    sign = 2 * truth - 1
    probabilities = 1 / (1 + np.exp(-scores))
    target_probabilities = 1 / (1 + np.exp(-sign * scores))
    cross_entropy = np.logaddexp(0, -sign * scores)
    weights = np.where(truth == 1, alpha, 1 - alpha)
    expected = weights * (1 - target_probabilities)**gamma * (
        probabilities - truth
        - gamma * sign * target_probabilities * cross_entropy
    )

    def objective(values):
      return _classification.sigmoid_focal_loss(
          values, labels, alpha=alpha, gamma=gamma
      ).sum()

    gradient = jax.grad(objective)
    if use_jit:
      gradient = jax.jit(gradient)
    np.testing.assert_allclose(gradient(logits), expected, atol=2e-6)

  def setUp(self):
    super().setUp()
    self.ys = np.array([[2.0, 0.1, -2.0], [0.3, -0.1, 1.2]], dtype=np.float32)
    self.ts = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    # Relaxed tolerance to accommodate log-space numerical stability improvement
    # The log-space focal loss implementation has slightly different numerical
    # behavior for extreme values, which is expected and desirable for numerical
    # stability
    self._rtol = 5e-3 if jax.default_backend() != 'cpu' else 2e-5

    logit = lambda x: jnp.log(x / (1.0 - x))
    self.large_ys = logit(jnp.array([0.9, 0.98, 0.3, 0.99]))
    self.small_ys = logit(jnp.array([0.1, 0.02, 0.09, 0.15]))
    self.ones_ts = jnp.array([1.0, 1.0, 1.0, 1.0])

  def test_focal_equals_ce(self):
    """If gamma == 0 and alpha == 0 we expect a CE loss."""
    np.testing.assert_allclose(
        jax.jit(_classification.sigmoid_focal_loss)(
            self.ys, self.ts, gamma=0.0
        ),
        _classification.sigmoid_binary_cross_entropy(self.ys, self.ts),
        rtol=self._rtol,
    )

  def test_focal_gamma_zero_matches_binary_cross_entropy(self):
    """sigmoid_focal_loss == sigmoid_binary_cross_entropy for gamma=0."""
    # Test with various inputs to ensure consistency
    test_logits = jnp.array([[-1.0, 0.0, 1.0], [2.0, -2.0, 0.5]])
    test_labels = jnp.array([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]])

    focal_loss = jax.jit(_classification.sigmoid_focal_loss)(
        test_logits, test_labels, gamma=0.0
    )
    binary_ce_loss = _classification.sigmoid_binary_cross_entropy(
        test_logits, test_labels
    )

    np.testing.assert_allclose(
        focal_loss,
        binary_ce_loss,
        rtol=self._rtol,
        err_msg='Focal loss with gamma=0 should match binary cross-entropy'
    )

  def test_scale(self):
    """This test should catch problems with p_t."""
    gamma = 2
    focal_loss = jax.jit(_classification.sigmoid_focal_loss)(
        self.ys, self.ts, gamma=gamma
    )
    p = jax.nn.sigmoid(self.ys)
    ce_loss = _classification.sigmoid_binary_cross_entropy(self.ys, self.ts)
    p_t = p * self.ts + (1 - p) * (1 - self.ts)
    scale = (1 - p_t) ** gamma
    focal_scale = focal_loss / ce_loss
    np.testing.assert_allclose(focal_scale, scale, rtol=self._rtol)

  def test_large_logit_fl_less_than_ce(self):
    """If gamma == 2 and alpha == 0.5, the impact of large logits is reduced."""
    focal_loss = jax.jit(_classification.sigmoid_focal_loss)(
        self.large_ys, self.ones_ts, gamma=2, alpha=0.5
    )
    ce_loss = _classification.sigmoid_binary_cross_entropy(
        self.large_ys, self.ones_ts
    )
    loss_ratio = ce_loss / focal_loss
    expected_ratio = 2.0 / ((1.0 - jax.nn.sigmoid(self.large_ys)) ** 2)
    np.testing.assert_allclose(loss_ratio, expected_ratio, rtol=self._rtol)

  def test_small_logit_fl_less_than_ce(self):
    """If gamma == 2, small logits retain their weight."""
    focal_loss = jax.jit(_classification.sigmoid_focal_loss)(
        self.small_ys, self.ones_ts, gamma=2
    )
    ce_loss = _classification.sigmoid_binary_cross_entropy(
        self.small_ys, self.ones_ts
    )
    loss_ratio = ce_loss / focal_loss
    expected_ratio = 1.0 / ((1.0 - jax.nn.sigmoid(self.small_ys)) ** 2)
    np.testing.assert_allclose(loss_ratio, expected_ratio, rtol=self._rtol)

  def test_alpha_one(self):
    """Test if re-weighting with alpha=1 is ok."""
    np.testing.assert_allclose(
        jax.jit(_classification.sigmoid_focal_loss)(
            self.ys, self.ts, gamma=0.0, alpha=1
        ),
        _classification.sigmoid_binary_cross_entropy(self.ys, self.ts)
        * self.ts,
        rtol=self._rtol,
    )

  def test_ignore_positive(self):
    """If alpha == 0 positive examples do not matter."""
    focal_loss = jax.jit(_classification.sigmoid_focal_loss)(
        self.ys, self.ts, alpha=0
    )
    ce_loss = _classification.sigmoid_binary_cross_entropy(self.ys, self.ts)
    assert all(ce_loss[self.ts == 1] > 0)
    assert all(focal_loss[self.ts == 1] == 0)

  def test_ignore_negative(self):
    """If alpha == 1 negative examples do not matter."""
    focal_loss = jax.jit(_classification.sigmoid_focal_loss)(
        self.ys, self.ts, alpha=1
    )
    ce_loss = _classification.sigmoid_binary_cross_entropy(self.ys, self.ts)
    assert all(ce_loss[self.ts == 0] > 0)
    assert all(focal_loss[self.ts == 0] == 0)

  def test_extreme_logits_finite_gradients(self):
    """Test that extreme logits with gamma < 1 produce finite gradients."""
    # Test cases with very extreme logits and non-integer labels
    extreme_logits = jnp.array([100.0, -100.0, 75.0, -75.0, 50.0, -50.0])
    # Include non-integer labels to test soft label stability
    labels = jnp.array([0.9, 0.1, 0.8, 0.2, 1.0, 0.0])

    # Test with gamma < 1 which is most problematic for numerical stability
    gamma = 0.5

    def loss_fn(logits):
      return jnp.sum(jax.jit(_classification.sigmoid_focal_loss)(
          logits, labels, gamma=gamma
      ))

    # Compute loss and gradients
    loss_value = loss_fn(extreme_logits)
    gradients = jax.grad(loss_fn)(extreme_logits)

    # Verify that both loss and gradients are finite
    self.assertTrue(jnp.isfinite(loss_value),
                    f'Loss should be finite for {gamma=}, got {loss_value}')
    self.assertTrue(jnp.all(jnp.isfinite(gradients)),
                    f'Gradients should be finite for {gamma=}, got {gradients}')

    # Test Hessians for numerical stability
    hessian = jax.hessian(loss_fn)(extreme_logits)
    self.assertTrue(jnp.all(jnp.isfinite(hessian)),
                    f'Hessians should be finite for {gamma=}')


if __name__ == '__main__':
  absltest.main()
