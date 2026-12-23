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
"""Classification losses."""

import functools
import math
import operator
from typing import Optional, Union

import jax
import jax.numpy as jnp
import jax.scipy.special
from optax import projections
from optax._src import utils
from optax._src.deprecations import warn_deprecated_function  # pylint: disable=g-importing-member


def canonicalize_axis(axis, ndim):
  """Vendored version of :func:`numpy.lib.array_utils.normalize_axis_index`.
  """
  if 0 <= (axis := operator.index(axis)) < ndim:
    return axis
  elif -ndim <= axis < 0:
    return axis + ndim
  else:
    raise ValueError(f'axis {axis} is out of bounds for array of '
                     f'dimension {ndim}')


def canonicalize_axes(axes, ndim) -> tuple[int, ...]:
  """Vendored version of :func:`numpy.lib.array_utils.normalize_axis_tuple`.
  """
  return tuple(canonicalize_axis(x, ndim) for x in axes)


def sigmoid_binary_cross_entropy(
    logits: jax.typing.ArrayLike,
    labels: jax.typing.ArrayLike,
) -> jax.Array:
  """Computes element-wise sigmoid cross entropy given logits and labels.

  This function can be used for binary or multiclass classification (where each
  class is an independent binary prediction and different classes are not
  mutually exclusive e.g. predicting that an image contains both a cat
  and a dog.)

  Because this function is overloaded, please ensure your `logits` and `labels`
  are compatible with each other. If you're passing in binary `labels` (values
  in {0, 1}), ensure your `logits` correspond to class 1 only. If you're
  passing in per-class target probabilities or one-hot `labels`, please ensure
  your `logits` are also multiclass. Be particularly careful if you're relying
  on implicit broadcasting to reshape `logits` or `labels`.

  Args:
    logits: Each element is the unnormalized log probability of a binary
      prediction. See note about compatibility with `labels` above.
    labels: Binary labels whose values are {0,1} or multi-class target
      probabilities. See note about compatibility with `logits` above.

  Returns:
    cross entropy for each binary prediction, same shape as `logits`.

  References:
    Goodfellow et al, `Deep Learning
    <http://www.deeplearningbook.org/contents/prob.html>`_, 2016
  """
  utils.check_subdtype(logits, jnp.floating)
  # pyrefly: ignore [missing-attribute]
  labels = jnp.astype(labels, logits.dtype)
  log_p = jax.nn.log_sigmoid(logits)
  # log(1 - sigmoid(x)) = log_sigmoid(-x), the latter more numerically stable
  # pyrefly: ignore[unsupported-operation]
  log_not_p = jax.nn.log_sigmoid(-logits)
  return -labels * log_p - (1.0 - labels) * log_not_p


def hinge_loss(
    predictor_outputs: jax.typing.ArrayLike, targets: jax.typing.ArrayLike
) -> jax.Array:
  """Computes the hinge loss for binary classification.

  Args:
    predictor_outputs: Outputs of the decision function.
    targets: Target values. Target values should be strictly in the set {-1, 1}.

  Returns:
    loss value.
  """
  return jnp.maximum(0, 1 - predictor_outputs * targets)


def perceptron_loss(
    predictor_outputs: jax.typing.ArrayLike, targets: jax.typing.ArrayLike
) -> jax.Array:
  """Binary perceptron loss.

  Args:
    predictor_outputs: score produced by the model (float).
    targets: Target values. Target values should be strictly in the set {-1, 1}.

  Returns:
    loss value.

  References:
    `Perceptron <https://en.wikipedia.org/wiki/Perceptron>`_, Wikipedia
  """
  utils.check_shapes_equal(predictor_outputs, targets)
  # pyrefly: ignore[unsupported-operation]
  return jnp.maximum(0, -predictor_outputs * targets)


def sparsemax_loss(
    logits: jax.typing.ArrayLike,
    labels: jax.typing.ArrayLike,
) -> jax.Array:
  """Binary sparsemax loss.

  This loss is zero if and only if `jax.nn.sparse_sigmoid(logits) == labels`.

  Args:
    logits: score produced by the model (float).
    labels: ground-truth integer label (0 or 1).

  Returns:
    loss value

  References:
    Learning with Fenchel-Young Losses. Mathieu Blondel, André F. T. Martins,
    Vlad Niculae. JMLR 2020. (Sec. 4.4)

  .. versionadded:: 0.2.3
  """
  # pyrefly: ignore[unsupported-operation]
  return jax.nn.sparse_plus(jnp.where(labels, -logits, logits))


@jax.custom_jvp
def weighted_logsoftmax(
    x: jax.typing.ArrayLike, weights: jax.typing.ArrayLike) -> jax.Array:
  r"""Weighted logsoftmax.

  Computes
  .. math::
    (w_i \log(\exp x_i /(\sum_i \exp x_i )) )_{i=1}^n

  for :math:`x` the input ``x``, :math:`w` the ``weights``.
  For :math:`w_i = 0`, :math:`x_i=-\infty`, this implementation ensures that the
  output is 0 and not nan at the ith entry following the convention that
  :math:`0 \log 0 = 0`.

  Args:
    x: input array.
    weights: weights.

  Returns:
    logsoftmax of x multiplied elementwise by weights
  """
  logsoftmax_x = jax.nn.log_softmax(x, axis=-1)
  return jnp.where(
      weights != 0.0, weights * logsoftmax_x, jnp.zeros_like(logsoftmax_x)
  )


def _weighted_logsoftmax_jvp(primals, tangents):
  """Custom JVP of weighted logsoftmax."""
  (x, weights) = primals
  (x_dot, weights_dot) = tangents
  logsoftmax_x = jax.nn.log_softmax(x, axis=-1)
  result = jnp.where(
      weights != 0.0, weights * logsoftmax_x, jnp.zeros_like(logsoftmax_x)
  )
  out_tangents = (
      weights * x_dot
      - weights
      * jnp.sum(x_dot * jax.nn.softmax(x, axis=-1), axis=-1, keepdims=True)
      + weights_dot * logsoftmax_x
  )
  return result, out_tangents


weighted_logsoftmax.defjvp(_weighted_logsoftmax_jvp)


def safe_softmax_cross_entropy(
    logits: jax.typing.ArrayLike,
    labels: jax.typing.ArrayLike,
) -> jax.Array:
  """Computes the softmax cross entropy between sets of logits and labels.

  Contrarily to :func:`optax.softmax_cross_entropy` this function handles
  ``labels*logsoftmax(logits)`` as ``0`` when ``logits=-inf`` and ``labels=0``,
  following the convention that ``0 log 0 = 0``.

  Args:
    logits: Unnormalized log probabilities, with shape `[..., num_classes]`.
    labels: Valid probability distributions (non-negative, sum to 1), e.g a one
      hot encoding specifying the correct class for each input; must have a
      shape broadcastable to `[..., num_classes]`.

  Returns:
    cross entropy between each prediction and the corresponding target
    distributions, with shape `[...]`.
  """
  utils.check_subdtype(logits, jnp.floating)
  return -jnp.sum(weighted_logsoftmax(logits, labels), axis=-1)


def _compute_cross_entropy_and_jvp(
    logits: jax.Array,
    labels: jax.Array,
    logits_dot: jax.Array,
    where: Optional[jax.Array] = None,
) -> tuple[jax.Array, jax.Array]:
  r"""Computes precision-stabilized integer-label cross-entropy and its JVP.

  Given logits vector $z \in \mathbb{R}^K$ and target class index $t$,
  standard cross-entropy is:
  $$\text{loss} = \log \sum_{j=1}^K \exp(z_j) - z_t
                = \log \left( \exp(z_t) + \sum_{j \ne t} \exp(z_j) \right) - z_t
                = \log \left( 1 + \sum_{j \ne t} \exp(z_j - z_t) \right)
                = \text{softplus}\left( \text{logsumexp}_{j \ne t}(z_j - z_t)
                \right)$$

  By factoring out $z_t$, we compute competitor log-sum-exp
  $w = \text{logsumexp}_{j \ne t}(z_j - z_t)$ and evaluate $\text{loss} =
  \text{log1p}(\exp(w))$.
  This ensures numerical stability even when $z_t \gg z_j$ (high confidence).

  The gradient with respect to logits $z$ is:
  - For competitor classes $j \ne t$:
    $$\frac{\partial \text{loss}}{\partial z_j} = \frac{\exp(z_j)}{\sum_k
    \exp(z_k)} = \exp(z_j - (z_t + \text{loss}))$$
  - For target class $t$:
    $$\frac{\partial \text{loss}}{\partial z_t} = \frac{\exp(z_t)}{\sum_k
    \exp(z_k)} - 1 = -\sum_{j \ne t} \frac{\partial \text{loss}}{\partial z_j} =
    -\exp(w - \text{loss})$$

  Evaluating the target gradient as $-\exp(w - \text{loss})$ avoids catastrophic
  cancellation of the form $p_t - 1 = 1.0 - 1.0 = 0.0$ in reduced-precision
  floating point formats (e.g. bfloat16, float16) when the model is highly
  confident ($p_t \approx 1$).

  Args:
    logits: Unnormalized log probabilities, with shape `[..., num_classes]`.
    labels: Target class integer indices, with shape `[...]`.
    logits_dot: Tangent vector for `logits`, with shape `[..., num_classes]`.
    where: Optional boolean mask, broadcastable to `[..., num_classes]`.

  Returns:
    A tuple of `(loss, loss_dot)` representing the primal output and tangent.
  """
  # 1. Extract target logit z_t and shift all logits: \Delta z_j = z_j - z_t
  expanded_labels = jnp.expand_dims(labels, -1)
  target_logits = jnp.take_along_axis(logits, expanded_labels, axis=-1)
  shifted_logits = logits - target_logits

  # 2. Competitor log-sum-exp: w = \log \sum_{j \ne t} \exp(z_j - z_t)
  competitor_shifted_logits = jnp.put_along_axis(
      shifted_logits, expanded_labels, -jnp.inf, axis=-1, inplace=False
  )
  log_sum_exp_competitors = jax.nn.logsumexp(
      competitor_shifted_logits, axis=-1, keepdims=True, where=where
  )

  # 3. Cross-entropy loss: \text{loss} = \log(1 + \exp(w)) = \text{softplus}(w)
  expanded_loss = jnp.logaddexp(log_sum_exp_competitors, 0.0)

  # 4. Competitor gradients (j \ne t):
  #    \partial \text{loss} / \partial z_j = \exp(z_j - (z_t + \text{loss}))
  #    (with limit 1.0 as z_j -> +\infty)
  log_normalizer_threshold = target_logits + expanded_loss
  competitor_gradient = jnp.exp(logits - log_normalizer_threshold)
  competitor_gradient = jnp.where(
      jnp.isposinf(logits), 1.0, competitor_gradient
  )

  # 5. Target gradient (j = t):
  #    \partial \text{loss} / \partial z_t = -\exp(w - \text{loss})
  #    (avoids p_t - 1.0 cancellation; limit -1.0 as w -> +\infty)
  target_gradient = jnp.where(
      jnp.isposinf(log_sum_exp_competitors),
      -1.0,
      -jnp.exp(log_sum_exp_competitors - expanded_loss),
  )

  # 6. Combine gradients and apply mask if present
  gradient = jnp.put_along_axis(
      competitor_gradient,
      expanded_labels,
      target_gradient,
      axis=-1,
      inplace=False,
  )
  loss = expanded_loss.squeeze(-1)
  if where is not None:
    loss = jnp.where(jnp.any(where, axis=-1), loss, 0.0)
    gradient = jnp.where(where, gradient, 0.0)

  # 7. Directional derivative (JVP):
  #    \dot{loss} = \sum_j (\partial loss / \partial z_j) \dot{z}_j
  loss_dot = jnp.sum(gradient * logits_dot, axis=-1)
  return loss, loss_dot


@jax.custom_jvp
def _cross_entropy_core(logits: jax.Array, labels: jax.Array) -> jax.Array:
  loss, _ = _compute_cross_entropy_and_jvp(
      logits, labels, jnp.zeros_like(logits)
  )
  return loss


@_cross_entropy_core.defjvp
def _cross_entropy_jvp(
    primals: tuple[jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
  logits, labels = primals
  logits_dot, _ = tangents
  return _compute_cross_entropy_and_jvp(logits, labels, logits_dot)


@jax.custom_jvp
def _cross_entropy_masked_core(
    logits: jax.Array,
    labels: jax.Array,
    where: jax.Array,
) -> jax.Array:
  loss, _ = _compute_cross_entropy_and_jvp(
      logits, labels, jnp.zeros_like(logits), where=where
  )
  return loss


@_cross_entropy_masked_core.defjvp
def _cross_entropy_masked_jvp(
    primals: tuple[jax.Array, jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
  logits, labels, where = primals
  logits_dot, _, _ = tangents
  return _compute_cross_entropy_and_jvp(logits, labels, logits_dot, where=where)


def softmax_cross_entropy(
    logits: jax.typing.ArrayLike,
    labels: jax.typing.ArrayLike,
    axis: Union[int, tuple[int, ...], None] = -1,
    where: Union[jax.typing.ArrayLike, None] = None,
) -> jax.Array:
  r"""Computes the softmax cross entropy between sets of logits and labels.

  This loss function is commonly used for multi-class classification tasks. It
  measures the dissimilarity between the predicted probability distribution
  (obtained by applying the softmax function to the logits) and the true
  probability distribution (represented by the one-hot encoded labels).
  This loss is also known as categorical cross entropy.

  Let :math:`x` denote the ``logits`` array of size ``[batch_size,
  num_classes]`` and :math:`y` denote the ``labels`` array of size
  ``[batch_size, num_classes]``. Then this function returns a vector
  :math:`\sigma` of size ``[batch_size]`` defined as:

  .. math::
    \sigma_i =
    - \sum_j y_{i j} \log\left(\frac{\exp(x_{i j})}{\sum_k
    \exp(x_{i k})}\right) \,.

  Args:
    logits: Unnormalized log probabilities, with shape ``[batch_size,
      num_classes]``.
    labels: One-hot encoded labels, with shape `[batch_size, num_classes]`. Each
      row represents the true class distribution for a single example.
    axis: Axis or axes along which to compute.
    where: Elements to include in the computation of shape ``[batch_size]`` or
      logits.shape.

  Returns:
    Cross-entropy between each prediction and the corresponding target
    distributions, with shape ``[batch_size]``.

  Examples:
    >>> import optax
    >>> import jax.numpy as jnp
    >>> jnp.set_printoptions(precision=4)
    >>> # example: batch_size = 2, num_classes = 3
    >>> logits = jnp.array([[1.2, -0.8, -0.5], [0.9, -1.2, 1.1]])
    >>> labels = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    >>> print(optax.softmax_cross_entropy(logits, labels))
    [0.2761 2.9518]

  References:
    `Cross-entropy Loss <https://en.wikipedia.org/wiki/Cross-entropy>`_,
    Wikipedia

    `Multinomial Logistic Regression
    <https://en.wikipedia.org/wiki/Multinomial_logistic_regression>`_, Wikipedia

  .. seealso::
    This function is similar to
    :func:`optax.losses.softmax_cross_entropy_with_integer_labels`,
    but accepts one-hot labels instead of integer labels.

    :func:`optax.losses.safe_softmax_cross_entropy` provides an alternative
    implementation that differs on how ``logits=-inf`` are handled.

  .. versionchanged:: 0.2.4
    Added ``axis`` and ``where`` arguments.
  """
  utils.check_subdtype(logits, jnp.floating)
  # pyrefly: ignore [missing-attribute]
  if where is not None and where.ndim != logits.ndim:
    where = jnp.expand_dims(where, axis)  # pyrefly: ignore[bad-argument-type]
  log_probs = jax.nn.log_softmax(logits, axis, where)
  # pyrefly: ignore[no-matching-overload]
  return -(labels * log_probs).sum(axis, where=where)


def softmax_cross_entropy_with_integer_labels(
    logits: jax.typing.ArrayLike,
    labels: jax.typing.ArrayLike,
    axis: Union[int, tuple[int, ...]] = -1,
    where: Union[jax.typing.ArrayLike, None] = None,
) -> jax.Array:
  r"""Computes softmax cross entropy between the logits and integer labels.

  This loss is useful for classification problems with integer labels that are
  not one-hot encoded. This loss is also known as categorical cross entropy.

  Let :math:`x` denote the ``logits`` array of size ``[batch_size,
  num_classes]`` and :math:`y` denote the ``labels`` array of size
  ``[batch_size]``. Then this function returns a vector
  :math:`\sigma` of size ``[batch_size]`` defined as:

  .. math::
    \sigma_i =
    \log\left(\frac{\exp(x_{i y_i})}{\sum_j
    \exp(x_{i j})}\right)\,.

  Args:
    logits: Unnormalized log probabilities, with shape ``[batch_size,
      num_classes]``.
    labels: Integers specifying the correct class for each input, with shape
      ``[batch_size]``. Class labels are assumed to be between 0 and
      ``num_classes - 1`` inclusive.
    axis: Axis or axes along which to compute. If a tuple of axes is passed
      then ``num_classes`` must match the total number of elements in ``axis``
      dimensions and a label is interpreted as a flat index in a ``logits``
      slice of shape ``logits[axis]``.
    where: Elements to include in the computation of shape ``[batch_size]``
      or logits.shape.

  Returns:
    Cross-entropy between each prediction and the corresponding target
    distributions, with shape ``[batch_size]``.

  Examples:
    >>> import optax
    >>> import jax.numpy as jnp
    >>> jnp.set_printoptions(precision=4)
    >>> # example: batch_size = 2, num_classes = 3
    >>> logits = jnp.array([[1.2, -0.8, -0.5], [0.9, -1.2, 1.1]])
    >>> labels = jnp.array([0, 1])
    >>> print(optax.softmax_cross_entropy_with_integer_labels(logits, labels))
    [0.2761 2.9518]

    >>> import jax.numpy as jnp
    >>> import numpy as np
    >>> import optax
    >>> jnp.set_printoptions(precision=4)
    >>> # example: batch_size = (1, 2), num_classes = 12 (i.e. 3 * 4)
    >>> shape = (1, 2, 3, 4)
    >>> logits = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape)
    >>> # elements indices in slice of shape (3, 4)
    >>> ix = jnp.array([[1, 2]])
    >>> jx = jnp.array([[1, 3]])
    >>> labels = jnp.ravel_multi_index((ix, jx), shape[2:])
    >>> cross_entropy = optax.softmax_cross_entropy_with_integer_labels(
    ...     logits, labels, axis=(2, 3))
    >>> print(cross_entropy)
    [[6.4587 0.4587]]

  References:
    `Cross-entropy Loss <https://en.wikipedia.org/wiki/Cross-entropy>`_,
    Wikipedia

    `Multinomial Logistic Regression
    <https://en.wikipedia.org/wiki/Multinomial_logistic_regression>`_, Wikipedia

  .. note::
    ``logits``, ``labels`` and ``where`` are annotated as
    :obj:`jax.typing.ArrayLike` for backwards compatibility, but this function
    operates on them as :class:`jax.Array` (it relies on ``ndim``, ``shape``,
    ``transpose`` and ``reshape``), so they should have been denoted as
    :class:`jax.Array`. Inputs are converted with :func:`jax.numpy.asarray`
    wherever array operations are required.

  .. seealso:: This function is similar to
    :func:`optax.losses.softmax_cross_entropy`, but accepts integer labels
    instead of one-hot labels.

  .. versionchanged:: 0.2.4
    Added ``axis`` and ``where`` arguments.
  """
  logits = jnp.asarray(logits)
  labels = jnp.asarray(labels)
  utils.check_subdtype(logits, jnp.floating)
  utils.check_subdtype(labels, jnp.integer)
  if where is not None:
    where = jnp.asarray(where)
    if where.ndim != logits.ndim:
      where = jnp.expand_dims(where, axis)
  if isinstance(axis, int):
    axis = canonicalize_axis(axis, logits.ndim)
  elif isinstance(axis, tuple):
    # Move all "feature" dimensions to the end preserving axis ordering and
    # subsequent flattening "feature" dimensions to a single one.
    logit_axis = canonicalize_axes(axis, logits.ndim)
    batch_axis = tuple(x for x in range(logits.ndim) if x not in logit_axis)
    axis = len(batch_axis)
    logits = logits.transpose(batch_axis + logit_axis)
    logits = logits.reshape(logits.shape[:len(batch_axis)] + (-1,))
    if where is not None:
      where = where.transpose(batch_axis + logit_axis)
      where = where.reshape(where.shape[:len(batch_axis)] + (-1,))
  else:
    raise ValueError('Keyword argument \'axis\' must be of type \'int\' or '
                     f'\'tuple[int, ...]\' but actual type is {type(axis)}.')
  logits_arr = jnp.asarray(logits)
  labels_arr = jnp.asarray(labels)
  where_arr = jnp.asarray(where) if where is not None else None

  if axis != logits_arr.ndim - 1:
    logits_arr = jnp.moveaxis(logits_arr, axis, -1)
    if where_arr is not None:
      where_arr = jnp.moveaxis(where_arr, axis, -1)

  if where_arr is None:
    return _cross_entropy_core(logits_arr, labels_arr)
  else:
    return _cross_entropy_masked_core(logits_arr, labels_arr, where_arr)


@functools.partial(
    warn_deprecated_function,
    replacement='softmax_cross_entropy_with_integer_labels',
)
def multiclass_logistic_loss(
    logits: jax.typing.ArrayLike,
    labels: jax.typing.ArrayLike,
) -> jax.Array:
  return softmax_cross_entropy_with_integer_labels(logits, labels)


_dot_last_dim = jnp.vectorize(jnp.dot, signature='(n),(n)->()')


def multiclass_hinge_loss(
    scores: jax.typing.ArrayLike,
    labels: jax.typing.ArrayLike,
) -> jax.Array:
  """Multiclass hinge loss.

  Args:
    scores: scores produced by the model (floats).
    labels: ground-truth integer labels.

  Returns:
    loss values

  References:
    `Hinge loss <https://en.wikipedia.org/wiki/Hinge_loss>`_, Wikipedia

  .. versionadded:: 0.2.3
  """
  # pyrefly: ignore [missing-attribute]
  one_hot_labels = jax.nn.one_hot(labels, scores.shape[-1])
  return jnp.max(scores + 1.0 - one_hot_labels, axis=-1) - _dot_last_dim(
      scores, one_hot_labels
  )


def multiclass_perceptron_loss(
    scores: jax.typing.ArrayLike,
    labels: jax.typing.ArrayLike,
) -> jax.Array:
  """Multiclass perceptron loss.

  Args:
    scores: scores produced by the model.
    labels: ground-truth integer labels.

  Returns:
    loss values.

  References:
    Michael Collins. Discriminative training methods for Hidden Markov Models:
    Theory and experiments with perceptron algorithms. EMNLP 2002

  .. versionadded:: 0.2.2
  """
  # pyrefly: ignore [missing-attribute]
  one_hot_labels = jax.nn.one_hot(labels, scores.shape[-1])
  return jnp.max(scores, axis=-1) - _dot_last_dim(scores, one_hot_labels)


def poly_loss_cross_entropy(
    logits: jax.typing.ArrayLike,
    labels: jax.typing.ArrayLike,
    *,
    epsilon: jax.typing.ArrayLike = 2.0,
    axis: Union[int, tuple[int, ...], None] = -1,
    where: Union[jax.typing.ArrayLike, None] = None,
) -> jax.Array:
  r"""Computes PolyLoss between logits and labels.

  The PolyLoss is a loss function that decomposes commonly
  used classification loss functions into a series of weighted
  polynomial bases. It is inspired by the Taylor expansion of
  cross-entropy loss and focal loss in the bases of :math:`(1 - P_t)^j`.

  .. math::
    L_{Poly} = \sum_1^\infty \alpha_j \cdot (1 - P_t)^j \\
    L_{Poly-N} = (\epsilon_1 + 1) \cdot (1 - P_t) + \ldots + \\
    (\epsilon_N + \frac{1}{N}) \cdot (1 - P_t)^N +
    \frac{1}{N + 1} \cdot (1 - P_t)^{N + 1} + \ldots = \\
    - \log(P_t) + \sum_{j = 1}^N \epsilon_j \cdot (1 - P_t)^j

  This function provides a simplified version of :math:`L_{Poly-N}`
  with only the coefficient of the first polynomial term being changed.

  Args:
    logits: Unnormalized log probabilities, with shape `[..., num_classes]`.
    labels: Valid probability distributions (non-negative, sum to 1), e.g. a
      one hot encoding specifying the correct class for each input;
      must have a shape broadcastable to `[..., num_classes]`.
    epsilon: The coefficient of the first polynomial term.
      According to the paper, the following values are recommended:
      - For the ImageNet 2d image classification, epsilon = 2.0.
      - For the 2d Instance Segmentation and object detection, epsilon = -1.0.
      - It is also recommended to adjust this value based on the task, e.g. by
      using grid search.
    axis: Axis or axes along which to compute.
    where: Elements to include in the computation.

  Returns:
    Poly loss between each prediction and the corresponding target
    distributions, with shape `[...]`.

  References:
    Leng et al, `PolyLoss: A Polynomial Expansion Perspective of Classification
    Loss Functions <https://arxiv.org/pdf/2204.12511.pdf>`_, 2022

  .. versionchanged:: 0.2.4
    Added ``axis`` and ``where`` arguments.
  """
  utils.check_subdtype(logits, jnp.floating)
  utils.check_subdtype(labels, jnp.floating)
  out_dtype = jnp.result_type(logits, labels, epsilon)
  acc_dtype = jnp.float64 if out_dtype == jnp.float64 else jnp.float32
  logits = jnp.asarray(logits, acc_dtype)
  labels = jnp.asarray(labels, acc_dtype)
  if where is not None:
    where = jnp.asarray(where)
  largest = jnp.max(logits, axis, where=where, initial=-jnp.inf, keepdims=True)
  shifted = logits - jax.lax.stop_gradient(largest)
  if where is not None:
    shifted = jnp.where(where, shifted, 0.)
    labels = jnp.where(where, labels, 0.)
  weights = jnp.exp(shifted)
  total = jnp.sum(weights, axis, where=where, keepdims=True)
  total = jnp.where(total == 0, 1., total)  # Empty or fully masked slice.

  # At most one included class can be this confident. Sum the other
  # probabilities to recover its q = 1-p even when p rounds to one.
  at_max = shifted == 0
  confident = at_max & (total < 1 + 1 / 16)
  normalizer = jnp.squeeze(total, axis=axis)
  tail = jnp.sum(jnp.where(at_max, 0., weights), axis) / normalizer
  top_label = jnp.sum(jnp.where(confident, labels, 0.), axis)
  other_labels = jnp.where(confident, 0., labels)
  # Factor the shared normalizer out of the other classes' weighted sums.
  other_mass = jnp.sum(other_labels, axis)
  other_ce = (
      other_mass * jnp.log(normalizer) - jnp.sum(other_labels * shifted, axis)
  )
  other_one_minus_pt = (
      other_mass - jnp.sum(other_labels * weights, axis) / normalizer
  )

  # Write Poly-1 as [-log(1-q) - q] + (1+epsilon)*q. For the confident
  # class q < 1/16, so the series sum(q**k/k, k >= 2) also has an accurate
  # derivative. Truncating at degree n loses a fraction q**(n-1) of it.
  degree = 14 if acc_dtype == jnp.float64 else 7
  series = 1 / degree
  for k in range(degree - 1, 1, -1):
    series = 1 / k + tail * series
  epsilon = jnp.asarray(epsilon, acc_dtype)
  loss = other_ce + epsilon * other_one_minus_pt
  loss = loss + (top_label * tail) * ((epsilon + 1) + tail * series)
  return loss.astype(out_dtype)


def kl_divergence(
    log_predictions: jax.typing.ArrayLike,
    targets: jax.typing.ArrayLike,
    axis: Union[int, tuple[int, ...], None] = -1,
    where: Union[jax.typing.ArrayLike, None] = None,
) -> jax.Array:
  """Computes the Kullback-Leibler divergence (relative entropy) loss.

  Measures the information gain achieved if target probability distribution
  would be used instead of predicted probability distribution.

  Args:
    log_predictions: Probabilities of predicted distribution with shape [...,
      dim]. Expected to be in the log-space to avoid underflow.
    targets: Probabilities of target distribution with shape [..., dim].
      Expected to be non-negative.
    axis: Axis or axes along which to compute.
    where: Elements to include in the computation.

  Returns:
    Kullback-Leibler divergence of predicted distribution from target
    distribution with shape [...].

  References:
    Kullback and Leibler, `On Information and Sufficiency
    <https://www.jstor.org/stable/2236703>`_, 1951

  .. versionchanged:: 0.2.4
    Added ``axis`` and ``where`` arguments.
  """
  utils.check_subdtype(log_predictions, jnp.floating)
  utils.check_subdtype(targets, jnp.floating)
  log_predictions = jnp.asarray(log_predictions)
  targets = jnp.asarray(targets)
  # Double-where guard avoids both 0 * (-inf) = NaN when log_predictions == -inf
  # and NaN gradients w.r.t. targets at 0 from differentiating jnp.log(targets).
  is_zero_target = targets == 0.0
  safe_targets = jnp.where(is_zero_target, 1.0, targets)
  safe_log_predictions = jnp.where(is_zero_target, 0.0, log_predictions)
  loss = jnp.where(
      is_zero_target,
      0.0,
      safe_targets * (jnp.log(safe_targets) - safe_log_predictions),
  )
  return jnp.sum(loss, axis=axis, where=where)


def kl_divergence_with_log_targets(
    log_predictions: jax.typing.ArrayLike,
    log_targets: jax.typing.ArrayLike,
    axis: Union[int, tuple[int, ...], None] = -1,
    where: Union[jax.typing.ArrayLike, None] = None,
) -> jax.Array:
  """Computes the Kullback-Leibler divergence (relative entropy) loss.

  Version of kl_div_loss where targets are given in log-space.

  Args:
    log_predictions: Probabilities of predicted distribution with shape [...,
      dim]. Expected to be in the log-space to avoid underflow.
    log_targets: Probabilities of target distribution with shape [..., dim].
      Expected to be in the log-space.
    axis: Axis or axes along which to compute.
    where: Elements to include in the computation.

  Returns:
    Kullback-Leibler divergence of predicted distribution from target
    distribution with shape [...].

  .. versionchanged:: 0.2.4
    Added ``axis`` and ``where`` arguments.
  """
  utils.check_subdtype(log_predictions, jnp.floating)
  utils.check_subdtype(log_targets, jnp.floating)
  log_predictions = jnp.asarray(log_predictions)
  log_targets = jnp.asarray(log_targets)
  # Mask log_targets == -inf (zero target probability) to avoid 0 * (-inf) = NaN
  # in both the forward value and gradients.
  is_zero_target = jnp.isneginf(log_targets)
  safe_log_targets = jnp.where(is_zero_target, 0.0, log_targets)
  safe_log_predictions = jnp.where(is_zero_target, 0.0, log_predictions)
  loss = jnp.where(
      is_zero_target,
      0.0,
      jnp.exp(safe_log_targets) * (safe_log_targets - safe_log_predictions),
  )
  return jnp.sum(loss, axis=axis, where=where)


def _expm1_minus_x_small(x: jax.Array) -> jax.Array:
  """Evaluates expm1(x) - x >= 0 via Horner series for |x| < 0.5."""
  nmant = jnp.finfo(x.dtype).nmant
  if nmant <= 7:  # bfloat16
    n_terms = 4
  elif nmant <= 10:  # float16
    n_terms = 5
  elif nmant <= 23:  # float32
    n_terms = 8
  else:  # float64
    n_terms = 15
  acc = jnp.asarray(1.0 / math.factorial(n_terms + 1), dtype=x.dtype)
  for k in range(n_terms - 2, -1, -1):
    acc = acc * x + jnp.asarray(1.0 / math.factorial(k + 2), dtype=x.dtype)
  return (x * x) * acc


def _kl_with_logits_core(
    logits: jax.Array,
    target_logits: jax.Array,
    axis: Union[int, tuple[int, ...], None],
    where: Union[jax.Array, None],
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Computes KL(softmax(target_logits) || softmax(logits)) and its partials."""
  if where is None:
    active = jnp.ones(logits.shape, dtype=jnp.bool_)
    if axis is None:
      axes = tuple(range(logits.ndim))
    elif isinstance(axis, int):
      axes = (canonicalize_axis(axis, logits.ndim),)
    else:
      axes = canonicalize_axes(axis, logits.ndim)
    any_active = all(logits.shape[a] > 0 for a in axes)
  else:
    active = where
    any_active = jnp.any(active, axis=axis, keepdims=True)

  q_neg_inf = jnp.isneginf(logits)
  p_neg_inf = jnp.isneginf(target_logits)
  valid_q = active & (~(p_neg_inf & q_neg_inf))
  valid_p = active & (~p_neg_inf)
  valid_both = valid_p & (~q_neg_inf)

  # Max over active entries detects NaNs, +inf, and all-(-inf) inputs while
  # providing the shift for log_softmax without extra reductions.
  q_max = jnp.max(
      jnp.where(active, logits, -jnp.inf),
      axis=axis,
      keepdims=True,
      initial=-jnp.inf,
  )
  p_max = jnp.max(
      jnp.where(active, target_logits, -jnp.inf),
      axis=axis,
      keepdims=True,
      initial=-jnp.inf,
  )
  has_nan_kl = (
      jnp.isnan(q_max)
      | jnp.isnan(p_max)
      | (any_active & (jnp.isinf(q_max) | jnp.isinf(p_max)))
  )
  has_inf_kl = jnp.any(valid_p & q_neg_inf, axis=axis, keepdims=True)

  q_shifted = jnp.where(
      valid_q, logits - jnp.where(jnp.isfinite(q_max), q_max, 0.0), -jnp.inf
  )
  exp_q = jnp.exp(q_shifted)
  sum_exp_q = jnp.sum(exp_q, axis=axis, keepdims=True)
  safe_sum_exp_q = jnp.where(sum_exp_q > 0.0, sum_exp_q, 1.0)
  log_q = q_shifted - jnp.log(safe_sum_exp_q)
  q = exp_q / safe_sum_exp_q

  p_shifted = jnp.where(
      valid_p,
      target_logits - jnp.where(jnp.isfinite(p_max), p_max, 0.0),
      -jnp.inf,
  )
  exp_p = jnp.exp(p_shifted)
  sum_exp_p = jnp.sum(exp_p, axis=axis, keepdims=True)
  safe_sum_exp_p = jnp.where(sum_exp_p > 0.0, sum_exp_p, 1.0)
  log_p_ref = p_shifted - jnp.log(safe_sum_exp_p)
  p_ref = exp_p / safe_sum_exp_p

  # Compute log_ratio = log(p / q) directly from unshifted logit differences
  # (target_logits - logits) when close so small non-max perturbations are not
  # rounded away by max-shifting; fall back to log_p_ref - log_q otherwise.
  d_raw = jnp.where(valid_both, target_logits - logits, 0.0)
  q_max_both = jnp.max(
      jnp.where(valid_both, logits, -jnp.inf),
      axis=axis,
      keepdims=True,
      initial=-jnp.inf,
  )
  d_ref = jnp.max(
      jnp.where(valid_both & (logits == q_max_both), d_raw, -jnp.inf),
      axis=axis,
      keepdims=True,
      initial=-jnp.inf,
  )
  delta = jnp.where(valid_both, d_raw - d_ref, -jnp.inf)
  delta_max = jnp.max(delta, axis=axis, keepdims=True, initial=-jnp.inf)
  can_use_expm1 = jnp.isfinite(d_ref) & (delta_max <= 1.0)
  safe_delta = jnp.where(valid_both & can_use_expm1, delta, 0.0)
  e_sum = jnp.sum(
      q * jnp.where(valid_both, jnp.expm1(safe_delta), -1.0),
      axis=axis,
      where=valid_q,
      keepdims=True,
  )
  # Gate log1p(e_sum) on e_sum > -0.5 so rounding e_sum to -1 (e.g. bf16)
  # falls back cleanly to log_p_ref - log_q instead of blowing up.
  use_expm1 = can_use_expm1 & (e_sum > -0.5)
  log_ratio_small = delta - jnp.log1p(jnp.where(use_expm1, e_sum, 0.0))
  log_ratio_large = log_p_ref - log_q
  log_ratio = jnp.where(
      valid_both,
      jnp.where(use_expm1, log_ratio_small, log_ratio_large),
      -jnp.inf,
  )
  p = jnp.where(
      use_expm1,
      jnp.exp(
          jnp.where(valid_both & use_expm1, log_q + log_ratio_small, -jnp.inf)
      ),
      p_ref,
  )

  # Evaluate KL = sum_i p_i * (expm1(-log_ratio_i) - (-log_ratio_i)) >= 0
  # with the Horner series for |log_ratio| < 0.5 and p * (log_ratio - 1) + q
  # outside to avoid exp overflow when q is tiny.
  small_ratio = valid_both & (jnp.abs(log_ratio) < 0.5)
  safe_ratio_small = jnp.where(small_ratio, log_ratio, 0.0)
  series_term = p * _expm1_minus_x_small(-safe_ratio_small)
  safe_ratio_large = jnp.where(p == 0.0, 0.0, log_ratio)
  large_term = p * (safe_ratio_large - 1.0) + q
  kl_keepdims = jnp.sum(
      jnp.where(small_ratio, series_term, large_term),
      axis=axis,
      where=valid_q,
      keepdims=True,
  )
  kl_keepdims = jnp.where(
      has_nan_kl, jnp.nan, jnp.where(has_inf_kl, jnp.inf, kl_keepdims)
  )
  kl = (
      jnp.reshape(kl_keepdims, ())
      if axis is None
      else jnp.squeeze(kl_keepdims, axis=axis)
  )

  bad_kl = ~jnp.isfinite(kl_keepdims)
  safe_kl = jnp.where(bad_kl, 0.0, kl_keepdims)
  d_logits_valid = jnp.where(
      valid_q,
      jnp.where(small_ratio, -q * jnp.expm1(safe_ratio_small), q - p),
      0.0,
  )
  d_target_valid = jnp.where(valid_q, p * (safe_ratio_large - safe_kl), 0.0)
  d_logits = jnp.where(active, jnp.where(bad_kl, jnp.nan, d_logits_valid), 0.0)
  d_target_logits = jnp.where(
      active, jnp.where(bad_kl, jnp.nan, d_target_valid), 0.0
  )
  return kl, d_logits, d_target_logits


@functools.partial(jax.custom_jvp, nondiff_argnums=(2,))
def _kl_divergence_with_logits_impl(
    logits: jax.Array,
    target_logits: jax.Array,
    axis: Union[int, tuple[int, ...], None],
    where: Union[jax.Array, None],
) -> jax.Array:
  """Custom-JVP implementation of `kl_divergence_with_logits`."""
  kl, _, _ = _kl_with_logits_core(logits, target_logits, axis, where)
  return kl


@_kl_divergence_with_logits_impl.defjvp
def _kl_divergence_with_logits_jvp(axis, primals, tangents):
  """Analytic JVP for `_kl_divergence_with_logits_impl`."""
  logits, target_logits, where = primals
  logits_dot, target_logits_dot, _ = tangents
  kl, d_logits, d_target_logits = _kl_with_logits_core(
      logits, target_logits, axis, where
  )
  kl_dot = jnp.sum(
      d_logits * logits_dot + d_target_logits * target_logits_dot,
      axis=axis,
      where=where,
  )
  return kl, kl_dot


def kl_divergence_with_logits(
    logits: jax.typing.ArrayLike,
    target_logits: jax.typing.ArrayLike,
    axis: Union[int, tuple[int, ...], None] = -1,
    where: Union[jax.typing.ArrayLike, None] = None,
) -> jax.Array:
  """Computes ``KL(softmax(target_logits) || softmax(logits))`` from logits.

  Unlike computing ``kl_divergence(log_softmax(logits),
  softmax(target_logits))``,
  this function operates directly on unnormalized logits using a non-negative
  decomposition and analytic gradients. This avoids catastrophic cancellation
  (including negative KL values) when distributions are close, input rounding
  errors from materializing probabilities, and softmax cancellation in the
  backward pass when ``logits`` and ``target_logits`` coincide.

  Args:
    logits: Unnormalized log-probabilities of the predicted distribution.
    target_logits: Unnormalized log-probabilities of the target distribution.
    axis: Axis or axes along which to compute.
    where: Elements to include in the computation.

  Returns:
    Non-negative Kullback-Leibler divergence of predicted distribution from
    target distribution.
  """
  utils.check_subdtype(logits, jnp.floating)
  utils.check_subdtype(target_logits, jnp.floating)
  logits_arr, target_logits_arr = jnp.broadcast_arrays(
      jnp.asarray(logits), jnp.asarray(target_logits)
  )
  dtype = jnp.result_type(logits_arr, target_logits_arr)
  logits_arr = logits_arr.astype(dtype)
  target_logits_arr = target_logits_arr.astype(dtype)
  if where is None:
    where_arr = None
  else:
    where_arr = jnp.broadcast_to(
        jnp.asarray(where, dtype=jnp.bool_), logits_arr.shape
    )
  return _kl_divergence_with_logits_impl(
      logits_arr, target_logits_arr, axis, where_arr
  )


def _pointwise_generalized_kl(
    log_predictions: jax.Array,
    targets: jax.Array,
) -> jax.Array:
  """Pointwise non-negative generalized KL: p * (log(p) - x) + exp(x) - p."""
  zero_target = targets == 0.0
  safe_targets = jnp.where(zero_target, 1.0, targets)
  d = log_predictions - jnp.log(safe_targets)
  small_d = jnp.abs(d) < 0.5
  safe_d_small = jnp.where(small_d, d, 0.0)
  # For |d| < 0.5, evaluate p * (expm1(d) - d) = p * d^2 * sum d^k / (k + 2)!
  # directly to avoid catastrophic cancellation and negative values.
  series_val = safe_targets * _expm1_minus_x_small(safe_d_small)
  # Mask inactive branches so jnp.exp cannot overflow during differentiation.
  safe_log_pred_large = jnp.where(zero_target | small_d, 0.0, log_predictions)
  safe_d_large = jnp.where(zero_target | small_d, 0.0, d)
  large_val = (
      jnp.exp(safe_log_pred_large) - safe_targets - safe_targets * safe_d_large
  )
  pos_val = jnp.where(small_d, series_val, large_val)
  safe_log_pred_zero = jnp.where(zero_target, log_predictions, 0.0)
  return jnp.where(zero_target, jnp.exp(safe_log_pred_zero), pos_val)


def generalized_kl_divergence(
    log_predictions: jax.typing.ArrayLike,
    targets: jax.typing.ArrayLike,
    axis: Union[int, tuple[int, ...], None] = -1,
    where: Union[jax.typing.ArrayLike, None] = None,
) -> jax.Array:
  """Computes the generalized Kullback-Leibler divergence loss.

  Measures the information gain achieved if target probability distribution
  would be used instead of predicted probability distribution.

  This function generalizes the standard Kullback-Leibler divergence to
  unnormalized probability distributions. Technically, this is the Bregman
  divergence generated by the convex function f(x) = x log x - x.

  Args:
    log_predictions: Probabilities of predicted distribution with shape [...,
      dim]. Expected to be in the log-space to avoid underflow.
    targets: Probabilities of target distribution with shape [..., dim].
      Expected to be non-negative.
    axis: Axis or axes along which to compute.
    where: Elements to include in the computation.

  Returns:
    Generalized Kullback-Leibler divergence of predicted distribution from
    target distribution with shape [...].

  References:
    Boyd and Vandenberghe, `Convex Optimization
    <https://stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf>`_,
    p. 90.

    L. M. Bregman, `The relaxation method of finding the common point of convex
    sets and its application to the solution of problems in convex programming
    <https://www.sciencedirect.com/science/article/pii/0041555367900407>`_,
    1967.

  .. versionadded:: 0.2.4
  """
  utils.check_subdtype(log_predictions, jnp.floating)
  utils.check_subdtype(targets, jnp.floating)
  log_predictions_arr, targets_arr = jnp.broadcast_arrays(
      jnp.asarray(log_predictions), jnp.asarray(targets)
  )
  dtype = jnp.result_type(log_predictions_arr, targets_arr)
  loss = _pointwise_generalized_kl(
      log_predictions_arr.astype(dtype), targets_arr.astype(dtype)
  )
  return jnp.sum(loss, axis=axis, where=where)


@functools.partial(
    warn_deprecated_function, replacement='generalized_kl_divergence'
)
def convex_kl_divergence(
    log_predictions: jax.typing.ArrayLike,
    targets: jax.typing.ArrayLike,
    axis: Union[int, tuple[int, ...], None] = -1,
    where: Union[jax.typing.ArrayLike, None] = None,
) -> jax.Array:
  return generalized_kl_divergence(
      log_predictions, targets, axis=axis, where=where
  )


def ctc_loss_with_forward_probs(
    logits: jax.typing.ArrayLike,
    logit_paddings: jax.typing.ArrayLike,
    labels: jax.typing.ArrayLike,
    label_paddings: jax.typing.ArrayLike,
    *,
    blank_id: int = 0,
    log_epsilon: jax.typing.ArrayLike = -1e5,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  r"""Computes CTC loss and CTC forward-probabilities.

  The CTC loss is a loss function based on log-likelihoods of the model that
  introduces a special blank symbol :math:`\phi` to represent variable-length
  output sequences.

  Forward probabilities returned by this function, as auxiliary results, are
  grouped into two part: blank alpha-probability and non-blank alpha
  probability. Those are defined as follows:

  .. math::
    \alpha_{\mathrm{BLANK}}(t, n) =
    \sum_{\pi_{1:t-1}} p(\pi_t = \phi | \pi_{1:t-1}, y_{1:n-1}, \cdots), \\
    \alpha_{\mathrm{LABEL}}(t, n) =
    \sum_{\pi_{1:t-1}} p(\pi_t = y_n | \pi_{1:t-1}, y_{1:n-1}, \cdots).

  Here, :math:`\pi` denotes the alignment sequence in the reference
  [Graves et al, 2006] that is blank-inserted representations of ``labels``.
  The return values are the logarithms of the above probabilities.

  Args:
    logits: (B, T, K)-array containing logits of each class where B denotes
      the batch size, T denotes the max time frames in ``logits``, and K
      denotes the number of classes including a class for blanks.
    logit_paddings: (B, T)-array. Padding indicators for ``logits``. Each
      element must be either 1.0 or 0.0, and ``logitpaddings[b, t] == 1.0``
      denotes that ``logits[b, t, :]`` are padded values.
    labels: (B, N)-array containing reference integer labels where N denotes
      the max time frames in the label sequence.
    label_paddings: (B, N)-array. Padding indicators for ``labels``. Each
      element must be either 1.0 or 0.0, and ``labelpaddings[b, n] == 1.0``
      denotes that ``labels[b, n]`` is a padded label. In the current
      implementation, ``labels`` must be right-padded, i.e. each row
      ``labelpaddings[b, :]`` must be repetition of zeroes, followed by
      repetition of ones.
    blank_id: Id for blank token. ``logits[b, :, blank_id]`` are used as
      probabilities of blank symbols.
    log_epsilon: Numerically-stable approximation of log(+0).

  Returns:
    A tuple ``(loss_value, logalpha_blank, logalpha_nonblank)``. Here,
    ``loss_value`` is a (B,)-array containing the loss values for each sequence
    in the batch, ``logalpha_blank`` and ``logalpha_nonblank`` are
    (T, B, N+1)-arrays where the (t, b, n)-th element denotes
    \log \alpha_B(t, n) and \log \alpha_L(t, n), respectively, for ``b``-th
    sequence in the batch.

  References:
    Graves et al, `Connectionist temporal classification: labelling unsegmented
    sequence data with recurrent neural networks
    <https://dl.acm.org/doi/abs/10.1145/1143844.1143891>`_, 2006
  """

  utils.check_rank(logits, 3)
  utils.check_rank(labels, 2)
  utils.check_shapes_equal(labels, label_paddings)
  # pyrefly: ignore[bad-index]
  utils.check_shapes_equal(logits[..., 0], logit_paddings)
  # pyrefly: ignore [missing-attribute]
  batchsize, unused_maxinputlen, num_classes = logits.shape
  # pyrefly: ignore [missing-attribute]
  batchsize_of_labels, maxlabellen = labels.shape
  if batchsize_of_labels != batchsize:
    raise ValueError(
        f'Expected `labels` to have batch size {batchsize}, got'
        f' {batchsize_of_labels}.'
    )

  # Padded frames are ignored, including when every padded logit is -inf.
  logits = jnp.where(jnp.asarray(logit_paddings)[..., None] != 0, 0.0, logits)
  logprobs = jax.nn.log_softmax(logits)
  labellens = maxlabellen - jnp.sum(label_paddings, axis=1).astype(jnp.int32)

  # repeat[b, n] == 1.0 when label[b, n] == label[b, n+1].
  # pyrefly: ignore[bad-index]
  repeat = (labels[:, :-1] == labels[:, 1:]).astype(jnp.float32)
  repeat = jnp.pad(repeat, ((0, 0), (0, 1)))

  logprobs_phi = logprobs[:, :, blank_id : blank_id + 1]  # [B, T, 1]
  logprobs_phi = jnp.transpose(logprobs_phi, (1, 0, 2))  # [T, B, 1]

  # Gather instead of multiplying by one-hot labels: an unrelated class with
  # log-probability -inf would otherwise contribute 0 * -inf = NaN.
  # Preserve the zero contribution of out-of-range labels used for padding.
  label_indices = jnp.where(
      jnp.asarray(labels) < 0, jnp.int32(num_classes), labels
  )
  logprobs_emit = jnp.take_along_axis(
      logprobs, label_indices[:, None, :], axis=-1, fill_value=0.0
  )  # [B, T, N]
  logprobs_emit = jnp.transpose(logprobs_emit, (1, 0, 2))  # [T, B, N]

  logalpha_phi_init = (
      jnp.ones((batchsize, maxlabellen + 1)) * log_epsilon
  )  # [B, N]
  logalpha_phi_init = logalpha_phi_init.at[:, 0].set(0.0)
  logalpha_emit_init = jnp.ones((batchsize, maxlabellen)) * log_epsilon

  def logaddexp(x, y):
    # Unreachable states have zero probability and must not contribute NaN
    # gradients through logaddexp(-inf, -inf) to reachable final states.
    both_zero = jnp.isneginf(x) & jnp.isneginf(y)
    x = jnp.where(both_zero, 0.0, x)
    y = jnp.where(both_zero, 0.0, y)
    return jnp.where(both_zero, -jnp.inf, jnp.logaddexp(x, y))

  def update_phi_score(phi, added_score):
    # Update `phi[:, 1:]`` with adding `added_score` in log space.
    return jnp.concatenate(
        [phi[:, :1], logaddexp(phi[:, 1:], added_score)], axis=-1
    )

  def loop_body(prev, x):
    prev_phi, prev_emit = prev
    # emit-to-phi epsilon transition, except if the next label is repetition
    prev_phi_orig = prev_phi
    prev_phi = update_phi_score(prev_phi, prev_emit + log_epsilon * repeat)

    logprob_emit, logprob_phi, pad = x

    # phi-to-emit transition
    next_emit = logaddexp(
        prev_phi[:, :-1] + logprob_emit, prev_emit + logprob_emit
    )
    # self-loop transition
    next_phi = prev_phi + logprob_phi
    # emit-to-phi blank transition only when the next label is repetition
    next_phi = update_phi_score(
        next_phi, prev_emit + logprob_phi + log_epsilon * (1.0 - repeat)
    )

    pad = pad.reshape((batchsize, 1))
    next_emit = jnp.where(pad != 0, prev_emit, next_emit)
    next_phi = jnp.where(pad != 0, prev_phi_orig, next_phi)

    return (next_phi, next_emit), (next_phi, next_emit)

  # pyrefly: ignore [missing-attribute]
  xs = (logprobs_emit, logprobs_phi, logit_paddings.transpose((1, 0)))
  _, (logalpha_phi, logalpha_emit) = jax.lax.scan(
      loop_body, (logalpha_phi_init, logalpha_emit_init), xs
  )

  # last row needs to be updated with the last epsilon transition
  logalpha_phi_last = update_phi_score(logalpha_phi[-1], logalpha_emit[-1])
  logalpha_phi = logalpha_phi.at[-1].set(logalpha_phi_last)

  # Probabilities cannot exceed 1.0 (log-probabilities cannot exceed 0.0). Due
  # to float32 rounding in log_softmax and logaddexp, values can round slightly
  # above zero for confident predictions. Clamp to maintain mathematical bounds.
  logalpha_phi = jnp.minimum(logalpha_phi, 0.0)
  logalpha_emit = jnp.minimum(logalpha_emit, 0.0)
  logalpha_phi_last = logalpha_phi[-1]

  # extract per_seq_loss
  per_seq_loss = -jnp.take_along_axis(
      logalpha_phi_last, labellens[:, None], axis=-1
  ).squeeze(axis=-1)
  per_seq_loss = jnp.maximum(per_seq_loss, 0.0)

  return per_seq_loss, logalpha_phi, logalpha_emit


def ctc_loss(
    logits: jax.typing.ArrayLike,
    logit_paddings: jax.typing.ArrayLike,
    labels: jax.typing.ArrayLike,
    label_paddings: jax.typing.ArrayLike,
    *,
    blank_id: int = 0,
    log_epsilon: jax.typing.ArrayLike = -1e5,
) -> jax.Array:
  """Computes CTC loss.

  See docstring for ``ctc_loss_with_forward_probs`` for details.

  Args:
    logits: (B, T, K)-array containing logits of each class where B denotes the
      batch size, T denotes the max time frames in ``logits``, and K denotes the
      number of classes including a class for blanks.
    logit_paddings: (B, T)-array. Padding indicators for ``logits``. Each
      element must be either 1.0 or 0.0, and ``logitpaddings[b, t] == 1.0``
      denotes that ``logits[b, t, :]`` are padded values.
    labels: (B, N)-array containing reference integer labels where N denotes the
      max time frames in the label sequence.
    label_paddings: (B, N)-array. Padding indicators for ``labels``. Each
      element must be either 1.0 or 0.0, and ``labelpaddings[b, n] == 1.0``
      denotes that ``labels[b, n]`` is a padded label. In the current
      implementation, ``labels`` must be right-padded, i.e. each row
      ``labelpaddings[b, :]`` must be repetition of zeroes, followed by
      repetition of ones.
    blank_id: Id for blank token. ``logits[b, :, blank_id]`` are used as
      probabilities of blank symbols.
    log_epsilon: Numerically-stable approximation of log(+0).

  Returns:
    (B,)-array containing loss values for each sequence in the batch.
  """
  per_seq_loss, _, _ = ctc_loss_with_forward_probs(
      logits,
      logit_paddings,
      labels,
      label_paddings,
      blank_id=blank_id,
      log_epsilon=log_epsilon,
  )
  return per_seq_loss


def sigmoid_focal_loss(
    logits: jax.typing.ArrayLike,
    labels: jax.typing.ArrayLike,
    *,
    alpha: Optional[jax.typing.ArrayLike] = None,
    gamma: jax.typing.ArrayLike = 2.0,
) -> jax.Array:
  r"""Sigmoid focal loss with numerical stability improvements.

  The focal loss is a dynamically scaled cross entropy loss, where the scaling
  factor decays to zero as confidence in the correct class increases. This
  addresses class imbalance by down-weighting easy examples and focusing on
  hard examples.

  This implementation uses log-space computation for the focal weight
  :math:`(1-p_t)^\gamma` to ensure numerical stability, especially for
  :math:`\gamma < 2` and extreme logit values.

  The loss is defined as:

  .. math::
    FL(p_t) = -\alpha_t (1-p_t)^\gamma \log(p_t)

  where :math:`p_t` is the predicted probability of the correct class:

  .. math::
    p_t = \begin{cases}
      p & \text{if } y = 1 \\
      1-p & \text{if } y = 0
    \end{cases}

  and :math:`\alpha_t` is the weighting factor:

  .. math::
    \alpha_t = \begin{cases}
      \alpha & \text{if } y = 1 \\
      1-\alpha & \text{if } y = 0
    \end{cases}

  Args:
    logits: Array of unnormalized log probabilities, with shape `[..., ]`.
      The predictions for each example.
    labels: Array of labels with shape broadcastable to `logits`. Can be:
      - Binary labels `{0, 1}` for binary classification
      - Continuous labels `[0, 1]` for soft targets or label smoothing
    alpha: (optional) Weighting factor in range `(0, 1)` to balance positive vs
      negative examples. Default `None` (no weighting).
    gamma: Exponent of the modulating factor `(1 - p_t)`. Higher values focus
      more on hard examples. Default `2.0`.

  Returns:
    Focal loss values with shape identical to `logits`.

  References:
    Lin et al, `Focal Loss for Dense Object Detection
    <https://arxiv.org/abs/1708.02002>`_, 2017

  .. versionchanged:: 0.2.5
    Added numerical stability improvements using log-space computation.
    Added support for continuous labels in `[0, 1]`.
  .. versionchanged:: 0.2.9
    Reduced peak memory usage of focal weight computation.
  """
  utils.check_subdtype(logits, jnp.floating)
  # pyrefly: ignore [missing-attribute]
  labels = jnp.astype(labels, logits.dtype)

  # Cross-entropy loss
  ce_loss = sigmoid_binary_cross_entropy(logits, labels)

  # Compute log(1 - p_t) by branching on y >= 0.5 to factor out the
  # larger of {y, 1-y}, decomposing log(sum) into stable primitives.
  y_prime = jnp.where(labels >= 0.5, labels, 1.0 - labels)
  # pyrefly: ignore[unsupported-operation]
  x_prime = jnp.where(labels >= 0.5, -logits, logits)

  log_one_minus_p_t = (
      jax.nn.log_sigmoid(x_prime)
      + jnp.log(y_prime)
      + jax.nn.softplus(-x_prime + jnp.log1p(-y_prime) - jnp.log(y_prime))
  )

  # Focal weight and final loss
  focal_weight = jnp.exp(gamma * log_one_minus_p_t)
  loss = ce_loss * focal_weight

  # Alpha weighting
  if alpha is None:
    return loss
  weighted = (alpha * labels + (1.0 - alpha) * (1.0 - labels)) * loss
  return weighted  # pyrefly: ignore[bad-return]


def _multiclass_sparsemax_loss(
    scores: jax.typing.ArrayLike, label: jax.typing.ArrayLike
) -> jax.Array:
  scores = jnp.asarray(scores)
  proba = projections.projection_simplex(scores)
  # Fenchel conjugate of the Gini negentropy, defined by:
  # cumulant = jnp.dot(proba, scores) + 0.5 * jnp.dot(proba, (1 - proba)).
  scores = (scores - scores[label]).at[label].set(0.0)
  return jnp.dot(proba, jnp.where(proba, scores, 0.0)) + 0.5 * (
      1.0 - jnp.dot(proba, proba)
  )


def multiclass_sparsemax_loss(
    scores: jax.typing.ArrayLike,
    labels: jax.typing.ArrayLike,
) -> jax.Array:
  """Multiclass sparsemax loss.

  Args:
    scores: scores produced by the model.
    labels: ground-truth integer labels.

  Returns:
    loss values

  References:
    Martins et al, `From Softmax to Sparsemax: A Sparse Model of Attention and
    Multi-Label Classification <https://arxiv.org/abs/1602.02068>`, 2016.
  """
  return jax.vmap(_multiclass_sparsemax_loss)(scores, labels)
