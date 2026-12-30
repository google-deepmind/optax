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

"""Euclidean projections."""

from typing import Any

import jax
from jax import flatten_util
import jax.numpy as jnp
import optax.tree


def projection_non_negative(tree: Any) -> Any:
  r"""Projection onto the non-negative orthant.

  .. math::

    \underset{p}{\text{argmin}} ~ \|x - p\|_2^2 \quad
    \textrm{subject to} \quad p \ge 0

  where :math:`x` is the input tree.

  Args:
    tree: tree to project.

  Returns:
    projected tree, with the same structure as ``tree``.
  """
  return jax.tree.map(jax.nn.relu, tree)


def projection_box(tree: Any, lower: Any, upper: Any) -> Any:
  r"""Projection onto box constraints.

  .. math::

    \underset{p}{\text{argmin}} ~ \|x - p\|_2^2 \quad \textrm{subject to} \quad
    \text{lower} \le p \le \text{upper}

  where :math:`x` is the input tree.

  Args:
    tree: tree to project.
    lower:  lower bound, a scalar or tree with the same structure as
      ``tree``.
    upper:  upper bound, a scalar or tree with the same structure as
      ``tree``.

  Returns:
    projected tree, with the same structure as ``tree``.
  """
  return jax.tree.map(jnp.clip, tree, lower, upper)


def projection_hypercube(tree: Any, scale: Any = 1) -> Any:
  r"""Projection onto the (unit) hypercube.

  .. math::

    \underset{p}{\text{argmin}} ~ \|x - p\|_2^2 \quad \textrm{subject to} \quad
    0 \le p \le \text{scale}

  where :math:`x` is the input tree.

  By default, we project to the unit hypercube (`scale=1`).

  This is a convenience wrapper around
  :func:`projection_box <optax.projections.projection_box>`.

  Args:
    tree: tree to project.
    scale: scale of the hypercube, a scalar or a tree (default: 1).

  Returns:
    projected tree, with the same structure as ``tree``.
  """
  return projection_box(tree, lower=0, upper=scale)


@jax.custom_jvp
def _projection_unit_simplex(values: jax.typing.ArrayLike) -> jax.Array:
  """Projection onto the unit simplex."""
  s = 1
  # pyrefly: ignore [missing-attribute]
  n_features = values.shape[0]
  u = jnp.sort(values)[::-1]
  cumsum_u = jnp.cumsum(u)
  ind = jnp.arange(n_features) + 1
  cond = s / ind + (u - cumsum_u / ind) > 0
  idx = jnp.count_nonzero(cond)
  return jax.nn.relu(s / idx + (values - cumsum_u[idx - 1] / idx))


@_projection_unit_simplex.defjvp
def _projection_unit_simplex_jvp(
    primals: list[jax.typing.ArrayLike], tangents: list[jax.typing.ArrayLike]
) -> tuple[jax.Array, jax.Array]:
  (values,) = primals
  (values_dot,) = tangents
  primal_out = _projection_unit_simplex(values)
  supp = primal_out > 0
  card = jnp.count_nonzero(supp)
  tangent_out = supp * values_dot - (jnp.dot(supp, values_dot) / card) * supp
  return primal_out, tangent_out


def projection_simplex(tree: Any, scale: jax.typing.ArrayLike = 1) -> Any:
  r"""Projection onto a simplex.

  This function solves the following constrained optimization problem,
  where ``x`` is the input tree.

  .. math::

    \underset{p}{\text{argmin}} ~ \|x - p\|_2^2 \quad \textrm{subject to} \quad
    p \ge 0, p^\top 1 = \text{scale}

  By default, the projection is onto the probability simplex (unit simplex).

  Args:
    tree: tree to project.
    scale: nonnegative value the projected tree should sum to (default: 1).
      A zero scale projects every input to a tree of zeros.

  Returns:
    projected tree, a tree with the same structure as ``tree``.

  Example:

    Here is an example using a tree::

      >>> import jax.numpy as jnp
      >>> from optax import tree, projections
      >>> data = {"w": jnp.array([2.5, 3.2]), "b": 0.5}
      >>> print(tree.sum(data))
      6.2
      >>> new_data = projections.projection_simplex(data)
      >>> print(tree.sum(new_data))
      1.0000002

  .. versionadded:: 0.2.3
  """
  values, unravel_fn = flatten_util.ravel_pytree(tree)
  # Keep the unit-simplex projection finite at zero scale, including its JVP.
  zero_scale = jnp.asarray(scale) == 0
  safe_scale = jnp.where(zero_scale, 1, scale)
  safe_values = jnp.where(zero_scale, jnp.zeros_like(values), values)
  new_values = scale * _projection_unit_simplex(safe_values / safe_scale)
  return unravel_fn(jnp.asarray(new_values))


def projection_l1_sphere(tree: Any, scale: jax.typing.ArrayLike = 1) -> Any:
  r"""Projection onto the l1 sphere.

  This function solves the following constrained optimization problem,
  where ``x`` is the input tree.

  .. math::

    \underset{y}{\text{argmin}} ~ \|x - y\|_2^2 \quad \textrm{subject to} \quad
    \|y\|_1 = \text{scale}

  Args:
    tree: tree to project.
    scale: radius of the sphere.

  Returns:
    projected tree, with the same structure as ``tree``.
  """
  tree_abs = jax.tree.map(jnp.abs, tree)
  tree_sign = jax.tree.map(jnp.sign, tree)
  tree_abs_proj = projection_simplex(tree_abs, scale)
  return optax.tree.mul(tree_sign, tree_abs_proj)


def projection_l1_ball(tree: Any, scale: jax.typing.ArrayLike = 1) -> Any:
  r"""Projection onto the l1 ball.

  This function solves the following constrained optimization problem,
  where ``x`` is the input tree.

  .. math::

    \underset{y}{\text{argmin}} ~ \|x - y\|_2^2 \quad \textrm{subject to} \quad
    \|y\|_1 \le \text{scale}

  Args:
    tree: tree to project.
    scale: radius of the ball.

  Returns:
    projected tree, with the same structure as ``tree``.

  Example:

      >>> import jax.numpy as jnp
      >>> from optax import tree, projections
      >>> data = {"w": jnp.array([2.5, 3.2]), "b": 0.5}
      >>> print(tree.norm(data, ord=1))
      6.2
      >>> new_data = projections.projection_l1_ball(data)
      >>> print(tree.norm(new_data, ord=1))
      1.0000002

  .. versionadded:: 0.2.4
  """
  l1_norm = optax.tree.norm(tree, ord=1)
  return jax.lax.cond(
      l1_norm <= scale,
      lambda tree: tree,
      lambda tree: projection_l1_sphere(tree, scale),
      operand=tree,
  )


def projection_l2_sphere(tree: Any, scale: jax.typing.ArrayLike = 1) -> Any:
  r"""Projection onto the l2 sphere.

  This function solves the following constrained optimization problem,
  where ``x`` is the input tree.

  .. math::

    \underset{y}{\text{argmin}} ~ \|x - y\|_2^2 \quad \textrm{subject to} \quad
    \|y\|_2 = \text{value}

  Args:
    tree: tree to project.
    scale: radius of the sphere.

  Returns:
    projected tree, with the same structure as ``tree``.

  .. versionadded:: 0.2.4
  """
  factor = scale / optax.tree.norm(tree)
  return optax.tree.scale(factor, tree)


def projection_l2_ball(tree: Any, scale: jax.typing.ArrayLike = 1) -> Any:
  r"""Projection onto the l2 ball.

  This function solves the following constrained optimization problem,
  where ``x`` is the input tree.

  .. math::

    \underset{y}{\text{argmin}} ~ \|x - y\|_2^2 \quad \textrm{subject to} \quad
    \|y\|_2 \le \text{scale}

  Args:
    tree: tree to project.
    scale: radius of the ball.

  Returns:
    projected tree, with the same structure as ``tree``.

  .. versionadded:: 0.2.4
  """
  squared_norm = optax.tree.norm(tree, squared=True)
  factor = scale / jnp.sqrt(jnp.maximum(squared_norm, scale**2))
  return optax.tree.scale(factor, tree)


def projection_linf_ball(tree: Any, scale: jax.typing.ArrayLike = 1) -> Any:
  r"""Projection onto the l-infinity ball.

  This function solves the following constrained optimization problem,
  where ``x`` is the input tree.

  .. math::

    \underset{y}{\text{argmin}} ~ \|x - y\|_2^2 \quad \textrm{subject to} \quad
    \|y\|_{\infty} \le \text{scale}

  Args:
    tree: tree to project.
    scale: radius of the ball.

  Returns:
    projected tree, with the same structure as ``tree``.
  """
  # pyrefly: ignore[unsupported-operation]
  lower = optax.tree.full_like(tree, -scale)
  upper = optax.tree.full_like(tree, scale)
  return projection_box(tree, lower=lower, upper=upper)


def projection_vector(x: Any, a: Any) -> Any:
  r"""Projection onto a vector.

  Projects a tree ``x`` onto the vector defined by a tree ``a``:

  .. math::

    \operatorname{proj}_a x = \frac{\langle x, a \rangle}{\langle a, a \rangle}
    a

  Args:
    x: tree to project.
    a: tree onto which to project. Must have the same structure as ``x``.

  Returns:
    tree with the same structure as ``x``.
  """
  scalar = optax.tree.vdot(x, a) / optax.tree.vdot(a, a)
  return optax.tree.scale(scalar, a)


def _project_hyperplane_or_halfspace(
    x: Any, a: Any, b: jax.typing.ArrayLike, *, halfspace: bool
) -> Any:
  """Projects ``x`` onto ``<a, y> = b`` or ``<a, y> <= b``."""
  jax.tree.map(lambda xi, ai: None, x, a)
  x_leaves = jax.tree.leaves(x)
  if not x_leaves:
    return x
  a_leaves = jax.tree.leaves(a)
  out_dtype = jnp.result_type(*x_leaves, *a_leaves, b, 1.0)
  acc_dtype = jnp.promote_types(out_dtype, jnp.float32)
  if halfspace and jnp.issubdtype(acc_dtype, jnp.complexfloating):
    raise ValueError('projection_halfspace does not support complex inputs.')
  real_dtype = jnp.finfo(acc_dtype).dtype

  x_acc = jax.tree.map(lambda leaf: jnp.asarray(leaf, dtype=acc_dtype), x)
  a_acc = jax.tree.map(lambda leaf: jnp.asarray(leaf, dtype=acc_dtype), a)
  b_acc = jnp.asarray(b, dtype=acc_dtype)

  # Rescale (a, b) by a clamped power-of-2 normal multiplier near 1 / ||a||_inf
  # so <a, a> cannot overflow or underflow and XLA never flushes 1 / scale to
  # zero. Stopping gradients through the discrete exponent shift preserves
  # exact derivatives of all orders.
  max_shift = jnp.finfo(real_dtype).maxexp - 4
  one = jnp.ones((), dtype=real_dtype)
  zero = jnp.zeros((), dtype=acc_dtype)

  a_norm = jax.lax.stop_gradient(optax.tree.norm(a_acc, ord='inf'))
  nonzero = a_norm > 0
  safe_a_norm = jnp.where(nonzero & jnp.isfinite(a_norm), a_norm, one)
  _, exp_a = jnp.frexp(safe_a_norm)
  shift_a = jnp.clip(-jax.lax.stop_gradient(exp_a), -max_shift, max_shift)
  scale_a = jnp.ldexp(one, shift_a)

  a_scaled = optax.tree.scale(scale_a, a_acc)
  aa = optax.tree.vdot(a_scaled, a_scaled)

  # Downscale (x, b) by a power of 2 when max_i |x_i * a_scaled_i| or
  # |b * scale_a| approaches finfo.max so b * scale_a - <x, a_scaled> cannot
  # overflow prematurely without underflowing unconstrained leaves.
  b_finite = jnp.isfinite(b_acc)
  safe_b = jnp.where(b_finite, b_acc, jnp.zeros_like(b_acc))
  pre_down = jnp.ldexp(one, -4)
  xa_pre = jax.tree.map(
      lambda xi, ai: (pre_down * jax.lax.stop_gradient(xi))
      * jax.lax.stop_gradient(ai),
      x_acc,
      a_scaled,
  )
  xa_norm = optax.tree.norm(xa_pre, ord='inf')
  b_norm = jax.lax.stop_gradient(optax.tree.norm(safe_b, ord='inf'))
  xa_pos = jnp.isfinite(xa_norm) & (xa_norm > 0)
  _, exp_xa_pre = jnp.frexp(jnp.where(xa_pos, xa_norm, one))
  exp_xa = jnp.where(xa_pos, exp_xa_pre + 4, 0)
  _, exp_b = jnp.frexp(jnp.where(b_norm > 0, b_norm, one))
  headroom = max_shift - 32
  extra_down = jax.lax.stop_gradient(
      jnp.maximum(0, jnp.maximum(exp_xa - headroom, exp_b + shift_a - headroom))
  )
  down_1 = jnp.minimum(extra_down, max_shift)
  down_2 = jnp.minimum(extra_down - down_1, max_shift)
  down_xb_1 = jnp.ldexp(one, -down_1)
  down_xb_2 = jnp.ldexp(one, -down_2)
  up_xb_1 = jnp.ldexp(one, down_1)
  up_xb_2 = jnp.ldexp(one, down_2)

  total_b_shift = shift_a - down_1 - down_2
  b_shift_1 = jnp.clip(total_b_shift, -max_shift, max_shift)
  b_shift_2 = jnp.clip(total_b_shift - b_shift_1, -max_shift, max_shift)
  b_scaled = (safe_b * jnp.ldexp(one, b_shift_1)) * jnp.ldexp(one, b_shift_2)
  x_down = optax.tree.scale(down_xb_2, optax.tree.scale(down_xb_1, x_acc))
  # pyrefly: ignore[unsupported-operation]
  num = jnp.where(b_finite, b_scaled - optax.tree.vdot(x_down, a_scaled), b_acc)

  if halfspace:
    infeasible = num < 0
    safe_num = jnp.where(infeasible, num, zero)
    safe_aa = jnp.where(infeasible, aa, one)
    corr = jnp.where(
        infeasible, ((safe_num / safe_aa) * up_xb_1) * up_xb_2, zero
    )
    scalar = jnp.where(jnp.isnan(num), jnp.full_like(corr, jnp.nan), corr)
  else:
    scalar = ((num / aa) * up_xb_1) * up_xb_2

  out = optax.tree.add_scale(x_acc, scalar, a_scaled)
  return jax.tree.map(lambda leaf: leaf.astype(out_dtype), out)


def projection_hyperplane(x: Any, a: Any, b: jax.typing.ArrayLike) -> Any:
  r"""Projection onto a hyperplane.

  Projects a tree ``x`` onto the hyperplane defined by a tree ``a`` and scalar
  ``b``.

  .. math::

    \operatorname{argmin}_y \|x - y\|_2^2 \quad \text{subject to} \quad
    \langle a, y \rangle = b

  Args:
    x: tree to project.
    a: tree defining hyperplane onto which to project. Must have the same
      structure as ``x``.
    b: scalar defining hyperplane onto which to project.

  Returns:
    tree with the same structure as ``x``.
  """
  return _project_hyperplane_or_halfspace(x, a, b, halfspace=False)


def projection_halfspace(x: Any, a: Any, b: jax.typing.ArrayLike) -> Any:
  r"""Projection onto a halfspace.

  Projects a tree ``x`` onto the halfspace defined by a tree ``a`` and scalar
  ``b``.

  .. math::

    \operatorname{argmin}_y \|x - y\|_2^2 \quad \text{subject to} \quad
    \langle a, y \rangle \leq b

  Args:
    x: tree to project.
    a: tree defining halfspace onto which to project. Must have the same
      structure as ``x``.
    b: scalar defining halfspace onto which to project.

  Returns:
    tree with the same structure as ``x``.
  """
  return _project_hyperplane_or_halfspace(x, a, b, halfspace=True)
