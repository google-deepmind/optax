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
"""Tests for numerical methods in `numerics.py`."""

import functools
import itertools
import re

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from optax._src import numerics
from optax._src import utils

_ALL_ORDS = [None, np.inf, -np.inf, "fro", "nuc", 0, 1, 2, -2, -2, -1.5, 1.5]


def int32_array(i):
  return jnp.array(i, dtype=jnp.int32)


def float32_array(i):
  return jnp.array(i, dtype=jnp.float32)


def _np_array(dtype):
  return functools.partial(np.asarray, dtype=dtype)


def _jnp_array(dtype):
  return functools.partial(jnp.asarray, dtype=dtype)


def _invalid_ord_axis_inputs(ord_axis_keepdims):
  ord_, axis = ord_axis_keepdims[0], ord_axis_keepdims[1]
  return any((
      (ord_ == 0 and axis is None),
      (isinstance(ord_, float) and axis is None),
      (isinstance(ord_, str) and axis is not None),
  ))


class NumericsTest(parameterized.TestCase):

  @parameterized.parameters(*(
      "bfloat16",
      "float16",
      "float32",
      "float64",
      "int8",
      "int16",
      "int32",
      "int64",
      "uint8",
      "uint16",
      "uint32",
      "uint64",
  ))
  def test_safe_increment(self, dtype):
    """Tests that safe_increment works for all dtypes."""
    if dtype in ["float64", "int64", "uint64"]:
      jax.config.update("jax_enable_x64", True)
    dtype = jnp.dtype(dtype)
    inc_fn = jax.jit(numerics.safe_increment)

    with self.subTest("Increments correctly"):
      base = jnp.asarray(3, dtype=dtype)
      incremented = inc_fn(base)
      expected = jnp.asarray(4, dtype=dtype)
      np.testing.assert_array_equal(incremented, expected)

    with self.subTest("Avoids overflow"):
      if jnp.issubdtype(dtype, jnp.integer):
        max_val = jnp.iinfo(dtype).max
      elif jnp.issubdtype(dtype, jnp.floating):
        max_val = jnp.finfo(dtype).max
      else:
        raise ValueError(f"Unsupported dtype: {dtype}")
      base = jnp.asarray(max_val, dtype=dtype)
      incremented = inc_fn(base)
      np.testing.assert_array_equal(incremented, base)
    if dtype in ["float64", "int64", "uint64"]:
      jax.config.update("jax_enable_x64", False)

  @parameterized.product(
      str_dtype=[
          "bool",
          "complex64",
      ]
  )
  def test_safe_increment_exceptions(self, str_dtype):
    """Tests that safe_increment raises exceptions for invalid dtypes."""
    dtype = jnp.dtype(str_dtype)
    self.assertRaises(
        ValueError, numerics.safe_increment, jnp.asarray(1, dtype=dtype)
    )

  @parameterized.parameters(
      itertools.filterfalse(
          _invalid_ord_axis_inputs,
          itertools.product(_ALL_ORDS, [None, 0, 1], [False, True]),
      )
  )
  def test_safe_norm(self, ord, axis, keepdims):  # pylint: disable=redefined-builtin
    dnorm_dx = jax.jit(
        jax.jacfwd(
            functools.partial(
                numerics.safe_norm, ord=ord, axis=axis, keepdims=keepdims
            ),
            argnums=0,
        )
    )
    # Test gradient is 0. in 0. when zero min norm is used.
    g = dnorm_dx(float32_array(jnp.zeros((3, 4))), float32_array(0.0))
    np.testing.assert_array_equal(g, jnp.zeros_like(g))
    # Test gradient is 0. in 0. when non zero min norm is used.
    g = dnorm_dx(float32_array(jnp.zeros((3, 4))), float32_array(3.0))
    np.testing.assert_array_equal(g, jnp.zeros_like(g))

  @parameterized.named_parameters(
      ("square", (2, 2), 1, False),
      ("rectangular", (2, 3), -1, False),
      ("matrix", (2, 1, 3), (-2, -1), False),
      ("keepdims", (2, 3), 1, True),
  )
  def test_safe_norm_per_example(self, shape, axis, keepdims):
    x = jnp.zeros(np.prod(shape)).at[:2].set(jnp.array([3.0, 4.0]))
    x = x.reshape(shape)
    norms = jnp.linalg.norm(x, axis=axis, keepdims=keepdims)
    limits = jnp.array([1.0, 6.0]).reshape(norms.shape)
    norm = jax.jit(
        functools.partial(numerics.safe_norm, axis=axis, keepdims=keepdims)
    )
    np.testing.assert_allclose(norm(x, limits), jnp.maximum(norms, limits))
    grad = jax.grad(lambda v: norm(v, limits).sum())(x)
    np.testing.assert_allclose(grad, x / 5)

  def test_safe_norm_broadcasts_one_vector_to_multiple_bounds(self):
    x = jnp.array([3.0, 4.0])
    limits = jnp.array([1.0, 5.0, 6.0])
    np.testing.assert_allclose(
        numerics.safe_norm(x, limits), jnp.array([5.0, 5.0, 6.0])
    )

  def test_safe_rms(self):
    drms_dx = jax.jit(jax.grad(numerics.safe_root_mean_squares))
    # Test gradient is 0. in 0. when zero min rms is used.
    g = drms_dx(float32_array(0.0), float32_array(0.0))
    np.testing.assert_array_equal(g, jnp.zeros_like(g))
    # Test gradient is 0. in 0. when non zero min rms is used.
    g = drms_dx(float32_array(0.0), float32_array(3.0))
    np.testing.assert_array_equal(g, jnp.zeros_like(g))

  @parameterized.product(
      sq_fn=[lambda x: x**2, lambda x: x * x, jnp.square],
      x=[
          3,
          3.0,
          np.array([4, 5.2]),
          1j,
          3.0 + 1j,
          np.array([4 + 1j, 5.2 + 1j]),
      ],
  )
  def test_abs_sqr_hlo_equivalence(self, sq_fn, x):
    # Tests that JAX generates the same HLO from `numerics.abs_sq`,
    # `jnp.square(x)`, `x * x`,  and `x**2` if they are real
    # Check that it does not generate the same hlo if they are complex.

    def _get_hlo_repr(f, x):
      hlo_string = jax.jit(f).lower(x).compiler_ir(dialect="hlo").as_hlo_text()
      hlo_string = re.search(r"ENTRY.*", hlo_string, re.DOTALL)
      if hlo_string:
        hlo_string = hlo_string.group()
      else:
        raise ValueError(f"No ENTRY found in HLO string: {hlo_string}")
      hlo_string = re.sub("ENTRY.*?{", "ENTRY XXXX", hlo_string)
      hlo_string = re.sub("HloModule.*?\n", "", hlo_string)
      hlo_string = re.sub("ROOT.*?=", "ROOT result.2 =", hlo_string)
      return hlo_string

    if jnp.issubdtype(jnp.asarray(x).dtype, jnp.complexfloating):
      self.assertNotEqual(
          _get_hlo_repr(sq_fn, x),
          _get_hlo_repr(numerics.abs_sq, x),
      )
    else:
      self.assertEqual(
          _get_hlo_repr(sq_fn, x),
          _get_hlo_repr(numerics.abs_sq, x),
      )

  # Subnormal eps values are built on the host since some backends flush
  # subnormal device arrays to zero.
  @parameterized.named_parameters(
      ("python_float_float16", float, 1e-8, jnp.float16),
      ("np_float16_float16", np.float16, 3e-5, jnp.float16),
      ("python_float_bfloat16", float, 1e-39, jnp.bfloat16),
      ("np_bfloat16_bfloat16", _np_array(jnp.bfloat16), 1e-39, jnp.bfloat16),
      ("python_float_float32", float, 1e-39, jnp.float32),
      ("np_float32_float32", np.float32, 1e-39, jnp.float32),
      ("python_float_complex64", float, 1e-39, jnp.complex64),
  )
  def test_maybe_static_check_eps_raises_on_underflow(
      self, eps_type, eps, dtype
  ):
    with self.assertRaisesRegex(ValueError, "smallest normal"):
      numerics.maybe_static_check_eps(
          eps_type(eps), {"a": jnp.zeros(3, dtype)}
      )

  @parameterized.named_parameters(
      ("python_float", float),
      ("np_float64", np.float64),
  )
  def test_maybe_static_check_eps_raises_on_float64_underflow(self, eps_type):
    with utils.x64_precision():
      with self.assertRaisesRegex(ValueError, "smallest normal"):
        numerics.maybe_static_check_eps(
            eps_type(1e-310), {"a": jnp.zeros(3, jnp.float64)}
        )

  @parameterized.named_parameters(
      ("python_float_zero", float, 0.0, jnp.float16),
      ("jnp_float16_zero", _jnp_array(jnp.float16), 0.0, jnp.float16),
      ("python_float_normal_float16", float, 1e-4, jnp.float16),
      ("jnp_float16_normal_float16", _jnp_array(jnp.float16), 1e-4,
       jnp.float16),
      ("python_float_float32", float, 1e-8, jnp.float32),
      ("np_float32_promotes_float16", np.float32, 1e-8, jnp.float16),
      ("jnp_float32_promotes_float16", _jnp_array(jnp.float32), 1e-8,
       jnp.float16),
      ("jnp_bfloat16_promotes_to_float32", _jnp_array(jnp.bfloat16), 1e-8,
       jnp.float32),
  )
  def test_maybe_static_check_eps_accepts(self, eps_type, eps, dtype):
    numerics.maybe_static_check_eps(eps_type(eps), {"a": jnp.zeros(3, dtype)})

  def test_maybe_static_check_eps_skips_traced_eps(self):
    jax.jit(
        lambda eps: numerics.maybe_static_check_eps(
            eps, jnp.zeros(3, jnp.float16)
        )
    )(1e-8)


if __name__ == "__main__":
  absltest.main()
