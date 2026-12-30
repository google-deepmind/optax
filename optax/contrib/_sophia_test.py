# Copyright 2023 DeepMind Technologies Limited. All Rights Reserved.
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
"""Tests for the Sophia optimizer in `_sophia.py`."""

import contextlib
import io

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from optax._src import test_utils
from optax.contrib import _sophia
from optax.schedules import _inject


class SophiaTest(parameterized.TestCase):

  def test_hessian_diagonal_used_on_step_zero_and_update_interval(self):
    params = jnp.array([1.0, 2.0], dtype=jnp.float32)
    obj_100 = lambda p: 0.5 * jnp.sum(100.0 * p**2)
    obj_400 = lambda p: 0.5 * jnp.sum(400.0 * p**2)
    grads = jax.grad(obj_100)(params)  # [100.0, 200.0]

    tx = _sophia.scale_by_sophia(
        b1=0.0,
        b2=0.0,
        eps=1e-8,
        gamma=1.0,
        clip_threshold=10.0,
        update_interval=2,
    )
    state = tx.init(params)

    # Step 0 (count=0): fresh nu=[100, 100] must be used immediately.
    updates0, state = jax.jit(
        lambda g, s, p: tx.update(g, s, p, obj_fn=obj_100)
    )(grads, state, params)
    test_utils.assert_trees_all_close(
        updates0, jnp.array([1.0, 2.0]), rtol=1e-5, atol=1e-5
    )

    # Step 1 (count=1): Hessian is not recomputed; previous nu=[100, 100] used.
    updates1, state = jax.jit(
        lambda g, s, p: tx.update(g, s, p, obj_fn=obj_400)
    )(grads, state, params)
    test_utils.assert_trees_all_close(
        updates1, jnp.array([1.0, 2.0]), rtol=1e-5, atol=1e-5
    )

    # Step 2 (count=2 == update_interval): fresh nu=[400, 400] used immediately.
    updates2, state = jax.jit(
        lambda g, s, p: tx.update(g, s, p, obj_fn=obj_400)
    )(grads, state, params)
    test_utils.assert_trees_all_close(
        updates2, jnp.array([0.25, 0.5]), rtol=1e-5, atol=1e-5
    )

  @parameterized.parameters(0, 2)
  def test_verbose_print_win_rate_every_n_steps(self, print_every):
    params = jnp.array([1.0, 2.0], dtype=jnp.float32)
    obj_fn = lambda p: 0.5 * jnp.sum(100.0 * p**2)
    grads = jax.grad(obj_fn)(params)

    tx = _sophia.scale_by_sophia(
        verbose=True, print_win_rate_every_n_steps=print_every
    )
    state = tx.init(params)
    step = jax.jit(lambda g, s, p: tx.update(g, s, p, obj_fn=obj_fn))

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      for _ in range(4):
        _, state = step(grads, state, params)
      jax.effects_barrier()

    lines = [l for l in buf.getvalue().splitlines() if l.strip()]
    expected_prints = 0 if print_every == 0 else 2
    self.assertLen(lines, expected_prints)

  def test_verbose_zero_with_inject_hyperparams(self):
    params = jnp.array([1.0, 2.0], dtype=jnp.float32)
    obj_fn = lambda p: 0.5 * jnp.sum(100.0 * p**2)
    grads = jax.grad(obj_fn)(params)

    opt = _inject.inject_hyperparams(
        _sophia.sophia, static_args=('verbose', 'hessian_diagonal_fn')
    )(
        learning_rate=1e-2,
        verbose=True,
        print_win_rate_every_n_steps=0,
    )
    state = jax.jit(opt.init)(params)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      _, _ = jax.jit(lambda g, s, p: opt.update(g, s, p, obj_fn=obj_fn))(
          grads, state, params
      )
      jax.effects_barrier()
    self.assertEqual(buf.getvalue(), '')


if __name__ == '__main__':
  absltest.main()
