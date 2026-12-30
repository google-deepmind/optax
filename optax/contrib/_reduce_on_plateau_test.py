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
"""Tests for the Reduce on Plateau method in `reduce_on_plateau.py`."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from optax import schedules
from optax._src import test_utils
from optax.contrib import _reduce_on_plateau


class ReduceLROnPlateauTest(parameterized.TestCase):
  """Test for reduce_on_plateau scheduler."""

  def setUp(self):
    super().setUp()
    self.patience = 5
    self.cooldown = 5
    self.transform = _reduce_on_plateau.reduce_on_plateau(
        factor=0.1,
        patience=self.patience,
        rtol=1e-4,
        atol=0.0,
        cooldown=self.cooldown,
        accumulation_size=1,
        min_scale=0.01,
    )
    self.updates = {'params': jnp.array(1.0)}  # dummy updates

  def tearDown(self):
    super().tearDown()
    jax.config.update('jax_enable_x64', False)

  @parameterized.parameters(False, True)
  def test_learning_rate_reduced_after_cooldown_period_is_over(
      self, enable_x64
  ):
    """Test that learning rate is reduced after cooldown."""

    # Enable float64 if requested
    jax.config.update('jax_enable_x64', enable_x64)

    # Initialize the state
    state = self.transform.init(self.updates['params'])

    # Wait until patience runs out
    updates = self.updates
    for _ in range(self.patience + 1):
      updates, state = self.transform.update(
          updates=self.updates, state=state, value=jnp.asarray(1.0, dtype=float)
      )

    # Check that learning rate is reduced
    scale, best_value, plateau_count, cooldown_count, *_ = state
    test_utils.assert_trees_all_close(scale, 0.1)
    test_utils.assert_trees_all_close(best_value, 1.0)
    test_utils.assert_trees_all_close(plateau_count, 0)
    test_utils.assert_trees_all_close(cooldown_count, self.cooldown)
    test_utils.assert_trees_all_close(updates, {'params': jnp.array(0.1)})

    # One more step
    _, state = self.transform.update(
        updates=updates, state=state, value=jnp.asarray(1.0, dtype=float)
    )

    # Check that cooldown_count is decremented
    scale, best_value, plateau_count, cooldown_count, *_ = state
    test_utils.assert_trees_all_close(scale, 0.1)
    test_utils.assert_trees_all_close(best_value, 1.0)
    test_utils.assert_trees_all_close(plateau_count, 0)
    test_utils.assert_trees_all_close(cooldown_count, self.cooldown - 1)

  @parameterized.parameters(False, True)
  def test_learning_rate_is_not_reduced(self, enable_x64):
    """Test that plateau_count resets after a new best_value is found."""

    # Enable float64 if requested
    jax.config.update('jax_enable_x64', enable_x64)

    # State with positive plateau_count
    state = _reduce_on_plateau.ReduceLROnPlateauState(
        best_value=jnp.array(1.0),
        plateau_count=jnp.array(3, dtype=jnp.int32),
        scale=jnp.array(0.1),
        cooldown_count=jnp.array(0, dtype=jnp.int32),
        count=jnp.array(0, dtype=jnp.int32),
        avg_value=jnp.array(0.0),
    )

    # Update with better value
    _, new_state = self.transform.update(
        updates=self.updates, state=state, value=jnp.asarray(0.1, float)
    )

    # Check that plateau_count resets
    scale, best_value, plateau_count, *_ = new_state
    test_utils.assert_trees_all_close(plateau_count, 0)
    test_utils.assert_trees_all_close(scale, 0.1)
    test_utils.assert_trees_all_close(best_value, 0.1)

  @parameterized.parameters(False, True)
  def test_learning_rate_not_reduced_during_cooldown(self, enable_x64):
    """Test that learning rate is not reduced during cooldown."""

    # Enable float64 if requested
    jax.config.update('jax_enable_x64', enable_x64)

    # State with positive cooldown_count
    state = _reduce_on_plateau.ReduceLROnPlateauState(
        best_value=jnp.array(1.0),
        plateau_count=jnp.array(0, dtype=jnp.int32),
        scale=jnp.array(0.1),
        cooldown_count=jnp.array(3, dtype=jnp.int32),
        count=jnp.array(0, dtype=jnp.int32),
        avg_value=jnp.array(0.0),
    )

    # Update with worse value
    _, new_state = self.transform.update(
        updates=self.updates, state=state, value=jnp.asarray(2.0, dtype=float)
    )

    # Check that learning rate is not reduced and
    # plateau_count is not incremented
    scale, best_value, plateau_count, cooldown_count, *_ = new_state
    test_utils.assert_trees_all_close(scale, 0.1)
    test_utils.assert_trees_all_close(best_value, 1.0)
    test_utils.assert_trees_all_close(plateau_count, 0)
    test_utils.assert_trees_all_close(cooldown_count, 2)

  @parameterized.parameters(False, True)
  def test_learning_rate_not_reduced_after_end_scale_is_reached(
      self, enable_x64
  ):
    """Test that learning rate is not reduced if min_scale has been reached."""

    # Enable float64 if requested
    jax.config.update('jax_enable_x64', enable_x64)

    # State with scale == min_scale
    state = _reduce_on_plateau.ReduceLROnPlateauState(
        best_value=jnp.array(1.0),
        plateau_count=jnp.array(0, dtype=jnp.int32),
        scale=jnp.array(0.01),
        cooldown_count=jnp.array(0, dtype=jnp.int32),
        count=jnp.array(0, dtype=jnp.int32),
        avg_value=jnp.array(0.0),
    )

    # Wait until patience runs out
    updates = self.updates
    for _ in range(self.patience + 1):
      updates, state = self.transform.update(
          updates=self.updates,
          state=state,
          value=0.1,
      )

    # Check that learning rate is not reduced
    scale, best_value, plateau_count, cooldown_count, *_ = state
    test_utils.assert_trees_all_close(scale, 0.01)
    test_utils.assert_trees_all_close(best_value, 0.1)
    test_utils.assert_trees_all_close(plateau_count, 0)
    test_utils.assert_trees_all_close(cooldown_count, self.cooldown)
    test_utils.assert_trees_all_close(updates, {'params': jnp.array(0.01)})

  def test_learning_rate_reduced_with_zero_patience(self):
    """Test that learning rate is reduced on the first plateau if patience=0."""

    # Transform with zero patience
    transform = _reduce_on_plateau.reduce_on_plateau(
        factor=0.1,
        patience=0,
        rtol=1e-4,
        atol=0.0,
        cooldown=self.cooldown,
        accumulation_size=1,
        min_scale=0.01,
    )

    # Initialize the state
    state = transform.init(self.updates['params'])

    # Test with improving metric
    updates = self.updates
    for value in [5.0, 4.0, 3.0]:
      updates, state = transform.update(
          updates=self.updates,
          state=state,
          value=jnp.asarray(value, dtype=float),
      )

    # Check that learning rate is not reduced
    scale, best_value, plateau_count, cooldown_count, *_ = state
    test_utils.assert_trees_all_close(scale, 1.0)
    test_utils.assert_trees_all_close(best_value, 3.0)
    test_utils.assert_trees_all_close(plateau_count, 0)
    test_utils.assert_trees_all_close(cooldown_count, 0)
    test_utils.assert_trees_all_close(updates, {'params': jnp.array(1.0)})

    # One non-improving step
    updates, state = transform.update(
        updates=self.updates, state=state, value=jnp.asarray(3.0, dtype=float)
    )

    # Check that learning rate is reduced and cooldown starts
    scale, best_value, plateau_count, cooldown_count, *_ = state
    test_utils.assert_trees_all_close(scale, 0.1)
    test_utils.assert_trees_all_close(best_value, 3.0)
    test_utils.assert_trees_all_close(plateau_count, 0)
    test_utils.assert_trees_all_close(cooldown_count, self.cooldown)
    test_utils.assert_trees_all_close(updates, {'params': jnp.array(0.1)})

  def test_learning_rate_reduces_on_every_plateau_zero_patience_no_cooldown(
      self,
  ):
    """Test that each non-improving step reduces the scale if patience=0."""

    # Transform with zero patience and no cooldown
    transform = _reduce_on_plateau.reduce_on_plateau(
        factor=0.5,
        patience=0,
        rtol=1e-4,
        atol=0.0,
        cooldown=0,
        accumulation_size=1,
        min_scale=0.0,
    )

    # Initialize the state
    state = transform.init(self.updates['params'])

    # Improving, constant and worsening metric
    metric = [5.0, 4.0, 4.0, 3.0, 3.0, 6.0, 7.0]
    expected_scale = [1.0, 1.0, 0.5, 0.5, 0.25, 0.125, 0.0625]
    for value, expected in zip(metric, expected_scale):
      _, state = transform.update(
          updates=self.updates,
          state=state,
          value=jnp.asarray(value, dtype=float),
      )
      scale, best_value, plateau_count, cooldown_count, *_ = state
      test_utils.assert_trees_all_close(scale, expected)
      test_utils.assert_trees_all_close(plateau_count, 0)
      test_utils.assert_trees_all_close(cooldown_count, 0)

    # Check that the best value was tracked across the stream
    test_utils.assert_trees_all_close(best_value, 3.0)

  @parameterized.product(
      enable_x64=[False, True],
      dtype=[jnp.bfloat16, jnp.float16, jnp.float32],
  )
  def test_traced_hyperparameters(self, enable_x64, dtype):
    """Test traced factor, rtol, atol, and min_scale under jax.jit."""
    jax.config.update('jax_enable_x64', enable_x64)
    updates = {'params': jnp.array(1.0, dtype=dtype)}

    @jax.jit
    def run_steps(factor, rtol, atol, min_scale):
      transform = _reduce_on_plateau.reduce_on_plateau(
          factor=factor,
          patience=1,
          rtol=rtol,
          atol=atol,
          cooldown=1,
          accumulation_size=1,
          min_scale=min_scale,
      )
      state = transform.init(updates)
      _, state = transform.update(updates, state, value=jnp.asarray(1.0))
      out_updates, state = transform.update(
          updates, state, value=jnp.asarray(1.0)
      )
      _, cooldown_state = transform.update(
          updates, state, value=jnp.asarray(1.0)
      )
      return out_updates, state, cooldown_state

    out_updates, state, cooldown_state = run_steps(
        jnp.asarray(0.5),
        jnp.asarray(1e-3),
        jnp.asarray(0.0),
        jnp.asarray(0.1),
    )
    self.assertEqual(state.scale.dtype, dtype)
    self.assertEqual(cooldown_state.scale.dtype, dtype)
    self.assertEqual(out_updates['params'].dtype, dtype)
    test_utils.assert_trees_all_close(
        state.scale, jnp.asarray(0.5, dtype=dtype), atol=1e-2
    )
    test_utils.assert_trees_all_close(state.cooldown_count, 1)
    test_utils.assert_trees_all_close(cooldown_state.cooldown_count, 0)

  @parameterized.parameters(jnp.bfloat16, jnp.float32)
  def test_inject_hyperparams_under_jit(self, dtype):
    """Test reduce_on_plateau with inject_hyperparams under jax.jit."""
    updates = {'params': jnp.array(1.0, dtype=dtype)}
    transform = schedules.inject_hyperparams(
        _reduce_on_plateau.reduce_on_plateau
    )(
        factor=0.5,
        patience=1,
        rtol=1e-4,
        atol=0.0,
        cooldown=1,
        accumulation_size=1,
        min_scale=0.1,
    )
    init_fn = jax.jit(transform.init)
    update_fn = jax.jit(transform.update)

    state = init_fn(updates)
    _, state = update_fn(updates, state, value=jnp.asarray(1.0))
    out_updates, state = update_fn(updates, state, value=jnp.asarray(1.0))
    self.assertEqual(state.inner_state.scale.dtype, dtype)
    self.assertEqual(out_updates['params'].dtype, dtype)
    test_utils.assert_trees_all_close(
        state.inner_state.scale, jnp.asarray(0.5, dtype=dtype), atol=1e-2
    )

  def test_grad_and_vmap_over_factor(self):
    """Test differentiating and vmapping through factor."""
    updates = {'params': jnp.ones((2,), dtype=jnp.float32)}

    def scale_after_plateau(factor):
      transform = _reduce_on_plateau.reduce_on_plateau(
          factor=factor, patience=0, rtol=1e-4, atol=0.0
      )
      state = transform.init(updates)
      _, state = transform.update(updates, state, value=jnp.asarray(2.0))
      out_updates, state = transform.update(
          updates, state, value=jnp.asarray(2.0)
      )
      return jnp.sum(out_updates['params']), state.scale

    grad_factor = jax.grad(lambda f: scale_after_plateau(f)[0])(
        jnp.asarray(0.5)
    )
    test_utils.assert_trees_all_close(grad_factor, 2.0)

    factors = jnp.asarray([0.1, 0.5, 0.8])
    _, scales = jax.vmap(scale_after_plateau)(factors)
    test_utils.assert_trees_all_close(scales, factors)

  def test_concrete_validation_still_runs_with_other_traced_args(self):
    """Test concrete invalid args raise ValueError alongside traced args."""

    @jax.jit
    def bad_factor(rtol):
      return _reduce_on_plateau.reduce_on_plateau(factor=1.0, rtol=rtol)

    @jax.jit
    def bad_rtol(factor):
      return _reduce_on_plateau.reduce_on_plateau(factor=factor, rtol=-0.1)

    @jax.jit
    def bad_atol(factor):
      return _reduce_on_plateau.reduce_on_plateau(factor=factor, atol=-0.1)

    @jax.jit
    def bad_rtol_upper(factor):
      return _reduce_on_plateau.reduce_on_plateau(factor=factor, rtol=1.5)

    @jax.jit
    def both_zero_tols(factor):
      return _reduce_on_plateau.reduce_on_plateau(
          factor=factor, rtol=0.0, atol=0.0
      )

    with self.assertRaisesRegex(ValueError, 'Factor must be in the range'):
      bad_factor(jnp.asarray(1e-3))
    with self.assertRaisesRegex(ValueError, 'non-negative'):
      bad_rtol(jnp.asarray(0.5))
    with self.assertRaisesRegex(ValueError, 'non-negative'):
      bad_atol(jnp.asarray(0.5))
    with self.assertRaisesRegex(ValueError, 'less than or equal to 1.0'):
      bad_rtol_upper(jnp.asarray(0.5))
    with self.assertRaisesRegex(ValueError, 'At least one of rtol or atol'):
      both_zero_tols(jnp.asarray(0.5))


if __name__ == '__main__':
  absltest.main()
