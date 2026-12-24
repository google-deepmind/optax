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

  @parameterized.parameters(False, True)
  def test_negative_metric_values(self, enable_x64):
    """Test relative threshold and plateau detection for negative metrics."""
    jax.config.update('jax_enable_x64', enable_x64)
    transform = _reduce_on_plateau.reduce_on_plateau(
        factor=0.5,
        patience=2,
        rtol=0.1,
        atol=0.0,
        cooldown=0,
        accumulation_size=1,
        min_scale=0.0,
    )
    update_fn = jax.jit(transform.update)
    state = transform.init(self.updates['params'])

    # First finite negative metric establishes best_value = -10.0.
    _, state = update_fn(
        updates=self.updates, state=state, value=jnp.asarray(-10.0, dtype=float)
    )
    scale, best_value, plateau_count, *_ = state
    test_utils.assert_trees_all_close(best_value, -10.0)
    test_utils.assert_trees_all_close(plateau_count, 0)
    test_utils.assert_trees_all_close(scale, 1.0)

    # Worsening (-9.5), constant (-10.0), and insufficient improvement (-10.5)
    # do not beat the threshold -10.0 - 0.1 * 10.0 = -11.0.
    _, state = update_fn(
        updates=self.updates, state=state, value=jnp.asarray(-9.5, dtype=float)
    )
    scale, best_value, plateau_count, *_ = state
    test_utils.assert_trees_all_close(best_value, -10.0)
    test_utils.assert_trees_all_close(plateau_count, 1)
    test_utils.assert_trees_all_close(scale, 1.0)

    # Second non-improving step hits patience=2 and reduces scale.
    _, state = update_fn(
        updates=self.updates, state=state, value=jnp.asarray(-10.5, dtype=float)
    )
    scale, best_value, plateau_count, *_ = state
    test_utils.assert_trees_all_close(best_value, -10.0)
    test_utils.assert_trees_all_close(plateau_count, 0)
    test_utils.assert_trees_all_close(scale, 0.5)

    # Constant value also increments plateau_count.
    _, state = update_fn(
        updates=self.updates, state=state, value=jnp.asarray(-10.0, dtype=float)
    )
    scale, best_value, plateau_count, *_ = state
    test_utils.assert_trees_all_close(best_value, -10.0)
    test_utils.assert_trees_all_close(plateau_count, 1)
    test_utils.assert_trees_all_close(scale, 0.5)

    # Sufficient improvement (< -11.0) updates best_value and resets count.
    _, state = update_fn(
        updates=self.updates, state=state, value=jnp.asarray(-11.5, dtype=float)
    )
    scale, best_value, plateau_count, *_ = state
    test_utils.assert_trees_all_close(best_value, -11.5)
    test_utils.assert_trees_all_close(plateau_count, 0)
    test_utils.assert_trees_all_close(scale, 0.5)

  def test_rtol_one_improves_on_initial_inf(self):
    """Test that rtol=1.0 accepts the first finite metric over initial +inf."""
    transform = _reduce_on_plateau.reduce_on_plateau(
        factor=0.5,
        patience=1,
        rtol=1.0,
        atol=0.0,
        cooldown=0,
        accumulation_size=1,
        min_scale=0.0,
    )
    state = transform.init(self.updates['params'])

    # First finite metric must improve over initial best_value=+inf.
    _, state = transform.update(
        updates=self.updates, state=state, value=jnp.asarray(5.0, dtype=float)
    )
    scale, best_value, plateau_count, *_ = state
    test_utils.assert_trees_all_close(best_value, 5.0)
    test_utils.assert_trees_all_close(plateau_count, 0)
    test_utils.assert_trees_all_close(scale, 1.0)

    # With best_value=5.0 and rtol=1.0, threshold is 5.0 - 1.0 * 5.0 = 0.0.
    _, state = transform.update(
        updates=self.updates, state=state, value=jnp.asarray(1.0, dtype=float)
    )
    scale, best_value, *_ = state
    test_utils.assert_trees_all_close(best_value, 5.0)
    test_utils.assert_trees_all_close(scale, 0.5)

    # A value strictly below 0.0 improves upon best_value=5.0.
    _, state = transform.update(
        updates=self.updates, state=state, value=jnp.asarray(-0.1, dtype=float)
    )
    scale, best_value, plateau_count, *_ = state
    test_utils.assert_trees_all_close(best_value, -0.1)
    test_utils.assert_trees_all_close(plateau_count, 0)
    test_utils.assert_trees_all_close(scale, 0.5)

  def test_float16_high_rtol_positive_metric(self):
    """Test float16 positive metrics when rtol rounds to 1 in float16."""
    transform = _reduce_on_plateau.reduce_on_plateau(
        factor=0.5,
        patience=1,
        rtol=0.9999,
        atol=0.0,
        cooldown=0,
        accumulation_size=1,
        min_scale=0.0,
    )
    one = jnp.array(1.0, dtype=jnp.float16)
    state = transform.init(one)
    update_fn = jax.jit(transform.update)

    _, state = update_fn(
        updates=one, state=state, value=jnp.array(1.0, dtype=jnp.float16)
    )
    _, state = update_fn(
        updates=one, state=state, value=jnp.array(0.0, dtype=jnp.float16)
    )
    scale, best_value, plateau_count, *_ = state
    test_utils.assert_trees_all_close(best_value, jnp.array(0.0, jnp.float16))
    test_utils.assert_trees_all_close(plateau_count, 0)
    test_utils.assert_trees_all_close(scale, jnp.array(1.0, jnp.float16))


if __name__ == '__main__':
  absltest.main()
