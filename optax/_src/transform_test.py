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


"""Tests of gradient transformations."""

import functools

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from optax._src import alias
from optax._src import combine
from optax._src import test_utils
from optax._src import transform
from optax._src import update
import optax.tree

STEPS = 50
LR = 1e-2


class TransformTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.init_params = (jnp.array([1.0, 2.0]), jnp.array([3.0, 4.0]))
    self.per_step_updates = (jnp.array([500.0, 5.0]), jnp.array([300.0, 3.0]))

  @parameterized.named_parameters([
      ('adadelta', transform.scale_by_adadelta),
      ('adam', transform.scale_by_adam),
      ('adamax', transform.scale_by_adamax),
      ('adan', transform.scale_by_adan),
      ('lion', transform.scale_by_lion),
      ('polyak', transform.scale_by_polyak),
      ('rmsprop', transform.scale_by_rms),
      ('stddev', transform.scale_by_stddev),
      ('trust_ratio', transform.scale_by_trust_ratio),
      ('param_block_norm', transform.scale_by_param_block_norm),
      ('param_block_rms', transform.scale_by_param_block_rms),
      ('distance_over_gradients', transform.scale_by_distance_over_gradients),
      ('normalize_by_update_norm', transform.normalize_by_update_norm),
  ])
  def test_scalers(self, scaler_constr):
    params = self.init_params

    scaler = scaler_constr()
    init_fn = jax.jit(scaler.init)
    transform_fn = jax.jit(scaler.update)

    state = init_fn(params)
    test_utils.assert_tree_all_finite(state)

    if scaler_constr.__name__ == 'scale_by_polyak':
      extra_args = {'value': jnp.array(0.0)}
    else:
      extra_args = {}
    updates, state = transform_fn(
        self.per_step_updates, state, params, **extra_args
    )
    test_utils.assert_tree_all_finite((params, updates, state))
    test_utils.assert_trees_all_equal_shapes(params, updates)

  def test_apply_every(self):
    # The frequency of the application of sgd
    k = 4
    zero_update = (jnp.array([0.0, 0.0]), jnp.array([0.0, 0.0]))

    # optax sgd
    optax_sgd_params = self.init_params
    sgd = alias.sgd(LR, 0.0)
    state_sgd = sgd.init(optax_sgd_params)

    # optax sgd plus apply every
    optax_sgd_apply_every_params = self.init_params
    sgd_apply_every = combine.chain(
        transform.apply_every(k=k),
        transform.trace(decay=0, nesterov=False),
        transform.scale(-LR),
    )
    state_sgd_apply_every = sgd_apply_every.init(optax_sgd_apply_every_params)
    transform_fn = jax.jit(sgd_apply_every.update)

    for i in range(STEPS):
      # Apply a step of sgd
      updates_sgd, state_sgd = sgd.update(self.per_step_updates, state_sgd)
      optax_sgd_params = update.apply_updates(optax_sgd_params, updates_sgd)

      # Apply a step of sgd_apply_every
      updates_sgd_apply_every, state_sgd_apply_every = transform_fn(
          self.per_step_updates, state_sgd_apply_every
      )
      optax_sgd_apply_every_params = update.apply_updates(
          optax_sgd_apply_every_params, updates_sgd_apply_every
      )

      # Every k steps, check equivalence.
      if i % k == k - 1:
        test_utils.assert_trees_all_close(
            optax_sgd_apply_every_params, optax_sgd_params, atol=1e-6, rtol=1e-5
        )
      # Otherwise, check update is zero.
      else:
        test_utils.assert_trees_all_close(
            updates_sgd_apply_every, zero_update, atol=0.0, rtol=0.0
        )

  def test_scale(self):
    updates = self.per_step_updates
    for i in range(1, STEPS + 1):
      factor = 0.1**i
      rescaler = transform.scale(factor)
      # Apply rescaling.
      scaled_updates, _ = rescaler.update(updates, {})

      # Manually scale updates.
      manual_updates = jax.tree.map(lambda t: t * factor, updates)  # pylint:disable=cell-var-from-loop  # noqa: B023

      # Check the rescaled updates match.
      test_utils.assert_trees_all_close(scaled_updates, manual_updates)

  @parameterized.named_parameters([
      ('1d', [1.0, 2.0], [1.0, 2.0]),
      ('2d', [[1.0, 2.0], [3.0, 4.0]], [[-0.5, 0.5], [-0.5, 0.5]]),
      (
          '3d',
          [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]],
          [[[-1.5, -0.5], [0.5, 1.5]], [[-1.5, -0.5], [0.5, 1.5]]],
      ),
  ])
  def test_centralize(self, inputs, outputs):
    inputs = jnp.asarray(inputs)
    outputs = jnp.asarray(outputs)
    centralizer = transform.centralize()
    centralized_inputs, _ = centralizer.update(inputs, {})
    test_utils.assert_trees_all_close(centralized_inputs, outputs)

  def test_scale_by_optimistic_gradient(self):
    opt = transform.scale_by_optimistic_gradient()

    state = opt.init(jnp.asarray(10.0))

    grad_0 = jnp.asarray(2.0)
    opt_grad_0, state = opt.update(grad_0, state)

    grad_1 = jnp.asarray(3.0)
    opt_grad_1, state = opt.update(grad_1, state)

    grad_2 = jnp.asarray(4.0)
    opt_grad_2, _ = opt.update(grad_2, state)

    with self.subTest('Check initial update is correct'):
      # see https://github.com/google-deepmind/optax/issues/1082
      # initial step should yield 2 * grad_0 - grad_0 = grad_0
      test_utils.assert_trees_all_close(opt_grad_0, grad_0)

    with self.subTest('Check second update is correct'):
      test_utils.assert_trees_all_close(opt_grad_1, 2 * grad_1 - grad_0)

    with self.subTest('Check third update is correct'):
      test_utils.assert_trees_all_close(opt_grad_2, 2 * grad_2 - grad_1)

  def test_scale_by_optimistic_gradient_with_schedules(self):
    # alpha and beta change at every step: (alpha_t, beta_t) = (t + 1, 2 t + 1).
    opt = transform.scale_by_optimistic_gradient(
        alpha=lambda count: count + 1.0, beta=lambda count: 2.0 * count + 1.0
    )
    state = opt.init(jnp.asarray(10.0))

    grad_0 = jnp.asarray(2.0)
    opt_grad_0, state = jax.jit(opt.update)(grad_0, state)
    grad_1 = jnp.asarray(3.0)
    opt_grad_1, _ = jax.jit(opt.update)(grad_1, state)

    # At the initial step the previous gradient is the current one.
    test_utils.assert_trees_all_close(opt_grad_0, 2.0 * grad_0 - grad_0)
    test_utils.assert_trees_all_close(
        opt_grad_1, (2.0 + 3.0) * grad_1 - 3.0 * grad_0
    )

  def test_scale_by_novograd_with_weight_decay_schedule(self):
    params = jnp.asarray([1.0, -2.0])
    grads = jnp.asarray([0.5, 0.25])
    schedule = lambda count: 0.1 * (count + 1)
    scheduled = transform.scale_by_novograd(b1=0.0, weight_decay=schedule)
    state = scheduled.init(params)
    for step in range(3):
      fixed = transform.scale_by_novograd(b1=0.0, weight_decay=schedule(step))
      expected, _ = fixed.update(grads, state, params)
      updates, state = jax.jit(scheduled.update)(grads, state, params)
      test_utils.assert_trees_all_close(updates, expected)

  def test_scale_by_optimistic_gradient_constant_state_unchanged(self):
    state = transform.scale_by_optimistic_gradient(alpha=1.0, beta=0.5).init(
        jnp.zeros(2)
    )
    self.assertIsInstance(state, transform.ScaleByOptimisticGradientState)
    self.assertEqual(
        transform.ScaleByOptimisticGradientState._fields,
        ('is_initial_step', 'previous_gradient'),
    )

  @parameterized.parameters(
      (lambda c: c + 1.0, 0.5),
      (1.0, lambda c: 2.0 * c + 1.0),
  )
  def test_scale_by_optimistic_gradient_mixed_schedules(self, alpha, beta):
    opt = transform.scale_by_optimistic_gradient(alpha=alpha, beta=beta)
    state = opt.init(jnp.asarray(10.0))
    self.assertIsInstance(
        state, transform.ScaleByScheduledOptimisticGradientState
    )
    a = lambda c: alpha(c) if callable(alpha) else alpha
    b = lambda c: beta(c) if callable(beta) else beta
    g0, g1 = jnp.asarray(2.0), jnp.asarray(3.0)
    u0, state = jax.jit(opt.update)(g0, state)
    u1, _ = jax.jit(opt.update)(g1, state)
    test_utils.assert_trees_all_close(u0, a(0) * g0)
    test_utils.assert_trees_all_close(u1, (a(1) + b(1)) * g1 - b(1) * g0)

  @parameterized.named_parameters(
      ('novograd', lambda s: alias.novograd(0.1, b1=0.9, weight_decay=s)),
      (
          'optimistic',
          lambda s: alias.optimistic_gradient_descent(0.1, alpha=s, beta=s),
      ),
  )
  def test_schedules_bfloat16_scan(self, make_opt):
    opt = make_opt(lambda c: 0.1 * (c + 1))
    params = jnp.ones(3, jnp.bfloat16)

    def step(carry, _):
      params, state = carry
      grads = jnp.full_like(params, 0.5)
      updates, state = opt.update(grads, state, params)
      return (update.apply_updates(params, updates), state), None

    (params, _), _ = jax.lax.scan(step, (params, opt.init(params)), None, 3)
    self.assertEqual(params.dtype, jnp.bfloat16)

  def test_novograd_weight_decay_schedule_nonzero_b1(self):
    params = jnp.asarray([1.0, -2.0])
    grads = jnp.asarray([0.5, 0.25])
    schedule = lambda count: 0.1 * (count + 1)
    opt = transform.scale_by_novograd(b1=0.9, weight_decay=schedule)
    state = opt.init(params)
    u, state = opt.update(grads, state, params)
    mu0 = grads / (jnp.linalg.norm(grads) + 1e-8) + 0.1 * params
    test_utils.assert_trees_all_close(u, mu0)
    u, _ = opt.update(grads, state, params)
    nu = 0.25 * jnp.linalg.norm(grads) ** 2 + 0.75 * jnp.linalg.norm(grads) ** 2
    mu1 = 0.9 * mu0 + grads / (jnp.sqrt(nu) + 1e-8) + 0.2 * params
    test_utils.assert_trees_all_close(u, mu1, rtol=1e-5)

  def test_lion_modes_variants(self):
    updates = jnp.array([0.2, -2.0, 0.5, -0.8])
    b1 = 0.5
    smooth_beta = 2.0
    for mode in ('hard', 'smooth', 'refined'):
      opt = transform.scale_by_lion(
          b1=b1, b2=0.9, mode=mode, smooth_beta=smooth_beta
      )
      state: transform.ScaleByLionState = opt.init(updates)
      out_updates, _ = opt.update(updates, state)
      x = (1.0 - b1) * updates + b1 * state.mu

      if mode == 'hard':
        expected = jnp.sign(x)
      elif mode == 'smooth':
        expected = jnp.tanh(smooth_beta * x)
      else:
        expected = jnp.where(jnp.abs(x) < 1.0, x, jnp.sign(x))

      test_utils.assert_trees_all_close(out_updates, expected)

  def test_lion_invalid_mode_raises(self):
    updates = jnp.array([0.1, -0.2])
    opt = transform.scale_by_lion(mode='invalid_mode')
    state = opt.init(updates)
    with self.assertRaises(ValueError):
      opt.update(updates, state)

  def test_scale_by_polyak_l1_norm(self, tol=1e-10):
    """Polyak step-size on L1 norm."""
    # for this objective, the Polyak step-size has an exact model and should
    # converge to the minimizer in one step
    objective = lambda x: jnp.abs(x).sum()

    init_params = jnp.array([1.0, -1.0])
    polyak = transform.scale_by_polyak()
    polyak_state = polyak.init(init_params)
    # check that polyak state raises an error if it called without a value
    with self.assertRaises(TypeError):
      polyak.update(self.per_step_updates, polyak_state, init_params)

    value, grad = jax.value_and_grad(objective)(init_params)
    updates, _ = polyak.update(grad, polyak_state, init_params, value=value)
    # check that objective at (init_params - updates) is smaller than tol
    print(grad, value, updates)
    self.assertLess(objective(init_params - updates), tol)

  def test_rms_match_adam(self):
    """Test scale_by_rms add_eps_in_sqrt=False matches scale_by_adam(b1=0)."""
    fun = lambda x: optax.tree.norm(x, squared=True)

    rms = transform.scale_by_rms(
        decay=0.999, eps_in_sqrt=False, bias_correction=True
    )
    rms_params = self.init_params
    rms_state = rms.init(self.init_params)

    adam = transform.scale_by_adam(b1=0)
    adam_params = self.init_params
    adam_state = adam.init(self.init_params)

    for _ in range(5):
      rms_grads = jax.grad(fun)(rms_params)
      rms_updates, rms_state = rms.update(rms_grads, rms_state)
      rms_params = update.apply_updates(rms_params, rms_updates)

      adam_grads = jax.grad(fun)(adam_params)
      adam_updates, adam_state = adam.update(adam_grads, adam_state)
      adam_params = update.apply_updates(adam_params, adam_updates)

    test_utils.assert_trees_all_close(adam_params, rms_params)

  @parameterized.product(
      dtype_and_scale=((jnp.float16, 1e-4), (jnp.float32, 1e-35)),
      use_jit=(False, True),
  )
  def test_rprop_invariant_to_loss_scaling(self, dtype_and_scale, use_jit):
    dtype, loss_scale = dtype_and_scale
    params = jnp.array([0.01, 0.02], dtype=dtype)
    scaled_params = params
    solver = alias.rprop(learning_rate=2e-4)
    state = solver.init(params)
    scaled_state = solver.init(scaled_params)
    step = jax.jit(solver.update) if use_jit else solver.update
    grad_fn = jax.grad(jnp.vdot)
    for sign in (1.0, 1.0, -1.0, -1.0, 0.0, -1.0, -1.0):
      slope = jnp.array([sign, -sign], dtype=dtype)
      grads = grad_fn(params, slope)
      scaled_grads = grad_fn(scaled_params, slope * loss_scale)
      # Only the product of the normal inputs with a step can underflow.
      self.assertTrue(
          jnp.all(
              (scaled_grads == 0)
              | (jnp.abs(scaled_grads) >= jnp.finfo(dtype).tiny)
          )
      )
      updates, state = step(grads, state, params)
      scaled_updates, scaled_state = step(
          scaled_grads, scaled_state, scaled_params
      )
      test_utils.assert_trees_all_equal(scaled_updates, updates)
      test_utils.assert_trees_all_equal(scaled_state, state)
      params = update.apply_updates(params, updates)
      scaled_params = update.apply_updates(scaled_params, scaled_updates)
      test_utils.assert_trees_all_equal(scaled_params, params)

  def test_scale_by_yogi_zero_grads_give_zero_updates(self):
    opt = transform.scale_by_yogi(initial_accumulator_value=1e-6)
    params = jnp.ones(3)
    state = opt.init(params)
    test_utils.assert_trees_all_equal(state.mu, jnp.zeros(3))
    test_utils.assert_trees_all_equal(state.nu, jnp.full(3, 1e-6))
    for _ in range(3):
      updates, state = opt.update(jnp.zeros(3), state)
      test_utils.assert_trees_all_equal(updates, jnp.zeros(3))

  @parameterized.named_parameters(
      ('rss', transform.scale_by_rss),
      ('rms', transform.scale_by_rms),
      ('stddev', transform.scale_by_stddev),
      ('adam', transform.scale_by_adam),
      ('amsgrad', transform.scale_by_amsgrad),
      ('adamax', transform.scale_by_adamax),
      ('adadelta', transform.scale_by_adadelta),
      ('adan', transform.scale_by_adan),
      ('belief', transform.scale_by_belief),
      ('yogi', transform.scale_by_yogi),
      ('radam', transform.scale_by_radam),
      ('sm3', transform.scale_by_sm3),
      ('novograd', transform.scale_by_novograd),
  )
  def test_eps_underflow_raises(self, scaler_constr):
    params = jnp.ones(4, dtype=jnp.float16)
    scaler = scaler_constr(eps=1e-8)
    state = scaler.init(params)
    with self.assertRaisesRegex(ValueError, 'eps=1e-08 is smaller'):
      jax.jit(scaler.update)(params, state, params)

  @parameterized.named_parameters(
      ('adam', transform.scale_by_adam),
      ('amsgrad', transform.scale_by_amsgrad),
      ('adan', transform.scale_by_adan),
      ('belief', transform.scale_by_belief),
      ('yogi', transform.scale_by_yogi),
      ('radam', transform.scale_by_radam),
      ('novograd', transform.scale_by_novograd),
  )
  def test_eps_root_underflow_raises(self, scaler_constr):
    params = jnp.ones(4, dtype=jnp.float16)
    scaler = scaler_constr(eps=1e-3, eps_root=1e-8)
    state = scaler.init(params)
    with self.assertRaisesRegex(ValueError, 'eps_root=1e-08 is smaller'):
      jax.jit(scaler.update)(params, state, params)

  @parameterized.named_parameters(
      ('rss', transform.scale_by_rss),
      ('rms', transform.scale_by_rms),
      ('stddev', transform.scale_by_stddev),
      ('adam', transform.scale_by_adam),
      ('amsgrad', transform.scale_by_amsgrad),
      ('adamax', transform.scale_by_adamax),
      ('adadelta', transform.scale_by_adadelta),
      ('adan', transform.scale_by_adan),
      ('belief', functools.partial(transform.scale_by_belief, eps_root=0.0)),
      ('yogi', transform.scale_by_yogi),
      ('radam', transform.scale_by_radam),
      ('sm3', transform.scale_by_sm3),
      ('novograd', transform.scale_by_novograd),
  )
  def test_float16_normal_eps_zero_gradient(self, scaler_constr):
    zeros = jnp.zeros(4, dtype=jnp.float16)
    scaler = scaler_constr(eps=1e-4)
    updates, _ = jax.jit(scaler.update)(zeros, scaler.init(zeros), zeros)
    self.assertEqual(updates.dtype, jnp.float16)
    test_utils.assert_tree_all_finite(updates)


if __name__ == '__main__':
  absltest.main()
