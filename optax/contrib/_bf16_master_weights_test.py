# Copyright 2026 DeepMind Technologies Limited. All Rights Reserved.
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
"""Tests for `bf16_master_weights` in `_bf16_master_weights.py`."""

import os
import tempfile

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from optax._src import alias
from optax._src import base
from optax._src import combine
from optax._src import transform
from optax._src import update
from optax.contrib import _bf16_master_weights as bmw
from optax.schedules import _inject
from optax.transforms import _accumulation
from optax.transforms import _conditionality
from optax.transforms import _masking


def _f32_bits(x):
  return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint32))


def _bf16_bits(x):
  return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))


def _bf16_bits_jnp(x):
  return jax.lax.bitcast_convert_type(x, jnp.uint16)


def _round_half_away(x):
  """Reference bf16 rounding of float32 `x`: nearest, ties away from zero."""
  bits = jax.lax.bitcast_convert_type(x, jnp.uint32)
  return jax.lax.bitcast_convert_type(
      ((bits + 0x8000) >> 16).astype(jnp.uint16), jnp.bfloat16
  )


def _special_bf16():
  """bf16 edge values: zeros, extremes, binade edges, subnormals, inf, NaN."""
  values = []
  for sign in (0x0000, 0x8000):
    for mag in (
        0x0000,  # zero
        0x0001,  # smallest subnormal
        0x007F,  # largest subnormal
        0x0080,  # smallest normal
        0x0081,
        0x3F7F,  # largest value below 1
        0x3F80,  # 1
        0x3F81,
        0x4000,  # 2
        0x7F7E,
        0x7F7F,  # largest finite
        0x7F80,  # inf
        0x7FC0,  # NaN
    ):
      values.append(sign | mag)
  return np.array(values, dtype=np.uint16)


def _problem(seed=0):
  """A small least-squares problem with bf16 and float32 parameters."""
  k = jax.random.split(jax.random.key(seed), 4)
  x = jax.random.normal(k[0], (16, 64))
  y = jax.random.normal(k[1], (16, 32))
  params = {
      'w': (0.05 * jax.random.normal(k[2], (64, 32))).astype(jnp.bfloat16),
      'b': jnp.zeros((32,), jnp.bfloat16),
      'scale': jnp.ones((32,), jnp.float32),
  }

  def loss(p):
    pred = (x @ p['w'].astype(jnp.float32) + p['b']) * p['scale']
    return jnp.mean((pred - y) ** 2)

  return params, loss


def _run(opt, params, loss, steps, opt_state=None):
  """Trains bf16 `params` with `opt` and `optax.apply_updates`."""

  @jax.jit
  def step(carry, _):
    params, opt_state = carry
    grads = jax.grad(loss)(params)
    updates, opt_state = opt.update(grads, opt_state, params)
    return (update.apply_updates(params, updates), opt_state), None

  if opt_state is None:
    opt_state = opt.init(params)
  (params, opt_state), _ = jax.lax.scan(step, (params, opt_state), length=steps)
  return params, opt_state


def _run_reference(opt, params, loss, steps):
  """Trains float32 masters; gradients are taken at the bf16 rounding."""
  master = jax.tree.map(lambda p: p.astype(jnp.float32), params)
  view = lambda m: {
      k: _round_half_away(v) if params[k].dtype == jnp.bfloat16 else v
      for k, v in m.items()
  }

  @jax.jit
  def step(carry, _):
    master, opt_state = carry
    grads = jax.grad(loss)(view(master))
    grads = jax.tree.map(lambda g: g.astype(jnp.float32), grads)
    updates, opt_state = opt.update(grads, opt_state, master)
    return (update.apply_updates(master, updates), opt_state), None

  (master, _), _ = jax.lax.scan(step, (master, opt.init(master)), length=steps)
  return master, view(master)


class SplitCombineTest(parameterized.TestCase):

  def test_round_trip_is_bit_exact(self):
    # Every high half, with the low halves at the rounding boundaries and a
    # random sample of the others.
    lows = np.array(
        [0, 1, 2, 0x7FFE, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF], np.uint32
    )
    rng = np.random.default_rng(0)
    lows = np.concatenate([lows, rng.integers(0, 1 << 16, 23, np.uint32)])
    highs = np.arange(1 << 16, dtype=np.uint32)
    bits = (highs[:, None] << 16 | lows[None, :]).reshape(-1)
    x = jax.lax.bitcast_convert_type(jnp.asarray(bits), jnp.float32)

    hi, rem = jax.jit(bmw._split)(x)
    back = jax.jit(bmw._combine)(hi, rem)

    self.assertEqual(hi.dtype, jnp.bfloat16)
    self.assertEqual(rem.dtype, jnp.int16)
    is_nan = np.isnan(np.asarray(x))
    np.testing.assert_array_equal(_f32_bits(back)[~is_nan], bits[~is_nan])
    self.assertTrue(np.all(np.isnan(np.asarray(back)[is_nan])))
    self.assertTrue(np.all(np.isnan(np.asarray(hi, np.float32)[is_nan])))
    # The bf16 half is the nearest bf16 value, ties away from zero ...
    expected_hi = ((bits + 0x8000) >> 16).astype(np.uint16)
    np.testing.assert_array_equal(_bf16_bits(hi)[~is_nan], expected_hi[~is_nan])
    # ... which is round-to-nearest-even except on exact ties.
    not_tie = ~is_nan & ((bits & 0xFFFF) != 0x8000)
    np.testing.assert_array_equal(
        _bf16_bits(hi)[not_tie], _bf16_bits(x.astype(jnp.bfloat16))[not_tie]
    )

  def test_round_to_nearest_even_cannot_fit_int16(self):
    # Under round-to-nearest-even, 2^16 + 1 float32 values round to an even
    # bfloat16 such as 1.0: both ties next to it round to it. A remainder
    # keyed on the bfloat16 value has only 2^16 int16 codes, so ties cannot go
    # to even; they round away from zero instead.
    k = 0x3F80  # 1.0, even
    bits = np.arange((k << 16) - 32768, (k << 16) + 32769, dtype=np.uint32)
    x = jax.lax.bitcast_convert_type(jnp.asarray(bits), jnp.float32)
    rne = _bf16_bits(x.astype(jnp.bfloat16))
    self.assertTrue(np.all(rne == k))
    self.assertEqual(len(bits), (1 << 16) + 1)
    hi, rem = bmw._split(x)
    # Only the upper tie differs from round-to-nearest-even, by one spacing,
    # and the float32 value is still kept exactly.
    differs = _bf16_bits(hi) != rne
    np.testing.assert_array_equal(bits[differs], [(k << 16) + 0x8000])
    self.assertEqual(_bf16_bits(hi)[differs][0], k + 1)
    np.testing.assert_array_equal(_f32_bits(bmw._combine(hi, rem)), bits)

  def test_round_trip_random_bits(self):
    bits = np.random.default_rng(1).integers(
        0, 1 << 32, 1 << 22, dtype=np.uint32
    )
    x = jax.lax.bitcast_convert_type(jnp.asarray(bits), jnp.float32)
    back = jax.jit(lambda x: bmw._combine(*bmw._split(x)))(x)
    is_nan = np.isnan(np.asarray(x))
    np.testing.assert_array_equal(_f32_bits(back)[~is_nan], bits[~is_nan])

  def test_combine_matches_round_trip_definition(self):
    # _combine keeps (hi << 16) + r exactly when _split gives back (hi, r),
    # and falls back to hi otherwise: check every bf16 value with edge and
    # random remainders.
    rems = np.array([-32768, -32767, -2, -1, 0, 1, 2, 32766, 32767], np.int16)
    rng = np.random.default_rng(5)
    rems = np.concatenate([rems, rng.integers(-32768, 32768, 23, np.int16)])
    his = np.arange(1 << 16, dtype=np.uint32).astype(np.uint16)
    hi = jax.lax.bitcast_convert_type(
        jnp.asarray(np.repeat(his, len(rems))), jnp.bfloat16
    )
    rem = jnp.asarray(np.tile(rems, len(his)))

    def reference(hi, rem):
      bits = (
          jax.lax.bitcast_convert_type(hi, jnp.uint16).astype(jnp.uint32) << 16
      ) + rem.astype(jnp.int32).astype(jnp.uint32)
      master = jax.lax.bitcast_convert_type(bits, jnp.float32)
      hi2, rem2 = bmw._split(master)
      ok = (_bf16_bits_jnp(hi2) == _bf16_bits_jnp(hi)) & (rem2 == rem)
      return jnp.where(ok, master, bmw._bf16_to_f32(hi))

    np.testing.assert_array_equal(
        _f32_bits(jax.jit(bmw._combine)(hi, rem)),
        _f32_bits(jax.jit(reference)(hi, rem)),
    )

  def test_inconsistent_pairs_fall_back_to_param(self):
    hi = jnp.array(
        [0.0, -0.0, jnp.inf, -jnp.inf, jnp.nan, 1.0], dtype=jnp.bfloat16
    )
    rem = jnp.array([-1, -1, 5, 5, -7, -32768], dtype=jnp.int16)
    out = np.asarray(bmw._combine(hi, rem))
    # A negative remainder would wrap +0 to a NaN bit pattern and -0 to a
    # positive NaN, a positive one would turn an infinity into a NaN.
    self.assertEqual(_f32_bits(out[0]), 0)
    self.assertEqual(_f32_bits(out[1]), 0x80000000)
    self.assertEqual(out[2], np.inf)
    self.assertEqual(out[3], -np.inf)
    self.assertTrue(np.isnan(out[4]))
    # A tie that rounded up is consistent: 1.0 - 2^-9 in float32.
    self.assertEqual(out[5], np.float32(1.0 - 2.0**-9))


class StepTest(parameterized.TestCase):
  """`optax.apply_updates(p, step)` must land on the new bf16 value."""

  def _check(self, p, new_master):
    step, rem = jax.jit(bmw._step)(p, new_master)
    self.assertEqual(step.dtype, jnp.float32)
    landed = jax.jit(update.apply_updates)(p, step)
    self.assertEqual(landed.dtype, jnp.bfloat16)
    target, target_rem = bmw._split(new_master)
    exact = _bf16_bits(landed) == _bf16_bits(target)
    # The state is always consistent with where the parameter landed.
    np.testing.assert_array_equal(
        np.asarray(rem)[exact], np.asarray(target_rem)[exact]
    )
    np.testing.assert_array_equal(np.asarray(rem)[~exact], 0)
    back = bmw._combine(landed, rem)
    nan = np.isnan(np.asarray(new_master))
    np.testing.assert_array_equal(
        _f32_bits(back)[exact & ~nan], _f32_bits(new_master)[exact & ~nan]
    )
    self.assertTrue(np.all(np.isnan(np.asarray(back)[nan])))
    return landed, target, exact

  @np.errstate(all='ignore')
  def test_all_special_pairs(self):
    s = _special_bf16()
    p = jax.lax.bitcast_convert_type(
        jnp.asarray(np.repeat(s, len(s))), jnp.bfloat16
    )
    q = jax.lax.bitcast_convert_type(
        jnp.asarray(np.tile(s, len(s))), jnp.bfloat16
    )
    rem = jnp.asarray(
        np.random.default_rng(2).integers(-32768, 32768, q.shape), jnp.int16
    )
    new_master = bmw._combine(q, rem)
    landed, _, exact = self._check(p, new_master)
    pf = np.asarray(p, np.float32)
    qf = np.asarray(q, np.float32)
    nan = np.isnan(pf) | np.isnan(qf)
    # Unchanged values stay put, -0, inf and NaN included. (Subnormals may be
    # flushed to zero by the backend's float32 arithmetic.)
    subnormal = (pf != 0) & (np.abs(pf) < 2.0**-126)
    same = (_bf16_bits(p) == _bf16_bits(q)) & ~subnormal
    np.testing.assert_array_equal(_bf16_bits(landed)[same], _bf16_bits(p)[same])
    # Between finite normal values (or zeros) every step is exact unless the
    # value shrinks by 2^16 or more, or the difference overflows float32 or is
    # subnormal (which the backend may flush to zero).
    normal = lambda v: (np.abs(v) >= 2.0**-126) | (v == 0)
    ok = (
        ~nan
        & np.isfinite(pf)
        & np.isfinite(qf)
        & normal(pf)
        & normal(qf)
        & (np.abs(pf) < 2.0**16 * np.abs(qf))
        & (
            np.abs(qf.astype(np.float64) - pf.astype(np.float64))
            <= np.finfo(np.float32).max
        )
        & normal(qf.astype(np.float64) - pf.astype(np.float64))
    )
    self.assertTrue(np.all(exact[ok]))
    # Infinities are reached from finite values.
    to_inf = np.isinf(qf) & np.isfinite(pf)
    np.testing.assert_array_equal(
        _bf16_bits(landed)[to_inf], _bf16_bits(q)[to_inf]
    )

  def test_random_steps(self):
    rng = np.random.default_rng(3)
    n = 1 << 21
    # Realistic: a step of a few bf16 spacings or less around normal values.
    p32 = rng.normal(0, 1, n).astype(np.float32) * np.float32(
        10.0 ** rng.integers(-20, 20, n)
    )
    p = jnp.asarray(p32).astype(jnp.bfloat16)
    delta = rng.normal(0, 1, n) * 10.0 ** rng.uniform(-12, 0, n)
    new_master = jnp.asarray(
        (np.asarray(p, np.float32) * (1 + delta)).astype(np.float32)
    )
    _, _, exact = self._check(p, new_master)
    self.assertTrue(np.all(exact))

  @np.errstate(all='ignore')
  def test_random_bit_patterns(self):
    rng = np.random.default_rng(4)
    n = 1 << 21
    p = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0, 1 << 16, n, np.uint32).astype(np.uint16)),
        jnp.bfloat16,
    )
    new_master = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0, 1 << 32, n, np.uint32)), jnp.float32
    )
    landed, target, exact = self._check(p, new_master)
    pf = np.asarray(p, np.float32).astype(np.float64)
    qf = np.asarray(target, np.float32).astype(np.float64)
    lf = np.asarray(landed, np.float32).astype(np.float64)
    finite = np.isfinite(pf) & np.isfinite(qf)
    normal = lambda v: (np.abs(v) >= 2.0**-126) | (v == 0)
    in_range = (
        finite
        & normal(pf)
        & normal(qf)
        & (np.abs(qf - pf) <= np.finfo(np.float32).max)
        & normal(qf - pf)
    )
    # Exact unless the parameter shrinks by 2^16 or more (or the step is not a
    # normal float32 number) ...
    self.assertTrue(
        np.all(exact[in_range & (np.abs(pf) < 2.0**16 * np.abs(qf))])
    )
    # ... and then it lands within one float32 spacing of the old value.
    missed = in_range & ~exact
    self.assertGreater(missed.sum(), 0)
    self.assertTrue(
        np.all(np.abs(lf - qf)[missed] <= np.abs(pf)[missed] * 2.0**-23)
    )


class Bf16MasterWeightsTest(parameterized.TestCase):

  def test_state_layout(self):
    params, _ = _problem()
    params['none'] = None
    opt = bmw.bf16_master_weights(alias.adam(1e-3))
    state = opt.init(params)
    self.assertEqual(state.remainder['w'].dtype, jnp.int16)
    self.assertEqual(state.remainder['w'].shape, params['w'].shape)
    self.assertIsInstance(state.remainder['scale'], _masking.MaskedNode)
    self.assertIsNone(state.remainder['none'])
    # The inner optimizer runs on float32 masters.
    mu = state.inner_state[0].mu
    self.assertEqual(mu['w'].dtype, jnp.float32)
    self.assertEqual(mu['scale'].dtype, jnp.float32)

  def test_mu_dtype_is_respected(self):
    params, _ = _problem()
    opt = bmw.bf16_master_weights(alias.adam(1e-3, mu_dtype=jnp.bfloat16))
    state = opt.init(params)
    self.assertEqual(state.inner_state[0].mu['w'].dtype, jnp.bfloat16)
    self.assertEqual(state.inner_state[0].nu['w'].dtype, jnp.float32)

  @parameterized.parameters(3e-6, 1e-3)
  def test_matches_float32_master_reference(self, lr):
    params, loss = _problem()
    steps = 1000
    opt = bmw.bf16_master_weights(alias.adam(lr))
    out, state = _run(opt, params, loss, steps)
    ref_master, ref_view = _run_reference(alias.adam(lr), params, loss, steps)

    master = bmw.bf16_master_params(out, state)
    for k, p in params.items():
      np.testing.assert_array_equal(
          _f32_bits(master[k]), _f32_bits(ref_master[k]), err_msg=k
      )
      self.assertEqual(out[k].dtype, p.dtype)
    np.testing.assert_array_equal(
        _bf16_bits(out['w']), _bf16_bits(ref_view['w'])
    )
    np.testing.assert_array_equal(
        _bf16_bits(out['b']), _bf16_bits(ref_view['b'])
    )

  def test_plain_bf16_stalls_where_master_weights_move(self):
    params, loss = _problem()
    lr, steps = 3e-6, 1000
    plain, _ = _run(alias.adam(lr), params, loss, steps)
    ours, state = _run(
        bmw.bf16_master_weights(alias.adam(lr)), params, loss, steps
    )
    # A bf16 Adam step of ~3e-6 rounds away for every |w| >= 2^-8, whose
    # half spacing is at least 2^-17: plain bf16 never moves those weights.
    big = np.abs(np.asarray(params['w'], np.float32)) >= 2.0**-8
    self.assertGreater(big.mean(), 0.5)
    np.testing.assert_array_equal(
        _bf16_bits(plain['w'])[big], _bf16_bits(params['w'])[big]
    )
    moved = np.mean((_bf16_bits(ours['w']) != _bf16_bits(params['w']))[big])
    self.assertGreater(moved, 0.1)
    master = bmw.bf16_master_params(ours, state)
    drift = np.abs(
        np.asarray(master['w']) - np.asarray(params['w'], np.float32)
    )
    self.assertGreater(drift.max(), 1e-4)
    self.assertLess(drift.max(), lr * steps * 1.5)

  def test_resume_from_checkpoint_is_bit_identical(self):
    params, loss = _problem()
    opt = bmw.bf16_master_weights(alias.adamw(1e-4, weight_decay=0.1))
    full, full_state = _run(opt, params, loss, 400)

    half, half_state = _run(opt, params, loss, 200)
    leaves, _ = jax.tree.flatten((half, half_state))
    with tempfile.TemporaryDirectory() as d:
      path = os.path.join(d, 'ckpt.npz')
      np.savez(path, *[np.asarray(x) for x in leaves])
      template = (params, opt.init(params))
      template_leaves, treedef = jax.tree.flatten(template)
      with np.load(path) as f:
        # npz has no bfloat16: take each dtype from the template.
        loaded = [
            jnp.asarray(f[f'arr_{i}'].view(t.dtype))
            for i, t in enumerate(template_leaves)
        ]
    restored_params, restored_state = jax.tree.unflatten(treedef, loaded)
    self.assertEqual(restored_state.remainder['w'].dtype, jnp.int16)
    resumed, resumed_state = _run(
        opt, restored_params, loss, 200, restored_state
    )
    for a, b in zip(
        jax.tree.leaves((full, full_state)),
        jax.tree.leaves((resumed, resumed_state)),
    ):
      np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    # Rebuilding the state from the bf16 params loses the low bits.
    self.assertTrue(np.any(np.asarray(half_state.remainder['w']) != 0))

  def test_orbax_checkpoint(self):
    # pylint: disable=g-import-not-at-top,import-outside-toplevel
    try:
      import orbax.checkpoint as ocp
    except ImportError:
      self.skipTest('orbax-checkpoint is not installed')
    # pylint: enable=g-import-not-at-top,import-outside-toplevel
    params, loss = _problem()
    opt = bmw.bf16_master_weights(alias.adam(1e-4))
    full, full_state = _run(opt, params, loss, 100)
    half, half_state = _run(opt, params, loss, 50)
    with tempfile.TemporaryDirectory() as d:
      path = os.path.join(d, 'ckpt')
      with ocp.StandardCheckpointer() as ckptr:
        ckptr.save(path, {'params': half, 'opt_state': half_state})
      with ocp.StandardCheckpointer() as ckptr:
        restored = ckptr.restore(
            path, {'params': params, 'opt_state': opt.init(params)}
        )
    restored_state = restored['opt_state']
    self.assertIsInstance(restored_state, bmw.Bf16MasterWeightsState)
    self.assertEqual(restored_state.remainder['w'].dtype, jnp.int16)
    resumed, resumed_state = _run(
        opt, restored['params'], loss, 50, restored_state
    )
    for a, b in zip(
        jax.tree.leaves((full, full_state)),
        jax.tree.leaves((resumed, resumed_state)),
    ):
      np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

  def test_float_remainders_are_rejected(self):
    params, _ = _problem()
    opt = bmw.bf16_master_weights(alias.adam(1e-3))
    state = opt.init(params)
    bad = state._replace(
        remainder=jax.tree.map(lambda r: r.astype(jnp.float32), state.remainder)
    )
    grads = jax.tree.map(jnp.zeros_like, params)
    with self.assertRaisesRegex(ValueError, 'int16'):
      opt.update(grads, bad, params)
    with self.assertRaisesRegex(ValueError, 'int16'):
      bmw.bf16_master_params(params, bad)

  def test_params_must_stay_bf16(self):
    params, _ = _problem()
    opt = bmw.bf16_master_weights(alias.adam(1e-3))
    state = opt.init(params)
    f32 = jax.tree.map(lambda p: p.astype(jnp.float32), params)
    with self.assertRaisesRegex(ValueError, 'bfloat16'):
      opt.update(f32, state, f32)

  def test_requires_params(self):
    params, _ = _problem()
    opt = bmw.bf16_master_weights(alias.adam(1e-3))
    state = opt.init(params)
    with self.assertRaisesRegex(ValueError, base.NO_PARAMS_MSG):
      opt.update(params, state)

  def test_other_dtypes_pass_through(self):
    params = {
        'f32': jnp.linspace(-1, 1, 7, dtype=jnp.float32),
        'f16': jnp.linspace(-1, 1, 7, dtype=jnp.float16),
    }
    grads = jax.tree.map(lambda p: (p * 3).astype(p.dtype), params)
    inner = alias.sgd(1e-2, momentum=0.9)
    opt = bmw.bf16_master_weights(inner)
    state = opt.init(params)
    updates, state = opt.update(grads, state, params)
    expected, _ = inner.update(grads, inner.init(params), params)
    for k in params:
      np.testing.assert_array_equal(
          np.asarray(updates[k]), np.asarray(expected[k])
      )
      self.assertEqual(updates[k].dtype, expected[k].dtype)
    np.testing.assert_array_equal(
        np.asarray(bmw.bf16_master_params(params, state)['f16']),
        np.asarray(params['f16']),
    )

  def test_inject_hyperparams_inside(self):
    params, loss = _problem()
    make = lambda: _inject.inject_hyperparams(alias.adam)(learning_rate=1e-4)
    opt = bmw.bf16_master_weights(make())
    out, state = _run(opt, params, loss, 50)
    # Change the learning rate through the state, as a schedule would.
    state.inner_state.hyperparams['learning_rate'] = jnp.asarray(1e-5)
    out, state = _run(opt, out, loss, 50, state)

    ref = make()
    master = jax.tree.map(lambda p: p.astype(jnp.float32), params)
    ref_state = ref.init(master)

    @jax.jit
    def ref_step(master, ref_state):
      view = {
          k: _round_half_away(v) if params[k].dtype == jnp.bfloat16 else v
          for k, v in master.items()
      }
      grads = jax.tree.map(
          lambda g: g.astype(jnp.float32), jax.grad(loss)(view)
      )
      updates, ref_state = ref.update(grads, ref_state, master)
      return update.apply_updates(master, updates), ref_state

    for i in range(100):
      if i == 50:
        ref_state.hyperparams['learning_rate'] = jnp.asarray(1e-5)
      master, ref_state = ref_step(master, ref_state)
    got = bmw.bf16_master_params(out, state)
    for k in params:
      np.testing.assert_array_equal(_f32_bits(got[k]), _f32_bits(master[k]))

  def test_multi_steps_inside_matches_reference(self):
    params, loss = _problem()
    k = 4
    inner = lambda: _accumulation.MultiSteps(alias.adam(1e-4), k)
    opt = bmw.bf16_master_weights(inner().gradient_transformation())
    out, state = _run(opt, params, loss, 40)
    ref_master, _ = _run_reference(
        inner().gradient_transformation(), params, loss, 40
    )
    got = bmw.bf16_master_params(out, state)
    for name in params:
      np.testing.assert_array_equal(
          _f32_bits(got[name]), _f32_bits(ref_master[name])
      )

  def test_multi_steps_outside(self):
    params, loss = _problem()
    opt = _accumulation.MultiSteps(
        bmw.bf16_master_weights(alias.adam(1e-3)), every_k_schedule=4
    )
    state = opt.init(params)
    grads = jax.grad(loss)(params)
    update_fn = jax.jit(opt.update)
    for i in range(8):
      updates, new_state = update_fn(grads, state, params)
      new_params = update.apply_updates(params, updates)
      self.assertEqual(new_params['w'].dtype, jnp.bfloat16)
      inner_old = state.inner_opt_state.remainder['w']
      inner_new = new_state.inner_opt_state.remainder['w']
      if i % 4 != 3:  # Accumulation steps leave params and remainders alone.
        np.testing.assert_array_equal(
            _bf16_bits(new_params['w']), _bf16_bits(params['w'])
        )
        np.testing.assert_array_equal(
            np.asarray(inner_old), np.asarray(inner_new)
        )
      params, state = new_params, new_state
    # The master weights can be read through the MultiSteps state.
    self.assertEqual(
        bmw.bf16_master_params(params, state)['w'].dtype, jnp.float32
    )

  def test_chain_before_wrapper_and_lookup(self):
    params, loss = _problem()
    opt = combine.chain(
        transform.scale(1.0),
        bmw.bf16_master_weights(alias.sgd(1e-2)),
    )
    out, state = _run(opt, params, loss, 5)
    self.assertEqual(bmw.bf16_master_params(out, state)['w'].dtype, jnp.float32)
    with self.assertRaisesRegex(ValueError, 'more than one'):
      bmw.bf16_master_params(out, (state, state))
    with self.assertRaisesRegex(ValueError, 'no Bf16MasterWeightsState'):
      bmw.bf16_master_params(out, ())

  def test_init_on_other_dtype_is_rejected(self):
    params, _ = _problem()
    f32 = jax.tree.map(lambda p: p.astype(jnp.float32), params)
    opt = bmw.bf16_master_weights(alias.adam(1e-3))
    state = opt.init(f32)  # Then the model is cast to bf16.
    with self.assertRaisesRegex(ValueError, 'no remainder'):
      opt.update(params, state, params)
    with self.assertRaisesRegex(ValueError, 'no remainder'):
      bmw.bf16_master_params(params, state)

  def test_apply_if_finite_inside(self):
    params, loss = _problem()
    inner = lambda: _conditionality.apply_if_finite(
        alias.adam(1e-4), max_consecutive_errors=5
    )
    opt = bmw.bf16_master_weights(inner())
    out, state = _run(opt, params, loss, 20)
    ref_master, _ = _run_reference(inner(), params, loss, 20)
    got = bmw.bf16_master_params(out, state)
    for k in params:
      np.testing.assert_array_equal(_f32_bits(got[k]), _f32_bits(ref_master[k]))
    # A non-finite gradient is skipped: params and remainders stay as they are.
    bad = jax.tree.map(lambda p: jnp.full_like(p, jnp.nan), out)
    updates, new_state = jax.jit(opt.update)(bad, state, out)
    new_params = update.apply_updates(out, updates)
    for a, b in zip(
        jax.tree.leaves((out, state.remainder)),
        jax.tree.leaves((new_params, new_state.remainder)),
    ):
      np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

  def test_multi_transform_lookup(self):
    params, loss = _problem()
    labels = {'w': 'a', 'b': 'b', 'scale': 'b'}
    opt = combine.partition(
        {
            'a': bmw.bf16_master_weights(alias.adam(1e-4)),
            'b': bmw.bf16_master_weights(alias.sgd(1e-3)),
        },
        labels,
    )
    out, state = _run(opt, params, loss, 20)
    got = bmw.bf16_master_params(out, state)
    self.assertEqual(got['w'].dtype, jnp.float32)
    self.assertEqual(got['b'].dtype, jnp.float32)
    self.assertEqual(got['scale'].dtype, jnp.float32)
    self.assertTrue(
        np.any(np.asarray(got['w']) != np.asarray(out['w'], np.float32))
    )

  def test_inject_hyperparams_outside_lookup(self):
    params, loss = _problem()
    opt = _inject.inject_hyperparams(bmw.bf16_master_weights)(alias.adam(1e-4))
    out, state = _run(opt, params, loss, 20)
    ref_master, _ = _run_reference(alias.adam(1e-4), params, loss, 20)
    got = bmw.bf16_master_params(out, state)
    for k in params:
      np.testing.assert_array_equal(_f32_bits(got[k]), _f32_bits(ref_master[k]))


if __name__ == '__main__':
  absltest.main()
