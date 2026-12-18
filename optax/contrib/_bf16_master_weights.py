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
"""float32 master weights for bfloat16 params, stored as int16 remainders.

A bfloat16 number is the top 16 bits of a float32 number. This wrapper keeps,
for every bfloat16 parameter, the low 16 bits of a float32 master copy as a
signed int16 "remainder". The bfloat16 parameter together with its remainder
reconstructs the float32 master bit-exactly, so the inner optimizer runs on
float32 masters while the state grows by 2 bytes per parameter instead of the 4
bytes of a float32 master copy.
"""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from optax._src import base
from optax._src import update as update_lib
from optax.transforms import _masking


class Bf16MasterWeightsState(NamedTuple):
  """State of :func:`bf16_master_weights`.

  Attributes:
    remainder: For each bfloat16 parameter, an int16 array of the same shape
      and sharding holding the low 16 bits of its float32 master weight. Leaves
      for parameters of any other dtype are :class:`optax.MaskedNode`.
    inner_state: State of the wrapped optimizer, initialized on the float32
      master weights.
  """

  remainder: base.Updates
  inner_state: base.OptState


class _Pair(NamedTuple):
  update: Any
  remainder: Any


def _dtype_name(x):
  return getattr(x, 'dtype', type(x))


def _is_bf16(x: Any) -> bool:
  return getattr(x, 'dtype', None) == jnp.bfloat16


def _is_masked(x: Any) -> bool:
  return isinstance(x, _masking.MaskedNode)


def _bf16_to_f32(x: jax.Array) -> jax.Array:
  """Converts bfloat16 to float32 through the bits, keeping subnormals."""
  bits = jax.lax.bitcast_convert_type(x, jnp.uint16).astype(jnp.uint32)
  return jax.lax.bitcast_convert_type(bits << 16, jnp.float32)


def _split(x: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Splits float32 ``x`` into a bfloat16 value and an int16 remainder.

  The bfloat16 value is ``x`` rounded to the nearest bfloat16, with ties
  rounded away from zero, and ``(bits(hi) << 16) + remainder == bits(x)`` as
  32-bit integers. Ties cannot go to even: a remainder of +32768 does not fit
  in int16, so ties must round up in magnitude to give -32768 instead.

  Args:
    x: a float32 array.

  Returns:
    A pair ``(hi, remainder)`` of a bfloat16 array and an int16 array.
  """
  bits = jax.lax.bitcast_convert_type(x, jnp.uint32)
  remainder = jax.lax.bitcast_convert_type(
      (bits & 0xFFFF).astype(jnp.uint16), jnp.int16
  )
  top = (bits >> 16).astype(jnp.uint16)
  # A negative remainder means the low half is >= 0x8000: round the magnitude
  # up. The carry propagates into the exponent, and the largest finite values
  # round to infinity, as with round-to-nearest.
  hi = top + (remainder < 0).astype(jnp.uint16)
  # NaN: keep a quiet NaN of the same sign instead of letting the carry turn
  # it into an infinity or wrap it around.
  is_nan = jnp.isnan(x)
  hi = jnp.where(is_nan, top | 0x0040, hi)
  remainder = jnp.where(is_nan, jnp.zeros_like(remainder), remainder)
  return jax.lax.bitcast_convert_type(hi, jnp.bfloat16), remainder


def _combine(hi: jax.Array, remainder: jax.Array) -> jax.Array:
  """Inverse of :func:`_split`: rebuilds the float32 master weight.

  Only pairs that :func:`_split` can return are meaningful. The others (a
  remainder that would push a signed zero across the sign bit, or an infinity
  or NaN into another class) fall back to ``hi`` instead of giving a garbage
  or NaN bit pattern. For any other finite ``hi`` every remainder is valid, so
  a parameter changed outside of the optimizer keeps its stale remainder, an
  error of at most half a bfloat16 spacing.

  Args:
    hi: a bfloat16 array.
    remainder: an int16 array of the same shape.

  Returns:
    The float32 master weight.
  """
  hi_bits = jax.lax.bitcast_convert_type(hi, jnp.uint16)
  bits = (hi_bits.astype(jnp.uint32) << 16) + remainder.astype(
      jnp.int32
  ).astype(jnp.uint32)
  master = jax.lax.bitcast_convert_type(bits, jnp.float32)
  # Adding any int16 remainder to a non-NaN bfloat16 value gives a pair that
  # _split returns, except where the sum leaves the class of ``hi``: past the
  # sign bit of a zero or past an infinity. Those sums, and only those, are NaN
  # bit patterns, so a NaN result means the pair is not a valid one.
  return jnp.where(jnp.isnan(master), _bf16_to_f32(hi), master)


def _step(
    param: jax.Array, new_master: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Returns the float32 update for ``param`` and the new remainder."""
  new_hi, new_remainder = _split(new_master)
  param_bits = jax.lax.bitcast_convert_type(param, jnp.uint16)
  new_bits = jax.lax.bitcast_convert_type(new_hi, jnp.uint16)
  # Adding -0.0 leaves every value, -0.0 and infinities included, as is.
  step = jnp.where(
      param_bits == new_bits,
      jnp.float32(-0.0),
      _bf16_to_f32(new_hi) - _bf16_to_f32(param),
  )
  # Where optax.apply_updates cannot land exactly on new_hi, keep the state
  # consistent with where it does land: its remainder is then zero.
  landed = jnp.asarray(update_lib.apply_updates(param, step))
  exact = jax.lax.bitcast_convert_type(landed, jnp.uint16) == new_bits
  new_remainder = jnp.where(exact, new_remainder, jnp.zeros_like(new_remainder))
  return step, new_remainder


def _check_leaf(param: Any, remainder: Any) -> None:
  if _is_masked(remainder):
    if _is_bf16(param):
      raise ValueError(
          'bf16_master_weights: a bfloat16 parameter has no remainder. Was'
          ' the state initialized on parameters of another dtype? Call init'
          ' on the bfloat16 parameters.'
      )
    return
  if not _is_bf16(param):
    raise ValueError(
        'bf16_master_weights: a parameter with a remainder must be bfloat16,'
        f' got {_dtype_name(param)}. Apply the updates with'
        ' optax.apply_updates, which keeps the parameter dtype.'
    )
  if getattr(remainder, 'dtype', None) != jnp.int16:
    raise ValueError(
        'bf16_master_weights: remainders must be int16, got'
        f' {_dtype_name(remainder)}. They hold the low'
        ' bits of the float32 master weights, not the weights themselves:'
        ' save and restore them with their own dtype.'
    )


def bf16_master_weights(
    optimizer: base.GradientTransformation,
) -> base.GradientTransformationExtraArgs:
  r"""Runs ``optimizer`` on float32 master weights kept as bfloat16 + int16.

  Training directly in bfloat16 loses every update smaller than half a
  bfloat16 spacing of the parameter (about :math:`2^{-9}` relative): at small
  learning rates, as in fine-tuning, most updates round away and the
  parameters stall. The usual fix keeps a float32 master copy of the
  parameters in the optimizer state, which costs 4 bytes per parameter.

  This wrapper gives the same float32 master weights for 2 bytes per
  parameter. A bfloat16 number is the top half of a float32 number, so for
  every bfloat16 parameter the state stores only the low 16 bits of its
  float32 master, as a signed int16 remainder
  :math:`r = \mathrm{bits}(m) - (\mathrm{bits}(p) \ll 16)`, where ``p`` is the
  master ``m`` rounded to the nearest bfloat16 (ties away from zero, so that
  ``r`` always fits in int16). Each step:

  1. rebuilds the float32 master ``m`` from the parameter and its remainder,
     bit-exactly;
  2. runs ``optimizer`` on ``m`` with the gradients cast to float32, and adds
     its updates to ``m`` as :func:`optax.apply_updates` does on float32
     parameters;
  3. splits the new master ``m'`` into ``p'`` and a new remainder, and returns
     the float32 update ``p' - p``, which :func:`optax.apply_updates` adds to
     the bfloat16 parameter.

  The returned update lands the parameter exactly on ``p'`` whenever a
  float32 update can. The exceptions are steps where a parameter shrinks by a
  factor of :math:`2^{16}` or more (no float32 number added to ``p`` rounds
  to ``p'``), where ``p' - p`` overflows float32, and, on backends that flush
  subnormals to zero, where ``p' - p`` is subnormal. In these cases the
  remainder is computed against the value the parameter actually lands on, so
  the state stays consistent; after a large shrink the master weight is off
  by at most one float32 spacing of the old parameter. A parameter that
  rounded up to infinity (masters within half a bfloat16 spacing of the
  float32 maximum) cannot come back to a finite value through an update and
  becomes NaN.

  The trajectory of the master weights is then bit-identical to training
  float32 parameters with ``optimizer`` on gradients computed at the rounded
  bfloat16 parameters. The parameters used in the forward pass are the master
  weights rounded to nearest; they differ from ``m.astype(jnp.bfloat16)`` only
  on exact ties, which round away from zero instead of to even.

  Parameters of any other dtype pass through to ``optimizer`` unchanged and
  have no remainder.

  Args:
    optimizer: The optimizer to run on the float32 master weights. Its state
      is initialized on float32 copies of the bfloat16 parameters, so its
      accumulators are float32 unless it sets their dtype itself (for
      instance with ``mu_dtype``).

  Returns:
    A :class:`optax.GradientTransformationExtraArgs` whose state is a
    :class:`Bf16MasterWeightsState`. Its update needs ``params``.

  Examples:
    >>> import optax
    >>> import jax
    >>> import jax.numpy as jnp
    >>> def f(x): return jnp.sum((x.astype(jnp.float32) - 0.1) ** 2)
    >>> params = jnp.array([1.0, 2.0, 3.0], dtype=jnp.bfloat16)
    >>> opt = optax.contrib.bf16_master_weights(optax.adam(1e-4))
    >>> opt_state = opt.init(params)
    >>> for _ in range(100):
    ...   grads = jax.grad(f)(params)
    ...   updates, opt_state = opt.update(grads, opt_state, params)
    ...   params = optax.apply_updates(params, updates)
    >>> params  # plain bfloat16 Adam at this learning rate would not move
    Array([0.988281, 1.99219, 2.98438], dtype=bfloat16)
    >>> optax.contrib.bf16_master_params(params, opt_state)
    Array([0.99001956, 1.9900115 , 2.9900138 ], dtype=float32)

  References:
    Transformer Engine, `FusedAdam
    <https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/api/pytorch.html#transformer_engine.pytorch.optimizers.FusedAdam>`_

  .. warning::
    The master weight is the pair (bfloat16 parameter, remainder): neither
    half means anything alone.

    * The returned updates must be added to the parameters unchanged with
      :func:`optax.apply_updates` (as :class:`flax.nnx.Optimizer` does). Put
      this wrapper last, around the whole optimizer: a transformation chained
      after it would change the updates.
    * For bfloat16 parameters the updates are float32, so wrappers that pick
      between the inner updates and zeros of the gradients' dtype with
      ``lax.cond`` (:func:`optax.apply_if_finite`,
      :func:`optax.conditionally_mask`, :func:`optax.conditionally_transform`)
      fail around this wrapper. Put them inside it instead, where the
      gradients are float32: ``bf16_master_weights(apply_if_finite(adam(...),
      ...))``. :class:`optax.MultiSteps` works both inside and outside.
    * Save and restore the parameters and the optimizer state together, with
      the remainders as int16 (the update rejects remainders of any other
      dtype). Restoring only the parameters and calling ``init`` again throws
      the low bits away. Use :func:`bf16_master_params` to export the float32
      master weights.

  .. note::
    This is the same representation as ``store_param_remainders`` in NVIDIA
    Transformer Engine's ``FusedAdam``, used by Megatron-LM's precision-aware
    optimizer.
  """
  optimizer = base.with_extra_args_support(optimizer)

  def init_fn(params):
    master = jax.tree.map(
        lambda p: _bf16_to_f32(p) if _is_bf16(p) else p, params
    )
    remainder = jax.tree.map(
        lambda p: jnp.zeros_like(p, dtype=jnp.int16)
        if _is_bf16(p)
        else _masking.MaskedNode(),
        params,
    )
    return Bf16MasterWeightsState(
        remainder=remainder, inner_state=optimizer.init(master)
    )

  def update_fn(updates, state, params=None, **extra_args):
    if params is None:
      raise ValueError(base.NO_PARAMS_MSG)
    jax.tree.map(_check_leaf, params, state.remainder)

    master = jax.tree.map(
        lambda p, r: p if _is_masked(r) else _combine(p, r),
        params,
        state.remainder,
    )
    grads = jax.tree.map(
        lambda g, r: g if _is_masked(r) else g.astype(jnp.float32),
        updates,
        state.remainder,
    )
    inner_updates, inner_state = optimizer.update(
        grads, state.inner_state, master, **extra_args
    )
    # The new master is what float32 training would hold after this step.
    new_master = update_lib.apply_updates(master, inner_updates)

    pairs = jax.tree.map(
        lambda p, r, u, m: _Pair(u, r)
        if _is_masked(r)
        else _Pair(*_step(p, m)),
        params,
        state.remainder,
        inner_updates,
        new_master,
    )
    is_pair = lambda x: isinstance(x, _Pair)
    new_updates = jax.tree.map(lambda x: x.update, pairs, is_leaf=is_pair)
    new_remainder = jax.tree.map(lambda x: x.remainder, pairs, is_leaf=is_pair)
    return new_updates, Bf16MasterWeightsState(
        remainder=new_remainder, inner_state=inner_state
    )

  return base.GradientTransformationExtraArgs(init_fn, update_fn)


def bf16_master_params(
    params: base.Params, opt_state: base.OptState
) -> base.Params:
  """Returns the float32 master weights of :func:`bf16_master_weights`.

  Use it to evaluate, export or convert the master weights, for instance to
  continue training without the wrapper.

  Examples:
    >>> import optax
    >>> import jax
    >>> import jax.numpy as jnp
    >>> params = {'w': jnp.ones(3, jnp.bfloat16), 'b': jnp.zeros(3)}
    >>> opt = optax.contrib.bf16_master_weights(optax.adam(1e-3))
    >>> opt_state = opt.init(params)
    >>> jax.tree.map(lambda x: x.dtype, optax.contrib.bf16_master_params(
    ...     params, opt_state))
    {'b': dtype('float32'), 'w': dtype('float32')}

  Args:
    params: The bfloat16 parameters.
    opt_state: The optimizer state: a :class:`Bf16MasterWeightsState`, or any
      state that contains them, such as the state of an :func:`optax.chain`,
      :class:`optax.MultiSteps` or :func:`optax.inject_hyperparams` around
      it, or of an :func:`optax.multi_transform` with one per partition.

  Returns:
    The parameters with every bfloat16 leaf replaced by its float32 master
    weight. Other leaves are returned unchanged.
  """
  is_state = lambda x: isinstance(x, Bf16MasterWeightsState)
  found = [
      x for x in jax.tree.leaves(opt_state, is_leaf=is_state) if is_state(x)
  ]
  if not found:
    raise ValueError(
        'bf16_master_params: no Bf16MasterWeightsState in opt_state.'
    )

  def merge(*remainders):
    # Under multi_transform each state holds the remainders of its own
    # partition and MaskedNode elsewhere.
    present = [r for r in remainders if not (r is None or _is_masked(r))]
    if len(present) > 1:
      raise ValueError(
          'bf16_master_params: a parameter has remainders in more than one'
          ' Bf16MasterWeightsState.'
      )
    return present[0] if present else remainders[0]

  remainder = jax.tree.map(
      merge,
      *[s.remainder for s in found],
      is_leaf=lambda x: x is None or _is_masked(x),
  )
  jax.tree.map(_check_leaf, params, remainder)
  return jax.tree.map(
      lambda p, r: p if _is_masked(r) else _combine(p, r), params, remainder
  )
