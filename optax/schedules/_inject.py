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
"""Utilities to inject dynamically changing hyper-parameters."""

from collections.abc import Callable
import functools
import inspect
import typing
from typing import Iterable, NamedTuple, Optional, Union
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from optax._src import base
from optax._src import numerics
import optax.tree


def _convert_floats(x, dtype):
  """Convert float-like inputs to dtype, rest pass through."""
  # if the x is already a strong dtype jax.Array, return unchanged
  if isinstance(x, jax.Array) and not getattr(x, 'weak_type', False):
    return x
  # if x and target dtype are floating point types, cast to the specified dtype
  current_dtype = x.dtype if hasattr(x, 'dtype') else type(x)
  if (
      dtype is not None
      and jax.dtypes.issubdtype(current_dtype, jnp.floating)
      and jax.dtypes.issubdtype(dtype, jnp.floating)
  ):
    return jnp.asarray(x, dtype=dtype)
  # otherwise, pass through unchanged
  return x


def _integer_params(signature: inspect.Signature) -> set[str]:
  """Names of parameters declared as ``int`` or ``bool`` in a signature.

  A parameter counts if it is annotated ``int``/``bool`` (optionally inside
  ``Optional``/``Union``) or if its default value is an ``int`` or ``bool``.
  All non-``None`` members of the annotation must be ``int`` or ``bool``.
  For example, ``jax.typing.ArrayLike`` includes ``int`` and ``bool`` but also
  ``float``, so it does not declare an integer parameter.

  Args:
    signature: Signature of the wrapped transform factory.

  Returns:
    Set of parameter names declared as ``int`` or ``bool``.
  """
  names = set()
  for name, param in signature.parameters.items():
    annotation = param.annotation
    candidates = typing.get_args(annotation) or (annotation,)
    candidates = [c for c in candidates if c not in (None, type(None))]
    declared = bool(candidates) and all(
        c in (int, bool, 'int', 'bool') for c in candidates
    )
    if declared or (
        param.default is not param.empty and isinstance(param.default, int)
    ):
      names.add(name)
  return names


def _is_static_hyperparam(value) -> bool:
  """Whether a hyperparameter must be kept static instead of injected.

  Integer and boolean hyperparameters are used by inner factories to make
  structural decisions, for example ``min_dim_size_to_factor`` in
  :func:`optax.adafactor` or ``memory_size`` in :func:`optax.lbfgs`. Injecting
  them turns them into traced values and the factory then fails with a
  ``TracerBoolConversionError`` under :func:`jax.jit`.

  This covers Python ``bool`` and ``int`` as well as zero-dimensional NumPy and
  JAX values of integer or boolean dtype, which are passed for the same
  purpose. Values with one or more dimensions are left dynamic, so a raw
  ``uint32`` PRNG key from :func:`jax.random.PRNGKey` is unaffected.

  Args:
    value: Hyperparameter value to inspect.

  Returns:
    True if ``value`` should be kept static, False otherwise.
  """
  # Note `bool` is a subclass of `int`.
  if isinstance(value, int):
    return True
  dtype = getattr(value, 'dtype', None)
  if dtype is None or getattr(value, 'ndim', None) != 0:
    return False
  return jnp.issubdtype(dtype, jnp.integer) or jnp.issubdtype(dtype, jnp.bool_)


def _as_static_scalar(value):
  """Return a static integer/boolean hyperparameter as a Python scalar.

  Keeping such a value out of the injected hyperparameters is not enough on its
  own. A ``jax.Array`` that a jitted function closes over is staged out as a
  constant of the trace, so using one for structural control flow still raises
  ``TracerBoolConversionError``. Converting it to a Python scalar makes it a
  real compile-time constant. NumPy values already stay concrete under
  :func:`jax.jit`; they are converted too so both behave the same.

  A traced value cannot be made concrete. It is returned unchanged so the inner
  factory reports the problem itself rather than this raising a less clear one.

  Args:
    value: Static hyperparameter value to convert to a Python scalar.

  Returns:
    A Python scalar if ``value`` is a concrete scalar array, or ``value``
    unchanged otherwise.
  """
  if not hasattr(value, 'item'):
    return value
  try:
    return value.item()
  except jax.errors.ConcretizationTypeError:
    return value


class InjectHyperparamsState(NamedTuple):
  """Deprecated class kept for backwards compatibility.

  .. deprecated:: 0.1.9
    Use :class:`InjectStatefulHyperparamsState` instead.
  """

  count: jnp.ndarray  # shape=(), dtype=jnp.int32
  hyperparams: dict[str, jax.typing.ArrayLike]
  inner_state: base.OptState


class InjectStatefulHyperparamsState(NamedTuple):
  """Maintains inner transform state, hyperparameters, and step count."""

  count: jnp.ndarray  # shape=(), dtype=jnp.int32
  hyperparams: dict[str, jax.typing.ArrayLike]
  hyperparams_states: dict[str, base.ScheduleState]
  inner_state: base.OptState


def inject_hyperparams(
    inner_factory: Callable[..., base.GradientTransformation],
    static_args: Union[str, Iterable[str]] = (),
    hyperparam_dtype: Optional[jnp.dtype] = None,
) -> Callable[..., base.GradientTransformationExtraArgs]:
  """Wrapper to injects stateful hyperparameters into GradientTransformations.

  This wrapper allows you to pass schedules (i.e. a function that returns a
  numeric value given a step count) instead of constants for
  hyperparameters. You may only schedule numeric hyperparameters (i.e. boolean
  flags cannot be scheduled).

  This function supports both passing simple schedules
  that are function exclusively of the step count and also passing stateful
  schedules that rely on a complex internal state. The state updating can rely
  on additional information fed to gradient transformations via extra_args.

  For example, to use :func:`optax.scale_by_adam` with a piecewise linear
  schedule for beta_1 and constant for beta_2::

    >>> import optax
    >>> import jax.numpy as jnp
    >>> # Increase beta_1 linearly from 0.1 to 1.0 over 100 iterations.
    >>> linear_schedule = optax.piecewise_interpolate_schedule(
    ...    'linear', init_value=0.1, boundaries_and_scales={100: 10.})
    >>> float(linear_schedule(100))
    1.0
    >>> scheduled_adam = optax.inject_hyperparams(optax.scale_by_adam)(
    ...     b1=linear_schedule, b2=0.99)

  You may manually change numeric hyperparameters that were not scheduled
  through the ``hyperparams`` dict in the :py:class:`.InjectHyperparamsState`::

    >>> params, grads = jnp.array(0.), jnp.array(0.)
    >>> state = scheduled_adam.init(params)
    >>> updates, state = scheduled_adam.update(grads, state)
    >>> state.hyperparams['b2'] = 0.95
    >>> updates, state = scheduled_adam.update(updates, state)  # uses b2 = 0.95

  Manually overriding scheduled hyperparameters will have no effect (e.g.
  in the code sample above, you cannot manually adjust ``b1``).

  For mixed precision training, you may want hyperparameters to match a
  specific dtype. To avoid automatic casting to the parameter's highest
  precision dtype, pass the hyperparameter as a strongly typed JAX array::

    >>> scheduled_adam = optax.inject_hyperparams(optax.scale_by_adam)(
    ...     b1=linear_schedule, b2=jnp.array(0.99, jnp.float32))

  Args:
    inner_factory: a function that returns the inner
      :py:class:`.optax.GradientTransformation` with dynamic hyperparameters.
    static_args: a string or iterable of strings specifying which callable
      parameters are not schedules. inject_hyperparams treats all callables as
      schedules by default, so if a hyperparameter is a non-schedule callable,
      you must specify that using this argument. Boolean hyperparameters are
      always static (they are not injected). So are integer values, and
      zero-dimensional NumPy and JAX values of integer dtype, passed for a
      parameter declared as ``int`` or ``bool`` (by annotation or default
      value), since tracing them would break inner factories that use them for
      structural control flow. An integer passed for a float parameter, such as
      ``learning_rate=1``, is still injected.
    hyperparam_dtype: Optional datatype override. If specified, all float
      hyperparameters will be cast to this type.

  Returns:
    A callable that returns a
    :py:class:`.optax.GradientTransformationExtraArgs`. This callable accepts
    the same arguments as ``inner_factory``, except you may provide schedules
    in place of the constant arguments.

  .. versionchanged:: 0.1.9
    New parameter ``hyperparam_dtype``, the returned callable outputs a
    ``GradientTransformationExtraArgs`` instead of a ``GradientTransformation``.
  """
  static_args = (
      {static_args} if isinstance(static_args, str) else set(static_args)
  )
  inner_signature = inspect.signature(inner_factory)
  integer_params = _integer_params(inner_signature)

  if not static_args.issubset(inner_signature.parameters):
    raise ValueError(
        "`static_args` must specify a subset of `inner_factory`'s parameters. "
        f'Given `static_args`: {static_args}. `inner_factory` parameters: '
        f'{set(inner_signature.parameters.keys())}'
    )

  @functools.wraps(inner_factory)
  def wrapped_transform(
      *args, **kwargs
  ) -> base.GradientTransformationExtraArgs:
    bound_arguments = inner_signature.bind(*args, **kwargs)
    bound_arguments.apply_defaults()

    sched_hps, numeric_hps, other_hps = {}, {}, {}
    for name, value in bound_arguments.arguments.items():
      # Integer and boolean values of parameters declared as `int` or `bool`
      # are static; see `_is_static_hyperparam`.
      if name in static_args or isinstance(value, bool):
        other_hps[name] = value
      elif name in integer_params and _is_static_hyperparam(value):
        other_hps[name] = _as_static_scalar(value)
      elif isinstance(value, base.StatefulSchedule):
        sched_hps[name] = value
      elif callable(value):
        # pyrefly: ignore[bad-argument-type]
        sched_hps[name] = WrappedSchedule(value)
      elif isinstance(value, (int, float, jax.Array, np.ndarray)):
        numeric_hps[name] = value
      else:
        other_hps[name] = value

    def init_fn(params):
      count = jnp.zeros([], jnp.int32)
      dtype = hyperparam_dtype
      if dtype is None:
        dtype = optax.tree.dtype(params, 'highest')
      # `_convert_floats` casts weak floats (e.g. Python floats) to strongly
      # typed `jax.Array`s of `dtype`, while preserving strong `jax.Array`s.
      hparams = {
          k: jnp.asarray(_convert_floats(v, dtype))
          for k, v in numeric_hps.items()
      }
      hparams_states = {k: f.init() for k, f in sched_hps.items()}
      hparams.update({
          k: _convert_floats(f(hparams_states[k]), dtype)
          for k, f in sched_hps.items()
      })
      return InjectStatefulHyperparamsState(
          count=count,
          hyperparams=hparams,  # pyrefly: ignore[bad-argument-type]
          hyperparams_states=hparams_states,
          inner_state=inner_factory(**other_hps, **hparams).init(params),
      )

    def update_fn(updates, state, params=None, **extra_args):
      # Fallback dtype for non-scheduled entries manually overwritten with
      # Python floats in `state.hyperparams` between steps.
      dtype = hyperparam_dtype
      if dtype is None:
        dtype = optax.tree.dtype(
            updates if params is None else params, 'highest'
        )
      hparams = {
          k: _convert_floats(v, dtype)
          for k, v in state.hyperparams.items()
          if k not in sched_hps
      }
      # Preserve each schedule's initialized dtype from `state.hyperparams` so
      # carry dtypes remain consistent across steps (e.g. in `jax.lax.scan`).
      hparams.update({
          k: _convert_floats(
              f(state.hyperparams_states[k], **extra_args),
              getattr(state.hyperparams[k], 'dtype', dtype),
          )
          for k, f in sched_hps.items()
      })
      hyperparams_states = {
          k: f.update(state.hyperparams_states[k], **extra_args)
          for k, f in sched_hps.items()
      }

      updates, inner_state = base.with_extra_args_support(
          inner_factory(**other_hps, **hparams)
      ).update(updates, state.inner_state, params, **extra_args)

      return updates, InjectStatefulHyperparamsState(
          # pyrefly: ignore[bad-argument-type]
          count=numerics.safe_increment(state.count),
          hyperparams=hparams,
          hyperparams_states=hyperparams_states,
          inner_state=inner_state,
      )

    return base.GradientTransformationExtraArgs(init_fn, update_fn)

  return wrapped_transform


def inject_stateful_hyperparams(
    inner_factory: Callable[..., base.GradientTransformation],
    static_args: Union[str, Iterable[str]] = (),
    hyperparam_dtype: Optional[jnp.dtype] = None,
) -> Callable[..., base.GradientTransformationExtraArgs]:
  """Wrapper to injects stateful hyperparameters into GradientTransformations.

  Similar to `inject_hyperparams`, but supports both passing simple schedules
  that are function exclusively of the step count and also passing stateful
  schedules that rely on a complex internal state. The state updating can rely
  on additional information fed to gradient transformations via extra_args.

  Args:
    inner_factory: a function that returns the inner
      ``optax.GradientTransformation`` with dynamic hyperparameters.
    static_args: a string or iterable of strings specifying which callable
      parameters are not schedules. inject_hyperparams treats all callables as
      schedules by default, so if a hyperparameter is a non-schedule callable,
      you must specify that using this argument. Boolean hyperparameters are
      always static (they are not injected). So are integer values, and
      zero-dimensional NumPy and JAX values of integer dtype, passed for a
      parameter declared as ``int`` or ``bool`` (by annotation or default
      value), since tracing them would break inner factories that use them for
      structural control flow. An integer passed for a float parameter, such as
      ``learning_rate=1``, is still injected.
    hyperparam_dtype: Optional datatype override. If specified, all float
      hyperparameters will be cast to this type.

  Returns:
    A callable that returns a ``optax.GradientTransformation``. This callable
    accepts the same arguments as ``inner_factory``, except you may provide
    schedules in place of the constant arguments.

  .. deprecated:: 0.1.9
    Use :func:`inject_hyperparams` instead.
  """
  # raise deprecationwarning
  warnings.warn(
      'inject_stateful_hyperparams is deprecated, use inject_hyperparams'
      ' instead',
      DeprecationWarning,
  )
  return inject_hyperparams(inner_factory, static_args, hyperparam_dtype)


class WrappedScheduleState(NamedTuple):
  """The state for a wrapped schedule."""

  count: jax.typing.ArrayLike


class WrappedSchedule:
  """A stateful schedule that wraps a stateless schedule."""

  def __init__(self, schedule_fn: base.Schedule):
    self.schedule_fn = schedule_fn

  def init(
      self,
  ) -> WrappedScheduleState:
    return WrappedScheduleState(count=jnp.zeros([], jnp.int32))

  def update(
      self,
      state: WrappedScheduleState,
      **extra_args,
  ) -> WrappedScheduleState:
    del extra_args
    new_count = numerics.safe_increment(state.count)
    return WrappedScheduleState(count=new_count)

  def __call__(
      self,
      state: WrappedScheduleState,
      **extra_args,
  ) -> jax.typing.ArrayLike:
    return self.schedule_fn(state.count)
