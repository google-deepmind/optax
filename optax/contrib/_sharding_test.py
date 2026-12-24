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
"""Sharding and dtype-stability tests for optax.contrib optimizers."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from optax import contrib
from optax._src import alias
from optax._src import test_utils
from optax._src import update
from optax._src import utils

# Set device count before the JAX backend is initialized so that
# jax.make_mesh((8,), ...) works in the tests below.
jax.config.update('jax_num_cpu_devices', 8)

OPTIMIZERS = {
    'acprop': contrib.acprop(1e-3),
    'ademamix': contrib.ademamix(1e-3),
    'adopt': contrib.adopt(1e-2),
    'bf16_master_weights': contrib.bf16_master_weights(alias.adam(1e-3)),
    'cocob': contrib.cocob(),
    'dadapt_adamw': contrib.dadapt_adamw(1e-1),
    'dog': contrib.dog(1.0),
    'dowg': contrib.dowg(1.0),
    'galore': contrib.galore(1e-2, rank=4),
    'madgrad': contrib.madgrad(1e-2),
    'muon': contrib.muon(1e-2),
    'prodigy': contrib.prodigy(1e-1),
    'schedule_free_adamw': contrib.schedule_free_adamw(
        1e-2, warmup_steps=5000
    ),
    'schedule_free_sgd': contrib.schedule_free_sgd(
        1e-2, warmup_steps=5000
    ),
    'simplified_ademamix': contrib.simplified_ademamix(1e-3),
}


class ContribShardingTest(parameterized.TestCase):

  @parameterized.named_parameters(OPTIMIZERS.items())
  def test_state_sharding_type_stable(self, optimizer):
    if utils.parse_version(jax.__version__) < utils.parse_version('0.7.2'):
      self.skipTest('Skipping sharding-in-types test')

    mesh = jax.make_mesh(
        (8,), ('x',), axis_types=(jax.sharding.AxisType.Explicit,)
    )
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(None, 'x')
    )

    with jax.set_mesh(mesh):
      params = jnp.zeros((2, 8, 4), dtype=jnp.bfloat16, out_sharding=sharding)

      state = optimizer.init(params)
      _, state_after_update = optimizer.update(params, state, params)
      test_utils.assert_trees_all_equal(
          jax.tree.map(jax.typeof, state),
          jax.tree.map(jax.typeof, state_after_update),
      )

  def test_bf16_master_weights_remainder_follows_param_sharding(self):
    mesh = jax.make_mesh((8,), ('x',))
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(None, 'x')
    )
    w = jax.random.normal(jax.random.key(0), (16, 64)).astype(jnp.bfloat16)
    params = {'w': w, 'b': jnp.zeros((64,), jnp.float32)}
    opt = contrib.bf16_master_weights(alias.adam(1e-4))

    def train(params):
      @jax.jit
      def step(params, state):
        grads = jax.tree.map(
            lambda p: jnp.sin(p.astype(jnp.float32) * 7).astype(p.dtype),
            params,
        )
        updates, state = opt.update(grads, state, params)
        return update.apply_updates(params, updates), state

      state = jax.jit(opt.init)(params)
      for _ in range(20):
        params, state = step(params, state)
      return params, state

    sharded = dict(params, w=jax.device_put(w, sharding))
    state = opt.init(sharded)
    self.assertEqual(state.remainder['w'].sharding, sharding)
    out, state = train(sharded)
    self.assertTrue(
        state.remainder['w'].sharding.is_equivalent_to(sharding, 2)
    )
    self.assertTrue(out['w'].sharding.is_equivalent_to(sharding, 2))

    ref, ref_state = train(params)
    test_utils.assert_trees_all_equal(
        contrib.bf16_master_params(out, state),
        contrib.bf16_master_params(ref, ref_state),
    )


if __name__ == '__main__':
  absltest.main()
