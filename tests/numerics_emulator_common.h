#ifndef NANOCHAT_TESTS_NUMERICS_EMULATOR_COMMON_H_
#define NANOCHAT_TESTS_NUMERICS_EMULATOR_COMMON_H_

// The compact numeric trace for the emulation tier: one small model reaches
// the training, evaluation, generation, SFT, and RL phases without the
// ten-layer cost of the full numeric trace.

#include "nanochat/config.h"
#include "tests/numerics_trace.h"

namespace nanochat {
namespace numerics {

inline Config EmulatorConfig() {
  Config config;
  config.num_layers = 2;
  config.num_heads = 1;
  config.num_kv_heads = 1;
  config.hidden_dim = 128;
  config.seq_len = 8;
  config.vocab_size = 487;
  config.padded_vocab_size = 512;
  config.rope_base = 100000.0f;
  config.window_pattern = "L";
  config.value_embedding = true;
  return config;
}

inline TraceShape EmulatorShape() {
  TraceShape shape;
  shape.seed = 42;
  shape.steps = 1;
  shape.batches = 2;
  shape.eval_steps = 1;
  shape.gen_prompt = 3;
  shape.gen_tokens = 3;
  shape.rl_samples = 2;
  shape.rl_prompt = 3;
  shape.rl_tokens = 3;
  shape.rl_num_passes = 1;
  shape.rl_examples_per_rank = 1;
  return shape;
}

}  // namespace numerics
}  // namespace nanochat

#endif  // NANOCHAT_TESTS_NUMERICS_EMULATOR_COMMON_H_
