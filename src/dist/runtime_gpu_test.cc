// src/dist/runtime_gpu_test.cc -- two device threads that share one GPU.
//
// The gate: the mesh runtime builds two model replicas on two threads that
// share one physical GPU. The threads bind with `SelectDevice`, and the
// backend state is thread-local, so the two replicas must stay equal after a
// step. A broken device binding or shared backend scratch shows a parameter
// mismatch. The collective stages the gradients through the kernel seam, so the
// device pointers never reach the host.
//
// The test needs one accelerator only: the mesh uses the same device index at
// both positions. The `gpu` tag keeps it out of the default CPU test loop;
// `//src/dist:mesh_runtime_test` is the CPU proof.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nanochat/config.h"
#include "nanochat/kernels.h"
#include "nanochat/mesh.h"
#include "nanochat/model.h"
#include "nanochat/sandbox.h"
#include "nanochat/tensor.h"
#include "src/dist/mesh_runtime.h"
#include "tests/test_main.h"

namespace {

using nanochat::ComputeType;
using nanochat::Config;
using nanochat::CopyDir;
using nanochat::MeshRuntime;
using nanochat::MeshRuntimeConfig;
using nanochat::MeshSpec;
using nanochat::Model;
using nanochat::ParamView;

constexpr std::uint64_t kSeed = 20241001;
Config TinyConfig() {
  Config config;
  config.num_layers = 2;
  config.num_heads = 8;
  config.num_kv_heads = 2;
  config.hidden_dim = 32;
  config.seq_len = 8;
  config.vocab_size = 64;
  config.padded_vocab_size = 64;
  config.window_pattern = "SL";
  return config;
}

std::vector<int> MakeIds(int rows, int vocab, int a, int b) {
  std::vector<int> ids(static_cast<std::size_t>(rows));
  for (int i = 0; i < rows; ++i) {
    ids[static_cast<std::size_t>(i)] = (i * a + b) % vocab;
  }
  return ids;
}

// Copies one parameter to the host through the kernel seam, so the value is
// valid on a device backend.
std::vector<ComputeType> HostValues(const ParamView& view) {
  std::vector<ComputeType> host(static_cast<std::size_t>(view.count));
  if (view.count > 0 && view.value != nullptr) {
    nanochat::kernels::Memcpy(
        host.data(), view.value,
        static_cast<std::size_t>(view.count) * sizeof(ComputeType),
        CopyDir::kDeviceToHost);
  }
  return host;
}

void CompareReplicas(const Model& a, const Model& b) {
  const std::vector<ParamView> pa = a.params();
  const std::vector<ParamView> pb = b.params();
  ASSERT_EQ(pa.size(), pb.size())
      << "the replicas have different parameter counts";
  // The replicas must be byte-identical, so a byte compare is exact.
  for (std::size_t i = 0; i < pa.size(); ++i) {
    const std::vector<ComputeType> left = HostValues(pa[i]);
    const std::vector<ComputeType> right = HostValues(pb[i]);
    ASSERT_EQ(left.size(), right.size())
        << "a parameter has a different element count";
    ASSERT_FALSE(!left.empty() &&
                 std::memcmp(left.data(), right.data(),
                             left.size() * sizeof(ComputeType)) != 0)
        << std::string("replica parameter mismatch: ") + pa[i].name;
  }
}

}  // namespace

TEST(RuntimeGpuTest, DeviceThreads) {
  const std::vector<nanochat::DeviceInfo> devices =
      nanochat::EnumerateDevices();
  if (devices.empty() || !devices[0].is_device) {
    GTEST_SKIP() << "no accelerator on this host";
  }
  const int index = devices[0].index;

  const Config model = TinyConfig();
  MeshRuntimeConfig config;
  config.model = model;
  config.batch = 4;
  config.grad_accum = 2;
  config.seq = 8;
  config.seed = kSeed;
  config.scheduler.num_iterations = 2;

  const int rows = config.batch * config.seq;
  const std::vector<int> tokens = MakeIds(rows, model.vocab_size, 7, 3);
  const std::vector<int> targets = MakeIds(rows, model.vocab_size, 11, 5);

  // One replica on one device: the device thread and the model, without the
  // collective.
  {
    const MeshSpec single_mesh = MeshSpec::Data(std::vector<int>{index});
    MeshRuntime single(single_mesh, config);
    single.TrainStep(tokens.data(), targets.data());
  }

  // Two replicas on the same GPU: the in-process collective across two device
  // contexts.
  const MeshSpec mesh = MeshSpec::Data(std::vector<int>{index, index});
  MeshRuntime pair(mesh, config);
  EXPECT_EQ(pair.world_size(), 2) << "world_size is not 2";
  for (int step = 0; step < 2; ++step) {
    pair.TrainStep(tokens.data(), targets.data());
    const nanochat::MeshMetrics& metrics = pair.metrics();
    EXPECT_EQ(static_cast<int>(metrics.loss.size()), pair.world_size())
        << "metrics.loss must hold one entry per replica";
    EXPECT_TRUE((metrics.step_seconds > 0.0f))
        << "step_seconds must be positive";
  }
  CompareReplicas(*pair.model(0), *pair.model(1));
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
