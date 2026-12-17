// The rate report of the Muon optimizer family. It states two parts of the
// optimizer step, and `--parts stage|sync|all` selects them.
//
// **The stage part** (phase `optimizer`) states these kinds of row:
//
//   polar:<shape>:<rows>x<cols>
//       the five Polar Express iterations of one stacked shape group: three
//       batched GEMMs each, with the shapes and the flags `MuonUpdate` issues.
//   polar:<shape>:step
//       every group in the optimizer's order, so the row is the step's
//       orthogonalisation cost alone.
//   muon:<shape>:step
//       one `MuonUpdate` per group over the same buffers `src/optim/optim.cc`
//       passes, so the row is the whole optimizer phase of one step, at zero,
//       one, and five Polar Express iterations. The zero row is the rest of
//       the arithmetic, so the difference against five is the loop's own
//       cost.
//   muon_set:<shape>:step
//       the same phase through `OptimizerStage` with no AdamW half, which is
//       the set form of the Muon stage. The backend chooses how many groups it
//       fills the device with at once, so the pair against `muon:<shape>:step`
//       is the schedule's effect alone: same groups, same buffers, same
//       arithmetic.
//
// Every row also carries its model FLOPs utilization: the achieved rate over
// the peak dense rate of the running GPU at the build's compute precision. The
// report supplies it, so this file names no device and no rate:
// `BenchReport::UseDevicePeak` reads the GPU, and `--peak GFLOP/s` overrides
// it when the table does not hold the GPU.
//
// Every group is the grouped shape `src/optim/optim.cc` builds: the query and
// output projections of one shape, the key and value projections of another,
// and the two MLP matrices of two more, plus the value gate. The arithmetic
// count is the necessary count of the three GEMMs of each iteration, so the
// rate is what the plan divides by.
//
// **The sync part** (phase `sync`) states what one dispatch costs, so a reader
// can tell a launch floor from a rate: an empty launch at one block, at the
// resident grid, and at the thousands of blocks a full batched launch needs;
// one cooperative launch of the resident grid; and one grid barrier at two grid
// sizes. Its extras state the trade of one Polar Express iteration, which is
// five launches at the full grid against one launch plus three barriers.
//
// One run states one document: the stage rows of every size named, then the
// sync rows if `--parts` asks for them.
//
// The shapes default to the two profiles the plan measures: `h100` and `anchor_reference`.
// `--sizes` selects them, and `--layers`, `--hidden`, `--heads`, and
// `--kv-heads` build another.
//
// Run it through the broker, never directly:
//
//   tools/nanochat bench -- bazel-bin/backends/cuda/kernels/muon_benchmark
//   tools/nanochat bench -- .../muon_benchmark --sizes anchor_reference --json
//   tools/nanochat bench -- .../muon_benchmark --parts all --json
//
// See backends/cuda/kernels/README.md and

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/muon_fused.h"
#include "backends/cuda/kernels/muon_gemm.h"
#include "backends/cuda/kernels/testing/bench_protocol.h"
#include "backends/cuda/kernels/testing/bench_utils.h"
#include "backends/cuda/kernels/testing/gpu_test_utils.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"

namespace {

using nanochat::ComputeType;
using nanochat::GemmMode;
using nanochat::GemmParams;
using nanochat::MuonGroupArgs;
using nanochat::MuonParams;
using nanochat::dev::BenchDeviceName;
using nanochat::dev::BenchOptions;
using nanochat::dev::BenchReport;
using nanochat::dev::DevBuf;
using nanochat::dev::EventTimer;
using nanochat::kernels::MuonFusedDriver;
using nanochat::kernels::MuonFusedDriverName;
using nanochat::kernels::MuonFusedOptions;
using nanochat::kernels::MuonFusedPartialDoubles;
using nanochat::kernels::MuonFusedRun;
using nanochat::kernels::MuonFusedScratchFloats;
using nanochat::kernels::MuonFusedUpdate;
using nanochat::kernels::MuonFusedWorkspaceElements;

// --- The sync part ---------------------------------------------------------
//
// The dispatch rank of the optimizer step. It states what one launch costs and
// what one grid barrier costs, at the grid sizes an optimizer step uses, so a
// reader can tell a launch floor from a rate. The arithmetic of the step is the
// stage part's subject; this part measures no product at all.

namespace cg = cooperative_groups;

// The threads of one probe block, and the barriers one cooperative launch runs.
// The barrier count is large enough that the launch cost is a small part of the
// difference it divides out.
constexpr int kSyncThreads = 256;
constexpr int kBarriersPerLaunch = 64;

// The empty kernel stands in for a real launch: one block, one dependent
// dispatch. It writes nothing reachable, but the compiler cannot tell.
__global__ void EmptyKernel(float* sink) {
  if (blockIdx.x == 0xffffffffu && threadIdx.x == 0) sink[0] = 1.0f;
}

// `iterations` grid-wide barriers and no arithmetic, so the difference against
// zero iterations is the barrier itself.
__global__ void BarrierKernel(int iterations, float* sink) {
  const cg::grid_group grid = cg::this_grid();
  for (int i = 0; i < iterations; ++i) grid.sync();
  if (iterations < 0) sink[0] = 1.0f;
}

// One measurement with no flush: an empty launch reads no operand, so the
// second-level cache cannot change its answer.
template <typename Fn>
nanochat::dev::Timing TimeNoFlush(nanochat::dev::WindowTimer* timer,
                                  const BenchOptions& options, int iters,
                                  Fn&& call) {
  return nanochat::dev::TimeWithFlush(
      timer, call, iters, std::max(1, options.rounds),
      std::max(0, options.warmup), nullptr, 0.0);
}

// One row of the sync part: the two rows the report states for one timing, with
// the family's own identity and no rate, because a launch issues no arithmetic.
void AddSyncRow(BenchReport* report, nanochat::dev::WindowTimer* timer,
                const BenchOptions& options, const std::string& name,
                const std::string& shape, int iters, double* micros,
                std::function<void()> call) {
  const nanochat::dev::Timing timing = TimeNoFlush(timer, options, iters, call);
  *micros = 1e3 * timing.min_ms;
  nanochat::BenchRow row;
  row.name = name;
  row.shape = shape;
  row.family = "muon_orthogonalisation";
  row.phase = "sync";
  nanochat::dev::AddTiming(report, row, timing, /*flops=*/0.0);
}

// The sync part of one run. Allocates its own sink, states its rows in
// `report`, and prints the console lines unless the run asked for a document
// alone.
void RunSync(const BenchOptions& options, BenchReport* report, bool verbose) {
  int device = 0;
  nanochat::cuda_backend::CheckCuda(cudaGetDevice(&device), "cudaGetDevice");
  cudaDeviceProp props{};
  nanochat::cuda_backend::CheckCuda(cudaGetDeviceProperties(&props, device),
                                    "cudaGetDeviceProperties");
  const int sm_count = props.multiProcessorCount;

  int coop_supported = 0;
  nanochat::cuda_backend::CheckCuda(
      cudaDeviceGetAttribute(&coop_supported, cudaDevAttrCooperativeLaunch,
                             device),
      "cudaDevAttrCooperativeLaunch");
  // The resident grid: the whole grid a persistent fused kernel may launch, and
  // the only grid a cooperative launch may use, so one barrier row states it.
  int resident_per_sm = 0;
  nanochat::cuda_backend::CheckCuda(
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &resident_per_sm, BarrierKernel, kSyncThreads, 0),
      "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
  const int resident = resident_per_sm * sm_count;
  const int wide = 4000;

  DevBuf<float> sink(64);
  nanochat::dev::WindowTimer timer;
  double empty_one = 0.0;
  double empty_resident = 0.0;
  double empty_wide = 0.0;

  // What one dispatch costs, at the three grid sizes a step uses.
  AddSyncRow(report, &timer, options, "launch:empty:one", "1 block", 200,
             &empty_one, [&] {
               nanochat::cuda_backend::Launch(EmptyKernel, dim3(1),
                                              dim3(kSyncThreads), 0, sink.ptr);
             });
  AddSyncRow(report, &timer, options, "launch:empty:resident",
             std::to_string(resident) + " blocks", 200, &empty_resident, [&] {
               nanochat::cuda_backend::Launch(EmptyKernel, dim3(resident),
                                              dim3(kSyncThreads), 0, sink.ptr);
             });
  AddSyncRow(report, &timer, options, "launch:empty:wide",
             std::to_string(wide) + " blocks", 200, &empty_wide, [&] {
               nanochat::cuda_backend::Launch(EmptyKernel, dim3(wide),
                                              dim3(kSyncThreads), 0, sink.ptr);
             });

  if (coop_supported == 0) {
    if (verbose) {
      std::printf(
          "muon sync: no cooperative launch on this GPU, so no barrier row\n");
    }
    return;
  }

  const auto coop = [&](int blocks, int iterations) {
    return [&sink, blocks, iterations] {
      int count = iterations;
      void* args[] = {&count, &sink.ptr};
      const cudaError_t status = cudaLaunchCooperativeKernel(
          reinterpret_cast<void*>(BarrierKernel), dim3(blocks),
          dim3(kSyncThreads), args, 0, nullptr);
      (void)status;
      nanochat::cuda_backend::CheckLastError("cooperative launch");
    };
  };

  double coop_zero = 0.0;
  AddSyncRow(report, &timer, options, "launch:coop:resident",
             std::to_string(resident) + " blocks, 0 barriers", 3, &coop_zero,
             coop(resident, 0));
  double coop_many = 0.0;
  AddSyncRow(report, &timer, options, "sync:barrier:resident",
             std::to_string(resident) + " blocks x " +
                 std::to_string(kBarriersPerLaunch) + " barriers",
             3, &coop_many, coop(resident, kBarriersPerLaunch));
  const double barrier_us = (coop_many - coop_zero) / kBarriersPerLaunch;

  // The trade of one Polar Express iteration: five launches at a full batched
  // grid, against one launch at the resident grid plus three barriers.
  const double five_launch_us = 5.0 * empty_wide;
  const double fused_launch_us = empty_resident + 3.0 * barrier_us;
  report->SetExtra("us:iteration:five_launch", five_launch_us);
  report->SetExtra("us:iteration:fused_launch", fused_launch_us);
  report->SetExtra("us:iteration:sync_gain", five_launch_us - fused_launch_us);
  report->SetExtraInt("resident_blocks", resident);

  if (verbose) {
    std::printf(
        "muon sync: %s, %d SMs (sm_%d%d), %d blocks resident for a %d-thread "
        "block\n",
        BenchDeviceName().c_str(), sm_count, props.major, props.minor, resident,
        kSyncThreads);
    std::printf("  launch gap, 1 block      : %7.3f us\n", empty_one);
    std::printf("  launch gap, %-4d blocks   : %7.3f us\n", resident,
                empty_resident);
    std::printf("  launch gap, %-4d blocks   : %7.3f us\n", wide, empty_wide);
    std::printf("  grid barrier, %-4d blocks : %7.3f us\n", resident,
                barrier_us);
    std::printf(
        "  per iteration: five launches %.3f us against one launch plus three "
        "barriers %.3f us, net %.3f us\n\n",
        five_launch_us, fused_launch_us, five_launch_us - fused_launch_us);
  }
}

// The sizes a run names, in the order it spells them.
std::vector<std::string> SplitList(const std::string& text) {
  std::vector<std::string> items;
  std::string current;
  for (char c : text) {
    if (c == ',') {
      if (!current.empty()) items.push_back(current);
      current.clear();
    } else if (c != ' ') {
      current.push_back(c);
    }
  }
  if (!current.empty()) items.push_back(current);
  return items;
}

constexpr char kUsage[] =
    "usage: muon_benchmark [--parts stage|sync|lanes|all] [--sizes h100,anchor_reference] "
    "[--layers N --hidden N --heads N --kv-heads N] [--muon] [--peak GFLOP/s]";

// The Polar Express iteration count of the reference recipe.
constexpr int kPolarIters = 5;

// One stacked shape group: `num_params` matrices of `rows` by `cols`, which is
// the layout `MuonUpdate` reads.
struct Group {
  int num_params = 0;
  int rows = 0;
  int cols = 0;
};

// One model shape, named by the job profile it comes from.
struct Profile {
  const char* name;
  int layers;
  int hidden;
  int heads;
  int kv_heads;
  // The model shape this group set is, in the spelling `tools/nanochat
  // roofline` states on its rows (`ShapeString` in
  // `src/harness/performance_model.cc`): `B`, `T`, `H`, `KV`, `D`, `wl`, `L` in
  // that order. The benchmark states it on its step row so
  // `tools/nanochat attain` joins that row to the bound it belongs to, and a
  // join is the only way a fraction is produced (`docs/roofline.md`, the
  // attainment record). Empty when the group set is not a model shape's set:
  // the `h100` row here is eight heads at hidden 512, which is a probe shape
  // and not the profile of the same name in `python/nanochat_cpp/pipeline.py`.
  const char* model_shape;
};

constexpr Profile kProfiles[] = {
    {"h100", 8, 512, 8, 4, ""},
    {"anchor_reference", 20, 1280, 10, 5, "B=27 T=2048 H=10 KV=5 D=128 wl=mixed L=20"},
};

// The Muon groups of one model shape, in the ascending shape order
// `NanochatOptimizer::Build` uses. `src/graph/model.cc` creates two matrices of
// `query_dim` by `hidden` per layer, two of `kv_dim` by `hidden`, one of
// `hidden` by `hidden`, and the two MLP matrices; `has_value_embedding` puts
// the value gate on half of the layers.
std::vector<Group> GroupsFor(const Profile& profile) {
  const int head_dim = profile.hidden / profile.heads;
  const int query_dim = profile.heads * head_dim;
  const int kv_dim = profile.kv_heads * head_dim;
  const int mlp_dim = 4 * profile.hidden;
  const int value_gate_layers = profile.layers / 2;
  // `kVeGateChannels` of src/graph/ops.h, the value gate's column extent.
  constexpr int kVeGateChannels = 12;

  std::map<std::pair<int, int>, int> counts;
  counts[std::make_pair(query_dim, profile.hidden)] += profile.layers;
  counts[std::make_pair(kv_dim, profile.hidden)] += 2 * profile.layers;
  counts[std::make_pair(profile.hidden, profile.hidden)] += profile.layers;
  counts[std::make_pair(mlp_dim, profile.hidden)] += profile.layers;
  counts[std::make_pair(profile.hidden, mlp_dim)] += profile.layers;
  counts[std::make_pair(profile.kv_heads, kVeGateChannels)] +=
      value_gate_layers;

  std::vector<Group> groups;
  for (const auto& entry : counts) {
    if (entry.second <= 0) continue;
    groups.push_back(
        Group{entry.second, entry.first.first, entry.first.second});
  }
  return groups;
}

std::int64_t Mat(const Group& group) {
  return static_cast<std::int64_t>(group.rows) * group.cols;
}

std::int64_t Total(const Group& group) {
  return static_cast<std::int64_t>(group.num_params) * Mat(group);
}

// The Polar Express working set of one group: the reduction extent squared,
// stacked over the group.
std::int64_t MinTotal(const Group& group) {
  const std::int64_t min_dim = std::min(group.rows, group.cols);
  return static_cast<std::int64_t>(group.num_params) * min_dim * min_dim;
}

// One Polar Express iteration's necessary arithmetic: `A = X^T X` (or
// `X X^T`), `A2 = A A`, and `prod = X B` (or `B X`), each `2 * m * n * k` per
// matrix.
double IterationFlops(const Group& group) {
  const double rows = group.rows;
  const double cols = group.cols;
  const double min_dim = std::min(rows, cols);
  const double max_dim = std::max(rows, cols);
  const double a_mat = 2.0 * min_dim * min_dim * max_dim;
  const double a2_mat = 2.0 * min_dim * min_dim * min_dim;
  const double prod = 2.0 * rows * cols * min_dim;
  return static_cast<double>(group.num_params) * (a_mat + a2_mat + prod);
}

// One Polar Express iteration over one group, with the shapes and the flags of
// `muon.cu`. The working set is `[x | prod | a | b]` from one allocation, which
// is the layout both `MuonUpdate` paths slice, and `total` and `min_total` are
// that group's, so the caller sizes the allocation for the widest group and
// reuses it. The `a * a` product lands in `b` and the combination runs in place
// there, so no `a2` buffer exists to size.
void PolarIteration(const Group& group, ComputeType* x, ComputeType* prod,
                    ComputeType* a, ComputeType* b) {
  const std::int64_t mat = Mat(group);
  const std::int64_t min_sq = std::min(group.rows, group.cols);
  const bool tall = group.rows > group.cols;
  for (int it = 0; it < kPolarIters; ++it) {
    if (tall) {
      GemmParams ga;
      ga.m = group.cols;
      ga.n = group.cols;
      ga.k = group.rows;
      ga.batch_count = group.num_params;
      ga.transpose_a = true;
      ga.stride_a = mat;
      ga.stride_b = mat;
      ga.stride_c = min_sq * min_sq;
      nanochat::kernels::MuonBatchedGemm(ga, x, x, a);

      GemmParams ga2;
      ga2.m = group.cols;
      ga2.n = group.cols;
      ga2.k = group.cols;
      ga2.batch_count = group.num_params;
      ga2.stride_a = min_sq * min_sq;
      ga2.stride_b = min_sq * min_sq;
      ga2.stride_c = min_sq * min_sq;
      nanochat::kernels::MuonBatchedGemm(ga2, a, a, b);

      GemmParams gp;
      gp.m = group.rows;
      gp.n = group.cols;
      gp.k = group.cols;
      gp.batch_count = group.num_params;
      gp.stride_a = mat;
      gp.stride_b = min_sq * min_sq;
      gp.stride_c = mat;
      nanochat::kernels::MuonBatchedGemm(gp, x, b, prod);
    } else {
      GemmParams ga;
      ga.m = group.rows;
      ga.n = group.rows;
      ga.k = group.cols;
      ga.batch_count = group.num_params;
      ga.transpose_b = true;
      ga.stride_a = mat;
      ga.stride_b = mat;
      ga.stride_c = min_sq * min_sq;
      nanochat::kernels::MuonBatchedGemm(ga, x, x, a);

      GemmParams ga2;
      ga2.m = group.rows;
      ga2.n = group.rows;
      ga2.k = group.rows;
      ga2.batch_count = group.num_params;
      ga2.stride_a = min_sq * min_sq;
      ga2.stride_b = min_sq * min_sq;
      ga2.stride_c = min_sq * min_sq;
      nanochat::kernels::MuonBatchedGemm(ga2, a, a, b);

      GemmParams gp;
      gp.m = group.rows;
      gp.n = group.cols;
      gp.k = group.rows;
      gp.batch_count = group.num_params;
      gp.stride_a = min_sq * min_sq;
      gp.stride_b = mat;
      gp.stride_c = mat;
      nanochat::kernels::MuonBatchedGemm(gp, b, x, prod);
    }
  }
}

// One group's parameter and optimizer-state buffers, sized like the ones
// `NanochatOptimizer::Build` allocates.
struct GroupState {
  explicit GroupState(const Group& group)
      : values(static_cast<int>(Total(group))),
        master(static_cast<int>(Total(group))),
        grads(static_cast<int>(Total(group))),
        buf1(static_cast<int>(Total(group))),
        buf2(static_cast<int>(
            static_cast<std::int64_t>(group.num_params) *
            (group.rows >= group.cols ? group.rows : group.cols))) {}

  DevBuf<ComputeType> values;
  DevBuf<float> master;
  DevBuf<float> grads;
  DevBuf<float> buf1;
  DevBuf<float> buf2;
};

std::string ShapeLabel(const Profile& profile) { return profile.name; }

std::string GroupLabel(const Group& group) {
  return std::to_string(group.rows) + "x" + std::to_string(group.cols);
}

// The parameters of one group, with the scalars `NanochatOptimizer::Step`
// resolves for these tests.
MuonParams GroupParams(const Group& group, int ns_steps) {
  MuonParams p;
  p.num_params = group.num_params;
  p.rows = group.rows;
  p.cols = group.cols;
  p.lr = 0.02f;
  p.momentum = 0.95f;
  p.beta2 = 0.9f;
  p.weight_decay = 0.01f;
  p.ns_steps = ns_steps;
  p.red_dim = group.rows >= group.cols ? -1 : -2;
  p.nesterov = true;
  return p;
}

// One `MuonUpdate` call, which is whichever path the shape rule selects.
void RunMuon(const Group& group, GroupState& state, int ns_steps) {
  const MuonParams p = GroupParams(group, ns_steps);
  nanochat::kernels::MuonUpdate(p, state.grads.ptr, state.master.ptr,
                                state.values.ptr, state.buf1.ptr,
                                state.buf2.ptr);
}

// One fused call over the same buffers, so the two rows of a group differ only
// in the path. `options.driver` is `kAuto`, which is what `MuonUpdate` asks
// for.
MuonFusedRun RunMuonFused(const Group& group, GroupState& state, int ns_steps,
                          ComputeType* workspace, float* scratch,
                          double* partials) {
  const MuonParams p = GroupParams(group, ns_steps);
  MuonFusedOptions options;
  return MuonFusedUpdate(p, state.grads.ptr, state.master.ptr, state.values.ptr,
                         state.buf1.ptr, state.buf2.ptr, workspace, scratch,
                         partials, options);
}

// The statistics scratch and the double partials the fused path needs, sized
// for the widest group of a profile.
std::size_t FusedScratchLen(const std::vector<Group>& groups) {
  std::size_t len = 0;
  for (const Group& group : groups) {
    len = std::max<std::size_t>(
        len, MuonFusedScratchFloats(group.num_params, group.rows, group.cols));
  }
  return len;
}

std::size_t FusedPartialsLen(const std::vector<Group>& groups) {
  std::size_t len = 0;
  for (const Group& group : groups) {
    len = std::max<std::size_t>(
        len, MuonFusedPartialDoubles(group.num_params, group.rows, group.cols));
  }
  return len;
}

struct Bench {
  Profile profile;
  std::vector<Group> groups;
  std::vector<std::unique_ptr<GroupState>> states;
  DevBuf<ComputeType> workspace;  // [x | prod | a | b], widest group
  DevBuf<float> fused_scratch;    // [stat | vmean | scale], widest group
  DevBuf<double> fused_partials;  // the blocked passes' partials, widest group

  Bench(const Profile& p, std::vector<Group> g, std::size_t workspace_len)
      : profile(p),
        groups(std::move(g)),
        workspace(static_cast<int>(workspace_len)),
        fused_scratch(static_cast<int>(FusedScratchLen(groups))),
        fused_partials(static_cast<int>(FusedPartialsLen(groups))) {
    for (const Group& group : groups) {
      states.push_back(std::make_unique<GroupState>(group));
    }
  }

  // The workspace slices of one group, at that group's offsets, in a caller's
  // own workspace. Two lanes that run products at the same time need two of
  // these: one slice is written while the other lane reads the second.
  static void SliceAt(ComputeType* base, const Group& group, ComputeType** x,
                      ComputeType** prod, ComputeType** a, ComputeType** b) {
    const std::int64_t total = Total(group);
    const std::int64_t min_total = MinTotal(group);
    *x = base;
    *prod = *x + total;
    *a = *prod + total;
    *b = *a + min_total;
  }

  // The workspace slices of one group, at that group's offsets.
  void Slice(const Group& group, ComputeType** x, ComputeType** prod,
             ComputeType** a, ComputeType** b) const {
    SliceAt(workspace.ptr, group, x, prod, a, b);
  }

  // The products of every group: the fifteen batched calls of the five Polar
  // Express iterations, over the given workspace, which is what the `polar:`
  // rows time. `base` selects the workspace, because two lanes running
  // products at the same time must not share one.
  void Products(ComputeType* base) {
    for (const Group& group : groups) {
      ComputeType *x, *prod, *a, *b;
      SliceAt(base, group, &x, &prod, &a, &b);
      PolarIteration(group, x, prod, a, b);
    }
  }

  // Every pass of the stage that is not one of those products: the momentum,
  // the two whole-matrix statistics, the row equilibration, the two
  // renormalisation scales, the variance reduction, and the update. It is
  // `MuonUpdate` at zero Polar Express iterations, which is the row set the
  // `muon:...:step` row at `ns=0` states, and it runs out of the calling
  // lane's own cached workspace.
  void Elementwise(int ns_steps) {
    for (std::size_t i = 0; i < groups.size(); ++i) {
      RunMuon(groups[i], *states[i], ns_steps);
    }
  }

  long long TotalElements() const {
    long long total = 0;
    for (const Group& group : groups) total += Total(group);
    return total;
  }

  nanochat::dev::Timing PolarStepMs(const BenchOptions& opt) {
    EventTimer timer;
    return timer.Measure(
        [&] {
          for (const Group& group : groups) {
            ComputeType *x, *prod, *a, *b;
            Slice(group, &x, &prod, &a, &b);
            PolarIteration(group, x, prod, a, b);
          }
        },
        opt);
  }

  // One group's fused step, and the whole fused optimizer phase, over the same
  // buffers the multi-launch rows use. The driver that ran is reported, because
  // a GPU that refuses the cooperative launch answers with the phase driver.
  nanochat::dev::Timing FusedGroupMs(const BenchOptions& opt, std::size_t index,
                                     int ns_steps, MuonFusedDriver* driver) {
    MuonFusedRun run;
    EventTimer timer;
    const nanochat::dev::Timing ms = timer.Measure(
        [&] {
          run = RunMuonFused(groups[index], *states[index], ns_steps,
                             workspace.ptr, fused_scratch.ptr,
                             fused_partials.ptr);
        },
        opt);
    if (driver != nullptr) *driver = run.driver;
    return ms;
  }

  nanochat::dev::Timing FusedStepMs(const BenchOptions& opt, int ns_steps,
                                    MuonFusedDriver* driver) {
    MuonFusedRun run;
    EventTimer timer;
    const nanochat::dev::Timing ms = timer.Measure(
        [&] {
          for (std::size_t i = 0; i < groups.size(); ++i) {
            run = RunMuonFused(groups[i], *states[i], ns_steps, workspace.ptr,
                               fused_scratch.ptr, fused_partials.ptr);
          }
        },
        opt);
    if (driver != nullptr) *driver = run.driver;
    return ms;
  }

  // One group's optimizer phase at `ns_steps` iterations.
  nanochat::dev::Timing MuonGroupMs(const BenchOptions& opt, std::size_t index,
                                    int ns_steps) {
    EventTimer timer;
    return timer.Measure(
        [&] {
          const Group& group = groups[index];
          GroupState& state = *states[index];
          RunMuon(group, state, ns_steps);
        },
        opt);
  }

  // The whole optimizer phase of one step, over every group, at `ns_steps`
  // Polar Express iterations. Zero iterations leaves the momentum, the
  // equilibration, the renormalisation, the variance reduction, and the
  // update, so the difference against five is the loop's own cost.
  nanochat::dev::Timing MuonStepMs(const BenchOptions& opt, int ns_steps) {
    EventTimer timer;
    return timer.Measure(
        [&] {
          for (std::size_t i = 0; i < groups.size(); ++i) {
            RunMuon(groups[i], *states[i], ns_steps);
          }
        },
        opt);
  }

  // The same phase through `OptimizerStage` with no AdamW half, which is the
  // set form of the Muon stage. The pair against `MuonStepMs` is the schedule's
  // own effect, because every group runs the same arithmetic over the same
  // buffers.
  nanochat::dev::Timing MuonSetMs(const BenchOptions& opt, int ns_steps) {
    std::vector<MuonGroupArgs> args(groups.size());
    for (std::size_t i = 0; i < groups.size(); ++i) {
      const GroupState& state = *states[i];
      args[i].params = GroupParams(groups[i], ns_steps);
      args[i].stacked_grads = state.grads.ptr;
      args[i].stacked_master = state.master.ptr;
      args[i].stacked_values = state.values.ptr;
      args[i].buf1 = state.buf1.ptr;
      args[i].buf2 = state.buf2.ptr;
    }
    EventTimer timer;
    return timer.Measure(
        [&] {
          nanochat::kernels::OptimizerStage(nullptr, 0, args.data(),
                                            static_cast<int>(args.size()));
        },
        opt);
  }
};

// The widest group's workspace, in `ComputeType` elements. `MuonUpdate` and
// this benchmark slice it as `[x | prod | a | b]`, which is the fused path's
// `MuonFusedWorkspaceElements`; the `a2` slice the family used to carry is
// gone, because `b` holds the `a * a` product in place.
std::int64_t WorkspaceLen(const std::vector<Group>& groups) {
  std::int64_t len = 0;
  for (const Group& group : groups) {
    const std::int64_t needed = static_cast<std::int64_t>(
        MuonFusedWorkspaceElements(group.num_params, group.rows, group.cols));
    len = std::max(len, needed);
  }
  return len;
}

double StepFlops(const std::vector<Group>& groups) {
  double flops = 0.0;
  for (const Group& group : groups) flops += IterationFlops(group);
  return flops * kPolarIters;
}

const Profile* FindProfile(const std::string& name) {
  for (const Profile& profile : kProfiles) {
    if (name == profile.name) return &profile;
  }
  return nullptr;
}

void PrintGroups(const Bench& bench) {
  std::printf("%s: %d layers, hidden %d, %d heads, %d key/value heads\n",
              bench.profile.name, bench.profile.layers, bench.profile.hidden,
              bench.profile.heads, bench.profile.kv_heads);
  for (const Group& group : bench.groups) {
    std::printf("  group %-10s batch %-3d %8.3f MFLOP/step\n",
                GroupLabel(group).c_str(), group.num_params,
                IterationFlops(group) * kPolarIters / 1e6);
  }
  std::printf("  orthogonalisation %8.3f MFLOP/step\n\n",
              StepFlops(bench.groups) / 1e6);
}

}  // namespace

int main(int argc, char** argv) {
  nanochat::RequireSandboxOrDie("bench");

  BenchOptions opt;
  opt.warmup = 1;
  opt.iters = 1;
  opt.rounds = 3;
  std::vector<std::string> wanted = {"h100", "anchor_reference"};
  Profile custom = {"custom", 0, 0, 0, 0, ""};
  bool stage = true;
  bool sync = false;
  bool lanes = false;
  bool muon = false;
  bool verbose = true;
  // The peak rate the MFU column divides by, in GFLOP/s: zero until the GPU's
  // own entry is read, or until `--peak` names one.
  double peak_gflops = 0.0;

  for (int i = 1; i < argc; ++i) {
    const nanochat::BenchParse parsed =
        nanochat::ConsumeBenchOption(argc, argv, &i, &opt);
    if (parsed == nanochat::BenchParse::kConsumed) continue;
    if (parsed != nanochat::BenchParse::kNotMine) {
      return nanochat::BenchUsage(kUsage, parsed);
    }
    const std::string arg(argv[i]);
    auto next = [&](int* out) {
      if (i + 1 < argc) *out = std::atoi(argv[++i]);
    };
    if (arg == "--sizes" || arg == "--profile") {
      // `--profile` is the older spelling, kept so a recorded command runs.
      if (i + 1 >= argc) {
        return nanochat::BenchUsage(kUsage, nanochat::BenchParse::kBadValue);
      }
      wanted = SplitList(argv[++i]);
      if (wanted.empty()) {
        return nanochat::BenchUsage(kUsage, nanochat::BenchParse::kBadValue);
      }
    } else if (arg == "--parts" && i + 1 < argc) {
      const std::string value(argv[++i]);
      if (value == "stage") {
        stage = true;
        sync = false;
        lanes = false;
      } else if (value == "sync") {
        stage = false;
        sync = true;
        lanes = false;
      } else if (value == "lanes") {
        stage = true;
        sync = false;
        lanes = true;
      } else if (value == "all") {
        stage = true;
        sync = true;
        lanes = true;
      } else {
        return nanochat::BenchUsage(kUsage, nanochat::BenchParse::kBadValue);
      }
    } else if (arg == "--layers") {
      next(&custom.layers);
    } else if (arg == "--hidden") {
      next(&custom.hidden);
    } else if (arg == "--heads") {
      next(&custom.heads);
    } else if (arg == "--kv-heads") {
      next(&custom.kv_heads);
    } else if (arg == "--peak" && i + 1 < argc) {
      peak_gflops = std::atof(argv[++i]);
    } else if (arg == "--muon") {
      muon = true;
    } else {
      return nanochat::BenchUsage(kUsage, nanochat::BenchParse::kBadValue);
    }
  }
  // A machine-readable document is the report alone, so the console lines are
  // suppressed beside it.
  if (opt.json) verbose = false;
  if (custom.layers > 0) {
    custom.name = "custom";
    wanted = {"custom"};
  }

  // One report for the run: the stage rows of every size named, then the sync
  // rows when the parts ask for them. One run states one document.
  BenchReport report;
  report.UseDevicePeak(nanochat::dev::BenchDeviceName());
  report.SetStatistic(opt.statistic);
  if (peak_gflops > 0.0) report.SetPeakFlops(peak_gflops * 1e9);
  // The join identity of the roofline report's Muon rows: the family the
  // counter table names. The phase is stated per part, because one run states
  // the optimizer phase and the sync phase of the same step.
  report.SetRowIdentity("muon_orthogonalisation", "optimizer");

  if (stage) {
    if (verbose) {
      std::printf(
          "muon benchmark: compute dtype %s, %d Polar Express iterations\n",
          nanochat::kComputeIsBf16 ? "bf16" : "fp32", kPolarIters);
    }
    for (const std::string& name : wanted) {
      const Profile* profile = name == "custom" ? &custom : FindProfile(name);
      if (profile == nullptr) {
        std::fprintf(stderr, "muon benchmark: unknown size %s\n", name.c_str());
        return 2;
      }
      if (profile->layers <= 0 || profile->hidden <= 0 || profile->heads <= 0 ||
          profile->kv_heads <= 0) {
        std::fprintf(stderr,
                     "muon benchmark: size %s needs --layers, --hidden, "
                     "--heads, and --kv-heads\n",
                     profile->name);
        return 2;
      }

      Bench bench(*profile, GroupsFor(*profile),
                  static_cast<std::size_t>(WorkspaceLen(GroupsFor(*profile))));
      if (verbose) PrintGroups(bench);

      const std::string shape = ShapeLabel(bench.profile);
      for (std::size_t i = 0; i < bench.groups.size(); ++i) {
        const Group& group = bench.groups[i];
        const double flops = IterationFlops(group) * kPolarIters;
        EventTimer timer;
        const nanochat::dev::Timing ms = timer.Measure(
            [&] {
              ComputeType *x, *prod, *a, *b;
              bench.Slice(group, &x, &prod, &a, &b);
              PolarIteration(group, x, prod, a, b);
            },
            opt);
        nanochat::BenchRow row;
        row.name = "polar:" + shape + ":" + GroupLabel(group);
        row.shape = "batch=" + std::to_string(group.num_params);
        nanochat::dev::AddTiming(&report, row, ms, flops);
      }

      const double step_flops = StepFlops(bench.groups);
      const nanochat::dev::Timing polar = bench.PolarStepMs(opt);
      const std::string model_shape = bench.profile.model_shape;
      nanochat::BenchRow step_row;
      step_row.name = "polar:" + shape + ":step";
      // The products are the roofline's `muon_orthogonalisation` row, so the
      // step row states that row's shape and the two join. The `muon:` step
      // rows below keep a descriptive shape: they measure the products beside
      // the elementwise passes, and the bound prices the products only.
      step_row.shape = model_shape.empty()
                           ? std::to_string(bench.groups.size()) + " groups"
                           : model_shape;
      nanochat::dev::AddTiming(&report, step_row, polar, step_flops);

      if (muon) {
        for (std::size_t i = 0; i < bench.groups.size(); ++i) {
          const Group& group = bench.groups[i];
          const double one_flops = IterationFlops(group) * kPolarIters;
          const nanochat::dev::Timing ms =
              bench.MuonGroupMs(opt, i, kPolarIters);
          nanochat::BenchRow row;
          row.name = "muon:" + shape + ":" + GroupLabel(group);
          row.shape = "batch=" + std::to_string(group.num_params);
          nanochat::dev::AddTiming(&report, row, ms, one_flops);
        }
        for (int ns_steps : {0, 1, kPolarIters}) {
          const nanochat::dev::Timing ms = bench.MuonStepMs(opt, ns_steps);
          const double flops = step_flops * ns_steps / kPolarIters;
          nanochat::BenchRow row;
          row.name = "muon:" + shape + ":step";
          row.shape = std::to_string(bench.groups.size()) +
                      " groups, ns=" + std::to_string(ns_steps);
          nanochat::dev::AddTiming(&report, row, ms, flops);
        }
        // The same phase through the set entry, which is what the optimizer
        // issues: one call for every group, and the backend decides how many it
        // fills the device with at once. The `muon_set:` rows against the
        // `muon:` rows are the schedule's own effect, because every group runs
        // the same arithmetic over the same buffers.
        for (int ns_steps : {0, 1, kPolarIters}) {
          const nanochat::dev::Timing ms = bench.MuonSetMs(opt, ns_steps);
          const double flops = step_flops * ns_steps / kPolarIters;
          nanochat::BenchRow row;
          row.name = "muon_set:" + shape + ":step";
          row.shape = std::to_string(bench.groups.size()) +
                      " groups, ns=" + std::to_string(ns_steps);
          nanochat::dev::AddTiming(&report, row, ms, flops);
        }
        // The fused schedule is fp32: its workspace is sized in float elements
        // and its passes load float quads, so a bf16 build must not reach it.
        // One line says why the rows are absent.
        if constexpr (!nanochat::kComputeIsBf16) {
          // The same two measurements through the fused path, over the same
          // buffers. A reader compares `muon:` with `muon_fused:` row by row:
          // the group rows are the decision `MuonFusedSelected` is set from,
          // and the driver in the shape column is the one the GPU answered
          // with.
          for (std::size_t i = 0; i < bench.groups.size(); ++i) {
            const Group& group = bench.groups[i];
            const double one_flops = IterationFlops(group) * kPolarIters;
            MuonFusedDriver driver = MuonFusedDriver::kAuto;
            const nanochat::dev::Timing ms =
                bench.FusedGroupMs(opt, i, kPolarIters, &driver);
            nanochat::BenchRow row;
            row.name = "muon_fused:" + shape + ":" + GroupLabel(group);
            row.shape = "batch=" + std::to_string(group.num_params) +
                        ", driver=" + MuonFusedDriverName(driver);
            nanochat::dev::AddTiming(&report, row, ms, one_flops);
          }
          for (int ns_steps : {0, 1, kPolarIters}) {
            MuonFusedDriver driver = MuonFusedDriver::kAuto;
            const nanochat::dev::Timing ms =
                bench.FusedStepMs(opt, ns_steps, &driver);
            const double flops = step_flops * ns_steps / kPolarIters;
            nanochat::BenchRow row;
            row.name = "muon_fused:" + shape + ":step";
            row.shape = std::to_string(bench.groups.size()) +
                        " groups, ns=" + std::to_string(ns_steps) +
                        ", driver=" + MuonFusedDriverName(driver);
            nanochat::dev::AddTiming(&report, row, ms, flops);
          }
        } else if (verbose) {
          std::printf("muon_fused: skipped, the fused path is fp32 only\n");
        }
      }

      if (lanes) {
        // What one lane can hide behind the other. The products are the
        // compute half of the stage and the elementwise passes are its
        // streaming half, and the two touch no common buffer: a schedule that
        // ran one on each lane at the same time would take the larger of the
        // two rows and not their sum. The rows below state whether this device
        // can do that. `lane:gemm` and `lane:elementwise` are each half alone;
        // `lane:pair` is both at once, in three enqueue orders; and
        // `lane:gemm_two` and `lane:elementwise_two` are the control, where one
        // half is split over both lanes, so a reader can tell two lanes that
        // carry different work from two lanes that are each full.
        //
        // The elementwise half states the traffic of the passes it runs at zero
        // Polar Express iterations: 16 bytes an element for the momentum, 2 for
        // the Frobenius pass, 4 for the row equilibration, 2 for the divisor
        // pass, 4 for the divisor scale, 2 for the renormalisation pass, 4 for
        // its scale, 2 for the mean squares, and 12 for the update, which is 48
        // bytes an element of the grouped stack.
        DevBuf<ComputeType> second(
            static_cast<int>(WorkspaceLen(bench.groups)));
        const double half_flops = step_flops;
        const double elementwise_bytes =
            48.0 * static_cast<double>(bench.TotalElements());
        EventTimer timer;

        const auto gemm_split = [&](int parity) {
          ComputeType* base = parity == 0 ? bench.workspace.ptr : second.ptr;
          for (std::size_t i = static_cast<std::size_t>(parity);
               i < bench.groups.size(); i += 2) {
            ComputeType *x, *prod, *a, *b;
            Bench::SliceAt(base, bench.groups[i], &x, &prod, &a, &b);
            PolarIteration(bench.groups[i], x, prod, a, b);
          }
        };
        const auto elementwise_split = [&](int parity) {
          for (std::size_t i = static_cast<std::size_t>(parity);
               i < bench.groups.size(); i += 2) {
            RunMuon(bench.groups[i], *bench.states[i], 0);
          }
        };
        // Both halves at once, with the elementwise passes on the overlap lane.
        // `order` is 0 for the elementwise half first, 1 for the products
        // first, and 2 for the two halves interleaved group by group, which is
        // the shape a staggered schedule takes.
        const auto pair = [&](int order) {
          nanochat::cuda_backend::LaneWaitForCurrent(1);
          if (order == 2) {
            for (std::size_t i = 0; i < bench.groups.size(); ++i) {
              {
                const nanochat::cuda_backend::LaneScope scope(1);
                RunMuon(bench.groups[i], *bench.states[i], 0);
              }
              ComputeType *x, *prod, *a, *b;
              Bench::SliceAt(bench.workspace.ptr, bench.groups[i], &x, &prod,
                             &a, &b);
              PolarIteration(bench.groups[i], x, prod, a, b);
            }
          } else if (order == 1) {
            bench.Products(bench.workspace.ptr);
            const nanochat::cuda_backend::LaneScope scope(1);
            bench.Elementwise(0);
          } else {
            {
              const nanochat::cuda_backend::LaneScope scope(1);
              bench.Elementwise(0);
            }
            bench.Products(bench.workspace.ptr);
          }
          nanochat::cuda_backend::CurrentWaitForLane(1);
        };

        const auto lane_row =
            [&](const std::string& name, const std::string& label,
                const nanochat::dev::Timing& ms, double flops, double bytes) {
              nanochat::BenchRow row;
              row.name = "lane:" + name + ":" + shape + ":step";
              row.shape = label;
              row.bytes = bytes;
              nanochat::dev::AddTiming(&report, row, ms, flops);
            };
        lane_row(
            "gemm", "products only, lane 0",
            timer.Measure([&] { bench.Products(bench.workspace.ptr); }, opt),
            half_flops, 0.0);
        lane_row("elementwise", "elementwise only, lane 0",
                 timer.Measure([&] { bench.Elementwise(0); }, opt), 0.0,
                 elementwise_bytes);
        lane_row("gemm_two", "products split over both lanes",
                 timer.Measure(
                     [&] {
                       nanochat::cuda_backend::LaneWaitForCurrent(1);
                       {
                         const nanochat::cuda_backend::LaneScope scope(1);
                         gemm_split(1);
                       }
                       gemm_split(0);
                       nanochat::cuda_backend::CurrentWaitForLane(1);
                     },
                     opt),
                 half_flops, 0.0);
        lane_row("elementwise_two", "elementwise split over both lanes",
                 timer.Measure(
                     [&] {
                       nanochat::cuda_backend::LaneWaitForCurrent(1);
                       {
                         const nanochat::cuda_backend::LaneScope scope(1);
                         elementwise_split(1);
                       }
                       elementwise_split(0);
                       nanochat::cuda_backend::CurrentWaitForLane(1);
                     },
                     opt),
                 0.0, elementwise_bytes);
        lane_row("pair", "products + elementwise, elementwise first",
                 timer.Measure([&] { pair(0); }, opt), half_flops, 0.0);
        lane_row("pair_products_first",
                 "products + elementwise, products first",
                 timer.Measure([&] { pair(1); }, opt), half_flops, 0.0);
        lane_row("pair_by_group", "products + elementwise, group by group",
                 timer.Measure([&] { pair(2); }, opt), half_flops, 0.0);
      }
    }
  }

  if (sync) RunSync(opt, &report, verbose);

  report.Print(opt);
  return 0;
}
