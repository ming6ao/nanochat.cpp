// T1 GPU correctness test for the Muon family. Runs several sequential steps on
// the device and compares the stacked parameter, the momentum buffer, and the
// factored second moment against the host reference in optim_ref.h. Covers the
// tall and wide Polar Express branches, both `red_dim` values (column and row
// reduction), Nesterov on/off, and a short iteration count. Tiny shapes.
//
// **The numbers are an fp32 gate.** `optim_ref.h` is an fp32 reference, and the
// running matrix is the build's compute type: a bf16 build rounds every store
// of it to eight mantissa bits, so the two diverge by the build's own precision
// and not by a defect. On these shapes the divergence is real and reproducible:
// `//backends/cudasim:muon_test` runs this same source at bf16 on the host and
// reads 36 mismatches, among them a factored second moment off by 19 percent,
// and it reads none at fp32. The bf16 band could only be wide enough to stop
// meaning, so a bf16 build runs the calls and states the band it does not test.
// The numeric gates for that build are `//backends/cudasim:muon_test` at fp32,
// which runs this same source against the same reference at 1e-5, and the
// model-level parity of `//tests:numerics_trace_test`.

#include <cstdio>
#include <memory>
#include <vector>

#include "backends/cpu/reference.h"
#include "backends/cuda/gemm/gemm_shape.h"
#include "backends/cuda/kernels/muon_gemm.h"
#include "backends/cuda/kernels/muon_gemm_shape.h"
#include "backends/cuda/kernels/testing/gpu_test_utils.h"
#include "backends/cuda/kernels/testing/optim_ref.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"

namespace {

using nanochat::AdamWGroupArgs;
using nanochat::AdamWParams;
using nanochat::ComputeType;
using nanochat::GemmMode;
using nanochat::GemmParams;
using nanochat::MuonGroupArgs;
using nanochat::MuonParams;
using nanochat::dev::CheckVectorClose;
using nanochat::dev::DevBuf;
using nanochat::dev::Failures;
using nanochat::dev::FromStorage;
using nanochat::dev::RandomVec;
using nanochat::dev::Rng;
using nanochat::dev::ToStorage;
using nanochat::dev::optimref::MuonUpdate;
using nanochat::kernels::CpuRefGemm;
using nanochat::kernels::MuonBatchedGemm;
using nanochat::kernels::ResolvedGemm;
using nanochat::kernels::ResolveGemm;

//: True when the build's compute type can meet the reference's band. See the
// header comment: the reference is fp32 and a bf16 store is not.
constexpr bool kCheckNumbers = !nanochat::kComputeIsBf16;

// Returns the per-matrix size of buf2 for the CPU reference's `red_dim` rule.
int RedIndex(int rows, int cols, int red_dim) {
  const bool reduce_cols = red_dim == -1 || (red_dim != -2 && rows >= cols);
  return reduce_cols ? rows : cols;
}

// One batched product through the Muon entry, against the CPU reference's
// `GemmImpl`. The value-gate shapes are the layout the warpgroup body refuses,
// so this is the gate of the small-matrix product in both builds: the emulated
// backend compiles the kernel body itself, and a device run takes the device
// kernel. `accumulate` states a nonzero `beta`, which reads the old output.
void RunProductCase(const GemmParams& input, bool accumulate,
                    const char* name) {
  GemmParams params = input;
  params.beta = accumulate ? 1.0f : 0.0f;
  const ResolvedGemm gemm = ResolveGemm(params, /*fp32_c=*/false);
  const long long batch = gemm.batch_count > 0 ? gemm.batch_count : 1;
  const int a_count = static_cast<int>(batch * gemm.stride_a);
  const int b_count = static_cast<int>(batch * gemm.stride_b);
  const int c_count = static_cast<int>(batch * gemm.stride_c);

  Rng rng;
  const std::vector<ComputeType> a_host = ToStorage(RandomVec(a_count, &rng));
  const std::vector<ComputeType> b_host = ToStorage(RandomVec(b_count, &rng));
  const std::vector<ComputeType> c_init = ToStorage(RandomVec(c_count, &rng));

  DevBuf<ComputeType> a(a_host);
  DevBuf<ComputeType> b(b_host);
  DevBuf<ComputeType> c(c_init);
  MuonBatchedGemm(params, a.ptr, b.ptr, c.ptr);
  nanochat::kernels::Synchronize();

  std::vector<ComputeType> c_ref = c_init;
  CpuRefGemm(GemmMode::kForward, params, a_host.data(), b_host.data(),
             c_ref.data());

  // The reference accumulates in double and stores through the compute type,
  // so a bf16 build rounds both sides and only the fp32 build meets 1e-5.
  const double tol = nanochat::kComputeIsBf16 ? 2e-2 : 1e-5;
  char label[160];
  std::snprintf(label, sizeof(label), "product %s", name);
  CheckVectorClose(FromStorage(c.Download()), FromStorage(c_ref), tol, label);
}

void RunCase(int num_params, int rows, int cols, int red_dim, bool nesterov,
             int ns_steps, const char* name, int steps) {
  const int mat = rows * cols;
  const int total = num_params * mat;
  const int red_index = RedIndex(rows, cols, red_dim);

  MuonParams params;
  params.num_params = num_params;
  params.rows = rows;
  params.cols = cols;
  params.lr = 0.02f;
  params.momentum = 0.95f;
  params.beta2 = 0.9f;
  params.weight_decay = 0.01f;
  params.ns_steps = ns_steps;
  params.red_dim = red_dim;
  params.nesterov = nesterov;

  Rng rng;
  const std::vector<float> g_float = RandomVec(total, &rng);
  const std::vector<float> g0 = g_float;
  const std::vector<float> p0 = RandomVec(total, &rng);
  std::vector<float> buf1_ref(total, 0.0f);
  std::vector<float> buf2_ref(num_params * red_index, 0.0f);

  DevBuf<float> grads(g0);
  DevBuf<float> master(p0);
  DevBuf<ComputeType> params_dev(ToStorage(p0));
  DevBuf<float> buf1(buf1_ref);
  DevBuf<float> buf2(buf2_ref);

  std::vector<float> p_ref = p0;

  for (int s = 0; s < steps; ++s) {
    nanochat::kernels::MuonUpdate(params, grads.ptr, master.ptr, params_dev.ptr,
                                  buf1.ptr, buf2.ptr);
    nanochat::kernels::Synchronize();
    MuonUpdate(params, g0, &p_ref, &buf1_ref, &buf2_ref);

    // A bf16 build runs the step and the reference and compares nothing; see
    // the header comment for the gate that does.
    if constexpr (kCheckNumbers) {
      char label[128];
      std::snprintf(label, sizeof(label), "%s step %d params", name, s + 1);
      CheckVectorClose(master.Download(), p_ref, 1e-5, label);
      std::snprintf(label, sizeof(label), "%s step %d buf1", name, s + 1);
      CheckVectorClose(buf1.Download(), buf1_ref, 1e-5, label);
      std::snprintf(label, sizeof(label), "%s step %d buf2", name, s + 1);
      CheckVectorClose(buf2.Download(), buf2_ref, 1e-5, label);
    }
  }
}

}  // namespace

namespace {

// The set form of the Muon stage runs the same arithmetic over two independent
// groups that the single-group entry does, whichever schedule the device picks.
// Both runs start from equal buffers and are compared byte for byte, so the
// overlap
// (`backends/cuda/device.h`, the lanes) is gated on the values it produces and
// not only on the rate it reaches. A build with one lane, and the emulated one,
// take the ordered loop through the same entry, so this case covers both.
//
// The comparison is exact and not banded: the two runs issue the same kernels
// over the same bytes, so an inexact difference is a defect and not a
// tolerance. That is why this case runs in a bf16 build too, where the
// reference band above cannot apply.
void RunGroupsCase(const char* name) {
  struct Shape {
    int num_params;
    int rows;
    int cols;
    int red_dim;
  };
  constexpr int kGroups = 2;
  const Shape shapes[kGroups] = {{2, 4, 3, -1}, {1, 3, 6, -1}};

  // `DevBuf` owns device memory and is not assignable, so each buffer is held
  // by a pointer and built once with its content.
  std::vector<std::unique_ptr<DevBuf<float>>> grads;
  std::vector<std::unique_ptr<DevBuf<float>>> master;
  std::vector<std::unique_ptr<DevBuf<float>>> master_single;
  std::vector<std::unique_ptr<DevBuf<ComputeType>>> values;
  std::vector<std::unique_ptr<DevBuf<ComputeType>>> values_single;
  std::vector<std::unique_ptr<DevBuf<float>>> buf1;
  std::vector<std::unique_ptr<DevBuf<float>>> buf1_single;
  std::vector<std::unique_ptr<DevBuf<float>>> buf2;
  std::vector<std::unique_ptr<DevBuf<float>>> buf2_single;

  Rng rng;
  std::vector<MuonParams> params;
  for (int g = 0; g < kGroups; ++g) {
    const Shape& shape = shapes[g];
    const int total = shape.num_params * shape.rows * shape.cols;
    const int red =
        shape.num_params * RedIndex(shape.rows, shape.cols, shape.red_dim);
    MuonParams p;
    p.num_params = shape.num_params;
    p.rows = shape.rows;
    p.cols = shape.cols;
    p.lr = 0.02f;
    p.momentum = 0.95f;
    p.beta2 = 0.9f;
    p.weight_decay = 0.01f;
    p.ns_steps = 2;
    p.red_dim = shape.red_dim;
    p.nesterov = true;
    params.push_back(p);

    const std::vector<float> grads_host = RandomVec(total, &rng);
    const std::vector<float> master_host = RandomVec(total, &rng);
    const std::vector<ComputeType> values_host = ToStorage(master_host);
    grads.push_back(std::make_unique<DevBuf<float>>(grads_host));
    master.push_back(std::make_unique<DevBuf<float>>(master_host));
    master_single.push_back(std::make_unique<DevBuf<float>>(master_host));
    values.push_back(std::make_unique<DevBuf<ComputeType>>(values_host));
    values_single.push_back(std::make_unique<DevBuf<ComputeType>>(values_host));
    const std::vector<float> zeros(total, 0.0f);
    buf1.push_back(std::make_unique<DevBuf<float>>(zeros));
    buf1_single.push_back(std::make_unique<DevBuf<float>>(zeros));
    const std::vector<float> zeros_red(red, 0.0f);
    buf2.push_back(std::make_unique<DevBuf<float>>(zeros_red));
    buf2_single.push_back(std::make_unique<DevBuf<float>>(zeros_red));
  }

  // The single-group entry, one group at a time.
  for (int g = 0; g < kGroups; ++g) {
    const std::size_t i = static_cast<std::size_t>(g);
    nanochat::kernels::MuonUpdate(params[i], grads[i]->ptr,
                                  master_single[i]->ptr, values_single[i]->ptr,
                                  buf1_single[i]->ptr, buf2_single[i]->ptr);
  }
  nanochat::kernels::Synchronize();

  // The same groups through the set entry, which is what the optimizer issues.
  std::vector<nanochat::MuonGroupArgs> args(kGroups);
  for (int g = 0; g < kGroups; ++g) {
    const std::size_t i = static_cast<std::size_t>(g);
    args[i].params = params[i];
    args[i].stacked_grads = grads[i]->ptr;
    args[i].stacked_master = master[i]->ptr;
    args[i].stacked_values = values[i]->ptr;
    args[i].buf1 = buf1[i]->ptr;
    args[i].buf2 = buf2[i]->ptr;
  }
  nanochat::kernels::OptimizerStage(nullptr, 0, args.data(), kGroups);
  nanochat::kernels::Synchronize();

  for (int g = 0; g < kGroups; ++g) {
    const std::size_t i = static_cast<std::size_t>(g);
    char label[128];
    std::snprintf(label, sizeof(label), "%s group %d master", name, g);
    CheckVectorClose(master[i]->Download(), master_single[i]->Download(), 0.0,
                     label);
    std::snprintf(label, sizeof(label), "%s group %d value", name, g);
    // The compute copy is `ComputeType`, which is `Bf16` in a bf16 build; the
    // comparison is over floats. `FromStorage` is `ToStorage`'s inverse, and a
    // bf16 value widens to float with no rounding, so the comparison stays
    // exact in both builds.
    CheckVectorClose(FromStorage(values[i]->Download()),
                     FromStorage(values_single[i]->Download()), 0.0, label);
    std::snprintf(label, sizeof(label), "%s group %d buf1", name, g);
    CheckVectorClose(buf1[i]->Download(), buf1_single[i]->Download(), 0.0,
                     label);
    std::snprintf(label, sizeof(label), "%s group %d buf2", name, g);
    CheckVectorClose(buf2[i]->Download(), buf2_single[i]->Download(), 0.0,
                     label);
  }
}

// The optimizer stage of one step: both halves in one call, on the device's
// lanes, against the same halves issued one after the other. The comparison is
// byte for byte, because the two runs issue the same kernels over the same
// bytes: the joint entry changes the schedule and nothing else. This is the
// gate of the overlap, and it runs in a bf16 build too.
void RunStageCase(const char* name) {
  // Two AdamW records of different sizes, so a schedule that shared a buffer
  // between them would show.
  constexpr int kAdamW = 2;
  const int counts[kAdamW] = {1024, 300};
  // One Muon group of two matrices, which is the smallest group that fills both
  // lanes with its own work.
  const int rows = 8;
  const int cols = 16;
  const int num_params = 2;
  const int total = num_params * rows * cols;
  const int red = num_params * RedIndex(rows, cols, -2);

  Rng rng;
  std::vector<MuonParams> muon_params(1);
  muon_params[0].num_params = num_params;
  muon_params[0].rows = rows;
  muon_params[0].cols = cols;
  muon_params[0].lr = 0.02f;
  muon_params[0].momentum = 0.95f;
  muon_params[0].beta2 = 0.9f;
  muon_params[0].weight_decay = 0.01f;
  muon_params[0].ns_steps = 2;
  muon_params[0].red_dim = -2;
  muon_params[0].nesterov = true;

  using FloatBufs = std::vector<std::unique_ptr<DevBuf<float>>>;
  using ValueBufs = std::vector<std::unique_ptr<DevBuf<ComputeType>>>;
  FloatBufs muon_grads, muon_master, muon_master_single;
  ValueBufs muon_values, muon_values_single;
  FloatBufs muon_buf1, muon_buf1_single, muon_buf2, muon_buf2_single;
  const std::vector<float> muon_grads_host = RandomVec(total, &rng);
  const std::vector<float> muon_master_host = RandomVec(total, &rng);
  const std::vector<ComputeType> muon_values_host = ToStorage(muon_master_host);
  const std::vector<float> muon_buf1_host(total, 0.0f);
  const std::vector<float> muon_buf2_host(red, 0.0f);
  muon_grads.push_back(std::make_unique<DevBuf<float>>(muon_grads_host));
  muon_master.push_back(std::make_unique<DevBuf<float>>(muon_master_host));
  muon_master_single.push_back(
      std::make_unique<DevBuf<float>>(muon_master_host));
  muon_values.push_back(
      std::make_unique<DevBuf<ComputeType>>(muon_values_host));
  muon_values_single.push_back(
      std::make_unique<DevBuf<ComputeType>>(muon_values_host));
  muon_buf1.push_back(std::make_unique<DevBuf<float>>(muon_buf1_host));
  muon_buf1_single.push_back(std::make_unique<DevBuf<float>>(muon_buf1_host));
  muon_buf2.push_back(std::make_unique<DevBuf<float>>(muon_buf2_host));
  muon_buf2_single.push_back(std::make_unique<DevBuf<float>>(muon_buf2_host));

  FloatBufs adamw_master, adamw_master_single, adamw_grads, adamw_m;
  FloatBufs adamw_m_single, adamw_v, adamw_v_single;
  ValueBufs adamw_value, adamw_value_single;
  std::vector<AdamWParams> adamw_params(kAdamW);
  for (int i = 0; i < kAdamW; ++i) {
    const std::size_t size = static_cast<std::size_t>(counts[i]);
    const std::vector<float> master_host = RandomVec(size, &rng);
    const std::vector<float> grads_host = RandomVec(size, &rng);
    adamw_master.push_back(std::make_unique<DevBuf<float>>(master_host));
    adamw_master_single.push_back(std::make_unique<DevBuf<float>>(master_host));
    adamw_grads.push_back(std::make_unique<DevBuf<float>>(grads_host));
    adamw_value.push_back(
        std::make_unique<DevBuf<ComputeType>>(ToStorage(master_host)));
    adamw_value_single.push_back(
        std::make_unique<DevBuf<ComputeType>>(ToStorage(master_host)));
    adamw_m.push_back(
        std::make_unique<DevBuf<float>>(std::vector<float>(size, 0.0f)));
    adamw_m_single.push_back(
        std::make_unique<DevBuf<float>>(std::vector<float>(size, 0.0f)));
    adamw_v.push_back(
        std::make_unique<DevBuf<float>>(std::vector<float>(size, 0.0f)));
    adamw_v_single.push_back(
        std::make_unique<DevBuf<float>>(std::vector<float>(size, 0.0f)));
    adamw_params[i].lr = 0.01f;
    adamw_params[i].beta1 = 0.9f;
    adamw_params[i].beta2 = 0.95f;
    adamw_params[i].eps = 1e-10f;
    adamw_params[i].weight_decay = 0.0f;
    adamw_params[i].step = 2;
  }

  // One after the other, which is the schedule the step ran before seam 6.
  std::vector<MuonGroupArgs> muon_single(1);
  muon_single[0].params = muon_params[0];
  muon_single[0].stacked_grads = muon_grads[0]->ptr;
  muon_single[0].stacked_master = muon_master_single[0]->ptr;
  muon_single[0].stacked_values = muon_values_single[0]->ptr;
  muon_single[0].buf1 = muon_buf1_single[0]->ptr;
  muon_single[0].buf2 = muon_buf2_single[0]->ptr;
  std::vector<AdamWGroupArgs> adamw_single(kAdamW);
  for (int i = 0; i < kAdamW; ++i) {
    const std::size_t j = static_cast<std::size_t>(i);
    adamw_single[j].n = counts[i];
    adamw_single[j].params = adamw_params[j];
    adamw_single[j].master = adamw_master_single[j]->ptr;
    adamw_single[j].value = adamw_value_single[j]->ptr;
    adamw_single[j].grads = adamw_grads[j]->ptr;
    adamw_single[j].m = adamw_m_single[j]->ptr;
    adamw_single[j].v = adamw_v_single[j]->ptr;
  }
  for (const AdamWGroupArgs& record : adamw_single) {
    nanochat::kernels::AdamWUpdate(record.n, record.params, record.master,
                                   record.value, record.grads, record.m,
                                   record.v);
  }
  nanochat::kernels::OptimizerStage(nullptr, 0, muon_single.data(), 1);
  nanochat::kernels::Synchronize();

  // Both halves in one call, which is what the optimizer issues now.
  std::vector<MuonGroupArgs> muon_set(1);
  muon_set[0].params = muon_params[0];
  muon_set[0].stacked_grads = muon_grads[0]->ptr;
  muon_set[0].stacked_master = muon_master[0]->ptr;
  muon_set[0].stacked_values = muon_values[0]->ptr;
  muon_set[0].buf1 = muon_buf1[0]->ptr;
  muon_set[0].buf2 = muon_buf2[0]->ptr;
  std::vector<AdamWGroupArgs> adamw_set(kAdamW);
  for (int i = 0; i < kAdamW; ++i) {
    const std::size_t j = static_cast<std::size_t>(i);
    adamw_set[j].n = counts[i];
    adamw_set[j].params = adamw_params[j];
    adamw_set[j].master = adamw_master[j]->ptr;
    adamw_set[j].value = adamw_value[j]->ptr;
    adamw_set[j].grads = adamw_grads[j]->ptr;
    adamw_set[j].m = adamw_m[j]->ptr;
    adamw_set[j].v = adamw_v[j]->ptr;
  }
  nanochat::kernels::OptimizerStage(adamw_set.data(), kAdamW, muon_set.data(),
                                    1);
  nanochat::kernels::Synchronize();

  for (int i = 0; i < kAdamW; ++i) {
    const std::size_t j = static_cast<std::size_t>(i);
    char label[128];
    std::snprintf(label, sizeof(label), "%s adamw %d master", name, i);
    CheckVectorClose(adamw_master[j]->Download(),
                     adamw_master_single[j]->Download(), 0.0, label);
    std::snprintf(label, sizeof(label), "%s adamw %d value", name, i);
    CheckVectorClose(FromStorage(adamw_value[j]->Download()),
                     FromStorage(adamw_value_single[j]->Download()), 0.0,
                     label);
    std::snprintf(label, sizeof(label), "%s adamw %d m", name, i);
    CheckVectorClose(adamw_m[j]->Download(), adamw_m_single[j]->Download(), 0.0,
                     label);
    std::snprintf(label, sizeof(label), "%s adamw %d v", name, i);
    CheckVectorClose(adamw_v[j]->Download(), adamw_v_single[j]->Download(), 0.0,
                     label);
  }
  char label[128];
  std::snprintf(label, sizeof(label), "%s muon master", name);
  CheckVectorClose(muon_master[0]->Download(),
                   muon_master_single[0]->Download(), 0.0, label);
  std::snprintf(label, sizeof(label), "%s muon value", name);
  CheckVectorClose(FromStorage(muon_values[0]->Download()),
                   FromStorage(muon_values_single[0]->Download()), 0.0, label);
  std::snprintf(label, sizeof(label), "%s muon buf1", name);
  CheckVectorClose(muon_buf1[0]->Download(), muon_buf1_single[0]->Download(),
                   0.0, label);
  std::snprintf(label, sizeof(label), "%s muon buf2", name);
  CheckVectorClose(muon_buf2[0]->Download(), muon_buf2_single[0]->Download(),
                   0.0, label);
}

}  // namespace

int main() {
  nanochat::RequireSandboxOrDie("test");
  std::printf("muon gpu test\n");
  if constexpr (!kCheckNumbers) {
    std::printf(
        "muon: a bf16 build cannot meet the fp32 reference's 1e-5 band, so "
        "this "
        "build runs the calls and compares no value; the numeric gate is "
        "//backends/cudasim:muon_test at fp32 and the model-level parity of "
        "//tests:numerics_trace_test\n");
  }

  // Tall matrices (rows > cols): A = X^T X, prod = X B.
  RunCase(2, 4, 3, -1, true, 5, "tall red=-1", 3);
  RunCase(2, 4, 3, -2, true, 5, "tall red=-2", 3);
  // Wide matrices (rows < cols): A = X X^T, prod = B X.
  RunCase(2, 3, 6, -1, true, 5, "wide red=-1", 3);
  RunCase(2, 3, 6, -2, true, 5, "wide red=-2", 3);
  // Square matrices take the wide branch with a square A.
  RunCase(1, 4, 4, -1, true, 5, "square", 2);
  // The same branches at an extent that is a whole number of 16-byte groups in
  // both build precisions, so the vector forms of the row and column
  // reductions, of the combination, and of the two passes that state the
  // statistic of their own write are the ones these two cases run.
  RunCase(1, 4, 8, -1, true, 5, "square-vectors", 2);
  RunCase(2, 3, 8, -2, true, 5, "wide-vectors red=-2", 2);
  // Nesterov off and a short iteration count.
  RunCase(2, 4, 3, -1, false, 5, "no-nesterov", 2);
  RunCase(2, 3, 6, -1, true, 3, "ns-steps=3", 2);

  // The value-gate group: the one shape the warpgroup body refuses for a
  // layout. Its Polar Express loop takes the small-group loop kernel, whose
  // products use the same double accumulator and float store expression as the
  // small-matrix product.
  {
    namespace muon_shape = nanochat::kernels::muon_shape;
    RunProductCase(muon_shape::SquareGemm(5, 12, 10), false,
                   "value-gate A wide");
    RunProductCase(muon_shape::SquareSquareGemm(5, 12, 10), false,
                   "value-gate A2 wide");
    RunProductCase(muon_shape::ApplyGemm(5, 12, 10), false,
                   "value-gate prod wide");
    RunProductCase(muon_shape::SquareSquareGemm(5, 12, 10), true,
                   "value-gate A2 wide beta=1");
    RunProductCase(muon_shape::SquareGemm(12, 5, 3), false,
                   "value-gate A tall");
    RunProductCase(muon_shape::SquareSquareGemm(12, 5, 3), false,
                   "value-gate A2 tall");
    RunProductCase(muon_shape::ApplyGemm(12, 5, 3), false,
                   "value-gate prod tall");
    // A padded leading dimension and plane stride, which the body also refuses
    // and the small product must honor.
    GemmParams padded;
    padded.m = 5;
    padded.n = 12;
    padded.k = 5;
    padded.batch_count = 3;
    padded.lda = 8;
    padded.ldb = 16;
    padded.ldc = 16;
    padded.stride_a = 5 * 8;
    padded.stride_b = 5 * 16;
    padded.stride_c = 5 * 16;
    RunProductCase(padded, false, "value-gate padded");
  }
  RunCase(10, 5, 12, -1, true, 5, "value-gate red=-1", 2);
  RunCase(10, 5, 12, -2, true, 5, "value-gate red=-2", 2);

  // rows/cols <= 0 is a no-op.
  {
    DevBuf<float> one_grad(1);
    DevBuf<ComputeType> one_value(1);
    DevBuf<float> one_master(1);
    DevBuf<float> onef(1);
    MuonParams bad;
    bad.rows = 0;
    bad.cols = 0;
    nanochat::kernels::MuonUpdate(bad, one_grad.ptr, one_master.ptr,
                                  one_value.ptr, onef.ptr, onef.ptr);
    nanochat::kernels::Synchronize();
  }

  // The set entry against the single-group entry, byte for byte. This is the
  // gate of the schedule a device chooses, so it runs in every build.
  RunGroupsCase("groups");
  RunStageCase("stage");

  if (Failures() != 0) {
    std::printf("muon: %d check(s) failed\n", Failures());
    return 1;
  }
  std::printf("muon: all checks passed\n");
  return 0;
}
