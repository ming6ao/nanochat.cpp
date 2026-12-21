// T1 GPU correctness + finite-difference test for the smear family. Tiny shapes
// only. The device result is compared against the host reference in
// testing/smear_ref.h, and the backward is checked by central differences of
// that reference forward, so the kernel answers to the definition and not to a
// second kernel.

#include <cstdio>
#include <vector>

#include "backends/cuda/kernels/testing/gpu_test_utils.h"
#include "backends/cuda/kernels/testing/smear_ref.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"

namespace {

using nanochat::ComputeType;
using nanochat::dev::CheckFiniteDifference;
using nanochat::dev::CheckVectorClose;
using nanochat::dev::DevBuf;
using nanochat::dev::Failures;
using nanochat::dev::FromStorage;
using nanochat::dev::RandomVec;
using nanochat::dev::Rng;
using nanochat::dev::ToStorage;
using nanochat::kernels::SmearParams;
using nanochat::kernels::testing::SmearBackwardRef;
using nanochat::kernels::testing::SmearForwardRef;

// (batch, seq, hidden, channels). The third shape has a width that is not a
// multiple of the gate width, which is the ordinary case.
const SmearParams kShapes[] = {
    {2, 4, 8, 4},
    {1, 6, 12, 3},
    {3, 3, 5, 5},
};

void TestForwardBackward() {
  Rng rng;
  for (const SmearParams& shape : kShapes) {
    const int rows = shape.rows();
    const int hidden = shape.hidden;
    SmearParams params = shape;
    params.lambda = 0.7f;

    const std::vector<float> emb = RandomVec(rows * hidden, &rng);
    const std::vector<float> gate_w = RandomVec(shape.channels, &rng);
    const std::vector<float> dy = RandomVec(rows * hidden, &rng);

    DevBuf<ComputeType> d_emb(ToStorage(emb));
    DevBuf<ComputeType> d_w(ToStorage(gate_w));
    DevBuf<ComputeType> d_x0(rows * hidden);
    DevBuf<float> d_sig(rows);
    nanochat::kernels::SmearForward(params, d_emb.ptr, d_w.ptr, d_x0.ptr,
                                    d_sig.ptr);
    nanochat::kernels::Synchronize();

    std::vector<float> ref_x0(rows * hidden, 0.0f);
    std::vector<float> ref_sig(rows, 0.0f);
    SmearForwardRef(params, emb, gate_w, ref_x0.data(), ref_sig.data());
    CheckVectorClose(FromStorage(d_x0.Download()), ref_x0,
                     nanochat::kComputeIsBf16 ? 1e-2 : 1e-4, "fwd x0");
    CheckVectorClose(d_sig.Download(), ref_sig,
                     nanochat::kComputeIsBf16 ? 1e-2 : 1e-4, "fwd sig");

    // The backward accumulates the two parameter gradients, so seed them with a
    // value the kernel has to add to, exactly as the chain does.
    const std::vector<float> w_seed = RandomVec(shape.channels, &rng);
    const std::vector<float> l_seed = RandomVec(1, &rng);
    DevBuf<float> d_wgrad(shape.channels);
    DevBuf<float> d_lgrad(1);
    d_wgrad.Upload(w_seed);
    d_lgrad.Upload(l_seed);
    DevBuf<ComputeType> d_de(rows * hidden);
    DevBuf<ComputeType> d_dy(ToStorage(dy));
    nanochat::kernels::SmearBackward(params, d_emb.ptr, d_w.ptr, d_sig.ptr,
                                     d_dy.ptr, d_wgrad.ptr, d_lgrad.ptr,
                                     d_de.ptr);
    nanochat::kernels::Synchronize();

    std::vector<float> ref_de(rows * hidden, 0.0f);
    std::vector<float> ref_wgrad = w_seed;
    std::vector<float> ref_lgrad = l_seed;
    SmearBackwardRef(params, emb, gate_w, ref_sig.data(), dy, ref_wgrad.data(),
                     ref_lgrad.data(), ref_de.data());
    CheckVectorClose(FromStorage(d_de.Download()), ref_de,
                     nanochat::kComputeIsBf16 ? 1e-2 : 1e-4, "bwd de");
    CheckVectorClose(d_wgrad.Download(), ref_wgrad,
                     nanochat::kComputeIsBf16 ? 1e-2 : 1e-4, "bwd gate_w_grad");
    CheckVectorClose(d_lgrad.Download(), ref_lgrad,
                     nanochat::kComputeIsBf16 ? 1e-2 : 1e-4, "bwd lambda_grad");

    // Central differences of the reference forward, against the reference
    // backward: the definition has to be its own gradient before the kernel is
    // allowed to claim the same answer.
    const auto loss_at = [&](const std::vector<float>& emb_v) {
      std::vector<float> out(rows * hidden, 0.0f);
      SmearForwardRef(params, emb_v, gate_w, out.data(), nullptr);
      double total = 0.0;
      for (std::size_t i = 0; i < out.size(); ++i) total += out[i] * dy[i];
      return total;
    };
    CheckFiniteDifference(emb, ref_de, loss_at, 2e-3, "de");
  }
}

void TestFusedNormBackward() {
  Rng rng;
  for (const SmearParams& shape : kShapes) {
    const int rows = shape.rows();
    const int hidden = shape.hidden;
    SmearParams params = shape;
    params.lambda = 0.7f;
    nanochat::RmsNormParams norm;
    norm.rows = rows;
    norm.dim = hidden;
    norm.eps = 1e-6f;

    const std::vector<float> x = RandomVec(rows * hidden, &rng);
    const std::vector<float> gate_w = RandomVec(shape.channels, &rng);
    const std::vector<float> d_x0_host = RandomVec(rows * hidden, &rng);

    // Compute the reference forward on the device to obtain the same saved
    // sigmoid and normalization statistic the fused backward reads.
    DevBuf<ComputeType> d_raw(ToStorage(x));
    DevBuf<ComputeType> d_norm(rows * hidden);
    DevBuf<float> d_rstd(rows);
    nanochat::kernels::RmsNormForward(norm, d_raw.ptr, d_norm.ptr, d_rstd.ptr);
    DevBuf<ComputeType> d_x0(rows * hidden);
    DevBuf<float> d_sig(rows);
    DevBuf<ComputeType> d_gate_w(ToStorage(gate_w));
    nanochat::kernels::SmearForward(params, d_norm.ptr, d_gate_w.ptr, d_x0.ptr,
                                    d_sig.ptr);
    nanochat::kernels::Synchronize();

    const std::vector<float> w_seed = RandomVec(shape.channels, &rng);
    const std::vector<float> l_seed = RandomVec(1, &rng);
    DevBuf<float> old_wgrad(shape.channels);
    DevBuf<float> old_lgrad(1);
    DevBuf<float> new_wgrad(shape.channels);
    DevBuf<float> new_lgrad(1);
    old_wgrad.Upload(w_seed);
    old_lgrad.Upload(l_seed);
    new_wgrad.Upload(w_seed);
    new_lgrad.Upload(l_seed);
    DevBuf<ComputeType> d_dx0(ToStorage(d_x0_host));

    DevBuf<ComputeType> old_de(rows * hidden);
    DevBuf<ComputeType> old_demb(rows * hidden);
    nanochat::kernels::SmearBackward(params, d_norm.ptr, d_gate_w.ptr,
                                     d_sig.ptr, d_dx0.ptr, old_wgrad.ptr,
                                     old_lgrad.ptr, old_de.ptr);
    nanochat::kernels::RmsNormBackward(norm, d_raw.ptr, old_de.ptr, d_rstd.ptr,
                                       old_demb.ptr);

    DevBuf<ComputeType> new_demb(rows * hidden);
    nanochat::kernels::SmearNormBackwardParams fused;
    fused.smear = params;
    fused.norm = norm;
    nanochat::kernels::SmearNormBackward(
        fused, d_raw.ptr, d_norm.ptr, d_gate_w.ptr, d_sig.ptr, d_rstd.ptr,
        d_dx0.ptr, new_wgrad.ptr, new_lgrad.ptr, new_demb.ptr);
    nanochat::kernels::Synchronize();

    CheckVectorClose(FromStorage(new_demb.Download()),
                     FromStorage(old_demb.Download()), 2e-4,
                     "fused demb against composition");
    CheckVectorClose(new_wgrad.Download(), old_wgrad.Download(), 2e-4,
                     "fused gate_w_grad");
    CheckVectorClose(new_lgrad.Download(), old_lgrad.Download(), 2e-4,
                     "fused lambda_grad");
  }
}

void TestDecodeForward() {
  Rng rng;
  for (const int rows : {1, 3}) {
    const int hidden = 16;
    const int channels = 4;
    SmearDecodeParams params;
    params.rows = rows;
    params.hidden = hidden;
    params.channels = channels;
    params.lambda = 0.7f;
    const std::vector<float> emb = RandomVec(rows * hidden, &rng);
    const std::vector<float> prev = RandomVec(rows * hidden, &rng);
    const std::vector<float> gate_w = RandomVec(channels, &rng);

    DevBuf<ComputeType> d_emb(ToStorage(emb));
    DevBuf<ComputeType> d_prev(ToStorage(prev));
    DevBuf<ComputeType> d_w(ToStorage(gate_w));
    DevBuf<ComputeType> d_x0(rows * hidden);
    DevBuf<float> d_sig(rows);
    nanochat::kernels::SmearDecodeForward(params, d_emb.ptr, d_prev.ptr,
                                          d_w.ptr, d_x0.ptr, d_prev.ptr,
                                          d_sig.ptr);
    nanochat::kernels::Synchronize();

    std::vector<float> ref_x0(rows * hidden, 0.0f);
    std::vector<float> ref_sig(rows, 0.0f);
    for (int row = 0; row < rows; ++row) {
      const int base = row * hidden;
      float pre = 0.0f;
      for (int j = 0; j < channels; ++j) {
        pre += emb[base + j] * gate_w[j];
      }
      const float s = 1.0f / (1.0f + std::exp(-pre));
      ref_sig[row] = s;
      const float gate = 0.7f * s;
      for (int j = 0; j < hidden; ++j) {
        ref_x0[base + j] = emb[base + j] + gate * prev[base + j];
      }
    }
    const double tol = nanochat::kComputeIsBf16 ? 1e-2 : 1e-4;
    CheckVectorClose(FromStorage(d_x0.Download()), ref_x0, tol,
                     "decode fwd x0");
    CheckVectorClose(d_sig.Download(), ref_sig, tol, "decode fwd sig");
    CheckVectorClose(FromStorage(d_prev.Download()), emb, tol,
                     "decode fwd prev");
  }
}

}  // namespace

int main() {
  nanochat::RequireSandboxOrDie("test");
  std::printf("smear gpu test\n");
  TestForwardBackward();
  TestDecodeForward();
  TestFusedNormBackward();
  if (Failures() != 0) {
    std::printf("smear: %d check(s) failed\n", Failures());
    return 1;
  }
  std::printf("smear: all checks passed\n");
  return 0;
}
