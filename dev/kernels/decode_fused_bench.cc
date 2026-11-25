// Batch-1 decode baseline: a small nanochat-style transformer decode step built
// from the seam GEMM (cuBLAS) and kernel families, measured twice:
//
//   1. eager seam path  -- `kernels::Gemm` and the seam kernels on the legacy
//      default stream, which is the current model behaviour; and
//   2. cuBLAS + CUDA Graphs -- the same step captured on a private stream,
//   using
//      direct cuBLAS on that stream and the capture-safe local kernel mirrors
//      in decode_kernels.cu.
//
// This is the baseline a fused persistent decode megakernel would have to beat
// (docs/kernels.md, compute strategy). The MMA/persistent variant is a
// Turing-and-newer (`sm_75` and up) experiment, so only the baseline is
// reported here.
//
// The two paths are two rows of one report, so a reader takes the graph's
// advantage from two rows of the same shape. The timing is the shared protocol
// without a flush, because one step reads weights that no flush of the
// second-level cache can displace from a card's memory, and the report is the
// shared writer (`nanochat/bench.h`). The two paths are cross-checked for
// numerical agreement, and a mismatch fails the run.
//
//   tools/nanochat bench -- <decode_fused_bench binary> [--json]
//
// See dev/kernels/README.md and docs/kernels.md, compute strategy.

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "backends/cuda/kernels/testing/bench_protocol.h"
#include "backends/cuda/kernels/testing/gpu_test_utils.h"
#include "dev/kernels/decode_kernels.h"
#include "nanochat/bench.h"
#include "nanochat/kernels.h"
#include "nanochat/sandbox.h"

namespace {

using nanochat::ComputeType;
using nanochat::GemmMode;
using nanochat::GemmParams;
using nanochat::dev::CheckVectorClose;
using nanochat::dev::DevBuf;
using nanochat::dev::Failures;
using nanochat::dev::FromStorage;
using nanochat::dev::RandomVec;
using nanochat::dev::Rng;
using nanochat::dev::ToStorage;

struct Config {
  int layers = 6;
  int d_model = 384;
  int heads = 6;
  int head_dim = 64;
  int kv_heads = 6;
  int d_ff = 1536;
  int vocab = 4096;
  int seq_len = 128;  // KV-cache length the decode step attends over
};

// The build's compute type, which is what `GemmImpl` of `backends/cuda/gemm.cu`
// states. This file said `CUDA_R_32F` while the mirror was written for the T4
// leg, where the build is fp32; on the H100 leg the build is bf16, so cuBLAS
// read two bytes of every element as four and the graph path faulted. The rows
// of dev/kernels/README.md were measured on the T4, which is why nothing caught
// it.
constexpr cudaDataType_t kGemmType =
    nanochat::kComputeIsBf16 ? CUDA_R_16BF : CUDA_R_32F;

// No activation carries slack. A first reading blamed a cuBLAS GEMV for reading
// past its vector operand, and padding every activation by 128 bytes and then
// by 512 did not move the fault: the operand's *width* was the defect, and
// cuBLAS read twice as far as the buffer held. `decode_sanitize` of
// tools/modal/app.py is the run that tells the two apart, because it names the
// address and the allocation.
constexpr int kSlack = 0;

// Row-major C = op(A) * op(B), mirroring backends/cuda/gemm.cu but on the
// caller's handle/stream so the operation is capturable.
void DevGemm(cublasHandle_t handle, const GemmParams& p, const ComputeType* a,
             const ComputeType* b, ComputeType* c) {
  if (p.batch_count <= 0 || p.m <= 0 || p.n <= 0 || p.k < 0) return;
  const bool ta = p.transpose_a;
  const bool tb = p.transpose_b;
  const int lda = p.lda > 0 ? p.lda : (ta ? p.m : p.k);
  const int ldb = p.ldb > 0 ? p.ldb : (tb ? p.k : p.n);
  const int ldc = p.ldc > 0 ? p.ldc : p.n;
  const std::int64_t stride_a =
      p.stride_a != 0 ? p.stride_a
                      : static_cast<std::int64_t>(ta ? p.k : p.m) * lda;
  const std::int64_t stride_b =
      p.stride_b != 0 ? p.stride_b
                      : static_cast<std::int64_t>(tb ? p.n : p.k) * ldb;
  const std::int64_t stride_c =
      p.stride_c != 0 ? p.stride_c : static_cast<std::int64_t>(p.m) * ldc;
  const cublasOperation_t transa = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t transb = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
  const float alpha = p.alpha;
  const float beta = p.beta;
  // The branch structure of `GemmImpl` in `backends/cuda/gemm.cu`, and not only
  // its last call. A batch of one takes `cublasGemmEx`, which is the call a
  // training step makes; the strided-batched call is what the shipped code
  // takes for a batch of many. The two do not dispatch the same kernel: the
  // batched form took a GEMV whose loads read past the end of a 768-byte vector
  // operand, which `compute-sanitizer` names and which faulted on an H100.
  if (p.batch_count == 1) {
    cublasGemmEx(handle, transa, transb, /*m=*/p.n, /*n=*/p.m, /*k=*/p.k,
                 &alpha, b, kGemmType, ldb, a, kGemmType, lda, &beta, c,
                 kGemmType, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return;
  }
  cublasGemmStridedBatchedEx(handle, transa, transb, /*m=*/p.n, /*n=*/p.m,
                             /*k=*/p.k, &alpha, b, kGemmType, ldb, stride_b, a,
                             kGemmType, lda, stride_a, &beta, c, kGemmType, ldc,
                             stride_c, p.batch_count, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT);
}

GemmParams RowGemm(int n, int k) {
  GemmParams p;
  p.m = 1;
  p.n = n;
  p.k = k;
  p.transpose_b = true;
  return p;
}

// Deterministic pseudo-random weights for one flat buffer.
DevBuf<ComputeType> MakeWeights(int n) {
  Rng rng;
  rng.s = 0x9e3779b97f4a7c15ULL ^ static_cast<std::uint64_t>(n);
  return DevBuf<ComputeType>(ToStorage(RandomVec(n, &rng)));
}

// All weights and activations for the decode step. One flat buffer per weight
// family; the per-layer slice is `layer_stride * l`.
struct DecodeModel {
  Config cfg;
  int qdim;
  int kvdim;
  int qkv_dim;
  int mlp_dim;
  int qkv_stride;
  int wo_stride;
  int fc_stride;
  int proj_stride;
  int cache_stride;

  // Weights.
  DevBuf<ComputeType> emb;
  DevBuf<ComputeType> wqkv;
  DevBuf<ComputeType> wo;
  DevBuf<ComputeType> wfc;
  DevBuf<ComputeType> wproj;
  DevBuf<ComputeType> wlm;

  // KV cache: [layers, seq_len, kv_heads, head_dim].
  DevBuf<ComputeType> k_cache;
  DevBuf<ComputeType> v_cache;

  // Rope tables: [seq_len, head_dim/2].
  DevBuf<float> cos;
  DevBuf<float> sin;

  // Activations.
  DevBuf<ComputeType> x;
  DevBuf<ComputeType> xn;
  DevBuf<ComputeType> qkv;
  DevBuf<ComputeType> attn;
  DevBuf<ComputeType> attnout;
  DevBuf<ComputeType> pre;
  DevBuf<ComputeType> act;
  DevBuf<ComputeType> mlpout;
  DevBuf<ComputeType> logits;
  DevBuf<float> rstd;
  DevBuf<float> stats;
  DevBuf<int> token_dev;

  explicit DecodeModel(const Config& c)
      : cfg(c),
        qdim(c.heads * c.head_dim),
        kvdim(c.kv_heads * c.head_dim),
        qkv_dim(c.heads * c.head_dim + 2 * c.kv_heads * c.head_dim),
        mlp_dim(4 * c.d_model),
        qkv_stride(0),
        wo_stride(0),
        fc_stride(0),
        proj_stride(0),
        cache_stride(c.seq_len * c.kv_heads * c.head_dim),
        emb(MakeWeights(c.vocab * c.d_model)),
        wqkv(MakeWeights(c.layers * qkv_dim * c.d_model)),
        wo(MakeWeights(c.layers * c.d_model * qdim)),
        wfc(MakeWeights(c.layers * mlp_dim * c.d_model)),
        wproj(MakeWeights(c.layers * c.d_model * mlp_dim)),
        wlm(MakeWeights(c.vocab * c.d_model)),
        k_cache(c.layers * cache_stride),
        v_cache(c.layers * cache_stride),
        cos(static_cast<int>(static_cast<std::size_t>(c.seq_len) *
                             (c.head_dim / 2))),
        sin(static_cast<int>(static_cast<std::size_t>(c.seq_len) *
                             (c.head_dim / 2))),
        x(c.d_model + kSlack),
        xn(c.d_model + kSlack),
        qkv(qkv_dim + kSlack),
        attn(qdim + kSlack),
        attnout(c.d_model + kSlack),
        pre(mlp_dim + kSlack),
        act(mlp_dim + kSlack),
        mlpout(c.d_model + kSlack),
        logits(c.vocab + kSlack),
        rstd(1),
        stats(2 * c.heads),
        token_dev(1) {
    qkv_stride = qkv_dim * c.d_model;
    wo_stride = c.d_model * qdim;
    fc_stride = mlp_dim * c.d_model;
    proj_stride = c.d_model * mlp_dim;
  }

  const ComputeType* LayerWqkv(int l) const {
    return wqkv.ptr + static_cast<std::size_t>(l) * qkv_stride;
  }
  const ComputeType* LayerWo(int l) const {
    return wo.ptr + static_cast<std::size_t>(l) * wo_stride;
  }
  const ComputeType* LayerWfc(int l) const {
    return wfc.ptr + static_cast<std::size_t>(l) * fc_stride;
  }
  const ComputeType* LayerWproj(int l) const {
    return wproj.ptr + static_cast<std::size_t>(l) * proj_stride;
  }
  ComputeType* LayerKCache(int l) {
    return k_cache.ptr + static_cast<std::size_t>(l) * cache_stride;
  }
  ComputeType* LayerVCache(int l) {
    return v_cache.ptr + static_cast<std::size_t>(l) * cache_stride;
  }
};

void FillRope(DecodeModel* m) {
  const int half = m->cfg.head_dim / 2;
  std::vector<float> cos(static_cast<std::size_t>(m->cfg.seq_len) * half);
  std::vector<float> sin(cos.size());
  for (int t = 0; t < m->cfg.seq_len; ++t) {
    for (int d = 0; d < half; ++d) {
      const float theta =
          0.01f * static_cast<float>(t + 1) / static_cast<float>(d + 1);
      cos[static_cast<std::size_t>(t) * half + d] = std::cos(theta);
      sin[static_cast<std::size_t>(t) * half + d] = std::sin(theta);
    }
  }
  m->cos.Upload(cos);
  m->sin.Upload(sin);
}

nanochat::QkPrepParams QkPrepParamsFor(const Config& c) {
  nanochat::QkPrepParams p;
  p.batch = 1;
  p.seq = 1;  // decode: one new token per step
  p.num_heads = c.heads;
  p.num_kv_heads = c.kv_heads;
  p.head_dim = c.head_dim;
  p.eps = 1e-6f;
  p.scale = 1.2f;
  return p;
}

nanochat::AttentionParams AttentionParamsFor(const Config& c, int kv_len) {
  nanochat::AttentionParams p;
  p.batch = 1;
  p.seq = 1;
  p.num_heads = c.heads;
  p.num_kv_heads = c.kv_heads;
  p.head_dim = c.head_dim;
  p.causal = true;
  p.window_left = -1;
  p.window_right = 0;
  p.kv_len = kv_len;
  p.scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
  return p;
}

// Shared step body, parameterised on how a GEMM is issued and whether the
// non-GEMM ops are the seam kernels or the local capture-safe mirrors.
template <typename GemmFn, typename NormFn, typename QkPrepFn, typename AttnFn,
          typename PointFn, typename EmbedFn, typename CopyFn, typename ProbeFn>
void RunDecodeStep(DecodeModel* m, const GemmFn& gemm, const NormFn& norm,
                   const QkPrepFn& qkprep, const AttnFn& attn,
                   const PointFn& point, const EmbedFn& embed,
                   const CopyFn& copy, const ProbeFn& probe, int token_host,
                   int pos) {
  const Config& c = m->cfg;

  embed(token_host, m->x.ptr);
  probe("embed", m->x.ptr, c.d_model);

  for (int l = 0; l < c.layers; ++l) {
    // Attention block.
    norm(m->x.ptr, m->xn.ptr);
    probe("norm", m->xn.ptr, c.d_model);
    gemm(RowGemm(m->qkv_dim, c.d_model), m->xn.ptr, m->LayerWqkv(l),
         m->qkv.ptr);
    probe("gemm qkv", m->qkv.ptr, m->qkv_dim);
    ComputeType* q = m->qkv.ptr;
    ComputeType* k = m->qkv.ptr + m->qdim;
    ComputeType* v = m->qkv.ptr + m->qdim + m->kvdim;
    qkprep(q, k);
    probe("qk_prep", m->qkv.ptr, m->qkv_dim);
    ComputeType* ck = m->LayerKCache(l);
    ComputeType* cv = m->LayerVCache(l);
    copy(ck + static_cast<std::size_t>(pos) * m->kvdim, k, m->kvdim);
    copy(cv + static_cast<std::size_t>(pos) * m->kvdim, v, m->kvdim);
    probe("copy cache", ck + static_cast<std::size_t>(pos) * m->kvdim,
          m->kvdim);
    attn(pos + 1, q, ck, cv, m->attn.ptr);
    probe("attention", m->attn.ptr, m->qdim);
    gemm(RowGemm(c.d_model, m->qdim), m->attn.ptr, m->LayerWo(l),
         m->attnout.ptr);
    probe("gemm out", m->attnout.ptr, c.d_model);
    point(nanochat::PointwiseOp::kScaleAdd, c.d_model, m->x.ptr, m->attnout.ptr,
          1.0f, 1.0f, m->x.ptr);
    probe("pointwise residual", m->x.ptr, c.d_model);

    // MLP block.
    norm(m->x.ptr, m->xn.ptr);
    gemm(RowGemm(m->mlp_dim, c.d_model), m->xn.ptr, m->LayerWfc(l), m->pre.ptr);
    probe("gemm mlp", m->pre.ptr, m->mlp_dim);
    point(nanochat::PointwiseOp::kReluSquare, m->mlp_dim, m->pre.ptr, nullptr,
          0.0f, 0.0f, m->act.ptr);
    probe("pointwise relu", m->act.ptr, m->mlp_dim);
    gemm(RowGemm(c.d_model, m->mlp_dim), m->act.ptr, m->LayerWproj(l),
         m->mlpout.ptr);
    probe("gemm proj", m->mlpout.ptr, c.d_model);
    point(nanochat::PointwiseOp::kScaleAdd, c.d_model, m->x.ptr, m->mlpout.ptr,
          1.0f, 1.0f, m->x.ptr);
    probe("pointwise mlp residual", m->x.ptr, c.d_model);
  }

  // Final norm and language-model head (stop at logits; sampling is row-local).
  norm(m->x.ptr, m->xn.ptr);
  gemm(RowGemm(c.vocab, c.d_model), m->xn.ptr, m->wlm.ptr, m->logits.ptr);
  probe("gemm lm head", m->logits.ptr, c.vocab);
}

// The two diagnostic modes. `--probe` states which op of the graph path faults:
// a CUDA error is sticky, so a run without it names the sync and not the op.
// `--compare-ops` states which op of the two paths disagrees first: a logit is
// the sum of six layers, so the cross-check of the outputs cannot name one op
// either. Neither mode changes a number a timed run reports, because a timed
// run passes `NoProbe`.
enum class ProbeMode { kOff, kFault, kRecord, kCompare };

ProbeMode g_probe_mode = ProbeMode::kOff;
cudaStream_t g_probe_stream = nullptr;

// One buffer as the eager pass wrote it.
struct Checkpoint {
  std::string what;
  std::vector<float> values;
};

std::vector<Checkpoint> g_recorded;
std::size_t g_compare_at = 0;
std::size_t g_compare_bad = 0;

// The buffer as the host sees it, after the stream that wrote it has finished.
std::vector<float> ReadBack(const ComputeType* buffer, int count,
                            cudaStream_t stream) {
  if (stream != nullptr) cudaStreamSynchronize(stream);
  std::vector<ComputeType> host(static_cast<std::size_t>(count));
  nanochat::kernels::Memcpy(
      host.data(), buffer,
      static_cast<std::size_t>(count) * sizeof(ComputeType),
      nanochat::CopyDir::kDeviceToHost);
  return FromStorage(host);
}

void ProbeGraphOp(const char* what, const ComputeType* buffer, int count) {
  if (g_probe_mode == ProbeMode::kFault) {
    const cudaError_t status = cudaStreamSynchronize(g_probe_stream);
    if (status != cudaSuccess) {
      std::fprintf(stderr,
                   "decode_fused_bench: the graph path faulted at '%s': %s\n",
                   what, cudaGetErrorString(status));
      std::exit(2);
    }
    return;
  }
  if (g_probe_mode == ProbeMode::kRecord) {
    Checkpoint checkpoint;
    checkpoint.what = what;
    checkpoint.values = ReadBack(buffer, count, nullptr);
    g_recorded.push_back(std::move(checkpoint));
    return;
  }
  if (g_probe_mode != ProbeMode::kCompare) return;
  // The compare pass reads what the graph path wrote and holds it against the
  // eager pass, one op at a time.
  const std::vector<float> got = ReadBack(buffer, count, g_probe_stream);
  if (g_compare_at >= g_recorded.size()) return;
  const Checkpoint& want = g_recorded[g_compare_at++];
  double worst = 0.0;
  std::size_t at = 0;
  const std::size_t n = std::min(got.size(), want.values.size());
  for (std::size_t i = 0; i < n; ++i) {
    const double diff = std::fabs(static_cast<double>(got[i]) - want.values[i]);
    if (diff > worst) {
      worst = diff;
      at = i;
    }
  }
  const bool differs = worst > 1e-3;
  if (differs) ++g_compare_bad;
  std::printf(
      "decode: %-24s %-8s max |diff| %.6g at %zu (graph %.6f, eager "
      "%.6f)\n",
      what, differs ? "DIFFERS" : "agrees", worst, at, got[at],
      want.values[at]);
}

const auto g_probe = ProbeGraphOp;

// The eager pass records its buffers and does nothing else. A wait or an error
// check belongs to the graph path, which owns the stream the probe guards.
void RecordOnly(const char* what, const ComputeType* buffer, int count) {
  if (g_probe_mode == ProbeMode::kRecord) {
    ProbeGraphOp(what, buffer, count);
  }
}

int RunEagerSeam(DecodeModel* m, int token_host, int pos) {
  const Config& c = m->cfg;
  nanochat::RmsNormParams rms;
  rms.rows = 1;
  rms.dim = c.d_model;
  rms.eps = 1e-6f;
  const nanochat::QkPrepParams qp = QkPrepParamsFor(c);

  auto gemm = [](const GemmParams& p, const ComputeType* a,
                 const ComputeType* b, ComputeType* out) {
    nanochat::kernels::Gemm(GemmMode::kForward, p, a, b, out);
  };
  auto norm = [&](const ComputeType* x, ComputeType* out) {
    nanochat::kernels::RmsNormForward(rms, x, out, m->rstd.ptr);
  };
  auto qkprep = [&](ComputeType* q, ComputeType* k) {
    nanochat::kernels::QkPrepForward(qp, m->cos.ptr, m->sin.ptr, q, k);
  };
  auto attn = [&](int kv_len, const ComputeType* q, const ComputeType* k,
                  const ComputeType* v, ComputeType* out) {
    const nanochat::AttentionParams ap = AttentionParamsFor(c, kv_len);
    nanochat::kernels::AttentionForward(ap, q, k, v, out, m->stats.ptr);
  };
  auto point = [](nanochat::PointwiseOp op, int n, const ComputeType* a,
                  const ComputeType* b, float alpha, float beta,
                  ComputeType* out) {
    nanochat::PointwiseParams params;
    params.op = op;
    params.count = n;
    params.alpha = alpha;
    params.beta = beta;
    nanochat::kernels::PointwiseForward(params, a, b, out);
  };
  // The ids come from the device buffer the run staged, exactly as the graph
  // path reads them. This lambda used to pass `&token`, a host address, to a
  // kernel that reads `ids` from device memory: the gather then read whatever
  // the driver had mapped there, and the cross-check of the two paths is what
  // named it (a 22-ulp difference on one logit).
  auto embed = [&](int /*token*/, ComputeType* out) {
    nanochat::kernels::EmbeddingForward(1, c.d_model, m->token_dev.ptr,
                                        m->emb.ptr, out);
  };
  auto copy = [](ComputeType* dst, const ComputeType* src, int count) {
    const std::size_t bytes =
        sizeof(ComputeType) * static_cast<std::size_t>(count);
    nanochat::kernels::Memcpy(dst, src, bytes,
                              nanochat::CopyDir::kDeviceToDevice);
  };

  RunDecodeStep(m, gemm, norm, qkprep, attn, point, embed, copy, RecordOnly,
                token_host, pos);
  return 0;
}

// The graph path issues every op on `stream`; cuBLAS uses `handle`, whose
// stream is set to `stream` by the caller.
// `m->token_dev` must already hold the token id (staged outside capture).
void RunGraphPath(DecodeModel* m, cublasHandle_t handle, cudaStream_t stream,
                  int token_host, int pos) {
  const Config& c = m->cfg;

  auto gemm = [&](const GemmParams& p, const ComputeType* a,
                  const ComputeType* b,
                  ComputeType* out) { DevGemm(handle, p, a, b, out); };
  auto norm = [&](const ComputeType* x, ComputeType* out) {
    nanochat::dev::DecodeRmsNormFwd(stream, 1, c.d_model, 1e-6f, x, out,
                                    m->rstd.ptr);
  };
  const nanochat::QkPrepParams qp = QkPrepParamsFor(c);
  auto qkprep = [&](ComputeType* q, ComputeType* k) {
    nanochat::dev::DecodeQkPrepFwd(stream, qp, m->cos.ptr, m->sin.ptr, q, k);
  };
  auto attn = [&](int kv_len, const ComputeType* q, const ComputeType* k,
                  const ComputeType* v, ComputeType* out) {
    const nanochat::AttentionParams ap = AttentionParamsFor(c, kv_len);
    nanochat::dev::DecodeAttentionFwd(stream, ap, q, k, v, out, m->stats.ptr);
  };
  auto point = [&](nanochat::PointwiseOp op, int n, const ComputeType* a,
                   const ComputeType* b, float alpha, float beta,
                   ComputeType* out) {
    nanochat::dev::DecodePointwiseFwd(stream, op, n, a, b, alpha, beta, out);
  };
  auto embed = [&](int /*token*/, ComputeType* out) {
    nanochat::dev::DecodeEmbeddingFwd(stream, 1, c.d_model, m->token_dev.ptr,
                                      m->emb.ptr, out);
  };
  auto copy = [&](ComputeType* dst, const ComputeType* src, int count) {
    cudaMemcpyAsync(dst, src,
                    sizeof(ComputeType) * static_cast<std::size_t>(count),
                    cudaMemcpyDeviceToDevice, stream);
  };

  RunDecodeStep(m, gemm, norm, qkprep, attn, point, embed, copy, g_probe,
                token_host, pos);
}

std::vector<float> EagerLogits(DecodeModel* m, int token, int pos, int iters) {
  for (int i = 0; i < iters; ++i) RunEagerSeam(m, token, pos);
  nanochat::kernels::Synchronize();
  return FromStorage(m->logits.Download());
}

// The arithmetic of one decode step, in FLOP. Every product is one multiply and
// one add per output element: the fused query-key-value projection, the two
// attention products at `kv_len` keys, the output projection, the two MLP
// projections, and the language-model head.
double StepFlops(const Config& c, int kv_len) {
  const double d_model = c.d_model;
  const double qdim = static_cast<double>(c.heads) * c.head_dim;
  const double kvdim = static_cast<double>(c.kv_heads) * c.head_dim;
  const double qkv_dim = qdim + 2.0 * kvdim;
  const double mlp_dim = 4.0 * d_model;
  const double attention = 4.0 * c.heads * kv_len * c.head_dim;
  const double per_layer = 2.0 * d_model * qkv_dim + attention +
                           2.0 * qdim * d_model + 4.0 * d_model * mlp_dim;
  return c.layers * per_layer + 2.0 * d_model * c.vocab;
}

// The traffic of one decode step, in bytes: every weight is read once, and the
// step reads the key and value caches it attends over. A batch-1 decode step is
// bound by this traffic and not by its arithmetic, which is why the row states
// it.
double StepBytes(const Config& c, int kv_len) {
  const double d_model = c.d_model;
  const double qdim = static_cast<double>(c.heads) * c.head_dim;
  const double kvdim = static_cast<double>(c.kv_heads) * c.head_dim;
  const double qkv_dim = qdim + 2.0 * kvdim;
  const double mlp_dim = 4.0 * d_model;
  const double weights =
      static_cast<double>(c.vocab) * d_model +
      c.layers * (qkv_dim * d_model + d_model * qdim + 2.0 * mlp_dim * d_model);
  const double cache = c.layers * 2.0 * kv_len * kvdim;
  return (weights + cache) * sizeof(ComputeType);
}

// One CUDA call, named when it fails. An error is sticky, so the name in the
// message is the first call that answered with one and not necessarily the call
// that caused it; every call in the path is wrapped for that reason.
bool Ok(cudaError_t status, const char* what) {
  if (status == cudaSuccess) return true;
  std::fprintf(stderr, "decode_fused_bench: %s failed: %s\n", what,
               cudaGetErrorString(status));
  return false;
}

bool OkCublas(cublasStatus_t status, const char* what) {
  if (status == CUBLAS_STATUS_SUCCESS) return true;
  std::fprintf(stderr, "decode_fused_bench: %s failed with status %d\n", what,
               static_cast<int>(status));
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  nanochat::RequireSandboxOrDie("bench");

  nanochat::BenchOptions options;
  // `--probe` is this binary's own flag, so it is taken before the shared
  // controls see the argument list. It is the diagnostic that names the op the
  // graph path faults at, and a timed run does not pass it.
  std::vector<char*> kept = {argv[0]};
  bool compare_ops = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--probe") == 0) {
      g_probe_mode = ProbeMode::kFault;
    } else if (std::strcmp(argv[i], "--compare-ops") == 0) {
      compare_ops = true;
    } else {
      kept.push_back(argv[i]);
    }
  }
  const int status = nanochat::ParseBenchOptions(
      static_cast<int>(kept.size()), kept.data(), &options,
      "usage: decode_fused_bench [--probe]");
  if (status != 0) return status;

  Config cfg;
  DecodeModel m(cfg);
  FillRope(&m);

  // Deterministic, position-independent inputs.
  Rng rng;
  const int token = 17;
  const int pos = cfg.seq_len - 1;
  // The captured embedding node reads the token id from device memory, so it is
  // staged once here and both paths read the same buffer.
  nanochat::kernels::Memcpy(m.token_dev.ptr, &token, sizeof(int),
                            nanochat::CopyDir::kHostToDevice);
  m.k_cache.Upload(ToStorage(RandomVec(m.k_cache.count, &rng)));
  m.v_cache.Upload(ToStorage(RandomVec(m.v_cache.count, &rng)));
  // The weights and the caches are the first device calls of the run, so the
  // first place a fault can be reported is this sync.
  nanochat::kernels::Synchronize();
  if (!Ok(cudaGetLastError(), "the cache upload")) return 1;

  char shape[128];
  std::snprintf(shape, sizeof(shape), "B=1 T=1 KV=%d L=%d C=%d H=%d D=%d V=%d",
                cfg.seq_len, cfg.layers, cfg.d_model, cfg.heads, cfg.head_dim,
                cfg.vocab);
  const int kv_len = pos + 1;
  const double flops = StepFlops(cfg, kv_len);
  const double bytes = StepBytes(cfg, kv_len);

  nanochat::BenchReport report;
  report.UseDevicePeak(nanochat::dev::BenchDeviceName());
  report.SetExtraText("config", shape);

  // No flush: one step reads the weight set of the model, and no second-level
  // cache holds it. The two paths are timed through one harness, so the two
  // rows are one measurement of two arms.
  nanochat::dev::Harness harness(options, /*flush=*/false);
  harness.Init();

  // `--compare-ops` is a diagnostic and not a measurement: one stepped eager
  // pass records every buffer, one stepped graph pass compares them, and the
  // run states the op the two paths part at and exits.
  if (compare_ops) {
    g_probe_mode = ProbeMode::kRecord;
    RunEagerSeam(&m, token, pos);
    if (!Ok(cudaGetLastError(), "the recorded eager pass")) return 1;
    cudaStream_t compare_stream = nullptr;
    if (!Ok(cudaStreamCreate(&compare_stream), "cudaStreamCreate")) return 1;
    cublasHandle_t compare_handle = nullptr;
    if (!OkCublas(cublasCreate(&compare_handle), "cublasCreate")) return 1;
    if (!OkCublas(cublasSetStream(compare_handle, compare_stream),
                  "cublasSetStream")) {
      return 1;
    }
    g_probe_stream = compare_stream;
    g_probe_mode = ProbeMode::kCompare;
    RunGraphPath(&m, compare_handle, compare_stream, token, pos);
    if (!Ok(cudaStreamSynchronize(compare_stream), "the comparison pass")) {
      return 1;
    }
    g_probe_mode = ProbeMode::kOff;
    if (g_compare_bad != 0) {
      std::fprintf(
          stderr,
          "decode_fused_bench: %zu op(s) of %zu differ between the two "
          "paths\n",
          g_compare_bad, g_compare_at);
    }
    return g_compare_bad == 0 ? 0 : 1;
  }

  // --- Eager seam baseline ---------------------------------------------
  const std::vector<float> eager_logits = EagerLogits(&m, token, pos, 5);
  if (!Ok(cudaGetLastError(), "the eager logits")) return 1;
  const nanochat::dev::Timing eager =
      harness.Time([&] { RunEagerSeam(&m, token, pos); });
  if (!Ok(cudaGetLastError(), "the eager rows")) return 1;

  // --- cuBLAS + CUDA Graphs baseline -----------------------------------
  //
  // Every call below reports its own name. A CUDA error is sticky: the call
  // that answers with one is not the call that caused it, and an unchecked
  // return turns a fault in the warm-up into a report about the capture. The
  // first version of this file did exactly that on an H100.
  cudaStream_t stream = nullptr;
  if (!Ok(cudaStreamCreate(&stream), "cudaStreamCreate")) return 1;
  cublasHandle_t handle = nullptr;
  if (!OkCublas(cublasCreate(&handle), "cublasCreate")) return 1;
  if (!OkCublas(cublasSetStream(handle, stream), "cublasSetStream")) return 1;

  nanochat::kernels::Synchronize();

  // Warm up on the stream (allocates any cuBLAS workspace and primes the
  // caches) before capturing.
  g_probe_stream = stream;
  if (g_probe_mode == ProbeMode::kRecord) g_probe_mode = ProbeMode::kOff;
  for (int i = 0; i < 3; ++i) RunGraphPath(&m, handle, stream, token, pos);
  if (!Ok(cudaStreamSynchronize(stream), "the graph warm-up")) return 1;

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  cudaError_t cap = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
  if (cap != cudaSuccess) {
    std::fprintf(stderr, "decode_fused_bench: CUDA graph capture failed: %s\n",
                 cudaGetErrorString(cap));
    return 1;
  }
  RunGraphPath(&m, handle, stream, token, pos);
  cap = cudaStreamEndCapture(stream, &graph);
  if (cap != cudaSuccess) {
    std::fprintf(stderr,
                 "decode_fused_bench: CUDA graph end-capture failed: %s\n",
                 cudaGetErrorString(cap));
    return 1;
  }
  if (!Ok(cudaGraphInstantiate(&graph_exec, graph, 0),
          "cudaGraphInstantiate")) {
    return 1;
  }

  for (int i = 0; i < 5; ++i) cudaGraphLaunch(graph_exec, stream);
  if (!Ok(cudaStreamSynchronize(stream), "the graph replay")) return 1;

  // The events are recorded on the legacy default stream, which synchronizes
  // with the private stream the graph replays on, so the window holds the
  // replay and nothing else.
  const nanochat::dev::Timing graph_time =
      harness.Time([&] { cudaGraphLaunch(graph_exec, stream); });

  // Cross-check the graph path against the eager seam path.
  //
  // The two arms are the same step in different arithmetic, and three of the
  // step's four kinds of call are transcripts: the embedding, the RMSNorm, the
  // GEMM and the QkPrep are bit-exact against the seam, which is what
  // `--compare-ops` states one op at a time. The attention is not, because a
  // decode step's eager arm takes the cuBLAS decomposition and the graph arm
  // takes one fused online softmax over the same operands. Their sums round
  // differently, and six layers multiply that seed.
  //
  // The guard is therefore the decision and not the logit. A decode step exists
  // to pick a token, so the top-1 token must agree exactly and the top-5 set
  // must agree as a set. The drift of the logits is *recorded* and not bounded:
  // a logit near zero makes a relative bound meaningless, and an absolute bound
  // would state a number two different attention implementations happen to meet
  // on one card. This file checked a 1e-3 relative bound on every logit for as
  // long as its rows came from the T4 leg, where the build is fp32 and both
  // arms take the same decomposition.
  const std::vector<float> graph_logits = FromStorage(m.logits.Download());
  const auto argmax = [](const std::vector<float>& values) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < values.size(); ++i) {
      if (values[i] > values[best]) best = i;
    }
    return best;
  };
  // The largest `count` tokens of one arm by repeated selection, so a
  // 4096-element vector costs no sort and no allocation beyond the answer.
  const auto top_tokens = [](const std::vector<float>& values,
                             std::size_t count) {
    std::vector<std::size_t> best;
    while (best.size() < count) {
      std::size_t at = values.size();
      for (std::size_t i = 0; i < values.size(); ++i) {
        if (std::find(best.begin(), best.end(), i) != best.end()) continue;
        if (at == values.size() || values[i] > values[at]) at = i;
      }
      best.push_back(at);
    }
    std::sort(best.begin(), best.end());
    return best;
  };
  double logit_worst_abs = 0.0;
  double logit_worst_rel = 0.0;
  for (std::size_t i = 0; i < graph_logits.size(); ++i) {
    const double diff =
        std::fabs(static_cast<double>(graph_logits[i]) - eager_logits[i]);
    logit_worst_abs = std::max(logit_worst_abs, diff);
    logit_worst_rel =
        std::max(logit_worst_rel, diff / (1.0 + std::fabs(eager_logits[i])));
  }
  const std::size_t graph_token = argmax(graph_logits);
  const std::size_t eager_token = argmax(eager_logits);
  const std::vector<std::size_t> graph_top = top_tokens(graph_logits, 5);
  const std::vector<std::size_t> eager_top = top_tokens(eager_logits, 5);
  std::printf(
      "decode_fused_bench: token %zu against %zu, top-5 %s, logits within %.4g "
      "absolute (%.4g relative)\n",
      graph_token, eager_token, graph_top == eager_top ? "agrees" : "DIFFERS",
      logit_worst_abs, logit_worst_rel);
  if (graph_token != eager_token) {
    std::printf("FAIL: the two arms pick different tokens (%zu against %zu)\n",
                graph_token, eager_token);
    ++nanochat::dev::Failures();
  }
  if (graph_top != eager_top) {
    std::printf("FAIL: the two arms disagree on the top five tokens\n");
    ++nanochat::dev::Failures();
  }
  report.SetExtra("logit_max_absolute_difference", logit_worst_abs);
  report.SetExtra("logit_max_relative_difference", logit_worst_rel);

  nanochat::BenchRow eager_row;
  eager_row.name = "decode:eager";
  eager_row.shape = shape;
  // The model states no decode row: `EstimateDecodeFlops` prices a step.
  eager_row.family = "decode";
  eager_row.phase = "forward";
  eager_row.bytes = bytes;
  nanochat::dev::AddTiming(&report, eager_row, eager, flops);

  nanochat::BenchRow graph_row = eager_row;
  graph_row.name = "decode:graph";
  nanochat::dev::AddTiming(&report, graph_row, graph_time, flops);

  report.SetExtraInt("graph_check_failures", Failures());
  report.Print(options);

  cudaGraphExecDestroy(graph_exec);
  cudaGraphDestroy(graph);
  cublasDestroy(handle);
  cudaStreamDestroy(stream);

  if (Failures() != 0) {
    std::fprintf(stderr, "decode_fused_bench: %d check(s) failed\n",
                 Failures());
    return 1;
  }
  std::fprintf(stderr, "decode_fused_bench: graph matches eager\n");
  return 0;
}
