// The gate of the GEMM row list and of the seam's verdict.
//
// The table is the closed shape list the benchmark reports, so the checks are:
// the list matches the shapes `muon.cu` issues, and every Linear call of the
// throughput shape is one row.
//
// It also re-checks the seam's default rules, because `ResolveGemm` and
// `GemmImpl` must agree and only one of the two runs on a GPU, and it checks
// the Hopper mainloop's own rule and the fp8 arm's, which have no other gate
// off a GPU.
//
// CPU only: no device, no driver, no toolkit.

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

#include "backends/cuda/gemm/dispatch.h"
#include "backends/cuda/gemm/gemm_class.h"
#include "backends/cuda/gemm/gemm_shape.h"
#include "backends/cuda/gemm/linear_shape.h"
#include "backends/cuda/kernels/muon_gemm_shape.h"
#include "gtest/gtest.h"
#include "nanochat/kernels.h"
#include "tests/test_main.h"

namespace {

using nanochat::GemmParams;
using nanochat::kernels::CheckClosedListGemmClass;
using nanochat::kernels::GemmClassBudget;
using nanochat::kernels::GemmClassReport;
using nanochat::kernels::GemmRowCount;
using nanochat::kernels::GemmRowGemm;
using nanochat::kernels::GemmRowName;
using nanochat::kernels::GemmServesBatchedProduct;
using nanochat::kernels::IsCallableGemm;
using nanochat::kernels::IsWgmmaCallable;
using nanochat::kernels::JudgeWgmma;
using nanochat::kernels::ResolvedGemm;
using nanochat::kernels::ResolveGemm;
using nanochat::kernels::SameShape;
using nanochat::kernels::WgmmaRefusal;
namespace wgmma_tile = nanochat::kernels::wgmma_tile;

void Expect(bool condition, const std::string& what, const char* case_name) {
  EXPECT_TRUE(condition) << what << " (" << case_name << ")";
}

// The five Muon groups of section The Muon step. These are the literals the
// table is checked against.
struct Group {
  int rows;
  int cols;
  int batch;
};

constexpr Group kGroups[] = {
    {5, 12, 10},      {640, 1280, 40},  {1280, 1280, 40},
    {1280, 5120, 20}, {5120, 1280, 20},
};

// The Linear layers of the throughput shape, written out: the twenty-layer
// profile of `python/nanochat_cpp/pipeline.py` PROFILES, whose hidden width is
// 1280, whose key and value width is 640, whose feed-forward width is 5120, and
// whose classifier width is the padded vocabulary.
struct LinearLayer {
  const char* name;
  int in;
  int out;
};

constexpr LinearLayer kLinearLayers[] = {
    {"q", 1280, 1280},  {"kv", 1280, 640},     {"proj", 1280, 1280},
    {"fc", 1280, 5120}, {"cproj", 5120, 1280}, {"cls", 1280, 32768},
};

// The token positions of one micro-batch: sixteen sequences of 1024.
constexpr int kLinearRows = 16 * 1024;

// The table is one row per shape. The five groups contribute fifteen products,
// and two pairs of them are one shape each: `1280x1280:A2` is also its product,
// and the `1280x5120` square is the `5120x1280` square. The Linear side holds
// three calls of six layers, and the query projection shares its shape with the
// attention output projection in all three. Thirteen rows and fifteen rows.
TEST(DispatchTest, TableShape) {
  const char* kCase = "table shape";
  Expect(GemmRowCount() == 28, "the closed list holds twenty-eight rows",
         kCase);
  bool shared = false;
  for (int i = 0; i < GemmRowCount(); ++i) {
    if (std::string(GemmRowName(i)).find('+') != std::string::npos) {
      shared = true;
    }
  }
  Expect(shared, "a shared shape names both of its products", kCase);

  std::set<std::string> names;
  for (int i = 0; i < GemmRowCount(); ++i) {
    const std::string name = GemmRowName(i);
    Expect(!name.empty(), "every row has a name", kCase);
    Expect(names.insert(name).second, "every name is unique: " + name, kCase);
    Expect(IsCallableGemm(GemmRowGemm(i)),
           "every row is a callable shape: " + name, kCase);
  }
}

// Every shape `muon.cu` issues is one row, and the row matches it. A change to
// the Polar Express shapes therefore fails here until the table follows.
TEST(DispatchTest, TableMatchesTheCallSites) {
  const char* kCase = "table matches the call sites";
  for (const Group& group : kGroups) {
    const GemmParams issued[] = {
        nanochat::kernels::muon_shape::SquareGemm(group.rows, group.cols,
                                                  group.batch),
        nanochat::kernels::muon_shape::SquareSquareGemm(group.rows, group.cols,
                                                        group.batch),
        nanochat::kernels::muon_shape::ApplyGemm(group.rows, group.cols,
                                                 group.batch),
    };
    for (const GemmParams& params : issued) {
      const ResolvedGemm gemm = ResolveGemm(params, /*fp32_c=*/false);
      int matches = 0;
      for (int i = 0; i < GemmRowCount(); ++i) {
        if (SameShape(GemmRowGemm(i), gemm)) ++matches;
      }
      const std::string label = std::to_string(group.rows) + "x" +
                                std::to_string(group.cols) + " batch " +
                                std::to_string(group.batch);
      Expect(matches == 1,
             "one row for " + label + ", found " + std::to_string(matches),
             kCase);
    }
  }
}

// Every Linear call of the throughput shape is one row, and the row matches it.
// The three calls are the literals `src/graph/ops.cc` issues: `LinearForward`
// transposes its weight, `LinearDgrad` transposes nothing, and `LinearWgrad`
// transposes its first operand and stores fp32.
TEST(DispatchTest, TableMatchesTheLinearCalls) {
  const char* kCase = "table matches the Linear calls";
  for (const LinearLayer& layer : kLinearLayers) {
    GemmParams forward;
    forward.m = kLinearRows;
    forward.n = layer.out;
    forward.k = layer.in;
    forward.transpose_b = true;

    GemmParams dgrad;
    dgrad.m = kLinearRows;
    dgrad.n = layer.in;
    dgrad.k = layer.out;

    GemmParams wgrad;
    wgrad.m = layer.out;
    wgrad.n = layer.in;
    wgrad.k = kLinearRows;
    wgrad.transpose_a = true;

    struct Wanted {
      const char* call;
      GemmParams params;
      bool fp32_c;
    };
    const Wanted wanted[] = {{"fwd", forward, false},
                             {"dgrad", dgrad, false},
                             {"wgrad", wgrad, true}};
    for (const Wanted& want : wanted) {
      const ResolvedGemm gemm = ResolveGemm(want.params, want.fp32_c);
      int matches = 0;
      std::string name;
      for (int i = 0; i < GemmRowCount(); ++i) {
        if (SameShape(GemmRowGemm(i), gemm)) {
          ++matches;
          name = GemmRowName(i);
        }
      }
      const std::string label = std::string(want.call) + " " + layer.name;
      Expect(matches == 1,
             "one row for " + label + ", found " + std::to_string(matches),
             kCase);
      Expect(name.find(layer.name) != std::string::npos,
             "the row of " + label + " names its layer: " + name, kCase);
      Expect(name.find(want.call) != std::string::npos,
             "the row of " + label + " names its call: " + name, kCase);
    }
  }

  // The layer widths come from one model shape, so the derivation in
  // `linear_shape.h` must give these six layers and no other.
  nanochat::Config config;
  config.num_layers = 20;
  config.num_heads = 10;
  config.num_kv_heads = 5;
  config.hidden_dim = 1280;
  config.seq_len = 1024;
  config.vocab_size = 32768;
  config.padded_vocab_size = 32768;
  config.window_pattern = "SSL";
  const std::vector<nanochat::kernels::linear_shape::Layer> layers =
      nanochat::kernels::linear_shape::Layers(config);
  Expect(layers.size() == sizeof(kLinearLayers) / sizeof(kLinearLayers[0]),
         "the model shape holds six Linear layers", kCase);
  for (std::size_t i = 0; i < layers.size() && i < 6; ++i) {
    Expect(std::string(layers[i].name) == kLinearLayers[i].name,
           "layer " + std::to_string(i) + " has the right name", kCase);
    Expect(layers[i].in == kLinearLayers[i].in &&
               layers[i].out == kLinearLayers[i].out,
           "layer " + std::string(layers[i].name) + " has the right widths",
           kCase);
  }
}

TEST(DispatchTest, Resolve) {
  const char* kCase = "resolve";
  struct Case {
    bool ta;
    bool tb;
    int m;
    int n;
    int k;
  };
  const Case cases[] = {
      {false, false, 3, 4, 5},
      {false, true, 3, 4, 5},
      {true, false, 3, 4, 5},
      {true, true, 3, 4, 5},
  };
  for (const Case& c : cases) {
    GemmParams params;
    params.m = c.m;
    params.n = c.n;
    params.k = c.k;
    params.batch_count = 2;
    params.transpose_a = c.ta;
    params.transpose_b = c.tb;
    const ResolvedGemm gemm = ResolveGemm(params, /*fp32_c=*/false);
    Expect(gemm.lda == (c.ta ? c.m : c.k), "lda follows the transpose", kCase);
    Expect(gemm.ldb == (c.tb ? c.k : c.n), "ldb follows the transpose", kCase);
    Expect(gemm.ldc == c.n, "ldc defaults to n", kCase);
    Expect(
        gemm.stride_a == static_cast<std::int64_t>(c.ta ? c.k : c.m) * gemm.lda,
        "stride_a is the operand row count times its leading dimension", kCase);
    Expect(
        gemm.stride_b == static_cast<std::int64_t>(c.tb ? c.n : c.k) * gemm.ldb,
        "stride_b is the operand row count times its leading dimension", kCase);
    Expect(gemm.stride_c == static_cast<std::int64_t>(c.m) * gemm.ldc,
           "stride_c is the output row count times its leading dimension",
           kCase);
    Expect(IsCallableGemm(gemm), "a dense call is callable", kCase);
  }

  // An explicit value wins over the default.
  GemmParams explicit_params;
  explicit_params.m = 3;
  explicit_params.n = 4;
  explicit_params.k = 5;
  explicit_params.lda = 7;
  explicit_params.ldb = 9;
  explicit_params.ldc = 11;
  explicit_params.stride_a = 100;
  explicit_params.stride_b = 200;
  explicit_params.stride_c = 300;
  const ResolvedGemm gemm = ResolveGemm(explicit_params, /*fp32_c=*/true);
  Expect(gemm.lda == 7 && gemm.ldb == 9 && gemm.ldc == 11,
         "an explicit leading dimension wins", kCase);
  Expect(gemm.stride_a == 100 && gemm.stride_b == 200 && gemm.stride_c == 300,
         "an explicit stride wins", kCase);
  Expect(gemm.fp32_c, "the store type is carried", kCase);

  // The scalars are not part of the key.
  ResolvedGemm scaled = gemm;
  scaled.alpha = 0.5f;
  scaled.beta = 0.25f;
  Expect(SameShape(gemm, scaled), "the scalars are not part of the shape",
         kCase);
}

// **No Linear row reaches cuBLAS in a shipped run.** `GemmImpl` asks the
// warpgroup body first, and the shipped mode is `kWgmma`, so a call the body's
// judge accepts never reaches the library. The 15 Linear rows of the closed
// list are the model's whole class, so this check states that none of them
// falls through. It is the gate on the weight-gradient rows in particular: they
// are the two the body served slowest, and a rule change that handed one of
// them back to cuBLAS would pass every other check here.
TEST(DispatchTest, TheBodyServesEveryLinearRow) {
  const char* kCase = "the body serves every Linear row";
  // The judge reads the three pointers only for their sixteen-byte alignment,
  // so one aligned block answers for all of them.
  alignas(64) static char storage[64];
  const void* a = storage;
  const void* b = storage;
  void* c = storage;
  for (int i = 0; i < GemmRowCount(); ++i) {
    const std::string name = GemmRowName(i);
    // The Muon product is a batched call and the class still states a batch of
    // one, so it is outside the body's class by construction and this check
    // does not cover it. `TheJudgeServesTheMuonProduct` covers the other half.
    if (name.rfind("linear:", 0) != 0) continue;
    const ResolvedGemm gemm = GemmRowGemm(i);
    Expect(IsWgmmaCallable(gemm, a, b, c, /*device_ok=*/true),
           "the body takes " + name + ", which is what keeps cuBLAS off it",
           kCase);
  }
}

// The judge serves the Muon product wherever the tile divides its extents, and
// the seam's class does not admit a batch yet. Both halves are stated here,
// because the gap between them is the decision: the body's batched schedule
// exists and is measured by `gemm_bench`, and a shape joins the class when that
// measurement says so.
//
// The batch is no longer what refuses a Muon row. The one row the tile still
// refuses is the `5x12` micro group, whose extents are five rows and twelve
// columns: those break the tile's row count and the instruction's atom, and no
// batch axis changes that.
TEST(DispatchTest, TheJudgeServesTheMuonProduct) {
  const char* kCase = "the judge serves the Muon product";
  // The judge reads the three pointers only for their sixteen-byte alignment.
  alignas(64) static char storage[64];
  int covered = 0;
  int refused = 0;
  for (int i = 0; i < GemmRowCount(); ++i) {
    const std::string name = GemmRowName(i);
    if (name.rfind("muon:", 0) != 0) continue;
    const ResolvedGemm gemm = GemmRowGemm(i);
    Expect(gemm.batch_count > 1, name + " is a batched call", kCase);
    const WgmmaRefusal refusal =
        JudgeWgmma(gemm, storage, storage, storage, /*device_ok=*/true);
    // The rows are free and the contraction axis is not, so the one extent that
    // can refuse a Muon row is its `k`.
    const bool extent_holds = gemm.k % wgmma_tile::kAtomK == 0;
    if (extent_holds) {
      Expect(refusal == WgmmaRefusal::kNone,
             name +
                 " is served: its extents hold and a batch is no longer a "
                 "refusal",
             kCase);
    } else {
      Expect(refusal == WgmmaRefusal::kTile,
             name + " is refused by its extent and not by its batch", kCase);
      ++refused;
    }
    ++covered;
  }
  Expect(covered > 0, "the table holds Muon rows", kCase);
  // The model-sized groups are the ones a promotion would carry, so a rule that
  // refused every one of them would pass the loop above and lie.
  Expect(covered > refused, "some Muon row is served", kCase);
}

// Every shipped seam caller shape is either served by the warpgroup body or
// guarded before the seam. Linear and Muon rows are covered by the tests above.
// The attention calls state their own forms and strides, so they are listed
// here. The value-gate composition is a layout refusal, and the CUDA capability
// table claims the override that keeps that composition off the seam.
TEST(DispatchTest, ShippedSeamCallers) {
  const char* kCase = "shipped seam callers";
  alignas(64) static char storage[64];
  const auto served = [&](const std::string& label, const GemmParams& params,
                          bool fp32_c) {
    const ResolvedGemm gemm = ResolveGemm(params, fp32_c);
    const WgmmaRefusal refusal =
        JudgeWgmma(gemm, storage, storage, storage, /*device_ok=*/true);
    Expect(refusal == WgmmaRefusal::kNone,
           label + " is served, refusal " + WgmmaRefusalName(refusal), kCase);
  };

  nanochat::Config config;
  config.num_layers = 20;
  config.num_heads = 10;
  config.num_kv_heads = 5;
  config.hidden_dim = 1280;
  config.seq_len = 2048;
  config.vocab_size = 32768;
  config.padded_vocab_size = 32768;
  config.window_pattern = "SSL";
  const int seq = config.seq_len;
  const int dim = config.head_dim();
  const int kv_len = seq;
  const int batch_heads = 27 * config.num_heads;
  const int score_stride = ((kv_len + 15) / 16) * 16;

  // The dense backward's five calls, which collapse to three distinct shapes.
  GemmParams qk;
  qk.m = seq;
  qk.n = kv_len;
  qk.k = dim;
  qk.batch_count = batch_heads;
  qk.transpose_b = true;
  served("attention dense qk", qk, /*fp32_c=*/false);

  GemmParams av;
  av.m = seq;
  av.n = dim;
  av.k = kv_len;
  av.batch_count = batch_heads;
  served("attention dense av", av, /*fp32_c=*/false);

  GemmParams dk;
  dk.m = kv_len;
  dk.n = dim;
  dk.k = seq;
  dk.batch_count = batch_heads;
  dk.transpose_a = true;
  served("attention dense dk", dk, /*fp32_c=*/false);

  // The forward path's two strided calls.
  GemmParams forward_qk;
  forward_qk.m = seq;
  forward_qk.n = kv_len;
  forward_qk.k = dim;
  forward_qk.batch_count = batch_heads;
  forward_qk.transpose_b = true;
  forward_qk.lda = dim;
  forward_qk.stride_a = static_cast<std::int64_t>(seq) * dim;
  forward_qk.ldb = dim;
  forward_qk.stride_b = static_cast<std::int64_t>(score_stride) * dim;
  forward_qk.ldc = score_stride;
  forward_qk.stride_c = static_cast<std::int64_t>(seq) * score_stride;
  served("attention forward qk", forward_qk, /*fp32_c=*/false);

  GemmParams forward_av;
  forward_av.m = seq;
  forward_av.n = dim;
  forward_av.k = score_stride;
  forward_av.batch_count = batch_heads;
  forward_av.lda = score_stride;
  forward_av.stride_a = static_cast<std::int64_t>(seq) * score_stride;
  forward_av.ldb = dim;
  forward_av.stride_b = static_cast<std::int64_t>(score_stride) * dim;
  forward_av.ldc = dim;
  forward_av.stride_c = static_cast<std::int64_t>(seq) * dim;
  served("attention forward av", forward_av, /*fp32_c=*/false);

  // One block of the windowed backward at the short-window length. Every block
  // follows the same shape with a smaller tail block at the sequence end.
  const int window = config.short_window();
  const int q_len = window;
  const int k_len = window + window;
  const std::int64_t head_stride = static_cast<std::int64_t>(seq) * dim;
  const std::int64_t block_stride = static_cast<std::int64_t>(q_len) * k_len;

  GemmParams window_qk;
  window_qk.m = q_len;
  window_qk.n = k_len;
  window_qk.k = dim;
  window_qk.batch_count = batch_heads;
  window_qk.transpose_b = true;
  window_qk.lda = dim;
  window_qk.stride_a = head_stride;
  window_qk.ldb = dim;
  window_qk.stride_b = head_stride;
  window_qk.ldc = k_len;
  window_qk.stride_c = block_stride;
  served("attention windowed qk", window_qk, /*fp32_c=*/false);

  GemmParams window_dq;
  window_dq.m = q_len;
  window_dq.n = dim;
  window_dq.k = k_len;
  window_dq.batch_count = batch_heads;
  window_dq.lda = k_len;
  window_dq.stride_a = block_stride;
  window_dq.ldb = dim;
  window_dq.stride_b = head_stride;
  window_dq.ldc = dim;
  window_dq.stride_c = head_stride;
  served("attention windowed dq", window_dq, /*fp32_c=*/false);

  GemmParams window_dk;
  window_dk.m = k_len;
  window_dk.n = dim;
  window_dk.k = q_len;
  window_dk.batch_count = batch_heads;
  window_dk.transpose_a = true;
  window_dk.lda = k_len;
  window_dk.stride_a = block_stride;
  window_dk.ldb = dim;
  window_dk.stride_b = head_stride;
  window_dk.ldc = dim;
  window_dk.stride_c = head_stride;
  served("attention windowed dk", window_dk, /*fp32_c=*/false);

  // The value-gate composition shape is a layout refusal. The CUDA build
  // declares the value-gate override, so this composition is not a shipped
  // seam caller there.
  GemmParams gate;
  gate.m = 2048;
  gate.n = config.num_kv_heads;
  gate.k = 12;
  gate.lda = config.hidden_dim;
  gate.transpose_b = true;
  const WgmmaRefusal gate_refusal = JudgeWgmma(
      ResolveGemm(gate, /*fp32_c=*/false), storage, storage, storage, true);
  Expect(gate_refusal == WgmmaRefusal::kTile ||
             gate_refusal == WgmmaRefusal::kStride,
         "the value-gate composition stays guarded by its override", kCase);
}

// The batch rule names exactly the Muon products. A Linear row at a batch, and
// a Muon product at one plane, are both outside it: the rule states one family
// and not "any batched call".
TEST(DispatchTest, TheBatchRuleNamesTheMuonProducts) {
  const char* kCase = "the batch rule";
  int products = 0;
  int others = 0;
  for (int i = 0; i < GemmRowCount(); ++i) {
    const std::string name = GemmRowName(i);
    const ResolvedGemm row = GemmRowGemm(i);
    if (name.rfind("muon:", 0) == 0) {
      Expect(GemmServesBatchedProduct(row), name + " is a promoted product",
             kCase);
      ++products;
      ResolvedGemm single = row;
      single.batch_count = 1;
      Expect(!GemmServesBatchedProduct(single),
             name + " at one plane is outside the rule", kCase);
      // The group states how many products one call carries, so a batch the
      // group does not name is outside the rule too.
      ResolvedGemm wider = row;
      wider.batch_count = row.batch_count + 1;
      Expect(!GemmServesBatchedProduct(wider),
             name + " at another batch is outside the rule", kCase);
      continue;
    }
    ++others;
    Expect(!GemmServesBatchedProduct(row), name + " is not a Muon product",
           kCase);
    ResolvedGemm batched = row;
    batched.batch_count = 4;
    Expect(!GemmServesBatchedProduct(batched),
           name + " at a batch is still not a Muon product", kCase);
  }
  Expect(products > 0 && others > 0, "the table holds both families", kCase);
}

// The class accepts every shipped row of the body's class. The seam stops a
// call the class refuses, so this is the assertion that a stop cannot fire on a
// shape the model issues: a rule change that tightened a bound past these rows
// would end a training run at its first step.
TEST(DispatchTest, TheClassAcceptsEveryShippedRow) {
  const char* kCase = "the class accepts every shipped row";
  // The rates of the device the GEMM baseline was measured on: 989 TFLOP/s of
  // dense bf16, 3.35 TB/s of memory, and a 3 us launch.
  GemmClassBudget budget;
  budget.peak_flops = 989e12;
  budget.bandwidth_bytes_per_second = 3.35e12;
  budget.launch_us = 3.0;
  const GemmClassReport report = CheckClosedListGemmClass(budget);
  Expect(report.ok, "no closed-list row is refused", kCase);
  Expect(report.judged == GemmRowCount(), "every row is judged", kCase);
}

}  // namespace

TEST(DispatchTest, Harness) {
  std::printf("dispatch: ok, %d rows\n", GemmRowCount());
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
