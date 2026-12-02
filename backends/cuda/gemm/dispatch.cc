// The benchmark manifest of the GEMM rows, and the verdict a measurement reads.
//
// The Muon rows are derived from `muon_shape.h`, which `muon.cu` also uses, so
// the list and the call sites cannot drift. The Linear rows come from
// `linear_shape.h`, which fills the same `GemmParams` that `src/graph/ops.cc`
// fills, at the token count of one micro-batch of the throughput shape.
//
// A shipped run does not read the list at all: the warpgroup body's judge
// answers a shipped call. The list is the row set the benchmark reports.
//
// There is one path and no arm to name: the hand body computes every product,
// so a row states a rate and not a comparison.

#include "backends/cuda/gemm/dispatch.h"

#include <cstdlib>
#include <string>
#include <vector>

#include "backends/cuda/gemm/linear_shape.h"
#include "backends/cuda/kernels/muon_gemm_shape.h"
#include "nanochat/config.h"

namespace nanochat {
namespace kernels {

namespace {

// One Muon group of section The Muon step. The list lives in
// `muon_gemm_shape.h`, because the seam's batch rule reads the same five, so
// the table and the rule cannot drift.
using PolarGroup = muon_shape::PolarGroup;

constexpr const PolarGroup* kPolarGroups = muon_shape::kPolarGroups;
constexpr int kPolarGroupCount = muon_shape::kPolarGroupCount;

// The token positions of one micro-batch of the throughput shape: sixteen
// sequences of 1024, which is the batch section The cost on the H100 bounds and
// the batch a `big` job runs. A Linear call's m is that product, so it is part
// of the shape's key.
constexpr int kLinearRows = 16 * 1024;

// The model shape whose Linear calls the table holds: the `big` profile of
// `python/nanochat_cpp/pipeline.py` PROFILES, which is the twenty-layer shape.
// The layer widths then come from `Config`, so the table and the call sites
// cannot disagree about which layers a step issues.
Config LinearModel() {
  Config config;
  config.num_layers = 20;
  config.num_heads = 10;
  config.num_kv_heads = 5;
  config.hidden_dim = 1280;
  config.seq_len = 1024;
  config.vocab_size = 32768;
  config.padded_vocab_size = 32768;
  config.window_pattern = "SSL";
  return config;
}

struct Row {
  std::string name;
  ResolvedGemm gemm;
};

std::vector<Row>& Rows() {
  // Built once. The table is static, so a reader of the source sees every row.
  //
  // Two products of the five groups share a shape: the square of a group and
  // the apply product of a square group are one key, and the `1280x5120` and
  // `5120x1280` squares are the same `1280` square. A key is one call, so a
  // shared shape is one row and its name lists every product it serves.
  static std::vector<Row>* rows = [] {
    auto* table = new std::vector<Row>();
    auto add = [table](const std::string& name, const char* leaf,
                       const ResolvedGemm& gemm) {
      for (Row& row : *table) {
        if (SameShape(row.gemm, gemm)) {
          row.name += std::string("+") + leaf;
          return;
        }
      }
      table->push_back({name, gemm});
    };
    for (int group_index = 0; group_index < kPolarGroupCount; ++group_index) {
      const PolarGroup& group = kPolarGroups[group_index];
      const std::string base = std::string("muon:") + group.name + ":";
      add(base + "A", "A",
          ResolveGemm(
              muon_shape::SquareGemm(group.rows, group.cols, group.batch),
              /*fp32_c=*/false));
      add(base + "A2", "A2",
          ResolveGemm(
              muon_shape::SquareSquareGemm(group.rows, group.cols, group.batch),
              /*fp32_c=*/false));
      add(base + "prod", "prod",
          ResolveGemm(
              muon_shape::ApplyGemm(group.rows, group.cols, group.batch),
              /*fp32_c=*/false));
    }
    // The Linear calls of the same model shape. A row's name puts the call
    // first, so a shape two layers share reads `linear:fwd:q+proj`.
    for (const linear_shape::Layer& layer :
         linear_shape::Layers(LinearModel())) {
      const std::string base = "linear:";
      add(base + "fwd:" + layer.name, layer.name,
          ResolveGemm(linear_shape::Forward(kLinearRows, layer.in, layer.out),
                      /*fp32_c=*/false));
      add(base + "dgrad:" + layer.name, layer.name,
          ResolveGemm(linear_shape::Dgrad(kLinearRows, layer.in, layer.out),
                      /*fp32_c=*/false));
      add(base + "wgrad:" + layer.name, layer.name,
          ResolveGemm(linear_shape::Wgrad(kLinearRows, layer.in, layer.out),
                      /*fp32_c=*/true));
    }
    return table;
  }();
  return *rows;
}

}  // namespace

int GemmRowCount() { return static_cast<int>(Rows().size()); }

const char* GemmRowName(int index) {
  if (index < 0 || index >= GemmRowCount()) return "";
  return Rows()[static_cast<std::size_t>(index)].name.c_str();
}

const ResolvedGemm& GemmRowGemm(int index) {
  static const ResolvedGemm kEmpty;
  if (index < 0 || index >= GemmRowCount()) return kEmpty;
  return Rows()[static_cast<std::size_t>(index)].gemm;
}

bool GemmServesBatchedProduct(const ResolvedGemm& gemm) {
  if (gemm.batch_count <= 1) return false;
  GemmParams params;
  params.m = gemm.m;
  params.n = gemm.n;
  params.k = gemm.k;
  params.batch_count = gemm.batch_count;
  params.transpose_a = gemm.transpose_a;
  params.transpose_b = gemm.transpose_b;
  return muon_shape::IsGroupProduct(params);
}

}  // namespace kernels
}  // namespace nanochat
