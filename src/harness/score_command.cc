// `score_main` -- stateless scorer over an evaluation fixture.
//
// It reads a `NANOEVL1` fixture of padded token sequences (plus per-row valid
// lengths and an optional focus set), runs one `ScoreBatch`, and writes a
// result fixture with the per-position negative log-likelihood, the
// per-position argmax, and the focused logits. It performs no reduction:
// whether a candidate is correct is decided by the Python bridge, next to the
// reference task logic.
//
// The fixture wire format is owned by `python/nanochat_cpp/eval_fixture.py` and
// mirrored here and by the test dumper. The C++ side is tokenizer-agnostic: ids
// in, ids and logits out. The result file carries only `config/` and
// `result/` records, so a reader can parse it on its own.
//
//   tools/nanochat run t0-cpu -- <score_main> --fixture in.bin --out out.bin
//       --model model.ckpt

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "nanochat/model.h"
#include "src/data/record_file.h"
#include "src/harness/cli.h"
#include "src/harness/command.h"
#include "src/harness/train.h"

namespace nanochat {
namespace {

using nanochat::FindRecord;
using nanochat::LoadRecordFile;
using nanochat::MakeFloat32Record;
using nanochat::MakeInt32Record;
using nanochat::Record;
using nanochat::RecordDType;
using nanochat::RecordIntAt;
using nanochat::SaveRecordFile;

// The `NANOEVL1` eval fixture. The layout lives in `src/data/record_file.h`, so
// this binary shares the reader with the oracle tests.
constexpr std::uint32_t kVersion = nanochat::kRecordFileVersion;

// Reads a required int32 vector from a record the caller already looked up.
[[nodiscard]] absl::Status ReadRecordInt32(const Record* record,
                                           std::int64_t expected,
                                           std::vector<std::int32_t>* out) {
  if (record == nullptr) {
    return absl::InvalidArgumentError("missing required record");
  }
  if (record->dtype != RecordDType::kInt32 || record->numel() != expected) {
    return absl::InvalidArgumentError("record " + record->name +
                                      " has the wrong dtype or shape");
  }
  out->resize(static_cast<std::size_t>(expected));
  for (std::int64_t i = 0; i < expected; ++i) {
    (*out)[static_cast<std::size_t>(i)] =
        RecordIntAt(*record, static_cast<std::size_t>(i));
  }
  return absl::Status();
}

}  // namespace

constexpr char kProgram[] = "score_main";

int RunScore(int argc, char** argv) {
  nanochat::Config model_config;
  std::string fixture_path;
  std::string out_path;
  std::string model_path;
  std::uint64_t seed = 0;

  cli::FlagParser flags(kProgram, "score");
  flags.AddString("--fixture", &fixture_path);
  flags.AddString("--out", &out_path);
  flags.AddString("--model", &model_path);
  flags.AddU64("--seed", &seed);
  flags.AddModelFlags(&model_config);

  const int parse_status = flags.Parse(argc, argv);
  if (parse_status != -1) return parse_status;

  if (fixture_path.empty() || out_path.empty()) {
    std::fprintf(stderr, "score_main: --fixture and --out are required\n");
    const std::string usage = cli::RenderUsage("score");
    std::fputs(usage.c_str(), stderr);
    return 2;
  }

  std::vector<Record> records;
  const absl::Status loaded =
      LoadRecordFile(fixture_path, {"NANOEVL1"}, &records);
  if (!loaded.ok()) {
    std::fprintf(stderr, "score_main: %s\n",
                 std::string(loaded.message()).c_str());
    return 1;
  }

  const int batch = [&]() {
    const Record* r = FindRecord(records, "config/batch");
    return r != nullptr && r->dtype == RecordDType::kInt32 && r->numel() == 1
               ? static_cast<int>(RecordIntAt(*r, 0))
               : 0;
  }();
  const int seq = [&]() {
    const Record* r = FindRecord(records, "config/seq");
    return r != nullptr && r->dtype == RecordDType::kInt32 && r->numel() == 1
               ? static_cast<int>(RecordIntAt(*r, 0))
               : 0;
  }();
  const int pad_id = [&]() {
    const Record* r = FindRecord(records, "config/pad_id");
    return r != nullptr && r->dtype == RecordDType::kInt32 && r->numel() == 1
               ? static_cast<int>(RecordIntAt(*r, 0))
               : 0;
  }();
  if (batch <= 0 || seq <= 0) {
    std::fprintf(stderr,
                 "score_main: fixture has no usable config/batch or "
                 "config/seq\n");
    return 1;
  }

  const std::int64_t rows =
      static_cast<std::int64_t>(batch) * static_cast<std::int64_t>(seq);

  std::vector<std::int32_t> tokens_i32;
  const absl::Status tokens_status =
      ReadRecordInt32(FindRecord(records, "input/tokens"), rows, &tokens_i32);
  if (!tokens_status.ok()) {
    std::fprintf(stderr, "score_main: input/tokens: %s\n",
                 std::string(tokens_status.message()).c_str());
    return 1;
  }
  std::vector<std::int32_t> lengths_i32;
  const absl::Status lengths_status = ReadRecordInt32(
      FindRecord(records, "input/lengths"), batch, &lengths_i32);
  if (!lengths_status.ok()) {
    std::fprintf(stderr, "score_main: input/lengths: %s\n",
                 std::string(lengths_status.message()).c_str());
    return 1;
  }

  std::vector<int> tokens(tokens_i32.begin(), tokens_i32.end());
  std::vector<int> lengths(lengths_i32.begin(), lengths_i32.end());
  for (int b = 0; b < batch; ++b) {
    if (lengths[static_cast<std::size_t>(b)] < 0 ||
        lengths[static_cast<std::size_t>(b)] > seq) {
      std::fprintf(stderr, "score_main: input/lengths[%d] is outside [0, %d]\n",
                   b, seq);
      return 1;
    }
  }

  // Focus is optional. When present, each row's ids are a slice of the flat
  // focus id list; rows without focus carry position -1.
  std::vector<int> focus_positions(static_cast<std::size_t>(batch), -1);
  std::vector<int> focus_offsets(static_cast<std::size_t>(batch) + 1, 0);
  std::vector<int> focus_ids;
  bool has_focus = false;
  const Record* positions_record = FindRecord(records, "input/focus_positions");
  if (positions_record != nullptr) {
    std::vector<std::int32_t> positions;
    std::vector<std::int32_t> offsets;
    std::vector<std::int32_t> ids;
    absl::Status focus_status =
        ReadRecordInt32(positions_record, batch, &positions);
    if (focus_status.ok()) {
      focus_status = ReadRecordInt32(FindRecord(records, "input/focus_offsets"),
                                     batch + 1, &offsets);
    }
    if (focus_status.ok()) {
      focus_status =
          ReadRecordInt32(FindRecord(records, "input/focus_ids"),
                          offsets.empty() ? 0 : offsets.back(), &ids);
    }
    if (!focus_status.ok()) {
      std::fprintf(stderr, "score_main: focus records: %s\n",
                   std::string(focus_status.message()).c_str());
      return 1;
    }
    if (offsets.front() != 0 ||
        offsets.back() != static_cast<std::int32_t>(ids.size())) {
      std::fprintf(stderr, "score_main: focus offsets do not span focus ids\n");
      return 1;
    }
    for (int b = 0; b < batch; ++b) {
      if (offsets[static_cast<std::size_t>(b)] >
          offsets[static_cast<std::size_t>(b) + 1]) {
        std::fprintf(stderr, "score_main: focus offsets are not monotonic\n");
        return 1;
      }
      if (positions[static_cast<std::size_t>(b)] >= 0) has_focus = true;
    }
    focus_positions.assign(positions.begin(), positions.end());
    focus_offsets.assign(offsets.begin(), offsets.end());
    focus_ids.assign(ids.begin(), ids.end());
  }

  absl::StatusOr<std::unique_ptr<nanochat::Model>> created =
      nanochat::Model::Create(model_config);
  if (!created.ok()) {
    std::fprintf(stderr, "score_main: %s\n",
                 std::string(created.status().message()).c_str());
    return 1;
  }
  std::unique_ptr<nanochat::Model> model = std::move(*created);
  if (!model_path.empty()) {
    if (!nanochat::Checkpointer::LoadModel(model.get(), model_path)) {
      std::fprintf(stderr, "score_main: cannot load checkpoint %s\n",
                   model_path.c_str());
      return 1;
    }
  } else {
    model->InitWeights(seed);
  }

  std::vector<nanochat::ScoreFocus> focus(static_cast<std::size_t>(batch));
  for (int b = 0; b < batch; ++b) {
    const int start = focus_offsets[static_cast<std::size_t>(b)];
    const int end = focus_offsets[static_cast<std::size_t>(b) + 1];
    focus[static_cast<std::size_t>(b)].position =
        focus_positions[static_cast<std::size_t>(b)];
    focus[static_cast<std::size_t>(b)].ids =
        focus_ids.empty() ? nullptr : focus_ids.data() + start;
    focus[static_cast<std::size_t>(b)].count = end - start;
  }

  std::vector<nanochat::ScoreResult> results;
  nanochat::ScoreBatch(model.get(), tokens.data(), batch, seq, lengths.data(),
                       has_focus ? focus.data() : nullptr, &results);
  if (results.size() != static_cast<std::size_t>(batch)) {
    std::fprintf(stderr, "score_main: ScoreBatch did not score the batch\n");
    return 1;
  }

  std::vector<std::int32_t> argmax_out;
  std::vector<float> nll_values;
  std::vector<std::int32_t> focus_offsets_out(
      static_cast<std::size_t>(batch) + 1, 0);
  std::vector<float> focus_logits_out;
  nll_values.reserve(static_cast<std::size_t>(rows));
  argmax_out.reserve(static_cast<std::size_t>(rows));
  for (int b = 0; b < batch; ++b) {
    const nanochat::ScoreResult& result = results[static_cast<std::size_t>(b)];
    for (int p = 0; p < seq; ++p) {
      nll_values.push_back(result.nll[static_cast<std::size_t>(p)]);
      argmax_out.push_back(result.argmax[static_cast<std::size_t>(p)]);
    }
    for (float value : result.focus_logits) focus_logits_out.push_back(value);
    focus_offsets_out[static_cast<std::size_t>(b) + 1] =
        static_cast<std::int32_t>(focus_logits_out.size());
  }

  std::vector<Record> output;
  output.push_back(MakeInt32Record("config/version", {1},
                                   {static_cast<std::int32_t>(kVersion)}));
  output.push_back(MakeInt32Record("config/batch", {1}, {batch}));
  output.push_back(MakeInt32Record("config/seq", {1}, {seq}));
  output.push_back(MakeInt32Record("config/pad_id", {1}, {pad_id}));
  output.push_back(MakeFloat32Record(
      "result/nll",
      {static_cast<std::uint64_t>(batch), static_cast<std::uint64_t>(seq)},
      nll_values));
  output.push_back(MakeInt32Record(
      "result/argmax",
      {static_cast<std::uint64_t>(batch), static_cast<std::uint64_t>(seq)},
      argmax_out));
  output.push_back(MakeInt32Record("result/focus_offsets",
                                   {static_cast<std::uint64_t>(batch) + 1},
                                   focus_offsets_out));
  output.push_back(MakeFloat32Record(
      "result/focus_logits",
      {static_cast<std::uint64_t>(focus_logits_out.size())}, focus_logits_out));

  const absl::Status saved = SaveRecordFile(out_path, "NANOEVL1", output);
  if (!saved.ok()) {
    std::fprintf(stderr, "score_main: %s\n",
                 std::string(saved.message()).c_str());
    return 1;
  }
  std::printf("score_main: scored %d x %d, wrote %s\n", batch, seq,
              out_path.c_str());
  return 0;
}
}  // namespace nanochat
