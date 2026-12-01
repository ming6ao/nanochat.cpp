#include "src/data/sft_shard.h"

#include <cstdint>

#include "absl/status/status.h"
#include "src/data/record_file.h"

namespace nanochat {

absl::Status LoadSftShard(const std::string& path, SftShard* shard) {
  std::vector<Record> records;
  const absl::Status loaded = LoadRecordFile(path, {"NCSFT001"}, &records);
  if (!loaded.ok()) return loaded;
  const Record* tokens = FindRecord(records, "tokens");
  const Record* targets = FindRecord(records, "targets");
  if (tokens == nullptr || targets == nullptr || tokens->shape.size() != 2 ||
      targets->shape.size() != 2) {
    return absl::InvalidArgumentError(
        "the SFT shard must hold two rank-2 records, tokens and targets");
  }
  if (tokens->shape != targets->shape) {
    return absl::InvalidArgumentError(
        "the SFT shard records have different shapes");
  }
  const std::int64_t rows = static_cast<std::int64_t>(tokens->shape[0]);
  const std::int64_t seq = static_cast<std::int64_t>(tokens->shape[1]);
  if (rows < 1 || seq < 1) {
    return absl::InvalidArgumentError("the SFT shard has a nonpositive shape");
  }
  const std::int64_t numel = rows * seq;
  const absl::Status tokens_status =
      ReadRecordInt32Vector(records, "tokens", numel, &shard->tokens);
  if (!tokens_status.ok()) return tokens_status;
  const absl::Status targets_status =
      ReadRecordInt32Vector(records, "targets", numel, &shard->targets);
  if (!targets_status.ok()) return targets_status;
  shard->rows = static_cast<int>(rows);
  shard->seq = static_cast<int>(seq);
  return absl::Status();
}

}  // namespace nanochat
