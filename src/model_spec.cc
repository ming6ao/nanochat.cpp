// The spec reader and the derivation into `Config`
// (`include/nanochat/model_spec.h`).
//
// Three rules drive this file, and each of them is a rejection rather than a
// default:
//
//   * The field set is closed. An unknown key at any level is an error naming
//     the key, because a spec is a description of what a model *is*, and a
//     field the reader does not implement is a meaning the graph would silently
//  not run (`docs/contract.md`, additions are free).
//   * `spec_version` is exact. A file that declares a version this reader does
//     not implement is rejected by number instead of half-parsed, so a newer
//     package cannot be read as an older one.
//   * A block kind is closed in both directions. A kind name that does not
//     appear in the header's vocabulary is rejected with its name; it is never
//     rounded to the nearest kind the reader knows
//  (`docs/contract.md`, the block entry).
//
// `ModelSpecToConfig` then derives the runtime struct. `Config` stays the
// derived struct: it keeps `head_dim()`, `mlp_dim()`, `window_left()` and
// `Validate()`, and the spec never duplicates them. The one field the spec
// *does* drive is `window_pattern`, built from the ordered block list, so the
// block list and the mask the graph runs cannot disagree.
//
// Every rejection is an `absl::InvalidArgumentError` that names what it
// refused. A caller reads `ok()` before it reads the value, because exceptions
// are off, and an unreadable file keeps the status `json::ParseFile` answers.
// Each message is the one a log line or a test already reads, so a message is
// never reworded here (`docs/dependency-admission.md`, the migration).

#include "nanochat/model_spec.h"

#include <cmath>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "src/capability_names.h"
#include "src/json.h"

namespace nanochat {
namespace {

// ---------------------------------------------------------------------------
// Field access
// ---------------------------------------------------------------------------

std::string Quote(const std::string& value) { return "\"" + value + "\""; }

// The required member `name` of `object`. A missing field is an error naming
// the object and the field, so no caller dereferences a null.
[[nodiscard]] absl::StatusOr<const json::Value*> Member(
    const json::Value& object, const char* where, const char* name) {
  const json::Value* value = object.Find(name);
  if (value == nullptr) {
    return absl::InvalidArgumentError(std::string(where) + " has no \"" + name +
                                      "\" field");
  }
  return value;
}

// Rejects any key of `object` that is not in `allowed`. The field set is
// closed, so this runs on every object this reader reads.
[[nodiscard]] absl::Status RejectUnknownKeys(
    const json::Value& object, const char* where,
    const std::vector<const char*>& allowed) {
  for (const auto& entry : object.object()) {
    bool known = false;
    for (const char* name : allowed) {
      if (entry.first == name) {
        known = true;
        break;
      }
    }
    if (!known) {
      std::string spelled;
      for (const char* name : allowed) {
        if (!spelled.empty()) spelled += ", ";
        spelled += name;
      }
      return absl::InvalidArgumentError(
          std::string(where) + " has an unknown field " + Quote(entry.first) +
          "; the field set is closed and this reader implements: " + spelled);
    }
  }
  return absl::Status();
}

[[nodiscard]] absl::Status WantObject(const json::Value& value,
                                      const char* where) {
  if (value.is_object()) return absl::Status();
  return absl::InvalidArgumentError(
      std::string(where) + " must be an object, not " + value.KindName());
}

[[nodiscard]] absl::Status WantString(const json::Value& value,
                                      const char* where, std::string* out) {
  if (!value.is_string()) {
    return absl::InvalidArgumentError(
        std::string(where) + " must be a string, not " + value.KindName());
  }
  *out = value.string();
  return absl::Status();
}

[[nodiscard]] absl::Status WantInt(const json::Value& value, const char* where,
                                   int* out) {
  if (!value.Integer(out)) {
    return absl::InvalidArgumentError(
        std::string(where) + " must be an integer, not " + value.KindName());
  }
  return absl::Status();
}

[[nodiscard]] absl::Status WantFloat(const json::Value& value,
                                     const char* where, float* out) {
  if (!value.is_number()) {
    return absl::InvalidArgumentError(
        std::string(where) + " must be a number, not " + value.KindName());
  }
  *out = static_cast<float>(value.number());
  return absl::Status();
}

[[nodiscard]] absl::Status WantBool(const json::Value& value, const char* where,
                                    bool* out) {
  if (!value.is_bool()) {
    return absl::InvalidArgumentError(
        std::string(where) + " must be true or false, not " + value.KindName());
  }
  *out = value.boolean();
  return absl::Status();
}

template <typename Row, typename Enum, std::size_t N>
[[nodiscard]] absl::Status ParseEnum(const json::Value& value,
                                     const char* where, const char* what,
                                     const Row (&rows)[N], Enum* out) {
  std::string spelling;
  if (absl::Status status = WantString(value, where, &spelling); !status.ok()) {
    return status;
  }
  for (const Row& row : rows) {
    if (spelling == row.name) {
      *out = row.value;
      return absl::Status();
    }
  }
  std::string accepted;
  for (const Row& row : rows) {
    if (!accepted.empty()) accepted += ", ";
    accepted += row.name;
  }
  return absl::InvalidArgumentError(std::string(where) + " names an unknown " +
                                    what + " " + Quote(spelling) +
                                    "; this reader accepts: " + accepted);
}

// The typed required-field readers: one per scalar type, so a section reads as
// one line per field with no null in the middle.
[[nodiscard]] absl::Status NeedInt(const json::Value& object, const char* where,
                                   const char* name, int* out) {
  const absl::StatusOr<const json::Value*> member = Member(object, where, name);
  if (!member.ok()) return member.status();
  return WantInt(**member, (std::string(where) + "." + name).c_str(), out);
}

[[nodiscard]] absl::Status NeedFloat(const json::Value& object,
                                     const char* where, const char* name,
                                     float* out) {
  const absl::StatusOr<const json::Value*> member = Member(object, where, name);
  if (!member.ok()) return member.status();
  return WantFloat(**member, (std::string(where) + "." + name).c_str(), out);
}

[[nodiscard]] absl::Status NeedBool(const json::Value& object,
                                    const char* where, const char* name,
                                    bool* out) {
  const absl::StatusOr<const json::Value*> member = Member(object, where, name);
  if (!member.ok()) return member.status();
  return WantBool(**member, (std::string(where) + "." + name).c_str(), out);
}

[[nodiscard]] absl::Status NeedString(const json::Value& object,
                                      const char* where, const char* name,
                                      std::string* out) {
  const absl::StatusOr<const json::Value*> member = Member(object, where, name);
  if (!member.ok()) return member.status();
  return WantString(**member, (std::string(where) + "." + name).c_str(), out);
}

// The required member `name`, which must then parse as `what`.
template <typename Row, typename Enum, std::size_t N>
[[nodiscard]] absl::Status NeedEnum(const json::Value& object,
                                    const char* where, const char* name,
                                    const char* what, const Row (&rows)[N],
                                    Enum* out) {
  const absl::StatusOr<const json::Value*> member = Member(object, where, name);
  if (!member.ok()) return member.status();
  return ParseEnum(**member, (std::string(where) + "." + name).c_str(), what,
                   rows, out);
}

// ---------------------------------------------------------------------------
// The closed value vocabularies
// ---------------------------------------------------------------------------

// Each table is one row per enum value: the JSON spelling, the enum value. The
// spellings are the ones `models/nanochat-default/spec.json` uses, which are
// the header's enum names (`include/nanochat/model_spec.h`).
// `docs/contract.md` spells some of them differently (`gqa_self_attention`,
// `full`/`sliding`, `plain_residual`/`value_gated_residual`); the header is the
// field-list authority this reader implements, and the mismatch is recorded in
// that package's README and in this campaign's node report. An unknown spelling
// is rejected with the accepted set rather than mapped onto the nearest
// meaning.

struct NormRow {
  const char* name;
  NormKind value;
};
constexpr NormRow kNormRows[] = {
    {"rms_norm", NormKind::kRmsNorm},
};

struct AttentionRow {
  const char* name;
  AttentionKind value;
};
constexpr AttentionRow kAttentionRows[] = {
    {"causal", AttentionKind::kCausal},
    {"sliding_window", AttentionKind::kSlidingWindow},
};

struct VariantRow {
  const char* name;
  AttentionVariant value;
};
constexpr VariantRow kVariantRows[] = {
    {"mha", AttentionVariant::kMha},
    {"gqa", AttentionVariant::kGqa},
};

struct PositionRow {
  const char* name;
  PositionKind value;
};
constexpr PositionRow kPositionRows[] = {
    {"none", PositionKind::kNone},
    {"rope", PositionKind::kRope},
};

struct MlpRow {
  const char* name;
  MlpKind value;
};
constexpr MlpRow kMlpRows[] = {
    {"relu_square", MlpKind::kReluSquare},
};

struct ResidualRow {
  const char* name;
  ResidualKind value;
};
constexpr ResidualRow kResidualRows[] = {
    {"plain", ResidualKind::kPlain},
    {"blend", ResidualKind::kBlend},
};

struct DTypeRow {
  const char* name;
  DTypePolicy value;
};
constexpr DTypeRow kDTypeRows[] = {
    {"build_default", DTypePolicy::kBuildDefault},
    {"fp32", DTypePolicy::kFp32},
    {"bf16", DTypePolicy::kBf16},
    {"fp8", DTypePolicy::kFp8},
};

struct HeadRow {
  const char* name;
  HeadKind value;
};
constexpr HeadRow kHeadRows[] = {
    {"untied_linear", HeadKind::kUntiedLinear},
};

struct LossRow {
  const char* name;
  LossKind value;
};
constexpr LossRow kLossRows[] = {
    {"softcap_cross_entropy", LossKind::kSoftcapCrossEntropy},
};

// ---------------------------------------------------------------------------
// The sections
// ---------------------------------------------------------------------------

[[nodiscard]] absl::Status ParseRequires(const json::Value& value,
                                         ModelSpec* spec) {
  const char* where = "requires";
  if (!value.is_array()) {
    return absl::InvalidArgumentError(std::string(where) +
                                      " must be an array of strings, "
                                      "not " +
                                      value.KindName());
  }
  std::uint64_t mask = 0;
  for (const json::Value& entry : value.array()) {
    std::string name;
    if (absl::Status status = WantString(entry, "a requires entry", &name);
        !status.ok()) {
      return status;
    }
    std::uint64_t bit = 0;
    if (!ParseCapabilityName(name, &bit)) {
      return absl::InvalidArgumentError(
          "requires names " + Quote(name) +
          ", which is not in the capability vocabulary this "
          "build defines (docs/contract.md, the bits table)");
    }
    if (IsOverrideCapability(bit)) {
      return absl::InvalidArgumentError(
          "requires names the override bit " + Quote(name) +
          "; a model states what its semantics need, and an "
          "implementation choice is not a semantic "
          "(docs/contract.md, the bits table)");
    }
    mask |= bit;
  }
  spec->requires_features = mask;
  return absl::Status();
}

[[nodiscard]] absl::Status ParseDimensions(const json::Value& value,
                                           DimensionsSpec* out) {
  const char* where = "dimensions";
  absl::Status status = WantObject(value, where);
  if (!status.ok()) return status;
  status = RejectUnknownKeys(
      value, where,
      {"num_heads", "num_kv_heads", "hidden_dim", "seq_len", "rope_base"});
  if (!status.ok()) return status;
  status = NeedInt(value, where, "num_heads", &out->num_heads);
  if (!status.ok()) return status;
  status = NeedInt(value, where, "num_kv_heads", &out->num_kv_heads);
  if (!status.ok()) return status;
  status = NeedInt(value, where, "hidden_dim", &out->hidden_dim);
  if (!status.ok()) return status;
  status = NeedInt(value, where, "seq_len", &out->seq_len);
  if (!status.ok()) return status;
  return NeedFloat(value, where, "rope_base", &out->rope_base);
}

[[nodiscard]] absl::Status ParseBlock(const json::Value& value, int index,
                                      BlockSpec* out) {
  const std::string where = "blocks[" + std::to_string(index) + "]";
  const char* w = where.c_str();
  absl::Status status = WantObject(value, w);
  if (!status.ok()) return status;
  status = RejectUnknownKeys(value, w,
                             {"norm", "attention", "attention_variant",
                              "position", "mlp", "residual", "dtype"});
  if (!status.ok()) return status;
  status = NeedEnum(value, w, "norm", "norm kind", kNormRows, &out->norm);
  if (!status.ok()) return status;
  status = NeedEnum(value, w, "attention", "attention kind", kAttentionRows,
                    &out->attention);
  if (!status.ok()) return status;
  status = NeedEnum(value, w, "attention_variant", "attention variant",
                    kVariantRows, &out->attention_variant);
  if (!status.ok()) return status;
  status = NeedEnum(value, w, "position", "position kind", kPositionRows,
                    &out->position);
  if (!status.ok()) return status;
  status = NeedEnum(value, w, "mlp", "mlp kind", kMlpRows, &out->mlp);
  if (!status.ok()) return status;
  status = NeedEnum(value, w, "residual", "residual kind", kResidualRows,
                    &out->residual);
  if (!status.ok()) return status;
  return NeedEnum(value, w, "dtype", "dtype policy", kDTypeRows, &out->dtype);
}

[[nodiscard]] absl::Status ParseBlocks(const json::Value& value,
                                       ModelSpec* spec) {
  if (!value.is_array()) {
    return absl::InvalidArgumentError(
        std::string("blocks must be an array, not ") + value.KindName());
  }
  if (value.array().empty()) {
    return absl::InvalidArgumentError(
        "blocks is empty; its length *is* num_layers and the "
        "graph needs at least one block");
  }
  spec->blocks.clear();
  spec->blocks.reserve(value.array().size());
  for (std::size_t i = 0; i < value.array().size(); ++i) {
    BlockSpec block;
    if (absl::Status status =
            ParseBlock(value.array()[i], static_cast<int>(i), &block);
        !status.ok()) {
      return status;
    }
    spec->blocks.push_back(block);
  }
  return absl::Status();
}

[[nodiscard]] absl::Status ParseEmbeddings(const json::Value& value,
                                           EmbeddingsSpec* out) {
  const char* where = "embeddings";
  absl::Status status = WantObject(value, where);
  if (!status.ok()) return status;
  status = RejectUnknownKeys(
      value, where, {"vocab_size", "padded_vocab_size", "value_embedding"});
  if (!status.ok()) return status;
  status = NeedInt(value, where, "vocab_size", &out->vocab_size);
  if (!status.ok()) return status;
  status = NeedInt(value, where, "padded_vocab_size", &out->padded_vocab_size);
  if (!status.ok()) return status;
  return NeedBool(value, where, "value_embedding", &out->value_embedding);
}

[[nodiscard]] absl::Status ParseHead(const json::Value& value, HeadSpec* out) {
  const char* where = "head";
  absl::Status status = WantObject(value, where);
  if (!status.ok()) return status;
  status = RejectUnknownKeys(value, where, {"kind", "logit_softcap"});
  if (!status.ok()) return status;
  status = NeedEnum(value, where, "kind", "head kind", kHeadRows, &out->kind);
  if (!status.ok()) return status;
  return NeedFloat(value, where, "logit_softcap", &out->logit_softcap);
}

[[nodiscard]] absl::Status ParseLoss(const json::Value& value, LossSpec* out) {
  const char* where = "loss";
  absl::Status status = WantObject(value, where);
  if (!status.ok()) return status;
  status = RejectUnknownKeys(value, where, {"kind", "ignore_index"});
  if (!status.ok()) return status;
  status = NeedEnum(value, where, "kind", "loss kind", kLossRows, &out->kind);
  if (!status.ok()) return status;
  return NeedInt(value, where, "ignore_index", &out->ignore_index);
}

[[nodiscard]] absl::Status ParsePolicy(const json::Value& value,
                                       PolicySpec* out) {
  const char* where = "policy";
  absl::Status status = WantObject(value, where);
  if (!status.ok()) return status;
  status = RejectUnknownKeys(
      value, where,
      {"dtype", "allow_fused_overrides", "require_primitive_tier"});
  if (!status.ok()) return status;
  status =
      NeedEnum(value, where, "dtype", "dtype policy", kDTypeRows, &out->dtype);
  if (!status.ok()) return status;
  status = NeedBool(value, where, "allow_fused_overrides",
                    &out->allow_fused_overrides);
  if (!status.ok()) return status;
  return NeedBool(value, where, "require_primitive_tier",
                  &out->require_primitive_tier);
}

// The block list of the built-in default spec: `Config`'s own defaults, which
// means twelve blocks tiled `SSSL` with the ResFormer residual, rotary
// positions, and the relu^2 MLP on every block.
void FillDefaultBlocks(std::vector<BlockSpec>* blocks, int num_layers) {
  blocks->clear();
  blocks->reserve(static_cast<std::size_t>(num_layers));
  const char kPattern[] = "SSSL";
  const std::size_t pattern_len = sizeof(kPattern) - 1;
  for (int i = 0; i < num_layers; ++i) {
    BlockSpec block;
    block.attention = kPattern[static_cast<std::size_t>(i) % pattern_len] == 'S'
                          ? AttentionKind::kSlidingWindow
                          : AttentionKind::kCausal;
    blocks->push_back(block);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// The built-in default and the file lookup
// ---------------------------------------------------------------------------

const ModelSpec& DefaultModelSpec() {
  static const ModelSpec kDefault = [] {
    ModelSpec spec;
    spec.spec_version = kModelSpecVersion;
    spec.name = "default";
    spec.requires_features = kFeatureRope | kFeatureSlidingWindow |
                             kFeatureValueGate | kFeaturePrimitiveTierComplete;
    // `Config`'s own defaults: twelve blocks tiled `SSSL`.
    FillDefaultBlocks(&spec.blocks, Config().num_layers);
    return spec;
  }();
  return kDefault;
}

std::string ModelSpecPath(const std::string& name) {
  return "models/" + name + "/spec.json";
}

absl::StatusOr<ModelSpec> ParseModelSpec(const std::string& path) {
  json::Value root;
  const absl::Status parsed = json::ParseFile(path, &root);
  if (!parsed.ok()) return parsed;
  const char* where = "spec";
  absl::Status status = WantObject(root, where);
  if (!status.ok()) return status;

  ModelSpec spec;
  status =
      RejectUnknownKeys(root, where,
                        {"spec_version", "name", "requires", "dimensions",
                         "blocks", "embeddings", "head", "loss", "policy"});
  if (!status.ok()) return status;

  int version = 0;
  status = NeedInt(root, where, "spec_version", &version);
  if (!status.ok()) return status;
  if (version != kModelSpecVersion) {
    return absl::InvalidArgumentError(
        "spec_version " + std::to_string(version) +
        " is not this reader's version (" + std::to_string(kModelSpecVersion) +
        "); a spec format this build does not implement is "
        "refused by number, not half-parsed");
  }
  spec.spec_version = version;

  status = NeedString(root, where, "name", &spec.name);
  if (!status.ok()) return status;
  if (spec.name.empty()) return absl::InvalidArgumentError("name is empty");

  // Each required section is fetched once; a missing one is an error naming
  // it, so no section parser is called with a null.
  const absl::StatusOr<const json::Value*> requires_value =
      Member(root, where, "requires");
  if (!requires_value.ok()) return requires_value.status();
  const absl::StatusOr<const json::Value*> dimensions =
      Member(root, where, "dimensions");
  if (!dimensions.ok()) return dimensions.status();
  const absl::StatusOr<const json::Value*> blocks =
      Member(root, where, "blocks");
  if (!blocks.ok()) return blocks.status();
  const absl::StatusOr<const json::Value*> embeddings =
      Member(root, where, "embeddings");
  if (!embeddings.ok()) return embeddings.status();
  const absl::StatusOr<const json::Value*> head = Member(root, where, "head");
  if (!head.ok()) return head.status();
  const absl::StatusOr<const json::Value*> loss = Member(root, where, "loss");
  if (!loss.ok()) return loss.status();
  const absl::StatusOr<const json::Value*> policy =
      Member(root, where, "policy");
  if (!policy.ok()) return policy.status();

  status = ParseRequires(**requires_value, &spec);
  if (!status.ok()) return status;
  status = ParseDimensions(**dimensions, &spec.dimensions);
  if (!status.ok()) return status;
  status = ParseBlocks(**blocks, &spec);
  if (!status.ok()) return status;
  status = ParseEmbeddings(**embeddings, &spec.embeddings);
  if (!status.ok()) return status;
  status = ParseHead(**head, &spec.head);
  if (!status.ok()) return status;
  status = ParseLoss(**loss, &spec.loss);
  if (!status.ok()) return status;
  status = ParsePolicy(**policy, &spec.policy);
  if (!status.ok()) return status;

  status = ValidateModelSpec(spec);
  if (!status.ok()) return status;
  return spec;
}

absl::StatusOr<ModelSpec> LookupModelSpec(const char* name) {
  if (name == nullptr || *name == '\0') return DefaultModelSpec();
  return ParseModelSpec(ModelSpecPath(name));
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

absl::Status ValidateModelSpec(const ModelSpec& spec) {
  const DimensionsSpec& dims = spec.dimensions;
  if (spec.spec_version != kModelSpecVersion) {
    return absl::InvalidArgumentError("spec_version " +
                                      std::to_string(spec.spec_version) +
                                      " is not this build's version (" +
                                      std::to_string(kModelSpecVersion) + ")");
  }
  if (spec.blocks.empty()) {
    return absl::InvalidArgumentError(
        "blocks is empty; its length *is* num_layers");
  }
  if (dims.hidden_dim <= 0 || dims.num_heads <= 0 || dims.num_kv_heads <= 0 ||
      dims.seq_len <= 0) {
    return absl::InvalidArgumentError("dimensions must be positive");
  }
  if (spec.embeddings.vocab_size <= 0 ||
      spec.embeddings.padded_vocab_size <= 0) {
    return absl::InvalidArgumentError("vocabulary sizes must be positive");
  }
  if (dims.hidden_dim % dims.num_heads != 0) {
    return absl::InvalidArgumentError(
        "hidden_dim must be divisible by num_heads");
  }
  const int head_dim = dims.hidden_dim / dims.num_heads;
  if (head_dim % 2 != 0) {
    return absl::InvalidArgumentError(
        "head_dim must be even for rotary positions");
  }
  // **One head width, and it is 128.** The attention tile's value and gradient
  // products are `m64n128k16`: their `n` is the head width, and their
  // accumulator is 64 rows by the head width. A width of 128 is the widest
  // whose two accumulators, the score tile, and the operand words fit the
  // register file, and no narrower width is instantiated. A model that states
  // another width would take the batched path at five times the cost, or stop
  // in the seam where that path states a form the tensor-core tile lacks. So
  // the width is a conformance rule and not a schedule choice.
  if (head_dim != 128) {
    return absl::InvalidArgumentError(
        "head_dim must be 128: the attention tile states one width");
  }
  if (dims.num_heads % dims.num_kv_heads != 0) {
    return absl::InvalidArgumentError(
        "num_heads must be divisible by num_kv_heads");
  }
  if (spec.embeddings.padded_vocab_size < spec.embeddings.vocab_size) {
    return absl::InvalidArgumentError(
        "padded_vocab_size must be >= vocab_size");
  }
  if (!(dims.rope_base > 0.0f) || !std::isfinite(dims.rope_base)) {
    return absl::InvalidArgumentError("rope_base must be finite and positive");
  }
  if (!std::isfinite(spec.head.logit_softcap) ||
      spec.head.logit_softcap <= 0.0f) {
    return absl::InvalidArgumentError(
        "head.logit_softcap must be finite and positive");
  }
  // The short window `Config` derives for an `S` block: a quarter of the
  // context rounded up to a 128-token attention tile. It is a derived value,
  // not a declared one, so a context shorter than one tile is clamped by the
  // graph's `EffectiveWindow` rather than rejected here.
  const int short_window = ((dims.seq_len / 4 + 127) / 128) * 128;
  (void)short_window;
  for (std::size_t i = 0; i < spec.blocks.size(); ++i) {
    const BlockSpec& block = spec.blocks[i];
    const std::string at = "blocks[" + std::to_string(i) + "]";
    if (block.attention_variant == AttentionVariant::kMha &&
        dims.num_heads != dims.num_kv_heads) {
      return absl::InvalidArgumentError(
          at + " declares the mha variant but num_heads (" +
          std::to_string(dims.num_heads) + ") differs from num_kv_heads (" +
          std::to_string(dims.num_kv_heads) + ")");
    }
    if (block.attention_variant == AttentionVariant::kGqa &&
        dims.num_kv_heads > dims.num_heads) {
      return absl::InvalidArgumentError(
          at +
          " declares the gqa variant but num_kv_heads "
          "exceeds num_heads");
    }
    if (block.attention == AttentionKind::kSlidingWindow && dims.seq_len <= 0) {
      return absl::InvalidArgumentError(
          at +
          " declares a sliding window inside a non-positive "
          "context");
    }
  }
  const std::uint64_t named = AllNamedCapabilityBits();
  if ((spec.requires_features & ~named) != 0) {
    return absl::InvalidArgumentError(
        "requires_features carries bits this build has no "
        "vocabulary entry for");
  }
  if (IsOverrideCapability(spec.requires_features)) {
    return absl::InvalidArgumentError(
        "requires_features carries an override bit; a model "
        "never requires an implementation choice");
  }
  return absl::Status();
}

// ---------------------------------------------------------------------------
// The derivation
// ---------------------------------------------------------------------------

absl::StatusOr<Config> ModelSpecToConfig(const ModelSpec& spec) {
  const absl::Status valid = ValidateModelSpec(spec);
  if (!valid.ok()) return valid;

  Config derived;
  derived.num_layers = static_cast<int>(spec.blocks.size());
  derived.num_heads = spec.dimensions.num_heads;
  // `kMha` means one key/value head per query head, whatever the dimensions
  // section says; `kGqa` carries the declared count.
  derived.num_kv_heads =
      spec.blocks.front().attention_variant == AttentionVariant::kMha
          ? spec.dimensions.num_heads
          : spec.dimensions.num_kv_heads;
  derived.hidden_dim = spec.dimensions.hidden_dim;
  derived.seq_len = spec.dimensions.seq_len;
  derived.vocab_size = spec.embeddings.vocab_size;
  derived.padded_vocab_size = spec.embeddings.padded_vocab_size;
  derived.rope_base = spec.dimensions.rope_base;
  derived.value_embedding = spec.embeddings.value_embedding;

  // The mask the graph runs is built from the ordered block list, so the two
  // cannot disagree: 'S' for a sliding-window block, 'L' for a full-context
  // one. `Config::window_left` reads this string.
  derived.window_pattern.clear();
  derived.window_pattern.reserve(spec.blocks.size());
  for (const BlockSpec& block : spec.blocks) {
    derived.window_pattern.push_back(
        block.attention == AttentionKind::kSlidingWindow ? 'S' : 'L');
  }
  // `Config::window_pattern` is a pattern, not a per-layer record:
  // `window_left(layer)` indexes it modulo its length. The derived string is
  // therefore reduced to its shortest repeating unit, which is the same mask
  // for every layer (`"SSSLSSSLSSSL"` derives the historical `"SSSL"`) and a
  // non-periodic block list keeps its full spelling because no unit repeats.
  {
    const std::string full = derived.window_pattern;
    for (std::size_t unit = 1; unit <= full.size(); ++unit) {
      if (full.size() % unit != 0) continue;
      bool periodic = true;
      for (std::size_t i = unit; i < full.size() && periodic; ++i) {
        if (full[i] != full[i % unit]) periodic = false;
      }
      if (periodic) {
        derived.window_pattern = full.substr(0, unit);
        break;
      }
    }
  }

  // A fact with no representation in `Config` is an error rather than a
  // silent drop. Position is the live case: the derived struct has no field
  // for "no rotation", and the graph always rotates, so a `none` block would
  // run a different meaning than it declares.
  for (std::size_t i = 0; i < spec.blocks.size(); ++i) {
    if (spec.blocks[i].position == PositionKind::kNone) {
      return absl::InvalidArgumentError(
          "blocks[" + std::to_string(i) +
          "] declares no positional treatment, which Config "
          "cannot represent: the graph always applies "
          "rotary positions");
    }
  }

  // `Config::Validate` is a `bool` and a message because `config.h` is a
  // header a device source reaches. It is the one inner boundary here.
  std::string why;
  if (!derived.Validate(&why)) return absl::InvalidArgumentError(why);
  return derived;
}

}  // namespace nanochat
