#!/usr/bin/env python3
"""Generate the capability rows that are data, and check the rows that are
prose.

The capability vocabulary splits by *content*. The bits table of
``docs/contract.md`` is the authority for the fifteen names and their order, and
``include/nanochat/tensor.h`` is the authority for the values.
A table that holds nothing but a name, a bit and a position is therefore
derived, and a table that also carries a hand-written sentence is not:

* **emitted** -- ``backends/cpu/caps_names.h``, ``backends/cuda/caps_names.h``,
  the closed lists in ``backends/cpu/caps_test.cc``, ``kBackendNames``, and the
  backend build-feature table in ``src/spec/device_profile.cc``.
* **checked** -- the rows of ``src/spec/capability_names.h``, which keep a
  hand-written ``consequence`` sentence per row that the spec does not supply,
  the ``features[]`` arrays, and their build-owned bits against the seam and
  fused registrations. The check compares names, bits, and order.

Both modes read the same parse, so a name that is added to the spec and not to
the header is one failure with one message, not two.

Every emitted region sits between a ``BEGIN GENERATED`` and an ``END GENERATED``
marker pair, so the prose around it survives a rewrite. ``--write`` replaces the
bytes between the markers and touches nothing else; running it twice leaves the
tree unchanged.

The same ``--check`` also checks the block-kind aliases and the seam tier table,
which consume the same parse:

* **kind half** -- the kinds table of ``docs/contract.md`` names a kind that
  ``src/spec/model_spec.cc`` does not accept, or ``src/spec/model_spec.cc`` accepts a
  spelling that has no prose row. The reader is the field-list authority
  (``include/nanochat/model_spec.h``), so the divergences are an explicit alias
  table with a comment per row rather than a silent rename.
* **tier table** -- every seam symbol has one tier row, and every tier row names
  a symbol in ``include/nanochat/kernels.h``. The linker already requires the
  utility and primitive symbols, so ``caps.json`` does not repeat them.

Usage::

    # Rewrite every generated region from the spec and the header.
    python3 tools/contract_vocabulary.py --write

    # Check the hand-written rows, the block kinds, and the seam inventory.
    # Exits non-zero on a mismatch, naming the file and the row.
    python3 tools/contract_vocabulary.py --check

The script is standard-library only and hermetic: it reads the repository and
writes only the generated regions of the four files named above.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The prose authority for the fifteen names and their order: the bits table
#: of ``docs/contract.md``.
SPEC_BITS = "docs/contract.md"

#: The authority for the values: one `kFeature*` constant per bit.
TENSOR_H = "include/nanochat/tensor.h"

#: The authority for the seam inventory the six closed lists are read from.
KERNELS_H = "include/nanochat/kernels.h"

#: The prose authority for the block kinds: the kinds table of the same
#: ``docs/contract.md``.
SPEC_KINDS = "docs/contract.md"

#: The reader whose closed block-entry vocabularies the kind half compares.
MODEL_SPEC_CC = "src/spec/model_spec.cc"

#: The hand-written table the check mode compares against the parse.
CAPABILITY_NAMES_H = "src/spec/capability_names.h"

#: The device declarations whose `features[]` array the check mode compares.
CAPS_JSON = ("backends/cpu/caps.json", "backends/cuda/caps.json")

#: The backend registration source that supplies its fused-override bits.
FUSED_OVERRIDES_SOURCE = "backends/cuda/fused_overrides.cc"

#: The generated regions, one marker pair per region.
CPU_CAPS_NAMES_H = "backends/cpu/caps_names.h"
CUDA_CAPS_NAMES_H = "backends/cuda/caps_names.h"
CPU_CAPS_TEST_CC = "backends/cpu/caps_test.cc"
DEVICE_PROFILE_CC = "src/spec/device_profile.cc"

BEGIN = "// BEGIN GENERATED (tools/contract_vocabulary.py --write)"
END = "// END GENERATED (tools/contract_vocabulary.py --write)"

#: Generated caps-test lists whose declaration fields retired.
RETIRED_GENERATED_REGIONS = (
    (CPU_CAPS_TEST_CC, "kUtilities"),
    (CPU_CAPS_TEST_CC, "kCompositionFamilies"),
)

#: `clang-format` is switched off inside a generated region: the script cannot
#: reproduce the formatter's column packing, and a generated region must be a
#: fixed point of the generator rather than of the formatter.
FORMAT_OFF = "// clang-format off"
FORMAT_ON = "// clang-format on"

#: The header spellings that differ from the mechanical rule
#: (`kFeature` + upper camel case of the vocabulary name).
#: The naming rule of `docs/contract.md` states the rule;
#: `include/nanochat/tensor.h` spells these two differently, so the row records
#: what the header says. Keyed by vocabulary name, valued by the header's
#: constant.
HEADER_SPELLINGS = {
    # The header predates the `stateful_` prefix: bit 10 is `kFeatureAdamW`.
    "stateful_adamw": "kFeatureAdamW",
    # As above: bit 11 is `kFeatureMuon`.
    "stateful_muon": "kFeatureMuon",
}

#: The group whose bits a model never requires. A backend's build supplies an
#: override bit only when its registration table contains that capability.
OVERRIDE_GROUP = "Override"

#: The precision pair the reference backend does not claim: it has no
#: tensor-core fp8 path, and its fp8 emulation is the oracle a GPU's fp8 bits
#: are measured against rather than a mechanism it offers.
FP8_PAIR = ("fp8_storage", "fp8_gemm")

#: The reader's closed block-entry vocabularies, one per group of the block
#: entry in `docs/contract.md`. `kDTypeRows` is deliberately absent: a
#: per-block dtype policy is a field of the entry, not a kind
#: (`docs/contract.md`, "what is not a block kind").
READER_KIND_TABLES = (
    "kNormRows",
    "kAttentionRows",
    "kVariantRows",
    "kPositionRows",
    "kMlpRows",
    "kResidualRows",
)

#: `src/spec/model_spec.cc` accepts these spellings; the kinds table of
#: `docs/contract.md` names the kind each one stands for, or `None` when it
#: names no kind at all.
#: One row per divergence, with the reason on the row: the reader is the
#: field-list authority (`include/nanochat/model_spec.h`), so the mapping is
#: recorded here rather than papered over by a rename on either side.
KIND_ALIASES: dict[str, tuple[str | None, str]] = {
    # The one spelling the prose and the reader share.
    "rms_norm": ("rms_norm", "the same spelling on both sides"),
    # The prose carries the mask as the `attention_variant` field (`full` or
    # `sliding`); the reader carries it in `AttentionKind` instead, so its two
    # values stand for the one attention kind of that table.
    "causal": ("gqa_self_attention",
               "the full-context mask of the one attention kind; the prose "
               "calls the mask `attention_variant = full`"),
    "sliding_window": ("gqa_self_attention",
                       "the windowed mask of the same kind; that table says "
                       "that the variant is a field and not a kind"),
    # The prose's one attention kind carries the head mapping; the reader's
    # `AttentionVariant` spells the two cases of that mapping.
    "mha": ("gqa_self_attention",
            "the 1:1 head mapping, the degenerate case of the one attention "
            "kind (`num_kv_heads == num_heads`)"),
    "gqa": ("gqa_self_attention",
            "the group head mapping the prose kind is named for"),
    # A field's absence value, not a kind: recorded, not resolved. The prose's
    # closure rule of that table says every value a block may name appears
    # there,
    # so this row is an F17 instance for the contract owner.
    "none": (None,
             "the position field's absence value: a block that names it "
             "enters no position into q and k, so the kinds table lists no "
             "kind for it. Recorded, not resolved"),
    "rope": ("rope", "the same spelling on both sides"),
    # A spelling divergence `src/spec/model_spec.cc:213-214` does not record: the
    # prose spells the relu-squared MLP `relu2_mlp` and the reader
    # `relu_square`.
    "relu_square": ("relu2_mlp",
                    "the prose spells the relu-squared MLP `relu2_mlp`; the "
                    "reader's spelling is not in its recorded divergence "
                    "list"),
    "plain": ("plain_residual", "the prose spells the plain add "
                               "`plain_residual`"),
    # The prose names the second residual kind for the gate it adds; the
    # reader names it for the ResFormer blend, which the prose row does not
    # carry (`models/nanochat-default/README.md`, contract gap 1).
    "blend": ("value_gated_residual",
              "the header's `kBlend` is the ResFormer residual (per-layer "
              "scale plus learned embedding blend), which the prose's "
              "`value_gated_residual` does not carry"),
}

#: The tier of every symbol in `include/nanochat/kernels.h`, keyed by symbol.
#: The tier names are the tree's own (`docs/kernels.md` "Kernel tiers",
#: `docs/contract.md` "what is not a bit"). Utilities and primitives are tier
#: labels only; the linker enforces those symbols. Stateful and override bits
#: are build claims checked against the seam and backend registration.
SEAM_TIERS: dict[str, tuple[str, str]] = {
    # The seven device utilities of docs/kernels.md.
    "Alloc": ("utilities", "device memory"),
    "Free": ("utilities", "device memory"),
    "Memcpy": ("utilities", "device memory"),
    "CopyRows": ("utilities", "device memory"),
    "Memset": ("utilities", "device memory"),
    "Synchronize": ("utilities", "the stream barrier"),
    "GetCaps": ("utilities", "the capability report"),
    # The arithmetic tier every backend links, plus optional fp8 entries.
    "Gemm": ("primitives", "the forward GEMM"),
    "GemmWgrad": ("primitives", "the weight-gradient GEMM"),
    "QuantizeFp8": ("primitives", "optional: the `fp8_storage` bit"),
    "QuantizeFp8Both": ("primitives", "optional: the dual-layout `fp8_storage` bit"),
    "GemmScaledFp8": ("primitives", "optional: the `fp8_gemm` bit"),
    "RowReduce": ("primitives", "the per-segment reduction"),
    "SpanReduce": ("primitives", "the ragged reduction"),
    "AttentionForward": ("primitives", "causal group-query attention"),
    "AttentionBackward": ("primitives", "its backward"),
    "PointwiseForward": ("primitives", "the nine op codes"),
    "PointwiseBackward": ("primitives", "their backward"),
    "SampleTokens": ("primitives", "the device token sampler"),
    "EmbeddingForward": ("primitives", "the gather"),
    "EmbeddingBackward": ("primitives", "the scatter-add"),
    "SmearForward": ("primitives", "the bigram residual"),
    "SmearDecodeForward": ("primitives", "the cached-previous decode smear"),
    "SmearBackward": ("primitives", "its backward"),
    "SmearNormBackward": ("primitives", "fused smear and RMSNorm backward"),
    # The two build-owned training update features.
    "AdamWUpdate": ("stateful", "the `stateful_adamw` bit"),
    "MuonUpdate": ("stateful", "the `stateful_muon` bit"),
    "OptimizerStage": ("stateful", "the `stateful_adamw` and `stateful_muon` bits"),
    # The four compositions a backend may serve with one fused kernel, one
    # `override_*` bit each (docs/contract.md, the bits table, 12 to 15).
    "RmsNormForward": ("override", "the `override_rms_norm` family"),
    "RmsNormBackward": ("override", "the `override_rms_norm` family"),
    "QkPrepForward": ("override", "the `override_qk_prep` family"),
    "QkPrepBackward": ("override", "the `override_qk_prep` family"),
    "ClassifierForward": ("override", "the `override_classifier` family"),
    "ClassifierBackward": ("override", "the `override_classifier` family"),
    "ValueGateForward": ("override", "a composition with no override bit "
                                       "yet (docs/contract.md, what is not a "
                                       "bit)"),
    "ValueGateBackward": ("override", "a composition with no override bit "
                                        "yet (docs/contract.md, what is not a "
                                        "bit)"),
    # The two compositions with no fused counterpart and no bit.
    "GradNorm": ("composition", "built from SpanReduce"),
    "ScalarDot": ("composition", "built from SpanReduce"),
    "SumFp32": ("composition", "the fp32 form of ScalarDot with no second operand"),
}

@dataclass(frozen=True)
class CapabilityRow:
    """One row of the bits table in `docs/contract.md`, joined to the header."""

    position: int  # the spec's row number, 1-based: the order column
    name: str  # the vocabulary spelling
    group: str  # the spec's group column
    constant: str | None  # the header's spelling, None when the header has none
    bit: int | None  # the header's value, `1 << index`


def _read(root: Path, relative: str) -> str:
    """The text of `relative`, or an empty string when it is absent.

    A missing file is reported by the caller that needs it: `--check` has to
    name the file it could not compare, and `--write` must not create one.
    """
    try:
        return (root / relative).read_text(encoding="utf-8")
    except OSError:
        return ""


def _line_of(text: str, offset: int) -> int:
    """The 1-based line number of `offset`, for a diagnostic."""
    return text.count("\n", 0, offset) + 1


def mechanical_constant(name: str) -> str:
    """`kFeature` + upper camel case of `name` (docs/contract.md, the naming
    rule)."""
    return "kFeature" + "".join(part[:1].upper() + part[1:]
                                for part in name.split("_") if part)


def snake_case(name: str) -> str:
    """`GetCaps` -> `get_caps`: the vocabulary spelling of a seam symbol."""
    out = []
    for index, character in enumerate(name):
        if character.isupper() and index and not name[index - 1].isupper():
            out.append("_")
        out.append(character.lower())
    return "".join(out)


def parse_vocabulary(text: str) -> list[tuple[int, str, str]]:
    """The `| # | Name | Group |` rows of the bits table in `docs/contract.md`.

    Returns `(position, name, group)` in the order the spec lists them, which is
    the order every generated table carries.
    """
    rows: list[tuple[int, str, str]] = []
    in_section = False
    for line in text.splitlines():
        if line.startswith("## "):
            in_section = line.startswith("## The bits")
            continue
        if not in_section or not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 3 or not cells[0].isdigit():
            continue
        name = cells[1].strip("`")
        if not re.fullmatch(r"[a-z0-9_]+", name):
            continue
        rows.append((int(cells[0]), name, cells[2]))
    return rows


def parse_kernel_seam_version(text: str) -> int | None:
    """The seam version constant a linked backend must implement."""
    match = re.search(r"inline constexpr int kKernelSeamVersion = (\d+);",
                      text)
    return int(match.group(1)) if match else None


def parse_header_constants(text: str) -> dict[str, tuple[int, int]]:
    """The `kFeature*` constants of `include/nanochat/tensor.h`.

    Returns `constant -> (bit index, bit value)`, where the value is the mask
    bit `CapabilityBit(index)` computes.
    """
    constants: dict[str, tuple[int, int]] = {}
    for match in re.finditer(
            r"^inline constexpr std::uint64_t (kFeature\w+) = "
            r"CapabilityBit\((\d+)\);", text, re.MULTILINE):
        index = int(match.group(2))
        constants[match.group(1)] = (index, 1 << index)
    return constants


def capability_rows(root: Path) -> list[CapabilityRow]:
    """The vocabulary joined to the header: one row per bit the header defines.

    A vocabulary name whose constant the header does not define yields a row
    with `constant` and `bit` unset; no table here can carry it, because a name
    with no constant is a promise the planner can never see
    (`docs/contract.md`, "what is not a bit").
    """
    vocabulary = parse_vocabulary(_read(root, SPEC_BITS))
    constants = parse_header_constants(_read(root, TENSOR_H))
    rows: list[CapabilityRow] = []
    for position, name, group in vocabulary:
        spelling = HEADER_SPELLINGS.get(name, mechanical_constant(name))
        found = constants.get(spelling)
        rows.append(CapabilityRow(
            position=position,
            name=name,
            group=group,
            constant=spelling if found else None,
            bit=found[1] if found else None,
        ))
    return rows


def parse_seam(text: str) -> dict[str, str]:
    """The seam symbols of `include/nanochat/kernels.h`, keyed by section.

    The section is the `// --- Name ---` marker above the declaration, so a
    caller can ask for the device utilities without carrying its own copy of the
    six names.
    """
    symbols: dict[str, str] = {}
    section = ""
    in_namespace = False
    for line in text.splitlines():
        marker = re.match(r"^// --- (.+?) -+$", line)
        if marker:
            section = marker.group(1).strip()
            continue
        if line.startswith("namespace kernels {"):
            in_namespace = True
            continue
        if line.startswith("}  // namespace kernels"):
            in_namespace = False
            continue
        if not in_namespace:
            continue
        declaration = re.match(
            r"^[A-Za-z_][A-Za-z0-9_:<>]*\*?\s+\*?([A-Za-z_]\w*)\(", line)
        if declaration:
            symbols[declaration.group(1)] = section
    return symbols


def parse_override_constants(text: str) -> list[str]:
    """The capability bits in a backend's registered fused overrides."""
    table = re.search(
        r"constexpr FusedOverride kFusedOverrides\[\] = \{(.*?)\n\};",
        text, re.DOTALL)
    if table is None:
        return []
    return re.findall(
        r'\{\s*"[^"]+",\s*"[^"]+",\s*(kFeature\w+)\s*\}',
        table.group(1))


def backend_build_feature_names(root: Path, backend: str,
                                rows: list[CapabilityRow]) -> list[str]:
    """The bits supplied by one complete seam and its backend registrations."""
    seam = parse_seam(_read(root, KERNELS_H))
    build_names: set[str] = set()
    primitive_symbols = {
        symbol for symbol, (tier, _) in SEAM_TIERS.items()
        if tier == "primitives"
    }
    if primitive_symbols and primitive_symbols.issubset(seam):
        build_names.add("primitive_tier_complete")
    if "AdamWUpdate" in seam:
        build_names.add("stateful_adamw")
    if "MuonUpdate" in seam:
        build_names.add("stateful_muon")

    registrations = _read(root, f"backends/{backend}/fused_overrides.cc")
    constants = {row.constant: row for row in rows if row.constant is not None}
    for constant in parse_override_constants(registrations):
        row = constants.get(constant)
        if row is not None and row.group == OVERRIDE_GROUP:
            build_names.add(row.name)
    return [row.name for row in rows if row.name in build_names]


def render_backend_build_features(root: Path,
                                  rows: list[CapabilityRow]) -> list[str]:
    """The generated backend-to-build-feature table in `src/spec/device_profile.cc`."""
    backends = [Path(path).parent.name for path in CAPS_JSON
                if (root / path).is_file()]
    lines: list[str] = []
    feature_counts: dict[str, int] = {}
    for backend in backends:
        names = backend_build_feature_names(root, backend, rows)
        feature_counts[backend] = len(names)
        lines.extend(render_string_list(
            "const char* const", f"k{backend.title()}BuildFeatures", names))
    lines.append("constexpr BackendBuildFeatures kBackendBuildFeatures[] = {")
    for backend in backends:
        name = f"k{backend.title()}BuildFeatures"
        lines.append(
            f'    {{"{backend}", {name}, {feature_counts[backend]}}},')
    lines.append("};")
    return lines


def parse_enum(text: str, name: str) -> list[str]:
    """The member names of `enum class name { ... }`, in declaration order."""
    match = re.search(r"enum class " + name + r" \{(.*?)\n\};", text,
                      re.DOTALL)
    if match is None:
        return []
    return re.findall(r"^\s*(k\w+) = \d+,", match.group(1), re.MULTILINE)


def parse_prose_kinds(text: str) -> dict[str, str]:
    """The kind rows of the kinds table in `docs/contract.md`, as kind -> group.

    Each `### Group` heading introduces a table whose first column begins with
    the kind name in backticks, followed by nothing or by a note such as the
    spelling a `spec.json` writes. A kind is a meaning, so the group is carried
    beside it: it is what a reader needs to find the prose row again.
    """
    kinds: dict[str, str] = {}
    in_section = False
    group = ""
    for line in text.splitlines():
        if line.startswith("## "):
            in_section = line.startswith("## The kinds")
            group = ""
            continue
        if not in_section:
            continue
        if line.startswith("### "):
            group = line[4:].strip()
            continue
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not cells:
            continue
        name = re.match(r"`([a-z0-9_]+)`", cells[0])
        if name is not None:
            kinds[name.group(1)] = group
    return kinds


def parse_reader_kinds(text: str) -> dict[str, list[str]]:
    """The closed block-entry vocabularies of `src/spec/model_spec.cc`.

    Returns `table -> spellings` in declaration order, for the six tables a
    block entry names a kind in. The dtype policy table is not one of them
    (`docs/contract.md`, "what is not a block kind").
    """
    tables: dict[str, list[str]] = {}
    for name in READER_KIND_TABLES:
        match = re.search(r"constexpr \w+ " + name + r"\[\] = \{(.*?)\n\};",
                          text, re.DOTALL)
        tables[name] = (re.findall(r'\{"([a-z0-9_]+)",', match.group(1))
                        if match else [])
    return tables


def bit_words(positions: list[int]) -> str:
    """`bit 9`, `bits 10 and 11`, `bits 1 to 4`: the spec's row numbers."""
    if len(positions) == 1:
        return f"bit {positions[0]}"
    if len(positions) == 2:
        return f"bits {positions[0]} and {positions[1]}"
    return f"bits {positions[0]} to {positions[-1]}"


def render_entry_row(row: CapabilityRow) -> list[str]:
    """One `CapabilityNameEntry` initializer, wrapped at 80 columns."""
    line = f'    {{"{row.name}", {row.constant}, "{row.constant}"}},'
    if len(line) <= 80:
        return [line]
    return [f'    {{"{row.name}", {row.constant},',
            f'     "{row.constant}"}},']


def render_capability_names(rows: list[CapabilityRow]) -> list[str]:
    """The `kCapabilityNames[]` array, grouped and commented like the spec."""
    named = [row for row in rows if row.constant is not None]
    lines = ["inline constexpr CapabilityNameEntry kCapabilityNames[] = {"]
    group = ""
    for row in named:
        if row.group != group:
            group = row.group
            positions = [r.position for r in named if r.group == group]
            lines.append(f"    // {group} ({bit_words(positions)}).")
        lines.extend(render_entry_row(row))
    lines.append("};")
    return lines


def render_string_list(declaration: str, name: str,
                       items: list[str]) -> list[str]:
    """A `const char* const name[]` list: one line if it fits, else one each."""
    single = (f'{declaration} {name}[] = {{'
              + ", ".join(f'"{item}"' for item in items) + "};")
    if len(single) <= 80:
        return [single]
    return [f"{declaration} {name}[] = {{"] + [
        f'    "{item}",' for item in items] + ["};"]


def generated_regions(root: Path) -> dict[tuple[str, str], list[str]]:
    """Every generated region, keyed by `(path, symbol)`, as body lines.

    The key names the file and the declaration the region holds, so a region
    that disappears is a named failure rather than a silent skip.
    """
    rows = capability_rows(root)
    named = [row for row in rows if row.constant is not None]
    vocabulary = [row.name for row in rows]
    reference = [row.name for row in rows
                 if row.group != OVERRIDE_GROUP and row.name not in FP8_PAIR]
    kernels = _read(root, KERNELS_H)
    backends = [Path(path).parent.name for path in CAPS_JSON
                if (root / path).is_file()]

    regions: dict[tuple[str, str], list[str]] = {}
    for path in (CPU_CAPS_NAMES_H, CUDA_CAPS_NAMES_H):
        regions[(path, "kCapabilityNames")] = render_capability_names(named)
    regions[(CPU_CAPS_TEST_CC, "kVocabulary")] = render_string_list(
        "const char* const", "kVocabulary", vocabulary)
    regions[(CPU_CAPS_TEST_CC, "kReferenceFeatures")] = render_string_list(
        "const char* const", "kReferenceFeatures", reference)
    regions[(CPU_CAPS_TEST_CC, "kPointwiseCodes")] = render_string_list(
        "const char* const", "kPointwiseCodes",
        parse_enum(kernels, "PointwiseOp"))
    regions[(CPU_CAPS_TEST_CC, "kReduceOps")] = render_string_list(
        "const char* const", "kReduceOps", parse_enum(kernels, "ReduceOp"))
    regions[(DEVICE_PROFILE_CC, "kBackendNames")] = render_string_list(
        "constexpr const char*", "kBackendNames", backends)
    regions[(DEVICE_PROFILE_CC, "kBackendBuildFeatures")] = \
        render_backend_build_features(root, rows)
    return regions


def region_bounds(text: str, symbol: str) -> tuple[int, int] | None:
    """The character range between a region's markers, markers excluded.

    A region is found by its marker pair and must then contain `symbol`, so two
    regions in one file cannot be confused for each other.
    """
    begin = text.find(BEGIN)
    while begin != -1:
        body = begin + len(BEGIN)
        end = text.find(END, body)
        if end == -1:
            return None
        if symbol in text[body:end]:
            return body, end
        begin = text.find(BEGIN, end + len(END))
    return None


def render_region(body: list[str]) -> str:
    """The bytes a region holds: one marker pair around the generated lines."""
    return "\n" + "\n".join([FORMAT_OFF, *body, FORMAT_ON]) + "\n"


def remove_region(text: str, symbol: str) -> str:
    """Remove one retired generated region, including its markers."""
    bounds = region_bounds(text, symbol)
    if bounds is None:
        return text
    begin = text.rfind(BEGIN, 0, bounds[0])
    end = text.find(END, bounds[1])
    if begin == -1 or end == -1:
        return text
    line_end = text.find("\n", end + len(END))
    if line_end == -1:
        line_end = len(text)
    else:
        line_end += 1
    return text[:begin] + text[line_end:]


def check_retired_regions(root: Path) -> list[Mismatch]:
    """Fail when a generated inventory remains after its source retired."""
    mismatches: list[Mismatch] = []
    for path, symbol in RETIRED_GENERATED_REGIONS:
        text = _read(root, path)
        if text and region_bounds(text, symbol) is not None:
            mismatches.append(Mismatch(
                path, f"generated {symbol} remains; run "
                f"tools/contract_vocabulary.py --write to retire it"))
    return mismatches


def write_regions(root: Path) -> int:
    """Rewrite every generated region in place. Returns the exit code."""
    regions = generated_regions(root)
    failures = 0
    for path in dict.fromkeys(path for path, _ in regions):
        source = root / path
        text = _read(root, path)
        if not text:
            print(f"{path}: no such file; --write does not create one",
                  file=sys.stderr)
            failures += 1
            continue
        updated = text
        for retired_path, symbol in RETIRED_GENERATED_REGIONS:
            if retired_path == path:
                updated = remove_region(updated, symbol)
        for (region_path, symbol), body in regions.items():
            if region_path != path:
                continue
            bounds = region_bounds(updated, symbol)
            if bounds is None:
                print(f"{path}: no BEGIN/END GENERATED marker pair holds "
                      f"{symbol}; add the pair by hand", file=sys.stderr)
                failures += 1
                continue
            begin, end = bounds
            updated = updated[:begin] + render_region(body) + updated[end:]
        if updated != text:
            source.write_text(updated, encoding="utf-8")
    return 1 if failures else 0


@dataclass(frozen=True)
class Mismatch:
    """One failed comparison, in the `path:line: message` shape of `lint`."""

    where: str
    message: str

    def __str__(self) -> str:
        return f"{self.where}: {self.message}"


def check_capability_names(root: Path,
                           rows: list[CapabilityRow]) -> list[Mismatch]:
    """The name, bit, and order of every row of `src/spec/capability_names.h`.

    The `consequence` column is hand-written prose and is not compared: the
    spec does not supply it, so this script cannot be its authority.
    """
    text = _read(root, CAPABILITY_NAMES_H)
    if not text:
        return [Mismatch(CAPABILITY_NAMES_H, "the file is missing")]
    expected = [row for row in rows if row.constant is not None]
    found = list(re.finditer(
        r'\{"([a-z0-9_]+)",\s*(kFeature\w+),\s*"(kFeature\w+)"', text))
    if not found:
        return [Mismatch(CAPABILITY_NAMES_H,
                         "no kCapabilityNames[] row was found")]
    mismatches: list[Mismatch] = []
    constants = parse_header_constants(_read(root, TENSOR_H))
    for index, match in enumerate(found):
        where = f"{CAPABILITY_NAMES_H}:{_line_of(text, match.start())}"
        if index >= len(expected):
            mismatches.append(Mismatch(
                where, f"row {index + 1} is `{match.group(1)}`, which "
                       f"the bits table of {SPEC_BITS} has no constant "
                       f"for"))
            continue
        row = expected[index]
        if match.group(1) != row.name:
            mismatches.append(Mismatch(
                where, f"row {index + 1} is `{match.group(1)}` but "
                       f"the bits table of {SPEC_BITS} puts "
                       f"`{row.name}` there"))
        if match.group(2) != row.constant:
            mismatches.append(Mismatch(
                where, f"row `{row.name}` uses {match.group(2)} but "
                       f"include/nanochat/tensor.h spells it {row.constant}"))
        if match.group(3) != match.group(2):
            mismatches.append(Mismatch(
                where, f"row `{row.name}` carries the diagnostic spelling "
                       f"{match.group(3)} beside the constant "
                       f"{match.group(2)}"))
        found_bit = constants.get(match.group(2))
        if found_bit is None:
            mismatches.append(Mismatch(
                where, f"row `{row.name}` names {match.group(2)}, which "
                       f"include/nanochat/tensor.h does not define"))
        elif row.bit is not None and found_bit[1] != row.bit:
            mismatches.append(Mismatch(
                where, f"row `{row.name}` carries bit {found_bit[0]} "
                       f"({found_bit[1]}) but the header's order gives it "
                       f"{row.bit}"))
    if len(found) < len(expected):
        mismatches.append(Mismatch(
            CAPABILITY_NAMES_H,
            f"{len(found)} rows, but the bits table of {SPEC_BITS} and "
            f"include/nanochat/tensor.h define {len(expected)}"))
    return mismatches


def check_caps_json(root: Path, rows: list[CapabilityRow]) -> list[Mismatch]:
    """The `features[]` array of every declaration: name, bit, and order.

    The order is the spec's: a declaration lists a subset of the vocabulary and
    must list it in the vocabulary's order, so a reader can diff two
    declarations line by line.
    """
    order = {row.name: row.position for row in rows}
    bits = {row.name: row.bit for row in rows}
    spec_text = _read(root, SPEC_BITS)
    seam_version = parse_kernel_seam_version(_read(root, KERNELS_H))
    version_match = re.search(
        r"^Version: \*\*capability vocabulary (\d+)\*\*",
        spec_text, re.MULTILINE)
    mismatches: list[Mismatch] = []
    if version_match is None:
        mismatches.append(Mismatch(
            SPEC_BITS, "the capability vocabulary version row is missing"))
        current_version = None
    else:
        current_version = int(version_match.group(1))
    for path in CAPS_JSON:
        text = _read(root, path)
        if not text:
            mismatches.append(Mismatch(path, "the file is missing"))
            continue
        try:
            declaration = json.loads(text)
        except json.JSONDecodeError as error:
            mismatches.append(Mismatch(path, f"not JSON: {error}"))
            continue
        declared_version = declaration.get("capability_vocabulary")
        if current_version is not None and declared_version != current_version:
            mismatches.append(Mismatch(
                path,
                f"capability_vocabulary is {declared_version}, but "
                f"{SPEC_BITS} states {current_version}"))
        devices = declaration.get("devices", [])
        if not devices:
            mismatches.append(Mismatch(path, "no devices[] entry to check"))
        for device in devices:
            name = device.get('name', '?')
            where = f"{path} ({name})"
            if seam_version is None:
                mismatches.append(Mismatch(
                    KERNELS_H, "kKernelSeamVersion is missing"))
            elif device.get("seam") != seam_version:
                mismatches.append(Mismatch(
                    where,
                    f"seam pin is {device.get('seam')}, but "
                    f"include/nanochat/kernels.h sets "
                    f"kKernelSeamVersion to {seam_version}"))
            for duplicate in ("stateful", "supports_bf16", "supports_fp8",
                              "utilities", "primitives"):
                if duplicate not in device:
                    continue
                if duplicate in ("utilities", "primitives"):
                    message = (f"`{duplicate}` repeats linker-required symbols; "
                               f"the seam is the inventory")
                else:
                    message = (f"`{duplicate}` duplicates feature data; use "
                               f"`features[]`")
                mismatches.append(Mismatch(f"{path} ({name})", message))
            features = device.get("features", [])
            where = f"{path} ({name}.features)"
            previous = 0
            for index, feature in enumerate(features):
                row = f"row {index + 1} (`{feature}`)"
                if feature not in order:
                    mismatches.append(Mismatch(
                        where, f"{row} is not a name in the bits table of "
                               f"{SPEC_BITS}"))
                    continue
                if bits.get(feature) is None:
                    mismatches.append(Mismatch(
                        where, f"{row} has no kFeature constant in "
                               f"include/nanochat/tensor.h"))
                if order[feature] <= previous:
                    mismatches.append(Mismatch(
                        where, f"{row} is out of the spec's order: it follows "
                               f"a bit the spec lists later"))
                previous = order[feature]
    return mismatches


def check_build_offers(root: Path,
                       rows: list[CapabilityRow]) -> list[Mismatch]:
    """Compare build-owned feature claims with the seam and registrations."""
    mismatches: list[Mismatch] = []
    rows_by_constant = {
        row.constant: row for row in rows if row.constant is not None
    }
    build_bit_names = {
        row.name for row in rows
        if row.name == "primitive_tier_complete" or
        row.name.startswith("stateful_") or
        (row.group == OVERRIDE_GROUP and row.constant is not None)
    }
    for path in CAPS_JSON:
        text = _read(root, path)
        if not text:
            continue
        try:
            declaration = json.loads(text)
        except json.JSONDecodeError:
            continue
        backend = declaration.get("backend", Path(path).parent.name)
        source = f"backends/{backend}/fused_overrides.cc"
        for constant in parse_override_constants(_read(root, source)):
            row = rows_by_constant.get(constant)
            if row is None or row.group != OVERRIDE_GROUP:
                mismatches.append(Mismatch(
                    source,
                    f"registration supplies {constant}, which has no override "
                    f"bit in {SPEC_BITS} and {TENSOR_H}"))

        expected = set(backend_build_feature_names(root, backend, rows))
        for device in declaration.get("devices", []):
            features = set(device.get("features", []))
            where = f"{path} ({device.get('name', '?')}.features)"
            for name in sorted(expected - features):
                mismatches.append(Mismatch(
                    where,
                    f"build supplies `{name}` but the declaration omits it "
                    f"(build -> declaration)"))
            for name in sorted((features & build_bit_names) - expected):
                mismatches.append(Mismatch(
                    where,
                    f"declaration claims `{name}` but backend `{backend}` "
                    f"does not supply it (declaration -> build)"))
    return mismatches


def parse_generated_backend_features(text: str) -> dict[str, list[str]]:
    """The backend feature names in the generated mask region."""
    bounds = region_bounds(text, "kBackendBuildFeatures")
    if bounds is None:
        return {}
    body = text[bounds[0]:bounds[1]]
    arrays = {
        name: re.findall(r'"([a-z0-9_]+)"', array_body)
        for name, array_body in re.findall(
            r"const char\* const (k\w+BuildFeatures)\[\] = \{(.*?)\n\};",
            body, re.DOTALL)
    }
    result: dict[str, list[str]] = {}
    for backend, array_name in re.findall(
            r'\{"([a-z0-9_]+)",\s*(k\w+BuildFeatures),', body):
        result[backend] = arrays.get(array_name, [])
    return result


def check_generated_backend_features(
        root: Path, rows: list[CapabilityRow]) -> list[Mismatch]:
    """Check the emitted build mask against the same source used by --write."""
    text = _read(root, DEVICE_PROFILE_CC)
    if not text:
        return [Mismatch(DEVICE_PROFILE_CC, "the file is missing")]
    regions = generated_regions(root)
    body = regions[(DEVICE_PROFILE_CC, "kBackendBuildFeatures")]
    expected_text = render_region(body)
    bounds = region_bounds(text, "kBackendBuildFeatures")
    if bounds is None:
        return [Mismatch(DEVICE_PROFILE_CC,
                         "no generated backend build-feature table was found")]

    expected = {
        Path(path).parent.name: backend_build_feature_names(
            root, Path(path).parent.name, rows)
        for path in CAPS_JSON if (root / path).is_file()
    }
    actual = parse_generated_backend_features(text)
    mismatches: list[Mismatch] = []
    for backend, expected_names in expected.items():
        actual_names = actual.get(backend, [])
        for name in sorted(set(expected_names) - set(actual_names)):
            mismatches.append(Mismatch(
                f"{DEVICE_PROFILE_CC} ({backend})",
                f"generated build-feature table omits `{name}` supplied by "
                f"the seam or registration"))
        for name in sorted(set(actual_names) - set(expected_names)):
            mismatches.append(Mismatch(
                f"{DEVICE_PROFILE_CC} ({backend})",
                f"generated build-feature table claims `{name}` without a "
                f"seam symbol or registration"))
    if text[bounds[0]:bounds[1]] != expected_text and not mismatches:
        mismatches.append(Mismatch(
            DEVICE_PROFILE_CC,
            "generated backend build-feature table is stale; run "
            "tools/contract_vocabulary.py --write"))
    return mismatches


def check_block_kinds(root: Path) -> list[Mismatch]:
    """The kinds table of `docs/contract.md` against the spellings that
    `src/spec/model_spec.cc` accepts.

    Both directions fail: a kind the prose names and the reader does not accept
    is a model package that cannot load, and a spelling the reader accepts with
    no prose row is a meaning a reader of the contract cannot look up. The
    second direction is the one `models/nanochat-default/README.md` reports as
    F17, so its message says which of the two a repair has to touch.
    """
    prose = parse_prose_kinds(_read(root, SPEC_KINDS))
    if not prose:
        return [Mismatch(
            SPEC_KINDS, "no kind row was found in the kinds table")]
    reader_text = _read(root, MODEL_SPEC_CC)
    if not reader_text:
        return [Mismatch(MODEL_SPEC_CC, "the file is missing")]
    tables = parse_reader_kinds(reader_text)
    accepted = {spelling: table for table, spellings in tables.items()
                for spelling in spellings}
    mismatches: list[Mismatch] = []
    # Prose -> reader: a kind with no alias row and no accepted spelling.
    claimed = {kind for kind, _ in KIND_ALIASES.values() if kind is not None}
    for kind, group in prose.items():
        if kind not in claimed:
            mismatches.append(Mismatch(
                f"{SPEC_KINDS} ({group})",
                f"the kinds table names `{kind}`, which {MODEL_SPEC_CC} does "
                f"not accept and no alias row in this script maps"))
    # Reader -> prose: an accepted spelling with no alias row, or with one that
    # points at a kind the prose does not name.
    for spelling, table in accepted.items():
        if spelling not in KIND_ALIASES:
            mismatches.append(Mismatch(
                MODEL_SPEC_CC,
                f"{table} accepts `{spelling}`, which has no prose row in "
                f"the kinds table of {SPEC_KINDS} and no alias row in this "
                f"script: add one of the two"))
            continue
        kind, _ = KIND_ALIASES[spelling]
        if kind is not None and kind not in prose:
            mismatches.append(Mismatch(
                MODEL_SPEC_CC,
                f"{table} accepts `{spelling}`, whose alias row names "
                f"`{kind}`; the kinds table of {SPEC_KINDS} has no such "
                f"kind"))
    # An alias row that names a spelling the reader no longer accepts.
    for spelling in KIND_ALIASES:
        if spelling not in accepted:
            mismatches.append(Mismatch(
                MODEL_SPEC_CC,
                f"this script maps `{spelling}`, which no row table accepts: "
                f"the alias row is stale"))
    return mismatches


def check_seam_tiers(root: Path) -> list[Mismatch]:
    """Check that the tier table classifies every seam symbol once."""
    seam = parse_seam(_read(root, KERNELS_H))
    if not seam:
        return [Mismatch(KERNELS_H, "no seam symbol was found")]
    allowed_tiers = {
        "utilities", "primitives", "stateful", "override", "composition"
    }
    mismatches: list[Mismatch] = []
    for symbol, (tier, _) in SEAM_TIERS.items():
        if tier not in allowed_tiers:
            mismatches.append(Mismatch(
                KERNELS_H,
                f"tier row for `{symbol}` has invalid label `{tier}`; expected "
                f"utilities, primitives, stateful, override, or composition"))
    for symbol in seam:
        if symbol not in SEAM_TIERS:
            mismatches.append(Mismatch(
                KERNELS_H,
                f"`{symbol}` has no tier row in this script: add a tier row "
                f"(utilities, primitives, stateful, override, or composition)"))
    for symbol in SEAM_TIERS:
        if symbol not in seam:
            mismatches.append(Mismatch(
                KERNELS_H,
                f"this script classifies `{symbol}`, which "
                f"include/nanochat/kernels.h does not declare: the tier row "
                f"is stale"))
    return mismatches


def check(root: Path) -> int:
    """Compare the hand-written rows against the parse. The exit code."""
    rows = capability_rows(root)
    if not rows:
        print(f"{SPEC_BITS}: no capability row was found", file=sys.stderr)
        return 1
    mismatches = check_capability_names(root, rows)
    mismatches += check_caps_json(root, rows)
    mismatches += check_build_offers(root, rows)
    mismatches += check_generated_backend_features(root, rows)
    mismatches += check_retired_regions(root)
    mismatches += check_block_kinds(root)
    mismatches += check_seam_tiers(root)
    if mismatches:
        for mismatch in mismatches:
            print(f"FAIL: {mismatch}", file=sys.stderr)
        return 1
    absent = [row.name for row in rows if row.constant is None]
    devices = sum(len(json.loads(_read(root, path)).get("devices", []))
                  for path in CAPS_JSON if _read(root, path))
    print(f"checked {len(rows) - len(absent)} rows of {CAPABILITY_NAMES_H} and "
          f"{devices} features[] array(s) in {len(CAPS_JSON)} declarations: "
          f"name, bit, and order agree with the bits table of {SPEC_BITS} "
          f"and {TENSOR_H}", file=sys.stderr)
    for name in absent:
        print(f"recorded: `{name}` is a vocabulary bit with no constant in "
              f"{TENSOR_H}, so no table here carries it", file=sys.stderr)
    print("checked build-owned feature claims against the seam, backend "
          "registrations, and generated table", file=sys.stderr)
    print("checked in-tree seam pins against "
          "include/nanochat/kernels.h", file=sys.stderr)
    kinds = parse_prose_kinds(_read(root, SPEC_KINDS))
    seam = parse_seam(_read(root, KERNELS_H))
    print(f"checked {len(kinds)} kinds of the kinds table in {SPEC_KINDS} "
          f"against "
          f"{MODEL_SPEC_CC}, and {len(seam)} seam symbols of {KERNELS_H} "
          f"against the tier table: all {len(seam)} symbols are classified",
          file=sys.stderr)
    for spelling, (kind, reason) in KIND_ALIASES.items():
        if kind is None:
            print(f"recorded: {MODEL_SPEC_CC} accepts `{spelling}`, which has "
                  f"no prose row: {reason}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the capability rows that are data, and check the "
                    "rows that are prose, the block kinds, and the seam tiers.")
    parser.add_argument("--write", action="store_true",
                        help="rewrite every generated region")
    parser.add_argument("--check", action="store_true",
                        help="check the hand-written rows, build offers, block "
                             "kinds, and seam tiers; write nothing")
    parser.add_argument("--root", default=str(REPO_ROOT),
                        help="the repository root (default: this checkout)")
    arguments = parser.parse_args(argv)
    if arguments.write == arguments.check:
        parser.error("name exactly one of --write and --check")
    root = Path(arguments.root).resolve()
    if arguments.write:
        return write_regions(root)
    return check(root)


if __name__ == "__main__":
    sys.exit(main())
