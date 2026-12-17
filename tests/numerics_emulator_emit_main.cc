// tests/numerics_emulator_emit_main.cc -- writes the compact numeric golden.

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "nanochat/sandbox.h"
#include "tests/numerics_emulator_common.h"
#include "tests/numerics_trace.h"

namespace {

using nanochat::numerics::BackendName;
using nanochat::numerics::EmulatorConfig;
using nanochat::numerics::EmulatorShape;
using nanochat::numerics::PinSingleThreaded;
using nanochat::numerics::PrecisionName;
using nanochat::numerics::Record;
using nanochat::numerics::RunTrace;
using nanochat::numerics::SerializeTrace;
using nanochat::numerics::TraceStats;

std::string ValueOf(int argc, char** argv, const char* flag) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == flag) return argv[i + 1];
  }
  throw std::runtime_error(std::string("missing ") + flag);
}

void WriteFile(const std::string& path,
               const std::vector<std::uint8_t>& bytes) {
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("cannot open '" + path + "' for writing");
  out.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  if (!out) throw std::runtime_error("cannot write '" + path + "'");
}

}  // namespace

int main(int argc, char** argv) {
  nanochat::RequireSandboxOrDie("emit");
  PinSingleThreaded();
  try {
    const std::string out_path = ValueOf(argc, argv, "--out");
    const std::string tokenizer_path = ValueOf(argc, argv, "--tokenizer");
    if (BackendName() != "cpu" || PrecisionName() != "fp32") {
      throw std::runtime_error(
          "the emulator golden needs the CPU fp32 reference build");
    }
    TraceStats stats;
    std::vector<Record> records =
        RunTrace(EmulatorConfig(), EmulatorShape(), tokenizer_path, &stats);
    for (Record& record : records) record.name = "fp32/" + record.name;
    const std::vector<std::uint8_t> bytes = SerializeTrace(records);
    WriteFile(out_path, bytes);
    std::printf("numerics_emulator_emit: %s records %zu bytes %zu\n",
                out_path.c_str(), records.size(), bytes.size());
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "numerics_emulator_emit: %s\n", error.what());
    return 1;
  }
}
