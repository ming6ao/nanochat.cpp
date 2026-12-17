// tests/rl_trace_emit_main.cc -- writes the compact RL trace golden.
//
// Build with the CPU reference backend and run under the sandbox:
//   tools/nanochat build //tests:rl_trace_emit
//   tools/nanochat run t0-cpu -- bazel-bin/tests/rl_trace_emit --out
//   tests/data/rl_trace.bin

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "nanochat/sandbox.h"
#include "tests/numerics_trace.h"
#include "tests/rl_trace.h"

namespace {

using nanochat::numerics::BackendName;
using nanochat::numerics::HashBytes;
using nanochat::numerics::PinSingleThreaded;
using nanochat::numerics::PrecisionName;
using nanochat::numerics::Record;
using nanochat::numerics::SerializeTrace;
using nanochat::rltrace::RunRlTrace;
using nanochat::rltrace::TraceConfig;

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
    if (BackendName() != "cpu") {
      throw std::runtime_error(
          "the RL trace golden must come from the CPU reference build");
    }
    nanochat::rltrace::Stats stats;
    const std::vector<Record> records = RunRlTrace(TraceConfig(), &stats);
    const std::vector<std::uint8_t> bytes = SerializeTrace(records);
    WriteFile(out_path, bytes);
    std::printf("rl_trace_emit: %s\n", out_path.c_str());
    std::printf("rl_trace_emit: backend %s precision %s\n",
                BackendName().c_str(), PrecisionName().c_str());
    std::printf(
        "rl_trace_emit: records %d, bytes %zu, fnv1a %016llx\n", stats.records,
        bytes.size(),
        static_cast<unsigned long long>(HashBytes(bytes.data(), bytes.size())));
    std::printf("rl_trace_emit: last loss %.6g grad_norm %.6g\n",
                static_cast<double>(stats.loss),
                static_cast<double>(stats.grad_norm));
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "rl_trace_emit: %s\n", error.what());
    return 1;
  }
}
