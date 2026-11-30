// tests/test_main.cc -- the shared GoogleTest entry point
// (`tests/test_main.h`).

#include "tests/test_main.h"

#include <vector>

#include "gtest/gtest.h"
#include "nanochat/sandbox.h"

namespace nanochat {
namespace {

// The fixture paths of this run, in the order the target named them.
std::vector<std::string>& Arguments() {
  static std::vector<std::string> arguments;
  return arguments;
}

}  // namespace

const std::vector<std::string>& TestArguments() { return Arguments(); }

int TestMain(int argc, char** argv) {
  // An executable refuses to start outside the resource sandbox, and a test is
  // an executable (`docs/sandbox.md`).
  RequireSandboxOrDie("test");
  // GoogleTest reads flags, and a fixture path is not one. The path travels
  // through `TestArguments` instead, so a target keeps naming it with `args`.
  std::vector<char*> flags;
  flags.push_back(argv[0]);
  for (int i = 1; i < argc; ++i) {
    if (argv[i] != nullptr && argv[i][0] == '-') {
      flags.push_back(argv[i]);
    } else if (argv[i] != nullptr) {
      Arguments().push_back(argv[i]);
    }
  }
  int flag_count = static_cast<int>(flags.size());
  ::testing::InitGoogleTest(&flag_count, flags.data());
  return ::RUN_ALL_TESTS();
}

}  // namespace nanochat
