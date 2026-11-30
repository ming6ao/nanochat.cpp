#ifndef NANOCHAT_TESTS_TEST_MAIN_H_
#define NANOCHAT_TESTS_TEST_MAIN_H_

#include <exception>
#include <string>
#include <vector>

#include "absl/status/status.h"

// The one entry point every test binary uses. A test target links
// `//tests:test_main` and holds no `main` of its own, so the sandbox guard
// cannot be forgotten and GoogleTest is initialized the same way everywhere
// (`docs/testing.md`, the harness section).

namespace nanochat {

// Runs `argc`/`argv`: the sandbox guard, then GoogleTest. Returns the process
// exit code, which is the GoogleTest verdict.
//
// A positional argument is a fixture path, not a GoogleTest flag. `TestMain`
// keeps every positional argument for `TestArguments` and gives GoogleTest the
// flags alone, so a BUILD rule still names a fixture with `args` and a test
// body still reads it in order.
int TestMain(int argc, char** argv);

// The positional arguments the target was started with, in order. A target that
// names a fixture in its `args` reads it here.
const std::vector<std::string>& TestArguments();

// Runs `body` and answers a status: a throw from a fixture reader becomes a
// failure status. A harness states one expectation, so it holds no catch block
// and no failure report of its own.
template <typename Body>
absl::Status RunCatching(Body body) {
  try {
    body();
    return absl::OkStatus();
  } catch (const std::exception& error) {
    return absl::InternalError(error.what());
  }
}

}  // namespace nanochat

#endif  // NANOCHAT_TESTS_TEST_MAIN_H_
