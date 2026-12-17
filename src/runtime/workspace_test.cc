// src/runtime/workspace_test.cc -- the arena's slot alignment.

#include "src/runtime/workspace.h"

#include "nanochat/tensor.h"

#include <cstdint>
#include <memory>

#include "gtest/gtest.h"
#include "tests/test_main.h"

namespace {

TEST(WorkspaceTest, EverySlotStartsOnSixteenBytes) {
  nanochat::Workspace workspace;
  workspace.Reserve(4096);
  workspace.Reset();
  float* one_float = workspace.Alloc<float>(1);
  auto* one_compute = workspace.Alloc<nanochat::ComputeType>(1);
  auto* one_byte = workspace.Alloc<std::uint8_t>(1);
  ASSERT_NE(one_float, nullptr);
  ASSERT_NE(one_compute, nullptr);
  ASSERT_NE(one_byte, nullptr);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(one_float) % 16, 0u);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(one_compute) % 16, 0u);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(one_byte) % 16, 0u);
}

}  // namespace

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
