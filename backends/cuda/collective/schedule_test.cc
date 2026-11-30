// backends/cuda/collective/schedule_test.cc -- the ring schedule on the CPU.
//
// Exercises the ring reduce-scatter and all-gather at world sizes 1, 2, 4, and
// 8 with the in-process memory transport, judges the schedule trace, and checks
// that a peer that never completes returns a timeout instead of hanging.

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "absl/status/status_matchers.h"
#include "backends/cuda/collective/memory_transport.h"
#include "backends/cuda/collective/ring_schedule.h"
#include "backends/cuda/collective/ring_schedule_judge.h"
#include "backends/cuda/collective/transport.h"
#include "gtest/gtest.h"
#include "nanochat/sandbox.h"
#include "nanochat/tensor.h"
#include "tests/test_main.h"

namespace {

using ::absl_testing::IsOk;

using nanochat::ComputeType;
using nanochat::GradientType;
using nanochat::cuda_backend::AddFn;
using nanochat::cuda_backend::JudgeScheduleTrace;
using nanochat::cuda_backend::MemoryBus;
using nanochat::cuda_backend::MemoryTransport;
using nanochat::cuda_backend::RingAllReduceSum;
using nanochat::cuda_backend::RingChunkSize;
using nanochat::cuda_backend::ScheduleTrace;
using nanochat::cuda_backend::TimePoint;
using nanochat::cuda_backend::WaitResult;

void HostAdd(GradientType* dst, const GradientType* src, std::int64_t count) {
  for (std::int64_t i = 0; i < count; ++i) dst[i] += src[i];
}

float RankValue(int rank, std::int64_t index) {
  return static_cast<float>(rank) * 1000.0f + static_cast<float>(index) * 0.5f;
}

// One ring all-reduce across `world` logical ranks in one process. The world
// size and the element count are the variables under test, so they are the
// parameter of one case rather than six calls of a helper.
class RunWorldTest : public ::testing::TestWithParam<std::tuple<int, int>> {};

TEST_P(RunWorldTest, MatchesTheReference) {
  const int world = std::get<0>(GetParam());
  const int count = std::get<1>(GetParam());
  auto bus = std::make_shared<MemoryBus>();
  std::vector<std::vector<GradientType>> buffers(
      static_cast<std::size_t>(world));
  std::vector<std::vector<GradientType>> scratch(
      static_cast<std::size_t>(world));
  std::vector<std::unique_ptr<MemoryTransport>> next(
      static_cast<std::size_t>(world));
  std::vector<std::unique_ptr<MemoryTransport>> prev(
      static_cast<std::size_t>(world));
  std::vector<ScheduleTrace> traces(static_cast<std::size_t>(world));
  std::vector<char> ok(static_cast<std::size_t>(world), 0);

  for (int r = 0; r < world; ++r) {
    buffers[static_cast<std::size_t>(r)].resize(
        static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
      buffers[static_cast<std::size_t>(r)][static_cast<std::size_t>(i)] =
          RankValue(r, i);
    }
    const std::int64_t chunk = RingChunkSize(count, world);
    scratch[static_cast<std::size_t>(r)].assign(
        static_cast<std::size_t>(2 * chunk), 0.0f);
    next[static_cast<std::size_t>(r)] =
        std::make_unique<MemoryTransport>(bus, r, (r + 1) % world);
    prev[static_cast<std::size_t>(r)] =
        std::make_unique<MemoryTransport>(bus, r, (r - 1 + world) % world);
    next[static_cast<std::size_t>(r)]->RegisterWindow(nullptr, 0);
    prev[static_cast<std::size_t>(r)]->RegisterWindow(nullptr, 0);
  }

  const TimePoint deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(10);
  std::vector<std::thread> threads;
  for (int r = 0; r < world; ++r) {
    threads.emplace_back([&, r] {
      ok[static_cast<std::size_t>(r)] =
          RingAllReduceSum(next[static_cast<std::size_t>(r)].get(),
                           prev[static_cast<std::size_t>(r)].get(), r, world,
                           buffers[static_cast<std::size_t>(r)].data(), count,
                           scratch[static_cast<std::size_t>(r)].data(), HostAdd,
                           deadline, &traces[static_cast<std::size_t>(r)]);
    });
  }
  for (std::thread& thread : threads) thread.join();

  for (int r = 0; r < world; ++r) {
    ASSERT_TRUE(ok[static_cast<std::size_t>(r)])
        << "world " + std::to_string(world) + " rank " + std::to_string(r) +
               ": ring returned failure";
    for (int i = 0; i < count; ++i) {
      float expected = 0.0f;
      for (int k = 0; k < world; ++k) expected += RankValue(k, i);
      const float got =
          buffers[static_cast<std::size_t>(r)][static_cast<std::size_t>(i)];
      ASSERT_NEAR(got, expected, 1e-4f * (1.0f + std::fabs(expected)))
          << "world " + std::to_string(world) + " rank " + std::to_string(r) +
                 " element " + std::to_string(i);
    }
  }

  if (world > 1) {
    ScheduleTrace merged;
    for (const ScheduleTrace& trace : traces) {
      merged.insert(merged.end(), trace.begin(), trace.end());
    }
    const absl::Status verdict = JudgeScheduleTrace(merged);
    ASSERT_THAT(verdict, IsOk());
  }
}

// A peer that never sends must return kTimeout, not hang.
void RunTimeout() {
  auto bus = std::make_shared<MemoryBus>();
  MemoryTransport next(bus, 0, 1);
  MemoryTransport prev(bus, 0, 1);
  next.RegisterWindow(nullptr, 0);
  prev.RegisterWindow(nullptr, 0);
  constexpr int kCount = 8;
  std::vector<GradientType> buffer(kCount, 1.0f);
  std::vector<GradientType> scratch(2 * kCount, 0.0f);
  const TimePoint deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
  const bool ok = RingAllReduceSum(&next, &prev, 0, 2, buffer.data(), kCount,
                                   scratch.data(), HostAdd, deadline, nullptr);
  EXPECT_FALSE(ok) << "timeout: the ring did not detect the missing peer";
}

// The token lifecycle: Done and Wait do not consume a completed token.
void RunTokenLifetime() {
  auto bus = std::make_shared<MemoryBus>();
  MemoryTransport sender(bus, 0, 1);
  MemoryTransport receiver(bus, 1, 0);
  std::vector<ComputeType> payload = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<ComputeType> got(payload.size(), 0.0f);
  const nanochat::cuda_backend::Token send_token =
      sender.Send(0, payload.data(), payload.size() * sizeof(ComputeType));
  const nanochat::cuda_backend::Token recv_token =
      receiver.Recv(0, got.data(), got.size() * sizeof(ComputeType));
  const TimePoint deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(1);
  sender.Wait(send_token, deadline);
  EXPECT_EQ(receiver.Wait(recv_token, deadline), WaitResult::kCompleted)
      << "token: the receive did not complete";
  EXPECT_TRUE(receiver.Done(recv_token))
      << "token: Done after completion returned false";
  EXPECT_EQ(receiver.Wait(recv_token, deadline), WaitResult::kCompleted)
      << "token: a second Wait did not return completed";
  for (std::size_t i = 0; i < payload.size(); ++i) {
    if (got[i] != payload[i]) {
      ADD_FAILURE() << "token: payload mismatch";
      break;
    }
  }
}

}  // namespace

// An odd count exercises uneven chunks.
INSTANTIATE_TEST_SUITE_P(
    World, RunWorldTest,
    ::testing::Values(std::make_tuple(1, 16), std::make_tuple(2, 16),
                      std::make_tuple(4, 16), std::make_tuple(8, 16),
                      std::make_tuple(4, 10), std::make_tuple(8, 10)));

TEST(ScheduleTest, Harness) {
  RunTimeout();
  RunTokenLifetime();
}

int main(int argc, char** argv) { return nanochat::TestMain(argc, argv); }
