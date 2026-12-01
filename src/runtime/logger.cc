// The training logger. It is a host utility and not part of the loop: the model
// factory and the training loop both emit records, so the implementation sits
// below both in this package.

#include <cstdio>
#include <fstream>
#include <memory>
#include <string>

#include "nanochat/logger.h"

namespace nanochat {

// ---------------------------------------------------------------------------
// Logger
// ---------------------------------------------------------------------------

struct Logger::Impl {
  std::string path;
  std::ofstream file;
  bool to_file = false;
};

Logger::Logger() : impl_(std::make_unique<Impl>()) {}

Logger::Logger(const std::string& path) : impl_(std::make_unique<Impl>()) {
  impl_->path = path;
  if (!path.empty()) {
    impl_->file.open(path, std::ios::out | std::ios::app);
    impl_->to_file = impl_->file.is_open();
  }
}

Logger::~Logger() = default;

void Logger::Log(const LogRecord& record) {
  char buffer[512];
  std::snprintf(
      buffer, sizeof(buffer),
      "step %06d | loss %.6f | lr %.6g | grad_norm %.6g | "
      "tok/s %.3f | mfu %.2f%% | model_tflops %.3f | optim_tflops %.3f | "
      "step_ms %.3f | data_ms %.3f | "
      "fwd_ms %.3f | bwd_ms %.3f | sync_ms %.3f | opt_ms %.3f | "
      "eval_ms %.3f",
      record.step, static_cast<double>(record.loss),
      static_cast<double>(record.lr), static_cast<double>(record.grad_norm),
      static_cast<double>(record.tokens_per_second),
      static_cast<double>(record.mfu) * 100.0,
      static_cast<double>(record.model_tflops),
      static_cast<double>(record.optim_tflops),
      static_cast<double>(record.step_ms), static_cast<double>(record.data_ms),
      static_cast<double>(record.forward_ms),
      static_cast<double>(record.backward_ms),
      static_cast<double>(record.sync_ms), static_cast<double>(record.optim_ms),
      static_cast<double>(record.eval_ms));
  const std::string line(buffer);
  std::fputs(line.c_str(), stdout);
  std::fputc('\n', stdout);
  if (impl_->to_file) {
    impl_->file << line << '\n';
    impl_->file.flush();
  }
}

void Logger::Info(const std::string& message) {
  const std::string line = "[nanochat] " + message;
  std::fputs(line.c_str(), stdout);
  std::fputc('\n', stdout);
  if (impl_->to_file) {
    impl_->file << line << '\n';
    impl_->file.flush();
  }
}

void Logger::Close() {
  if (impl_->to_file) {
    impl_->file.close();
    impl_->to_file = false;
  }
}

}  // namespace nanochat
