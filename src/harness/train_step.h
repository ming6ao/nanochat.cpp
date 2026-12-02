#ifndef NANOCHAT_SRC_TRAIN_STEP_H_
#define NANOCHAT_SRC_TRAIN_STEP_H_

#include <functional>

#include "nanochat/model.h"
#include "nanochat/optim.h"

// The one accumulation body of a training step (harness workstream).
//
// Two drivers run the same order: the pretraining loop in
// `src/harness/train.cc` and the supervised-fine-tuning command in
// `src/harness/sft_command.cc`. They differ in where the rows come from, in how
// they read the loss, and in the evaluation and save cadence. They do not
// differ in the step itself, so the step lives here once.
//
// The body owns the order: zero the gradient, forward and backward each
// micro-batch, reduce, then step the optimizer. A driver supplies the rows, the
// scale, the loss policy, and an optional phase observer.

namespace nanochat {

// The rows of one micro-batch. The source owns where the rows come from.
class MicroBatchSource {
 public:
  struct Batch {
    const int* tokens = nullptr;
    const int* targets = nullptr;
    int batch = 0;
    int seq = 0;
  };

  virtual ~MicroBatchSource() = default;

  // Fills one micro-batch. Returns false when no row remains for this step, and
  // the step then ends with the micro-batches it already ran.
  virtual bool Next(Batch* batch) = 0;
};

// The phase boundary of one step. A driver that measures nothing uses the
// default methods, and pays nothing.
class StepObserver {
 public:
  virtual ~StepObserver() = default;

  // Fires before a micro-batch is fetched, so a timer can mark the start of the
  // data phase.
  virtual void BeforeData() {}
  virtual void AfterGradReset() {}
  virtual void AfterData() {}
  virtual void AfterForward() {}
  virtual void AfterBackward() {}
  // Fires after the reduce and before the optimizer step, so a driver can set
  // the rate the step applies.
  virtual void BeforeOptimizer() {}
  virtual void AfterReduce() {}
  virtual void AfterOptimizer() {}
};

// What the device loss accumulator holds after a micro-batch.
enum class LossAccumulation {
  kSum = 0,   // the micro-batch means add up, so one read gives the step's mean
  kLast = 1,  // each micro-batch replaces the total, so a read gives that one
};

// When the driver reads the loss. The loss stays on the device until a read,
// and a read empties the queue.
enum class LossRead {
  kNever = 0,           // the driver records no loss
  kEachMicroBatch = 1,  // one read after each forward
  kAfterStep = 2,       // one read after the optimizer
};

struct StepOutcome {
  float loss = 0.0f;      // the last mean the driver read, before any scaling
  int micro_batches = 0;  // how many micro-batches ran
};

// Runs one optimizer step over `accum` micro-batches. `backward_scale` is the
// factor a micro-batch gradient carries, which is 1 / (accum * world_size) for
// a mean loss. `reduce` may be empty, and a single rank passes nothing.
StepOutcome RunAccumulatedStep(Model* model, Optimizer* optimizer, int step,
                               int accum, float backward_scale,
                               LossAccumulation accumulation, LossRead loss,
                               MicroBatchSource* source,
                               const std::function<void()>& reduce = {},
                               StepObserver* observer = nullptr);

}  // namespace nanochat

#endif  // NANOCHAT_SRC_TRAIN_STEP_H_
