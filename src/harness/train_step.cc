// The one accumulation body of a training step. See `src/harness/train_step.h`.

#include "src/harness/train_step.h"

namespace nanochat {
namespace {

// Fires one observer hook, and does nothing when the driver measures nothing.
void Notify(StepObserver* observer, void (StepObserver::*hook)()) {
  if (observer != nullptr) {
    (observer->*hook)();
  }
}

}  // namespace

StepOutcome RunAccumulatedStep(Model* model, Optimizer* optimizer, int step,
                               int accum, float backward_scale,
                               LossAccumulation accumulation, LossRead loss,
                               MicroBatchSource* source,
                               const std::function<void()>& reduce,
                               StepObserver* observer) {
  StepOutcome outcome;
  model->ZeroGrad();
  Notify(observer, &StepObserver::AfterGradReset);

  const bool accumulate = accumulation == LossAccumulation::kSum;
  for (int micro = 0; micro < accum; ++micro) {
    Notify(observer, &StepObserver::BeforeData);
    MicroBatchSource::Batch batch;
    if (!source->Next(&batch)) {
      break;
    }
    outcome.micro_batches = micro + 1;
    Notify(observer, &StepObserver::AfterData);

    // The first micro-batch clears the previous step's total, so the device
    // accumulator holds this step alone.
    model->ForwardLossAccumulate(batch.tokens, batch.targets, batch.batch,
                                 batch.seq, accumulate && micro > 0);
    Notify(observer, &StepObserver::AfterForward);
    if (loss == LossRead::kEachMicroBatch) {
      outcome.loss = model->ConsumeLossSum();
    }

    model->BackwardAccumulate(backward_scale);
    Notify(observer, &StepObserver::AfterBackward);
  }

  if (reduce) {
    reduce();
  }
  Notify(observer, &StepObserver::AfterReduce);

  Notify(observer, &StepObserver::BeforeOptimizer);
  optimizer->Step(step);
  Notify(observer, &StepObserver::AfterOptimizer);

  if (loss == LossRead::kAfterStep && outcome.micro_batches > 0) {
    outcome.loss = model->ConsumeLossSum();
  }
  return outcome;
}

}  // namespace nanochat
