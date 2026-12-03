// The optimizer stage of one training step: every AdamW parameter and every
// Muon group, in one call.
//
// The two halves share no buffer. The AdamW parameters stream: the big profile
// states 293.6M elements, which is about 5.3 GB of traffic for the read of the
// gradient, the moment and the second moment, and the write of the master and
// the compute copy. The Muon groups compute: each Polar Express iteration runs
// three batched products, and the products reach 0.65 of their compute bound. A
// step that issues the halves one after the other leaves the memory system idle
// under the products, which is what this entry exists to stop.
//
// One order serves every backend. A device with no overlap lane runs the AdamW
// records and then the Muon groups. A device with one puts the AdamW half on
// the overlap lane, then round-robins the Muon groups over both: the groups
// that land on the overlap lane follow the AdamW calls in stream order, so no
// event keeps their order, and the rest start on the default stream at once.
//
// Every group runs through `MuonUpdate`, which reads the workspace of the lane
// the caller has selected, so a lane's groups cannot share a buffer with the
// other lane's. That also means the working set grows on first use inside the
// pipeline: `Alloc` is `cudaMalloc`, which synchronizes the device, so the
// first step of a run overlaps less than the ones after it. The buffers are
// cached from then on, so a measured step and a training step are unaffected.

#include "backends/cuda/device.h"
#include "nanochat/kernels.h"

namespace nanochat {
namespace kernels {

void OptimizerStage(const AdamWGroupArgs* adamw, int adamw_count,
                    const MuonGroupArgs* muon, int muon_count) {
  const int adamw_n = adamw == nullptr ? 0 : adamw_count;
  const int muon_n = muon == nullptr ? 0 : muon_count;

  // One path serves every device. A lane the device does not offer is the
  // current lane, and the two joins are no-ops there, so the calls below are
  // the ordered schedule: the AdamW records, then the Muon groups. The overlap
  // lane must see the gradients, the master, and the clip scale that the step's
  // earlier work wrote on the default stream.
  cuda_backend::LaneWaitForCurrent(1);
  {
    const cuda_backend::LaneScope lane(1);
    for (int i = 0; i < adamw_n; ++i) {
      const AdamWGroupArgs& record = adamw[i];
      AdamWUpdate(record.n, record.params, record.master, record.value,
                  record.grads, record.m, record.v);
    }
  }
  for (int i = 0; i < muon_n; ++i) {
    const cuda_backend::LaneScope lane(i % cuda_backend::kLaneCount);
    const MuonGroupArgs& group = muon[i];
    MuonUpdate(group.params, group.stacked_grads, group.stacked_master,
               group.stacked_values, group.buf1, group.buf2);
  }
  // The stage is one entry, so it joins what it started.
  cuda_backend::CurrentWaitForLane(1);
}

}  // namespace kernels
}  // namespace nanochat
