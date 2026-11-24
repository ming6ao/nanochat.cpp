#ifndef NANOCHAT_BACKENDS_CUDA_KERNELS_POINTWISE_CLASS_H_
#define NANOCHAT_BACKENDS_CUDA_KERNELS_POINTWISE_CLASS_H_

// The pointwise family's rule, from the one home above the seam. The rule
// itself is `include/nanochat/pointwise_class.h`, because the graph refuses a
// step on it and this package states the rate of the passes that clear it. This
// header is the path the package and its gate already name, so there is one
// threshold and one spelling.
//
// `docs/kernels.md` Part 4 section 1 is the record.

#include "nanochat/pointwise_class.h"

namespace nanochat {
namespace kernels {

// The same namespace, reached by the path a backend file spells.
namespace pointwise_class = ::nanochat::pointwise_class;

}  // namespace kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_KERNELS_POINTWISE_CLASS_H_
