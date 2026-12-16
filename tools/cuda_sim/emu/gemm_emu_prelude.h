#ifndef NANOCHAT_TOOLS_CUDA_SIM_EMU_GEMM_EMU_PRELUDE_H_
#define NANOCHAT_TOOLS_CUDA_SIM_EMU_GEMM_EMU_PRELUDE_H_

// The prelude of the emulated `gemm.cu` translation unit.
//
// The launch replacement and the other seam renames come from the common
// prelude. The two GEMM seam entries take their own names so the emulated
// backend can route to them beside the CPU reference. The withdrawn fp8 entry
// is renamed too, because the backend keeps its own stub for that entry.

#include "tools/cuda_sim/emu/emu_prelude.h"

#define Gemm EmuGemm
#define GemmWgrad EmuGemmWgrad
#define GemmScaledFp8 EmuGemmScaledFp8

#endif  // NANOCHAT_TOOLS_CUDA_SIM_EMU_GEMM_EMU_PRELUDE_H_
