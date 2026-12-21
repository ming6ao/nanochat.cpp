#ifndef NANOCHAT_BACKENDS_CPU_REFERENCE_PRELUDE_H_
#define NANOCHAT_BACKENDS_CPU_REFERENCE_PRELUDE_H_

// The force-include the reference loops compile with when a second backend
// serves the seam in the same binary.
//
// A seam entry point has one name, so one binary holds one definition of it.
// The emulated backend defines the seam, which leaves the reference loops with
// no name of their own. This prelude renames every seam entry to a `CpuRef`
// name, so `backends/cpu/reference.h` can declare them and the emulated backend
// can call the reference where its library policy delegates.
//
// A `#define` is used rather than a namespace rename for the reason
// `tools/cuda_sim/emu/emu_prelude.h` states: the source names
// `nanochat::kernels` itself, and renaming the namespace would also rename the
// types of `nanochat/tensor.h`, so the two sides would no longer compare.
//
// The list is the seam's entry points, one line each. A name the seam gains and
// this file misses is a duplicate definition at link time, so the pair of this
// file and `reference.h` fails loudly instead of drifting.

#define Alloc CpuRefAlloc
#define Free CpuRefFree
#define Memcpy CpuRefMemcpy
#define CopyRows CpuRefCopyRows
#define Memset CpuRefMemset
#define Synchronize CpuRefSynchronize
#define GetCaps CpuRefGetCaps

#define Gemm CpuRefGemm
#define GemmWgrad CpuRefGemmWgrad
#define QuantizeFp8 CpuRefQuantizeFp8
#define QuantizeFp8Both CpuRefQuantizeFp8Both
#define GemmScaledFp8 CpuRefGemmScaledFp8

// The two device entry points the reference states outside the seam's
// namespace. A binary that links the reference beside a real backend holds both
// definitions, and a sweep is such a binary: the CUDA device file enumerates
// the GPUs and the reference enumerates the one host device.
#define EnumerateDevices CpuRefEnumerateDevices
#define SelectDevice CpuRefSelectDevice

#define RmsNormForward CpuRefRmsNormForward
#define RmsNormBackward CpuRefRmsNormBackward
#define QkPrepForward CpuRefQkPrepForward
#define QkPrepBackward CpuRefQkPrepBackward
#define AttentionForward CpuRefAttentionForward
#define AttentionBackward CpuRefAttentionBackward
#define PointwiseForward CpuRefPointwiseForward
#define PointwiseBackward CpuRefPointwiseBackward
#define ClassifierForward CpuRefClassifierForward
#define ClassifierBackward CpuRefClassifierBackward
#define SampleTokens CpuRefSampleTokens
#define EmbeddingForward CpuRefEmbeddingForward
#define EmbeddingBackward CpuRefEmbeddingBackward
#define AdamWUpdate CpuRefAdamWUpdate
#define MuonUpdate CpuRefMuonUpdate
#define OptimizerStage CpuRefOptimizerStage
#define RowReduce CpuRefRowReduce
#define SpanReduce CpuRefSpanReduce
#define GradNorm CpuRefGradNorm
#define ScalarDot CpuRefScalarDot
#define SumFp32 CpuRefSumFp32
#define ValueGateForward CpuRefValueGateForward
#define ValueGateBackward CpuRefValueGateBackward
#define SmearForward CpuRefSmearForward
#define SmearDecodeForward CpuRefSmearDecodeForward
#define SmearBackward CpuRefSmearBackward
#define SmearNormBackward CpuRefSmearNormBackward

#endif  // NANOCHAT_BACKENDS_CPU_REFERENCE_PRELUDE_H_
