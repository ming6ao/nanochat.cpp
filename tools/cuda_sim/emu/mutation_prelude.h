#ifndef NANOCHAT_TOOLS_CUDA_SIM_EMU_MUTATION_PRELUDE_H_
#define NANOCHAT_TOOLS_CUDA_SIM_EMU_MUTATION_PRELUDE_H_

// The second force-include of a deliberately mutated copy of a device source.
//
// `emu_prelude.h` renames a seam entry to its `Emu` name, so the emulated
// device code links beside the CPU reference and the two can be compared. A
// mutated copy must also link beside the *real* emulated copy, or one symbol
// would have two definitions, so this file renames the entry a second time.
//
// The copy is produced by a `genrule` that applies one textual change and then
// refuses to emit the file unless the change landed (see
// `rms_norm_mutant_source` in this package's BUILD file). `mutation_test.cc`
// then asserts that the comparison the tier runs *rejects* the mutant. A
// verifier that has never been shown to fail is a false comfort: the engine's
// two-order driver, its poison fill, and its staged-region bound are all
// claims that a defect is visible, and this is the case that puts a real
// defect in front of them.
//
// Only the one entry point is renamed. A mutant that needs a second entry
// states it here.

#undef RmsNormForward
#define RmsNormForward MutRmsNormForward

#endif  // NANOCHAT_TOOLS_CUDA_SIM_EMU_MUTATION_PRELUDE_H_
