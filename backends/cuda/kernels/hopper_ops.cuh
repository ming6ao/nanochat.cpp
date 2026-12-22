#ifndef NANOCHAT_BACKENDS_CUDA_KERNELS_HOPPER_OPS_CUH_
#define NANOCHAT_BACKENDS_CUDA_KERNELS_HOPPER_OPS_CUH_

// The five Hopper mechanisms a warp-specialized tile needs, behind one
// interface.
//
// The five are the warpgroup matrix multiply-accumulate, the Tensor Memory
// Accelerator in both directions, the `mbarrier` handoff, the register budget
// of two roles, and the dynamic shared window. This header is the one place a
// kernel names them, so the kernel body states what it wants and not how the
// instruction spells it.
//
// **A product states each operand's orientation twice.** The descriptor states
// the two offsets the orientation implies, and the instruction's last two
// immediates state the orientation itself. A body that states one without the
// other reads the wrong bytes and returns a wrong answer, which is what the
// first GPU run of the two mn-major forms did (Part 3 section 4, risk 1). So
// `ScoreAtom` takes the two orientations as template parameters and passes them
// to the instruction, and the emulation reads them from there.
//
// **Three arms, one interface.** A `.cu` source reaches this header from two
// builds, and the arm decides what a call becomes.
//
//   1. The device arm, `__CUDA_ARCH__ >= 900`: the instructions in inline
//      assembly, which only a device pass can parse.
//   2. The emulation arm: the same calls computed on the host by
//      `tools/cuda_sim/emu/hopper_ops_host.h`. The emulator's prelude sets
//      `NANOCHAT_HOPPER_EMU_ARM`, and that macro is what selects it.
//   3. The empty arm: a host pass of nvcc in a device build. The functions
//      exist, so a kernel body compiles, and nothing runs them because no host
//      caller launches a kernel through them.
//
// The precedent is `mma_ops.cuh`, which wraps the warp-level pair the same
// way.
//
// **What the emulation checks that a rate cannot.** The mapped instruction
// reads its operand through the descriptor, so the emulation decodes the same
// fields the device encodes: the sixteen-byte address unit, the fourteen-bit
// fields, and the layout type. Every read it makes is bounds-checked against
// the staged region its descriptor named. The probe of
// `dev/kernels/wgmma_bench.cu` found three defects on a GPU, and every one was
// addressing; two of them fail on the CPU through this header.
//
// **What the emulation does not check.** It completes every asynchronous step
// at the point of issue, so a missing fence, a missing wait, and a missing
// transaction count are invisible here. The parking rule against that is a GPU
// run, andstates it.

#include <cstddef>
#include <cstdint>

#include <cuda.h>

#include "nanochat/kernels.h"

namespace nanochat {
namespace cuda_kernels {
namespace hopper {

//: The threads one warpgroup spans, which is the width the instruction spans.
constexpr int kWarpgroupThreads = 128;

//: The operand layout, which is the descriptor's own layout type.
enum class OperandLayout {
  //: Core matrices of eight rows of eight elements, sixteen bytes a row.
  kInterleaved = 0,
  //: A row-major panel of sixty-four columns, permuted by the 128-byte swizzle.
  kSwizzled128 = 1,
};

//: Which axis of an operand is the contiguous one, which is the descriptor's
//: orientation.
//:
//: A k-major panel keeps the contraction axis contiguous, so a copy of a
//: k-contiguous source fills it and the instruction reads an atom's two halves
//: one leading offset apart. An mn-major panel keeps the output axis
//: contiguous, which is the form a source whose columns are the k axis fills
//: The two differ in the descriptor's two
//: offsets and in nothing else.
enum class Major {
  //: The contraction axis is contiguous. The instruction's own form.
  kK = 0,
  //: The output axis is contiguous.
  kMN = 1,
};

// --- The two lane maps, which both arms state ------------------------------
//
// The instruction is warpgroup wide, so an accumulator slot names a (row,
// column) by the lane that holds it and the register index.section 5 publishes
// both maps and the probe measured them one element at a time; the emulation
// reads them from here and not from a copy.

//: The row of one accumulator slot of `m64nNk16`.
constexpr int SlotRow(int lane, int index) {
  return 16 * (lane / 32) + (lane % 32) / 4 + 8 * ((index / 2) % 2);
}

//: The column of one accumulator slot of `m64nNk16`.
constexpr int SlotColumn(int lane, int index) {
  return 8 * (index / 4) + 2 * (lane % 4) + (index % 2);
}

//: The row of one element of the register operand: four `b16x2` registers a
//: thread, eight elements, sixty-four query rows by sixteen keys.
constexpr int RegisterRow(int lane, int reg) {
  return 16 * (lane / 32) + (lane % 32) / 4 + 8 * (reg % 2);
}

//: The key of one element of the register operand, `half` being the element of
//: the packed pair.
constexpr int RegisterKey(int lane, int reg, int half) {
  return 8 * (reg / 2) + 2 * (lane % 4) + half;
}

//: The descriptor's field encoding: the address in sixteen-byte units, the
//: leading offset, the stride offset, the base offset, and the layout type. One
//: statement for every arm, so a device build and the emulation cannot drift.
__host__ __device__ constexpr std::uint64_t DescriptorBits(
    std::uint32_t address, int leading_bytes, int stride_bytes,
    OperandLayout layout, int base_offset) {
  return static_cast<std::uint64_t>((address >> 4) & 0x3FFFu) |
         (static_cast<std::uint64_t>((leading_bytes >> 4) & 0x3FFFu) << 16) |
         (static_cast<std::uint64_t>((stride_bytes >> 4) & 0x3FFFu) << 32) |
         (static_cast<std::uint64_t>(base_offset & 0x7) << 49) |
         (static_cast<std::uint64_t>(layout) << 62);
}

#if defined(NANOCHAT_HOPPER_EMU_ARM)

#include "tools/cuda_sim/emu/hopper_ops_host.h"

#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)

// ---------------------------------------------------------------------------
// The device arm
// ---------------------------------------------------------------------------

//: The shared-memory matrix descriptor: sixty-four bits of fields the
//: instruction reads. The address is in sixteen-byte units, so a staged tile
//: past a quarter of a mebibyte needs its own descriptor.
struct MatrixDescriptor {
  std::uint64_t bits;
  //: Which axis of the staged panel is contiguous. The instruction reads it
  //: from the two offsets, and the emulation reads it from here.
  Major major = Major::kK;
};

//: The descriptors the two products need, stated once. Layout zero is the
//: interleaved form; layout one is the 128-byte swizzle.
__device__ __forceinline__ MatrixDescriptor MakeMatrixDescriptor(
    const void* start, int leading_bytes, int stride_bytes,
    OperandLayout layout, int base_offset = 0, Major major = Major::kK) {
  return MatrixDescriptor{
      DescriptorBits(
          static_cast<std::uint32_t>(__cvta_generic_to_shared(start)),
          leading_bytes, stride_bytes, layout, base_offset),
      major};
}

//: A staged region, which the emulation bounds every operand read against. The
//: device instruction has no such check, so this is a no-op there.
__device__ __forceinline__ void DeclareSharedOperand(const void* /*base*/,
                                                     std::size_t /*bytes*/) {}

//: The score product: `d(row, key) += sum over the head width of Q(row,.) *
//: K(key,.)`, one sixteen-deep atom of it. One template holds both key widths,
//: because the accumulator count is the key width: sixty-four slots a thread at
//: a hundred and twenty-eight keys and thirty-two at sixty-four. The four flags
//: after the operands are the ones `dev/kernels/wgmma_bench.cu` measured and
//: every staged row it records was checked against.
//: The score product at the two hundred and fifty-six column width, which is
//: the schedule's. One accumulator slot a column pair, so a thread holds a
//: hundred and twenty-eight floats and the operand list is a hundred and
//: twenty-eight registers long.
template <int KeyWidth, Major kMajorA = Major::kK, Major kMajorB = Major::kK>
__device__ __forceinline__ void ScoreAtomWide(MatrixDescriptor query,
                                              MatrixDescriptor key, float* d,
                                              bool accumulate) {
  static_assert(KeyWidth == 256, "this form holds two hundred and fifty-six");
  const std::uint32_t scale = accumulate ? 1u : 0u;
  asm volatile(
      "{\n"
      "  .reg .pred p;\n"
      "  setp.ne.b32 p, %130, 0;\n"
      "  wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 \n"
      "  {%0, %1, %2, %3, \n"
      "   %4, %5, %6, %7, \n"
      "   %8, %9, %10, %11, \n"
      "   %12, %13, %14, %15, \n"
      "   %16, %17, %18, %19, \n"
      "   %20, %21, %22, %23, \n"
      "   %24, %25, %26, %27, \n"
      "   %28, %29, %30, %31, \n"
      "   %32, %33, %34, %35, \n"
      "   %36, %37, %38, %39, \n"
      "   %40, %41, %42, %43, \n"
      "   %44, %45, %46, %47, \n"
      "   %48, %49, %50, %51, \n"
      "   %52, %53, %54, %55, \n"
      "   %56, %57, %58, %59, \n"
      "   %60, %61, %62, %63, \n"
      "   %64, %65, %66, %67, \n"
      "   %68, %69, %70, %71, \n"
      "   %72, %73, %74, %75, \n"
      "   %76, %77, %78, %79, \n"
      "   %80, %81, %82, %83, \n"
      "   %84, %85, %86, %87, \n"
      "   %88, %89, %90, %91, \n"
      "   %92, %93, %94, %95, \n"
      "   %96, %97, %98, %99, \n"
      "   %100, %101, %102, %103, \n"
      "   %104, %105, %106, %107, \n"
      "   %108, %109, %110, %111, \n"
      "   %112, %113, %114, %115, \n"
      "   %116, %117, %118, %119, \n"
      "   %120, %121, %122, %123, \n"
      "   %124, %125, %126, %127}, \n"
      "   %128, %129, p, 1, 1, %131, %132;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
        "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
        "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]),
        "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]),
        "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
        "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
        "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]),
        "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]),
        "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]),
        "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]),
        "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]),
        "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]),
        "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]),
        "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]),
        "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]),
        "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]),
        "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]),
        "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]),
        "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]),
        "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]),
        "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]),
        "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]),
        "+f"(d[126]), "+f"(d[127])
      : "l"(query.bits), "l"(key.bits), "r"(scale),
        "n"(static_cast<int>(kMajorA)), "n"(static_cast<int>(kMajorB)));
}

//: The fp8 warpgroup product at the two-hundred-and-fifty-six column width.
//: The instruction has no transpose immediates: the descriptor states the
//: operand orientation. The accumulator is the same 128 fp32 slots the bf16
//: product uses, so the epilogue and the lane map are shared.
#define NANOCHAT_FP8_SCORE_ASM(INSTRUCTION)                                    \
  asm volatile(                                                                \
      "{\n"                                                                    \
      "  .reg .pred p;\n"                                                      \
      "  setp.ne.b32 p, %130, 0;\n"                                            \
      "  " INSTRUCTION                                                         \
      " \n"                                                                    \
      "  {%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  %8,  %9,  %10,  %11,  %12, " \
      " %13,  %14,  %15,  %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "    \
      "%24,  %25,  %26,  %27,  %28,  %29,  %30,  %31,  %32,  %33,  %34,  "     \
      "%35,  %36,  %37,  %38,  %39,  %40,  %41,  %42,  %43,  %44,  %45,  "     \
      "%46,  %47,  %48,  %49,  %50,  %51,  %52,  %53,  %54,  %55,  %56,  "     \
      "%57,  %58,  %59,  %60,  %61,  %62,  %63,  %64,  %65,  %66,  %67,  "     \
      "%68,  %69,  %70,  %71,  %72,  %73,  %74,  %75,  %76,  %77,  %78,  "     \
      "%79,  %80,  %81,  %82,  %83,  %84,  %85,  %86,  %87,  %88,  %89,  "     \
      "%90,  %91,  %92,  %93,  %94,  %95,  %96,  %97,  %98,  %99,  %100,  "    \
      "%101,  %102,  %103,  %104,  %105,  %106,  %107,  %108,  %109,  %110,  " \
      "%111,  %112,  %113,  %114,  %115,  %116,  %117,  %118,  %119,  %120,  " \
      "%121,  %122,  %123,  %124,  %125,  %126,  %127}, \n"                    \
      "  %128, %129, p, 1, 1;\n"                                               \
      "}\n"                                                                    \
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),            \
        "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),            \
        "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),       \
        "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),       \
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),       \
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),       \
        "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),       \
        "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),       \
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),       \
        "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),       \
        "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),       \
        "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),       \
        "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),       \
        "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]),       \
        "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]),       \
        "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),       \
        "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]),       \
        "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]),       \
        "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]),       \
        "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]),       \
        "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]),  \
        "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]),  \
        "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]),  \
        "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),  \
        "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]),  \
        "+f"(d[125]), "+f"(d[126]), "+f"(d[127])                               \
      : "l"(a.bits), "l"(b.bits), "r"(scale));

template <Fp8Format kFormatA, Fp8Format kFormatB>
__device__ __forceinline__ void ScoreAtomFp8(MatrixDescriptor a,
                                             MatrixDescriptor b, float* d,
                                             bool accumulate) {
  const std::uint32_t scale = accumulate ? 1u : 0u;
  if constexpr (kFormatA == Fp8Format::kE4M3 && kFormatB == Fp8Format::kE4M3) {
    NANOCHAT_FP8_SCORE_ASM(
        "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3")
  } else if constexpr (kFormatA == Fp8Format::kE5M2 &&
                       kFormatB == Fp8Format::kE4M3) {
    NANOCHAT_FP8_SCORE_ASM(
        "wgmma.mma_async.sync.aligned.m64n256k32.f32.e5m2.e4m3")
  } else if constexpr (kFormatA == Fp8Format::kE4M3 &&
                       kFormatB == Fp8Format::kE5M2) {
    NANOCHAT_FP8_SCORE_ASM(
        "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e5m2")
  } else {
    NANOCHAT_FP8_SCORE_ASM(
        "wgmma.mma_async.sync.aligned.m64n256k32.f32.e5m2.e5m2")
  }
}

#undef NANOCHAT_FP8_SCORE_ASM

template <int KeyWidth, Major kMajorA = Major::kK, Major kMajorB = Major::kK>
__device__ __forceinline__ void ScoreAtom(MatrixDescriptor query,
                                          MatrixDescriptor key, float* d,
                                          bool accumulate) {
  static_assert(KeyWidth == 256 || KeyWidth == 128 || KeyWidth == 64,
                "the instruction holds two hundred and fifty-six keys, a "
                "hundred and twenty-eight, or sixty-four");
  if constexpr (KeyWidth == 256) {
    ScoreAtomWide<256, kMajorA, kMajorB>(query, key, d, accumulate);
    return;
  }
  const std::uint32_t scale = accumulate ? 1u : 0u;
  if constexpr (KeyWidth == 128) {
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %66, 0;\n"
        "  wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "  {%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        "   %8,  %9,  %10, %11, %12, %13, %14, %15, "
        "   %16, %17, %18, %19, %20, %21, %22, %23, "
        "   %24, %25, %26, %27, %28, %29, %30, %31, "
        "   %32, %33, %34, %35, %36, %37, %38, %39, "
        "   %40, %41, %42, %43, %44, %45, %46, %47, "
        "   %48, %49, %50, %51, %52, %53, %54, %55, "
        "   %56, %57, %58, %59, %60, %61, %62, %63}, "
        "  %64, %65, p, 1, 1, %67, %68;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
          "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]),
          "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]),
          "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]),
          "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(query.bits), "l"(key.bits), "r"(scale),
          "n"(static_cast<int>(kMajorA)), "n"(static_cast<int>(kMajorB)));
  } else {
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %34, 0;\n"
        "  wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "  {%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        "   %8,  %9,  %10, %11, %12, %13, %14, %15, "
        "   %16, %17, %18, %19, %20, %21, %22, %23, "
        "   %24, %25, %26, %27, %28, %29, %30, %31}, "
        "  %32, %33, p, 1, 1, %35, %36;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
          "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
          "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
          "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
          "+f"(d[30]), "+f"(d[31])
        : "l"(query.bits), "l"(key.bits), "r"(scale),
          "n"(static_cast<int>(kMajorA)), "n"(static_cast<int>(kMajorB)));
  }
}

template <int KeyWidth, Major kMajorA = Major::kK, Major kMajorB = Major::kK>
__device__ __forceinline__ void ScoreAtomFirst(MatrixDescriptor query,
                                               MatrixDescriptor key, float* d) {
  static_assert(KeyWidth == 256 || KeyWidth == 128 || KeyWidth == 64,
                "the instruction holds two hundred and fifty-six keys, a "
                "hundred and twenty-eight, or sixty-four");
  static_assert(KeyWidth == 128 || KeyWidth == 64,
                "the first-atom form holds the two attention key widths");
  const std::uint32_t scale = 0u;
  if constexpr (KeyWidth == 128) {
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %66, 0;\n"
        "  wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "  {%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        "   %8,  %9,  %10, %11, %12, %13, %14, %15, "
        "   %16, %17, %18, %19, %20, %21, %22, %23, "
        "   %24, %25, %26, %27, %28, %29, %30, %31, "
        "   %32, %33, %34, %35, %36, %37, %38, %39, "
        "   %40, %41, %42, %43, %44, %45, %46, %47, "
        "   %48, %49, %50, %51, %52, %53, %54, %55, "
        "   %56, %57, %58, %59, %60, %61, %62, %63}, "
        "  %64, %65, p, 1, 1, %67, %68;\n"
        "}\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]),
          "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]),
          "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]),
          "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]),
          "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]),
          "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]),
          "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]),
          "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]),
          "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]),
          "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]),
          "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]),
          "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]),
          "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
        : "l"(query.bits), "l"(key.bits), "r"(scale),
          "n"(static_cast<int>(kMajorA)), "n"(static_cast<int>(kMajorB)));
  } else {
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %34, 0;\n"
        "  wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "  {%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        "   %8,  %9,  %10, %11, %12, %13, %14, %15, "
        "   %16, %17, %18, %19, %20, %21, %22, %23, "
        "   %24, %25, %26, %27, %28, %29, %30, %31}, "
        "  %32, %33, p, 1, 1, %35, %36;\n"
        "}\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]),
          "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]),
          "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]),
          "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]),
          "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]),
          "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]),
          "=f"(d[30]), "=f"(d[31])
        : "l"(query.bits), "l"(key.bits), "r"(scale),
          "n"(static_cast<int>(kMajorA)), "n"(static_cast<int>(kMajorB)));
  }
}

//: The value product with the probability tile in registers: `d(row, dim) +=
//: sum over the keys of P(row,.) * V(., dim)`, one sixteen-key atom of it.
//:
//: The first operand is always registers, and a register operand is k-major by
//: the instruction's own rule, so only the second operand's orientation is a
//: parameter. The attention backward of `attention_hopper_bwd.cu` is the one
//: caller that states `Major::kMN`: `dQ = dS K` contracts over the key index,
//: and the staged key ring keeps the head width contiguous, so that operand is
//: mn-major and the natural panel serves it with no transposition pass.
template <Major kMajorB = Major::kK>
__device__ __forceinline__ void ValueAtom(const std::uint32_t (&a)[4],
                                          MatrixDescriptor value, float* d) {
  asm volatile(
      "{\n"
      "  wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "  {%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
      "   %8,  %9,  %10, %11, %12, %13, %14, %15, "
      "   %16, %17, %18, %19, %20, %21, %22, %23, "
      "   %24, %25, %26, %27, %28, %29, %30, %31, "
      "   %32, %33, %34, %35, %36, %37, %38, %39, "
      "   %40, %41, %42, %43, %44, %45, %46, %47, "
      "   %48, %49, %50, %51, %52, %53, %54, %55, "
      "   %56, %57, %58, %59, %60, %61, %62, %63}, "
      "  {%64, %65, %66, %67}, %68, 1, 1, 1, %69;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
        "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
        "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]),
        "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]),
        "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
        "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
        "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]),
        "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]),
        "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]),
        "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(value.bits),
        "n"(static_cast<int>(kMajorB)));
}

//: The operand fence: it bounds the region the asynchronous instruction reads
//: from the ordinary stores that define the same registers. Without it `ptxas`
//: serializes the instruction against those stores; the probe records the
//: advisory and the fence that answers it.
__device__ __forceinline__ void Fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

template <int Count>
__device__ __forceinline__ void FenceAccumulator(float* d) {
#pragma unroll
  for (int i = 0; i < Count; ++i) asm volatile("" : "+f"(d[i]) : : "memory");
}

template <int Count>
__device__ __forceinline__ void FencePacked(std::uint32_t* a) {
#pragma unroll
  for (int i = 0; i < Count; ++i) asm volatile("" : "+r"(a[i]) : : "memory");
}

__device__ __forceinline__ void Commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int Pending>
__device__ __forceinline__ void Wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(Pending) : "memory");
}

// --- The handoff -----------------------------------------------------------

//: The shared address of one object, in the form the assembly takes.
__device__ __forceinline__ std::uint32_t SharedWord(const void* address) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(address));
}

__device__ __forceinline__ void BarrierInit(std::uint64_t* barrier,
                                            int arrivals) {
  asm volatile(
      "mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(SharedWord(barrier)),
      "r"(arrivals));
}

__device__ __forceinline__ void BarrierExpectTx(std::uint64_t* barrier,
                                                int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(
                   SharedWord(barrier)),
               "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void BarrierArrive(std::uint64_t* barrier) {
  asm volatile(
      "mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(SharedWord(barrier))
      : "memory");
}

//: States that this thread's asynchronous copies complete the barrier, so the
//: producer issues a stage and moves on instead of waiting for its own copy.
__device__ __forceinline__ void BarrierArriveOnCopies(std::uint64_t* barrier) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(
                   SharedWord(barrier))
               : "memory");
}

__device__ __forceinline__ void BarrierWait(std::uint64_t* barrier, int phase) {
  std::uint32_t complete = 0;
  do {
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
        "  selp.b32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(complete)
        : "r"(SharedWord(barrier)), "r"(phase)
        : "memory");
  } while (complete == 0);
}

//: `bar.sync id, count`: a barrier over `count` threads of the block, so a role
//: waits for its own warpgroups and not for the whole block.
template <int Count>
__device__ __forceinline__ void NamedBarrier(int id) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "n"(Count) : "memory");
}

// --- The tiled copy --------------------------------------------------------

//: A cache policy that keeps the staged operand tiles in L2, because the next
//: block of the same head reads the same keys, values, queries, or output
//: gradient.
__device__ __forceinline__ std::uint64_t EvictLastPolicy() {
  std::uint64_t policy = 0;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;"
               : "=l"(policy));
  return policy;
}

//: One tiled copy from global memory into shared memory, and the barrier it
//: lands on. The destination is the box in the map's own axis order, so the
//: layout of the staged tile is the map's and not this function's.
template <int Rank>
__device__ __forceinline__ void TmaLoad(void* destination,
                                        const CUtensorMap& map,
                                        const int* coordinates,
                                        std::uint64_t* barrier) {
  static_assert(Rank >= 2 && Rank <= 5, "a tiled copy is rank two to five");
  const std::uint32_t target = SharedWord(destination);
  const std::uint32_t arrive = SharedWord(barrier);
  const std::uint64_t address = reinterpret_cast<std::uint64_t>(&map);
  const std::uint64_t policy = EvictLastPolicy();
  if constexpr (Rank == 2) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::"
        "complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], "
        "%5;\n" ::"r"(target),
        "l"(address), "r"(coordinates[0]), "r"(coordinates[1]), "r"(arrive),
        "l"(policy)
        : "memory");
  } else if constexpr (Rank == 3) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::"
        "complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], "
        "%6;\n" ::"r"(target),
        "l"(address), "r"(coordinates[0]), "r"(coordinates[1]),
        "r"(coordinates[2]), "r"(arrive), "l"(policy)
        : "memory");
  } else if constexpr (Rank == 4) {
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::"
        "complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], "
        "[%6], %7;\n" ::"r"(target),
        "l"(address), "r"(coordinates[0]), "r"(coordinates[1]),
        "r"(coordinates[2]), "r"(coordinates[3]), "r"(arrive), "l"(policy)
        : "memory");
  } else {
    asm volatile(
        "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::"
        "complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4, %5, %6}], "
        "[%7], %8;\n" ::"r"(target),
        "l"(address), "r"(coordinates[0]), "r"(coordinates[1]),
        "r"(coordinates[2]), "r"(coordinates[3]), "r"(coordinates[4]),
        "r"(arrive), "l"(policy)
        : "memory");
  }
}

// --- The bulk store --------------------------------------------------------

//: One tiled store from shared memory back to the global tensor, and the group
//: it belongs to. The source is the box in the map's own axis order, so the
//: shared tile is the map's and not this function's. The store clamps every
//: write at the tensor's own extent, so a box wider than the output writes no
//: element past the last column.
template <int Rank>
__device__ __forceinline__ void TmaStore(const CUtensorMap& map,
                                         const int* coordinates,
                                         const void* source) {
  static_assert(Rank >= 2 && Rank <= 5, "a tiled copy is rank two to five");
  const std::uint32_t start = SharedWord(source);
  const std::uint64_t address = reinterpret_cast<std::uint64_t>(&map);
  if constexpr (Rank == 2) {
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, "
        "%2}], [%3];\n" ::"l"(address),
        "r"(coordinates[0]), "r"(coordinates[1]), "r"(start)
        : "memory");
  } else if constexpr (Rank == 3) {
    asm volatile(
        "cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%1, "
        "%2, %3}], [%4];\n" ::"l"(address),
        "r"(coordinates[0]), "r"(coordinates[1]), "r"(coordinates[2]),
        "r"(start)
        : "memory");
  } else if constexpr (Rank == 4) {
    asm volatile(
        "cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%1, "
        "%2, %3, %4}], [%5];\n" ::"l"(address),
        "r"(coordinates[0]), "r"(coordinates[1]), "r"(coordinates[2]),
        "r"(coordinates[3]), "r"(start)
        : "memory");
  } else {
    asm volatile(
        "cp.async.bulk.tensor.5d.global.shared::cta.bulk_group [%0, {%1, "
        "%2, %3, %4, %5}], [%6];\n" ::"l"(address),
        "r"(coordinates[0]), "r"(coordinates[1]), "r"(coordinates[2]),
        "r"(coordinates[3]), "r"(coordinates[4]), "r"(start)
        : "memory");
  }
}

__device__ __forceinline__ void TmaStoreCommit() {
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}

//: Waits until at most `Pending` store groups are in flight, which is the wait
//: a staging buffer states before it is written again.
template <int Pending>
__device__ __forceinline__ void TmaStoreWait() {
  asm volatile("cp.async.bulk.wait_group.read %0;\n" ::"n"(Pending) : "memory");
}

// --- Fences and the register budget ---------------------------------------

//: Orders the ordinary stores that staged a tile ahead of the asynchronous
//: proxy that reads it.
__device__ __forceinline__ void FenceAsyncShared() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

template <int Count>
__device__ __forceinline__ void RegistersGive() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Count) : "memory");
}

template <int Count>
__device__ __forceinline__ void RegistersTake() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Count) : "memory");
}

#else

// ---------------------------------------------------------------------------
// The empty arm: a host pass of nvcc in a device build
// ---------------------------------------------------------------------------
//
// The functions exist so a kernel body compiles, and no host code path calls
// them: a kernel runs on a device, where the first arm is what was compiled.
// The emulation arm is what gives these calls a host meaning.

struct MatrixDescriptor {
  std::uint64_t bits;
  Major major = Major::kK;
};

inline MatrixDescriptor MakeMatrixDescriptor(const void* /*start*/,
                                             int /*leading_bytes*/,
                                             int /*stride_bytes*/,
                                             OperandLayout /*layout*/,
                                             int /*base_offset*/ = 0,
                                             Major major = Major::kK) {
  return MatrixDescriptor{0, major};
}

inline void DeclareSharedOperand(const void* /*base*/, std::size_t /*bytes*/) {}
template <int KeyWidth, Major kMajorA = Major::kK, Major kMajorB = Major::kK>
inline void ScoreAtom(MatrixDescriptor /*query*/, MatrixDescriptor /*key*/,
                      float* /*d*/, bool /*accumulate*/) {}
template <int KeyWidth, Major kMajorA = Major::kK, Major kMajorB = Major::kK>
inline void ScoreAtomFirst(MatrixDescriptor /*query*/, MatrixDescriptor /*key*/,
                           float* /*d*/) {}
template <Fp8Format kFormatA, Fp8Format kFormatB>
inline void ScoreAtomFp8(MatrixDescriptor /*a*/, MatrixDescriptor /*b*/,
                         float* /*d*/, bool /*accumulate*/) {}
template <Major kMajorB = Major::kK>
inline void ValueAtom(const std::uint32_t (& /*a*/)[4],
                      MatrixDescriptor /*value*/, float* /*d*/) {}
inline void Fence() {}
template <int Count>
inline void FenceAccumulator(float* /*d*/) {}
template <int Count>
inline void FencePacked(std::uint32_t* /*a*/) {}
inline void Commit() {}
template <int Pending>
inline void Wait() {}
inline std::uint32_t SharedWord(const void* /*address*/) { return 0; }
inline void BarrierInit(std::uint64_t* /*barrier*/, int /*arrivals*/) {}
inline void BarrierExpectTx(std::uint64_t* /*barrier*/, int /*bytes*/) {}
inline void BarrierArrive(std::uint64_t* /*barrier*/) {}
inline void BarrierArriveOnCopies(std::uint64_t* /*barrier*/) {}
inline void BarrierWait(std::uint64_t* /*barrier*/, int /*phase*/) {}
template <int Count>
inline void NamedBarrier(int /*id*/) {}
template <int Rank>
inline void TmaLoad(void* /*destination*/, const CUtensorMap& /*map*/,
                    const int* /*coordinates*/, std::uint64_t* /*barrier*/) {}
template <int Rank>
inline void TmaStore(const CUtensorMap& /*map*/, const int* /*coordinates*/,
                     const void* /*source*/) {}
inline void TmaStoreCommit() {}
template <int Pending>
inline void TmaStoreWait() {}
inline void FenceAsyncShared() {}
template <int Count>
inline void RegistersGive() {}
template <int Count>
inline void RegistersTake() {}

#endif  // the three arms

}  // namespace hopper
}  // namespace cuda_kernels
}  // namespace nanochat

#endif  // NANOCHAT_BACKENDS_CUDA_KERNELS_HOPPER_OPS_CUH_
