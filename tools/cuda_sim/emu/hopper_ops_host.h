#ifndef NANOCHAT_TOOLS_CUDA_SIM_EMU_HOPPER_OPS_HOST_H_
#define NANOCHAT_TOOLS_CUDA_SIM_EMU_HOPPER_OPS_HOST_H_

// The emulation arm of the four Hopper mechanisms.
//
// This header is *included inside* `namespace nanochat::cuda_kernels::hopper`,
// after `backends/cuda/kernels/hopper_ops.cuh` has stated the lane maps, the
// operand layout, and the interface. It opens no namespace of its own, and it
// states no symbol that header does not already name.
//
// **What it computes.** Each mechanism becomes the plain arithmetic the
// instruction performs, driven by the same descriptor bits the device encodes.
//
//   * The score product reads both operands out of the staged tile through the
//     descriptor, one core matrix address at a time, and each thread computes
//     the sixty-four accumulator slots the lane map says it owns. The cost is
//     the instruction's own arithmetic and not the warp width times it.
//   * The value product reads the probability tile from the calling thread's
//   own
//     four registers, through the register map, and the value tile through a
//     descriptor.
//   * A tiled copy is the box the map states, in the map's axis order, with the
//     128-byte swizzle applied to the innermost atom.
//   * A barrier is a cooperative wait: the fiber blocks and the scheduler
//     re-tests the object, so a handoff between roles makes progress.
//
// **What it checks.** Both products resolve every operand byte through the
// registered staging region of the block and refuse a read outside it, and the
// descriptor encoder refuses a leading or stride offset that the fourteen-bit
// field cannot hold or that is not a multiple of sixteen bytes. Two of the
// three defects the probe found on a GPU fail here instead.
//
// **What it does not check.** Every asynchronous step completes at the point of
// issue. A missing fence, a missing wait, and a transaction count that does not
// match the copy are invisible. A GPU run still decides those.

// --- The descriptor ---------------------------------------------------------

//: The shared-memory matrix descriptor. The fields are the device's: the
//: address in sixteen-byte units, the leading offset, the stride offset, the
//: base offset, and the layout type. The orientation is stated beside the bits,
//: because the device reads it from the two offsets and this arm must know it.
struct MatrixDescriptor {
  std::uint64_t bits;
  Major major = Major::kK;
};

namespace detail {

//: The fields of a descriptor, decoded from the same bits the device encodes.
struct DecodedDescriptor {
  std::uint32_t address;  // the shared address of the operand's first byte
  int leading;            // the offset between the two halves of the k axis
  int stride;             // the offset between two row groups
  int base;               // the base offset, in bytes
  OperandLayout layout;
};

inline DecodedDescriptor DecodeDescriptor(const MatrixDescriptor& descriptor) {
  DecodedDescriptor decoded;
  decoded.address = static_cast<std::uint32_t>(descriptor.bits & 0x3FFFu) << 4;
  decoded.leading = static_cast<int>((descriptor.bits >> 16) & 0x3FFFu) << 4;
  decoded.stride = static_cast<int>((descriptor.bits >> 32) & 0x3FFFu) << 4;
  decoded.base = static_cast<int>((descriptor.bits >> 49) & 0x7u) << 4;
  decoded.layout = static_cast<OperandLayout>((descriptor.bits >> 62) & 0x3u);
  return decoded;
}

//: The 128-byte swizzle of one shared address. The device permutes the sixteen-
//: byte chunk index of a hundred and twenty-eight byte row with the row's own
//: index inside a kilobyte frame, and it does so on the address it computed. So
//: the model is the address arithmetic and then this, and not a column formula:
//: `dev/kernels/wgmma_bench.cu` measured the form with a panel step and an atom
//: step, and only the address model reproduces both.
inline std::uint32_t Swizzle128(std::uint32_t address) {
  return address ^ (((address >> 7) & 7u) << 4);
}

//: The byte offset of one element of a staged tile, relative to the
//: descriptor's address, before any swizzle. `mn` is the output axis (m for the
//: query operand, n for the key operand) and `k` the contraction axis, which is
//: the head width for the score product and the key index for the value
//: product.
//:
//: **The orientation states which axis is contiguous.** A k-major panel keeps
//: the contraction axis contiguous, so a staged row is `kSwizzle` bytes of it
//: and eight rows are one strided group. An mn-major panel keeps the output
//: axis contiguous, so a staged row is sixty-four output values and the eight
//: rows of one block are eight values of the contraction axis.
inline int LayoutOffset(OperandLayout layout, int mn, int k, int leading,
                        int stride, Major major) {
  if (major == Major::kMN) {
    if (layout != OperandLayout::kSwizzled128) {
      // The tree states one mn-major form, and this is its guard: a second one
      // is a new layout the emulation would otherwise compute wrongly.
      std::fprintf(stderr,
                   "emu: an mn-major operand states the 128-byte swizzle only, "
                   "and this one states layout %d\n",
                   static_cast<int>(layout));
      std::abort();
    }
    return (mn / 64) * leading + (k / 8) * stride + (k % 8) * 128 +
           (mn % 64) * 2;
  }
  if (layout == OperandLayout::kInterleaved) {
    // A core matrix is eight rows of eight elements, sixteen bytes a row. The
    // two halves of the sixteen-deep `k` axis are one leading offset apart and
    // the next eight rows follow at one stride offset.
    return (mn / 8) * stride + (k / 8) * leading + (mn % 8) * 16 + (k % 8) * 2;
  }
  // The 128-byte swizzle: a row is a hundred and twenty-eight bytes, so a group
  // of eight rows is one kilobyte and the next group follows at one stride
  // offset. The caller advanced the descriptor to this atom's columns.
  return (mn / 8) * stride + (mn % 8) * 128 + k * 2;
}

//: A bf16 word as a float. The conversion is the top half of the float, which
//: is what a bf16 is.
inline float Bf16ToFloat(std::uint16_t bits) {
  const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

//: The element reads the products made: one read of one bf16 word through a
//: descriptor. It is the cost of the staged-region check, which decodes the
//: descriptor and resolves the region for every element. It is the figure a
//: comparison reports beside its wall clock. It is the emulation's own and
//: names nothing the device arm has.
inline std::int64_t& ElementReads() {
  static thread_local std::int64_t* reads = new std::int64_t(0);
  return *reads;
}

//: One element of a staged tile, through a descriptor, bounds-checked against
//: the region the descriptor named. A read outside that region is the defect
//: the probe found on a GPU, and it stops here with the figures a reader needs.
//:
//: **Which bound applies.** The region that holds the read answers. An atom of
//: a key tile that lands in the second copy box is checked against that box,
//: and not against the first. A read no declaration holds is the window's only
//: when the descriptor's own address is in no declaration. That is a tile the
//: kernel stored by hand, which no call names. A declared operand that leaves
//: every declared region is an overrun into the window, and the value ring of
//: the tile sits one kernel store past its key ring. That read must still stop
//: here.
inline float OperandElement(const MatrixDescriptor& descriptor, int mn, int k) {
  ++ElementReads();
  const DecodedDescriptor decoded = DecodeDescriptor(descriptor);
  const std::uint32_t relative = static_cast<std::uint32_t>(
      LayoutOffset(decoded.layout, mn, k, decoded.leading, decoded.stride,
                   descriptor.major));
  const std::uint32_t unswizzled =
      decoded.address + static_cast<std::uint32_t>(decoded.base) + relative;
  const std::uint32_t token = decoded.layout == OperandLayout::kSwizzled128
                                  ? Swizzle128(unswizzled)
                                  : unswizzled;
  bool read_declared = false;
  const ::nanochat::emu::SharedRegion* region =
      ::nanochat::emu::SharedRegionOf(token, &read_declared);
  // A declared operand may leave one declared region for another, and it may
  // not leave every one of them. Only an operand whose own address is in no
  // declaration is the tile a kernel stored by hand, and only that one may
  // take the window.
  const bool declared_operand =
      ::nanochat::emu::DeclaredRegionOf(decoded.address) != nullptr;
  const bool out_of_bounds = region == nullptr || token < region->token ||
                             token + 2 > region->token + region->bytes;
  if (out_of_bounds || (declared_operand && !read_declared)) {
    std::fprintf(
        stderr,
        "emu: a Hopper operand read past its staged region: descriptor "
        "address %u, layout %d, major %d, output axis %d, k %d, read at byte "
        "%u, region of %zu bytes at %u%s\n",
        decoded.address, static_cast<int>(decoded.layout),
        static_cast<int>(descriptor.major), mn, k, token,
        region != nullptr ? region->bytes : 0u,
        region != nullptr ? region->token : 0u,
        declared_operand ? ", and the operand is declared" : "");
    std::abort();
  }
  std::uint16_t bits = 0;
  std::memcpy(&bits,
              static_cast<const char*>(region->base) + (token - region->token),
              sizeof(bits));
  return Bf16ToFloat(bits);
}

//: The probability tile of one atom as the four lanes of a quad hold it: two
//: row groups of eight rows by sixteen keys. The instruction's first operand is
//: distributed, so an accumulation over sixteen keys reads four threads'
//: registers. On a device the tensor core does that. Here the quad exchanges
//: its four packed registers, once per atom and not once per element.
struct QuadOperand {
  float element[2][16];  // [row group][key]
};

inline QuadOperand GatherQuad(const std::uint32_t (&a)[4], int lane) {
  QuadOperand quad{};
  // The quad is four adjacent lanes of a warp: the shuffle's lane space is the
  // warp and not the warpgroup, so the base is taken modulo the warp.
  const int base = (lane % 32) & ~3;
  for (int source = 0; source < 4; ++source) {
    const int owner = base + source;
    for (int reg = 0; reg < 4; ++reg) {
      // The emulator maps a shuffle for `int`, `float`, and `double`, so a
      // packed pair travels as the bits of an `int`. The second register of a
      // pair holds the other row group, which is why `reg % 2` is the group.
      const int bits = static_cast<int>(a[reg]);
      const std::uint32_t packed =
          static_cast<std::uint32_t>(__shfl_sync(0xFFFFFFFFu, bits, owner));
      for (int half = 0; half < 2; ++half) {
        const std::uint16_t word = static_cast<std::uint16_t>(
            half == 0 ? (packed & 0xFFFFu) : (packed >> 16));
        quad.element[reg % 2][RegisterKey(owner, reg, half)] =
            Bf16ToFloat(word);
      }
    }
  }
  return quad;
}

//: One fourteen-bit field of a descriptor offset, which holds sixteen-byte
//: units. The encoder masks the field, so a value it cannot state would name
//: another operand in silence. The arm refuses it here, and a device has no
//: such check.
inline void CheckDescriptorOffset(const char* field, int bytes) {
  constexpr int kFieldMaxBytes = 0x3FFF * 16;
  constexpr int kFieldUnitBytes = 16;
  if (bytes < 0 || bytes > kFieldMaxBytes) {
    std::fprintf(stderr,
                 "emu: a Hopper descriptor %s of %d bytes does not fit the "
                 "fourteen-bit field, which holds 0 to %d\n",
                 field, bytes, kFieldMaxBytes);
    std::abort();
  }
  if (bytes % kFieldUnitBytes != 0) {
    std::fprintf(stderr,
                 "emu: a Hopper descriptor %s of %d bytes is not a multiple of "
                 "the sixteen-byte unit\n",
                 field, bytes);
    std::abort();
  }
}

}  // namespace detail

inline MatrixDescriptor MakeMatrixDescriptor(
    const void* start, int leading_bytes, int stride_bytes,
    OperandLayout layout, int base_offset = 0, Major major = Major::kK) {
  const std::uint32_t address =
      static_cast<std::uint32_t>(__cvta_generic_to_shared(start));
  // The address field is fourteen bits of sixteen-byte units, and the encoder
  // masks it. A token past the field, or below its unit, would name another
  // operand in silence. The arm refuses it here, and a device has no such
  // check.
  constexpr std::uint32_t kAddressFieldUnits = 0x3FFFu;
  constexpr std::uint32_t kAddressUnitBytes = 16;
  if (address > kAddressFieldUnits * kAddressUnitBytes) {
    std::fprintf(stderr,
                 "emu: a Hopper descriptor address of %u bytes does not fit "
                 "the address field, which holds %u\n",
                 address, kAddressFieldUnits * kAddressUnitBytes);
    std::abort();
  }
  if (address % kAddressUnitBytes != 0) {
    std::fprintf(stderr,
                 "emu: a Hopper descriptor address of %u bytes is not a "
                 "multiple of the sixteen-byte address unit\n",
                 address);
    std::abort();
  }
  detail::CheckDescriptorOffset("leading offset", leading_bytes);
  detail::CheckDescriptorOffset("stride offset", stride_bytes);
  // The base offset is three bits of sixteen-byte units, so the field holds
  // zero to seven of them.
  constexpr int kBaseOffsetMax = 7;
  if (base_offset < 0 || base_offset > kBaseOffsetMax) {
    std::fprintf(stderr,
                 "emu: a Hopper descriptor base offset of %d is outside the "
                 "three-bit field, which holds 0 to %d sixteen-byte units\n",
                 base_offset, kBaseOffsetMax);
    std::abort();
  }
  return MatrixDescriptor{
      DescriptorBits(address, leading_bytes, stride_bytes, layout, base_offset),
      major};
}

inline void DeclareSharedOperand(const void* base, std::size_t bytes) {
  ::nanochat::emu::RegisterSharedRegion(base, bytes);
}

// --- The products -----------------------------------------------------------

//: The score product. The two orientation flags are the instruction's own last
//: two immediates, and the hardware reads each operand by them; the descriptor
//: states the two offsets the orientation implies. This arm therefore takes the
//: orientation from the flags and not from the descriptor, so a body that
//: states one without the other reads the wrong bytes here as well as on a
//: GPU.
//: The fp8 warpgroup product is a template instantiation of the same body.
//: The emulated backend delegates the scaled fp8 GEMM to the CPU reference
//: (`coverage.json`, `GemmScaledFp8`), so this arm states the symbol and stops
//: if a future caller reaches it through the tile.
template <Fp8Format kFormatA, Fp8Format kFormatB>
inline void ScoreAtomFp8(MatrixDescriptor /*a*/, MatrixDescriptor /*b*/,
                         float* /*d*/, bool /*accumulate*/) {
  std::fprintf(
      stderr,
      "emu: the fp8 warpgroup tile is delegated to the CPU reference\n");
  std::abort();
}

template <int KeyWidth, Major kMajorA = Major::kK, Major kMajorB = Major::kK>
inline void ScoreAtom(MatrixDescriptor query, MatrixDescriptor key, float* d,
                      bool accumulate) {
  static_assert(KeyWidth == 256 || KeyWidth == 128 || KeyWidth == 64,
                "the instruction holds two hundred and fifty-six keys, a "
                "hundred and twenty-eight, or sixty-four");
  query.major = kMajorA;
  key.major = kMajorB;
  const int lane = static_cast<int>(threadIdx.x) % kWarpgroupThreads;
  const int slots = KeyWidth / 2;
#pragma unroll 1
  for (int index = 0; index < slots; ++index) {
    const int row = SlotRow(lane, index);
    const int column = SlotColumn(lane, index);
    float sum = 0.0f;
#pragma unroll 1
    for (int step = 0; step < 16; ++step) {
      sum += detail::OperandElement(query, row, step) *
             detail::OperandElement(key, column, step);
    }
    d[index] = accumulate ? d[index] + sum : sum;
  }
}

template <int KeyWidth, Major kMajorA = Major::kK, Major kMajorB = Major::kK>
inline void ScoreAtomFirst(MatrixDescriptor query, MatrixDescriptor key,
                           float* d) {
  ScoreAtom<KeyWidth, kMajorA, kMajorB>(query, key, d, false);
}

template <Major kMajorB = Major::kK>
inline void ValueAtom(const std::uint32_t (&a)[4], MatrixDescriptor value,
                      float* d) {
  value.major = kMajorB;
  const int lane = static_cast<int>(threadIdx.x) % kWarpgroupThreads;
  const detail::QuadOperand quad = detail::GatherQuad(a, lane);
#pragma unroll 1
  for (int index = 0; index < 64; ++index) {
    const float* probability = quad.element[(index / 2) % 2];
    const int column = SlotColumn(lane, index);
    float sum = 0.0f;
#pragma unroll 1
    for (int step = 0; step < 16; ++step) {
      sum += probability[step] * detail::OperandElement(value, column, step);
    }
    d[index] += sum;
  }
}

// --- The instruction's boundaries -------------------------------------------
//
// The emulation is synchronous, so a fence, a commit, and a wait have nothing
// to order and nothing to release. They stay as calls, because a kernel body is
// one text for both arms.

inline void Fence() {}
template <int Count>
inline void FenceAccumulator(float* /*d*/) {}
template <int Count>
inline void FencePacked(std::uint32_t* /*a*/) {}
inline void Commit() {}
template <int Pending>
inline void Wait() {}
inline void FenceAsyncShared() {}
template <int Count>
inline void RegistersGive() {}
template <int Count>
inline void RegistersTake() {}

// --- The handoff ------------------------------------------------------------

inline std::uint32_t SharedWord(const void* address) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(address));
}

inline void BarrierInit(std::uint64_t* barrier, int arrivals) {
  ::nanochat::emu::MbarrierInit(barrier, arrivals);
}

// The arm states both the arrival and the bytes the copy will land, which is
// what `mbarrier.arrive.expect_tx` does in one instruction.
inline void BarrierExpectTx(std::uint64_t* barrier, int bytes) {
  ::nanochat::emu::MbarrierExpectBytes(barrier, bytes);
  ::nanochat::emu::MbarrierArriveAt(barrier);
}

inline void BarrierArrive(std::uint64_t* barrier) {
  ::nanochat::emu::MbarrierArriveAt(barrier);
}

// The copies this thread issued are complete at the point they were issued, so
// the arrival the device defers is the arrival the emulation makes now.
inline void BarrierArriveOnCopies(std::uint64_t* barrier) {
  ::nanochat::emu::MbarrierArriveAt(barrier);
}

inline void BarrierWait(std::uint64_t* barrier, int phase) {
  ::nanochat::emu::MbarrierWaitParity(barrier, phase);
}

template <int Count>
inline void NamedBarrier(int id) {
  ::nanochat::emu::NamedBarrierSync(id, Count);
}

// --- The tiled copy ---------------------------------------------------------

namespace detail {

//: The byte offset of one element of a box inside the shared destination. The
//: box lands in the map's axis order with the innermost axis fastest, so the
//: offset is the mixed-radix index of the element times its size.
//:
//: A swizzled box is a table of hundred-and-twenty-eight-byte rows whatever its
//: rank: the innermost axis fills one row, the remaining axes number the rows
//: in their own mixed radix, and the swizzle permutes the sixteen-byte chunk
//: index of a row against the row's index inside a kilobyte frame. The map's
//: rank only numbers the rows here, which is why a rank-two panel and a
//: rank-four box of the same row count land identically. The device reads one
//: form for every rank, so the engine does too, and an innermost box wider than
//: the swizzle is refused where the map is encoded.
inline std::size_t BoxOffset(const CudaSimTensorMapFields& fields,
                             const int* index, std::size_t element_bytes) {
  if (fields.swizzle == CU_TENSOR_MAP_SWIZZLE_128B) {
    std::size_t row = 0;
    std::size_t extent = 1;
    for (unsigned int axis = 1; axis < fields.rank; ++axis) {
      row += extent * static_cast<std::size_t>(index[axis]);
      extent *= fields.box[axis];
    }
    const std::uint32_t unswizzled = static_cast<std::uint32_t>(
        (row / 8) * 1024 + (row % 8) * 128 +
        static_cast<std::size_t>(index[0]) * element_bytes);
    return Swizzle128(unswizzled);
  }
  std::size_t linear = 0;
  std::size_t extent = 1;
  for (unsigned int axis = 0; axis < fields.rank; ++axis) {
    linear += extent * static_cast<std::size_t>(index[axis]);
    extent *= fields.box[axis];
  }
  return linear * element_bytes;
}

}  // namespace detail

template <int Rank>
inline void TmaLoad(void* destination, const CUtensorMap& map,
                    const int* coordinates, std::uint64_t* barrier) {
  static_assert(Rank >= 2 && Rank <= 5, "a tiled copy is rank two to five");
  const CudaSimTensorMapFields& fields = ::nanochat::emu::TensorMapFields(map);
  if (static_cast<int>(fields.rank) != Rank) {
    std::fprintf(stderr, "emu: a tiled copy of rank %d read a map of rank %u\n",
                 Rank, fields.rank);
    std::abort();
  }
  const std::size_t element_bytes =
      ::nanochat::emu::TensorMapElementBytes(fields.data_type);
  std::size_t elements = 1;
  for (int axis = 0; axis < Rank; ++axis) elements *= fields.box[axis];
  const std::size_t bytes = elements * element_bytes;
  ::nanochat::emu::RegisterSharedRegion(destination, bytes);

  int index[kCudaSimTensorMapRank] = {};
  for (std::size_t i = 0; i < elements; ++i) {
    std::size_t rest = i;
    for (int axis = 0; axis < Rank; ++axis) {
      index[axis] = static_cast<int>(rest % fields.box[axis]);
      rest /= fields.box[axis];
    }
    // The source address, or a zero fill when the coordinate is past the
    // extent, which is what the engine's out-of-bounds rule states.
    bool inside = true;
    std::size_t source = 0;
    for (int axis = Rank - 1; axis >= 0; --axis) {
      const long long coordinate =
          static_cast<long long>(coordinates[axis]) + index[axis];
      if (coordinate < 0 ||
          coordinate >= static_cast<long long>(fields.dimension[axis])) {
        inside = false;
        break;
      }
      if (axis == 0) {
        source += static_cast<std::size_t>(coordinate) * element_bytes;
      } else {
        source += static_cast<std::size_t>(coordinate) * fields.stride[axis];
      }
    }
    char* target = static_cast<char*>(destination) +
                   static_cast<std::ptrdiff_t>(
                       detail::BoxOffset(fields, index, element_bytes));
    if (inside) {
      std::memcpy(target, static_cast<const char*>(fields.base) + source,
                  element_bytes);
    } else {
      std::memset(target, 0, element_bytes);
    }
  }
  if (barrier != nullptr) {
    ::nanochat::emu::MbarrierCopiedBytes(barrier, static_cast<int>(bytes));
  }
}

// --- The bulk store ---------------------------------------------------------

//: One tiled store from shared memory to the global tensor. The box is the
//: map's own, so the shared source is the box in the map's axis order, and a
//: write past the tensor's extent writes nothing.
//:
//: The emulation reads the shared source directly: the block's window is a host
//: array here, so the address a device would convert is the address it reads.
template <int Rank>
inline void TmaStore(const CUtensorMap& map, const int* coordinates,
                     const void* source) {
  static_assert(Rank >= 2 && Rank <= 5, "a tiled copy is rank two to five");
  const CudaSimTensorMapFields& fields = ::nanochat::emu::TensorMapFields(map);
  if (static_cast<int>(fields.rank) != Rank) {
    std::fprintf(stderr,
                 "emu: a tiled store of rank %d read a map of rank %u\n", Rank,
                 fields.rank);
    std::abort();
  }
  const std::size_t element_bytes =
      ::nanochat::emu::TensorMapElementBytes(fields.data_type);
  std::size_t elements = 1;
  for (int axis = 0; axis < Rank; ++axis) elements *= fields.box[axis];
  int index[kCudaSimTensorMapRank] = {};
  for (std::size_t i = 0; i < elements; ++i) {
    std::size_t rest = i;
    for (int axis = 0; axis < Rank; ++axis) {
      index[axis] = static_cast<int>(rest % fields.box[axis]);
      rest /= fields.box[axis];
    }
    // A write outside the tensor writes nothing, which is the engine's rule.
    bool inside = true;
    std::size_t target = 0;
    for (int axis = Rank - 1; axis >= 0; --axis) {
      const long long coordinate =
          static_cast<long long>(coordinates[axis]) + index[axis];
      if (coordinate < 0 ||
          coordinate >= static_cast<long long>(fields.dimension[axis])) {
        inside = false;
        break;
      }
      if (axis == 0) {
        target += static_cast<std::size_t>(coordinate) * element_bytes;
      } else {
        target += static_cast<std::size_t>(coordinate) * fields.stride[axis];
      }
    }
    if (!inside) continue;
    const char* from = static_cast<const char*>(source) +
                       static_cast<std::ptrdiff_t>(
                           detail::BoxOffset(fields, index, element_bytes));
    std::memcpy(
        const_cast<char*>(static_cast<const char*>(fields.base)) + target, from,
        element_bytes);
  }
}

// The store's group is complete at the point of issue, as every asynchronous
// step of this arm is.
inline void TmaStoreCommit() {}
template <int Pending>
inline void TmaStoreWait() {}

#endif  // NANOCHAT_TOOLS_CUDA_SIM_EMU_HOPPER_OPS_HOST_H_
