// A small CUPTI activity collector, loaded with LD_PRELOAD for a Modal trace.
//
// Nsight Systems cannot convert GPU ticks on the current Modal driver, so this
// library enables the CUPTI activity records directly and writes one CSV per
// process. The caller merges the files into the trace reports the loop reads.
//
// Output rows, with the timestamp in nanoseconds from CUPTI:
//   K,start,end,corr,grid,block,registers,shared,stream,device,name
//   M,start,end,corr,bytes,copy_kind,name
//   S,start,end,corr,bytes
//   A,start,end,callback_id

#include <cupti.h>
#include <unistd.h>

#include <cxxabi.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

FILE* g_out = nullptr;
std::uint64_t g_kernels = 0;
std::uint64_t g_copies = 0;
std::uint64_t g_sets = 0;
std::uint64_t g_apis = 0;

const char* Demangle(const char* name, char** owned) {
  *owned = nullptr;
  if (name == nullptr || name[0] != '_' || name[1] != 'Z') {
    return name == nullptr ? "" : name;
  }
  int status = 0;
  char* demangled = abi::__cxa_demangle(name, nullptr, nullptr, &status);
  if (status == 0 && demangled != nullptr) {
    *owned = demangled;
    return demangled;
  }
  std::free(demangled);
  return name;
}

const char* CopyName(unsigned int kind) {
  switch (kind) {
    case CUPTI_ACTIVITY_MEMCPY_KIND_HTOD:
      return "Memcpy Host-to-Device";
    case CUPTI_ACTIVITY_MEMCPY_KIND_DTOH:
      return "Memcpy Device-to-Host";
    case CUPTI_ACTIVITY_MEMCPY_KIND_DTOD:
      return "Memcpy Device-to-Device";
    case CUPTI_ACTIVITY_MEMCPY_KIND_HTOH:
      return "Memcpy Host-to-Host";
    case CUPTI_ACTIVITY_MEMCPY_KIND_PTOP:
      return "Memcpy Peer-to-Peer";
    default:
      return "Memcpy";
  }
}

void CUPTIAPI BufferRequested(std::uint8_t** buffer, std::size_t* size,
                              std::size_t* max_records) {
  *size = 8u * 1024u * 1024u;
  *buffer = static_cast<std::uint8_t*>(std::malloc(*size));
  *max_records = 0;
}

void CUPTIAPI BufferCompleted(CUcontext context, std::uint32_t stream_id,
                              std::uint8_t* buffer, std::size_t size,
                              std::size_t valid_size) {
  (void)context;
  (void)stream_id;
  (void)size;
  CUpti_Activity* record = nullptr;
  CUptiResult status = CUPTI_SUCCESS;
  while ((status = cuptiActivityGetNextRecord(buffer, valid_size, &record)) ==
         CUPTI_SUCCESS) {
    if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
      auto* kernel = reinterpret_cast<CUpti_ActivityKernel9*>(record);
      ++g_kernels;
      char* owned = nullptr;
      const char* name = Demangle(kernel->name, &owned);
      if (g_out != nullptr) {
        const unsigned long long grid =
            static_cast<unsigned long long>(kernel->gridX) * kernel->gridY *
            kernel->gridZ;
        const unsigned long long block =
            static_cast<unsigned long long>(kernel->blockX) * kernel->blockY *
            kernel->blockZ;
        std::fprintf(
            g_out, "K,%llu,%llu,%u,%llu,%llu,%llu,%llu,%u,%u,%s\n",
            static_cast<unsigned long long>(kernel->start),
            static_cast<unsigned long long>(kernel->end), kernel->correlationId,
            grid, block,
            static_cast<unsigned long long>(kernel->registersPerThread),
            static_cast<unsigned long long>(kernel->sharedMemoryExecuted),
            kernel->streamId, kernel->deviceId, name);
      }
      std::free(owned);
    } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
      auto* copy = reinterpret_cast<CUpti_ActivityMemcpy5*>(record);
      ++g_copies;
      if (g_out != nullptr) {
        std::fprintf(g_out, "M,%llu,%llu,%u,%llu,%u,%s\n",
                     static_cast<unsigned long long>(copy->start),
                     static_cast<unsigned long long>(copy->end),
                     copy->correlationId,
                     static_cast<unsigned long long>(copy->bytes),
                     static_cast<unsigned>(copy->copyKind),
                     CopyName(static_cast<unsigned int>(copy->copyKind)));
      }
    } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
      auto* set = reinterpret_cast<CUpti_ActivityMemset*>(record);
      ++g_sets;
      if (g_out != nullptr) {
        std::fprintf(g_out, "S,%llu,%llu,%u,%llu\n",
                     static_cast<unsigned long long>(set->start),
                     static_cast<unsigned long long>(set->end),
                     set->correlationId,
                     static_cast<unsigned long long>(set->bytes));
      }
    } else if (record->kind == CUPTI_ACTIVITY_KIND_RUNTIME) {
      auto* api = reinterpret_cast<CUpti_ActivityAPI*>(record);
      ++g_apis;
      if (g_out != nullptr) {
        std::fprintf(g_out, "A,%llu,%llu,%u\n",
                     static_cast<unsigned long long>(api->start),
                     static_cast<unsigned long long>(api->end),
                     static_cast<unsigned>(api->cbid));
      }
    }
  }
  std::free(buffer);
}

__attribute__((constructor)) void Init() {
  const char* prefix = std::getenv("CUPTI_TRACE_OUT");
  if (prefix == nullptr || *prefix == '\0') return;
  char path[1024];
  std::snprintf(path, sizeof(path), "%s.%d.csv", prefix,
                static_cast<int>(getpid()));
  g_out = std::fopen(path, "w");
  cuptiActivityRegisterCallbacks(BufferRequested, BufferCompleted);
  cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
  cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY);
  cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET);
  cuptiActivityEnable(CUPTI_ACTIVITY_KIND_RUNTIME);
}

__attribute__((destructor)) void Fini() {
  if (g_out == nullptr) return;
  cuptiActivityFlushAll(1);
  std::fflush(g_out);
  std::fclose(g_out);
  g_out = nullptr;
  std::fprintf(stderr,
               "CUPTI_PRELOAD kernels=%llu copies=%llu sets=%llu apis=%llu\n",
               static_cast<unsigned long long>(g_kernels),
               static_cast<unsigned long long>(g_copies),
               static_cast<unsigned long long>(g_sets),
               static_cast<unsigned long long>(g_apis));
}

}  // namespace
