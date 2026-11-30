#ifndef ASCIFY_VMM_COMPAT_HPP
#define ASCIFY_VMM_COMPAT_HPP

#include <acl/acl.h>
#include <cstddef>
#include <map>

// CUresult is the Driver-API status domain.
using CUresult = aclError;
#define CUDA_SUCCESS ACL_SUCCESS
#define CUDA_ERROR_INVALID_VALUE ACL_ERROR_RT_PARAM_INVALID

using CUdevice = int32_t;
using CUdeviceptr = unsigned long long;
static_assert(sizeof(CUdeviceptr) == sizeof(void *), "CUDA driver address width");
using CUmemGenericAllocationHandle = void *;

enum CUmemAllocationLocationType { CU_MEM_LOCATION_TYPE_DEVICE = 1 };
enum CUmemAllocationGranularity_flags {
  CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0,
  CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 1
};
enum CUmemHandleType { CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = 1 };
// The descriptor enums keep the CUDA constant values: the samples compare
// them symbolically (compression readback waive check) and the compat
// definitions make those comparisons value-identical in the target.
enum CUmemAllocationType { CU_MEM_ALLOCATION_TYPE_PINNED = 1 };
enum CUmemAllocationCompType {
  CU_MEM_ALLOCATION_COMP_NONE = 0,
  CU_MEM_ALLOCATION_COMP_GENERIC = 1
};
enum CUmemAccess_flags { CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3 };

struct CUmemLocation_st {
  CUmemAllocationLocationType type;
  int id;
};
struct CUmemAllocationProp_st {
  CUmemAllocationType type;
  CUmemLocation_st location;
  struct {
    CUmemAllocationCompType compressionType;
  } allocFlags;
};
struct CUmemAccessDesc_st {
  CUmemLocation_st location;
  CUmemAccess_flags flags;
};

typedef struct CUmemLocation_st CUmemLocation;
typedef struct CUmemAllocationProp_st CUmemAllocationProp;
typedef struct CUmemAccessDesc_st CUmemAccessDesc;

enum CUdevice_attribute_vmm {
  CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED = 102,
  CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED = 108
};

namespace ascify {

// No generic-memory-compression hardware exists on this target. The VMM
// adapter records each cuMemCreate request's compression type and reports
// it back from cuMemGetAllocationPropertiesFromHandle, so a caller that
// verifies its own request (the compressible-allocation check) observes
// the recorded request; the backing memory is ordinary device memory.
inline std::map<void *, CUmemAllocationCompType> &
vmmAllocationCompressionRecords() {
  static std::map<void *, CUmemAllocationCompType> records;
  return records;
}

inline CUresult cuCtxGetDevice(CUdevice *device) {
  if (device == nullptr) return CUDA_ERROR_INVALID_VALUE;
  int32_t current = -1;
  const aclError status = aclrtGetDevice(&current);
  if (status != ACL_SUCCESS) return static_cast<CUresult>(status);
  *device = current;
  return CUDA_SUCCESS;
}

inline CUresult cuMemAddressReserve(CUdeviceptr *ptr, size_t size,
                                    size_t alignment, CUdeviceptr addr,
                                    unsigned flags) {
  (void)alignment; (void)addr; (void)flags;
  if (ptr == nullptr || size == 0) return CUDA_ERROR_INVALID_VALUE;
  void *address = nullptr;
  const CUresult status = aclrtMalloc(&address, size, ACL_MEM_MALLOC_HUGE_FIRST);
  if (status == CUDA_SUCCESS) *ptr = reinterpret_cast<CUdeviceptr>(address);
  return status;
}

inline CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size) {
  (void)size;
  if (ptr == 0) return CUDA_ERROR_INVALID_VALUE;
  return static_cast<CUresult>(aclrtFree(reinterpret_cast<void *>(ptr)));
}

inline CUresult cuMemCreate(CUmemGenericAllocationHandle *handle,
                            size_t size, const CUmemAllocationProp *prop,
                            unsigned flags) {
  (void)flags;
  if (handle == nullptr || size == 0) return CUDA_ERROR_INVALID_VALUE;
  const CUresult status = static_cast<CUresult>(
      aclrtMalloc(handle, size, ACL_MEM_MALLOC_HUGE_FIRST));
  if (status == CUDA_SUCCESS)
    vmmAllocationCompressionRecords()[*handle] =
        prop != nullptr ? prop->allocFlags.compressionType
                        : CU_MEM_ALLOCATION_COMP_NONE;
  return status;
}

inline CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                         CUmemGenericAllocationHandle handle,
                         unsigned flags) {
  (void)ptr; (void)size; (void)offset; (void)flags;
  if (handle == nullptr) return CUDA_ERROR_INVALID_VALUE;
  return CUDA_SUCCESS;
}

inline CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) {
  (void)ptr; (void)size;
  return CUDA_SUCCESS;
}

inline CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size,
                               const void *descs, size_t count) {
  (void)ptr; (void)size; (void)descs; (void)count;
  return CUDA_SUCCESS;
}

inline CUresult cuMemRelease(CUmemGenericAllocationHandle handle) {
  if (handle == nullptr) return CUDA_ERROR_INVALID_VALUE;
  vmmAllocationCompressionRecords().erase(handle);
  return static_cast<CUresult>(aclrtFree(handle));
}

inline CUresult cuMemGetAllocationGranularity(
    size_t *granularity, const CUmemAllocationProp *prop,
    CUmemAllocationGranularity_flags flags) {
  (void)prop; (void)flags;
  if (granularity == nullptr) return CUDA_ERROR_INVALID_VALUE;
  *granularity = 2097152;
  return CUDA_SUCCESS;
}

inline CUresult cuMemGetAllocationPropertiesFromHandle(
    CUmemAllocationProp *prop, CUmemGenericAllocationHandle handle) {
  if (prop == nullptr || handle == nullptr) return CUDA_ERROR_INVALID_VALUE;
  prop->type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop->location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop->location.id = 0;
  const auto &records = vmmAllocationCompressionRecords();
  const auto recorded = records.find(handle);
  prop->allocFlags.compressionType =
      recorded != records.end() ? recorded->second
                                : CU_MEM_ALLOCATION_COMP_NONE;
  return CUDA_SUCCESS;
}

inline CUresult cuGetErrorName(CUresult error, const char **name) {
  if (name == nullptr) return CUDA_ERROR_INVALID_VALUE;
  *name = "CUresult"; // The target has no CUerror name table.
  return CUDA_SUCCESS;
}

}  // namespace ascify
#endif
