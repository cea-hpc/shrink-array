/*
 * Copyright 2026-2027 CEA (www.cea.fr)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

/**
 * @file backend.h
 * @brief The GPU runtime behind chunk/device/: CUDA or HIP, chosen by the compiler, and the
 *        few host calls the device containers make (allocate, free, set, copy, wait), which
 *        throw std::runtime_error on failure.
 *
 * @details Stage 1, experimental (see chunk_desc.h). Only a CUDA or HIP translation unit
 *          includes it: nvcc or clang -x cuda (NVIDIA, warps of 32), hipcc or clang -x hip
 *          (AMD, wavefronts of 64). CHUNK_DEVICE_HIP is defined for the latter.
 */

#if !defined(__CUDACC__) && !defined(__HIP__)
    #error "chunk/device/backend.h: a CUDA or HIP translation unit only"
#endif

#include <cstddef>   // std::size_t
#include <stdexcept> // std::runtime_error
#include <string>    // std::string
#include <utility>   // std::exchange, std::move, std::swap
#include <vector>    // std::vector (VmRange)

#if defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
    #define CHUNK_DEVICE_HIP 1
    #include <hip/hip_runtime.h> // hipMalloc, hipMemcpy, ...
#else
    #include <cuda.h>         // CUresult, CUmemAllocationProp, ... (types only: VmRange)
    #include <cuda_runtime.h> // cudaMalloc, cudaMemcpy, ...
#endif

namespace shrink_array::device
{

#if defined(CHUNK_DEVICE_HIP)
/// Threads per warp (wavefront).
inline constexpr int warp_size = 64;
using Error                    = hipError_t;
#else
/// Threads per warp.
inline constexpr int warp_size = 32;
using Error                    = cudaError_t;
#endif

/// @brief Throws std::runtime_error naming @p what if @p e is not success.
inline void check(Error e, const char* what);

/// @brief @p n objects of @p T in device memory (uninitialised); nullptr for n == 0.
template <typename T>
[[nodiscard]] T* allocate(std::size_t n);

/// @brief Frees what allocate() returned (nullptr: nothing); never throws.
inline void release(void* p) noexcept;

/**
 * @brief Where an array's descriptors and buffers live (docs/gpu_design.md 11, stage 6).
 * @details device: device memory, read and written by kernels only (the host goes through
 *          copies: to_host(), image()). shared: managed memory (cudaMallocManaged,
 *          hipMallocManaged), which the host also reads and writes, between phases -- coherent
 *          and without migration cost on the machines this mode is for (GH200 through
 *          NVLink-C2C, MI300A's unified HBM); elsewhere it works, its pages migrating. On a
 *          discrete AMD GPU (MI250) that migration does not scale: the host threads' page
 *          faults are served one at a time (svm_migrate_to_ram), and 1 GiB under 64 host threads
 *          did not finish in 10 minutes -- use device there. Keeping the pages in host memory
 *          instead (preferred location the host, accessed by the GPU) failed
 *          device_hybrid_validation, cause not found (docs/gpu_journal.md, "The MI250's device
 *          check").
 */
enum class Memory
{
    device,
    shared
};

/// @brief Whether the host reaches the current device's managed memory without migrating it
///        (DirectManagedMemAccessFromHost: the GH200 through NVLink-C2C).
[[nodiscard]] inline bool host_direct_managed_access() noexcept;

/// @brief Whether the host may touch managed memory while the device works on some
///        (ConcurrentManagedAccess). Without it -- WSL, Windows, the older GPUs -- a memset or a
///        copy of ANY managed block makes every managed page fault (SIGSEGV) on the host until
///        the device is idle. false when the driver does not say.
[[nodiscard]] inline bool concurrent_managed_access() noexcept;

/// @brief @p n objects of @p T in @p where memory (uninitialised); nullptr for n == 0. release()
///        frees both.
template <typename T>
[[nodiscard]] T* allocate(std::size_t n, Memory where);

/// @brief Sets @p n objects of @p T at @p p to zero bytes.
template <typename T>
void zero(T* p, std::size_t n);

/// @brief Copies @p n objects of @p T between host and device (either direction).
template <typename T>
void copy(T* dst, const T* src, std::size_t n);

/// @brief Waits for every kernel launched so far; reports a launch or execution error.
inline void synchronize();

/// @brief @p n objects of @p T in pinned host memory (uninitialised), that kernels write
///        directly (unified addressing); nullptr for n == 0.
template <typename T>
[[nodiscard]] T* allocate_pinned(std::size_t n);

/// @brief Frees what allocate_pinned() returned (nullptr: nothing); never throws.
inline void release_pinned(void* p) noexcept;

/**
 * @brief Owns what allocate() (@p Pinned false) or allocate_pinned() (@p Pinned true) returned,
 *        and gives it back when destroyed: an exception thrown between an allocation and its
 *        release, in a constructor or a growth, leaks nothing.
 * @details Movable, not copyable. get() is the pointer kernels and views take; the owner keeps
 *          it. A replacement is a move assignment from a new owner, allocated first: if that
 *          allocation throws, the old block is still there, still owned. An empty owner holds
 *          nullptr, which allocate(0) also gives.
 */
template <typename T, bool Pinned = false>
class Buffer
{
  public:
    Buffer() noexcept = default;
    /// @brief @p n objects of @p T (allocate(n), or allocate_pinned(n)).
    explicit Buffer(std::size_t n) : p_(Pinned ? allocate_pinned<T>(n) : allocate<T>(n)) {}
    /// @brief @p n objects of @p T in @p where memory (allocate(n, where)).
    Buffer(std::size_t n, Memory where)
        requires(!Pinned)
        : p_(allocate<T>(n, where))
    {
    }
    Buffer(const Buffer&)            = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& o) noexcept : p_(std::exchange(o.p_, nullptr)) {}
    Buffer& operator=(Buffer&& o) noexcept
    {
        Buffer(std::move(o)).swap(*this); // the old block released by the temporary
        return *this;
    }
    ~Buffer()
    {
        give_back(p_);
    }
    [[nodiscard]] T* get() const noexcept
    {
        return p_;
    }
    /// @brief The block given back now; the owner empty.
    void reset() noexcept
    {
        give_back(std::exchange(p_, nullptr));
    }
    void swap(Buffer& o) noexcept
    {
        std::swap(p_, o.p_);
    }

  private:
    static void give_back(T* p) noexcept
    {
        Pinned ? release_pinned(p) : release(p);
    }

    T* p_ = nullptr;
};

/// @brief Device (or managed) memory, owned: Buffer over allocate() / release().
template <typename T>
using DeviceBuffer = Buffer<T, false>;

/// @brief Pinned host memory, owned: Buffer over allocate_pinned() / release_pinned().
template <typename T>
using PinnedBuffer = Buffer<T, true>;

/**
 * @brief A range of device virtual addresses reserved once and backed by physical memory piece
 *        by piece, at its end: what is mapped never moves (DeviceArena's one arena that grows in
 *        place).
 * @details The virtual memory management API: cuMemAddressReserve, cuMemCreate, cuMemMap,
 *          cuMemSetAccess under CUDA, their hip equivalents under HIP. Under CUDA these are
 *          driver functions, reached through cudaGetDriverEntryPoint: no libcuda to link, the
 *          consumer keeps linking the runtime alone. Each map_to() maps one piece, a multiple
 *          of granule() bytes; unmap_to() gives the newest pieces back whole (a mapping is
 *          unmapped as it was made). Device memory of the current device, read and written by
 *          its kernels only; the host goes through copies, as with allocate().
 */
class VmRange
{
  public:
    /// @brief The mapping granule of the current device (2 MiB on the GH200, the MI300A, the
    ///        A100 and the MI250), 0 when the API is missing or the device lacks it. Never throws.
    [[nodiscard]] static std::size_t granularity() noexcept;

    /// @brief No range: base() nullptr.
    VmRange() noexcept = default;

    /// @brief Reserves @p bytes of addresses, rounded up to granule(), on the current device;
    ///        nothing mapped. Throws std::runtime_error where granularity() is 0 or on failure.
    explicit VmRange(std::size_t bytes);

    ~VmRange()
    {
        reset();
    }
    VmRange(const VmRange&)            = delete;
    VmRange& operator=(const VmRange&) = delete;
    VmRange(VmRange&& o) noexcept
        : base_(std::exchange(o.base_, nullptr))
        , reserved_(std::exchange(o.reserved_, 0))
        , mapped_(std::exchange(o.mapped_, 0))
        , granule_(std::exchange(o.granule_, 0))
        , device_(o.device_)
        , handles_(std::move(o.handles_))
        , begins_(std::move(o.begins_))
    {
        o.handles_.clear();
        o.begins_.clear();
    }
    VmRange& operator=(VmRange&& o) noexcept
    {
        if (this != &o)
        {
            reset();
            base_     = std::exchange(o.base_, nullptr);
            reserved_ = std::exchange(o.reserved_, 0);
            mapped_   = std::exchange(o.mapped_, 0);
            granule_  = std::exchange(o.granule_, 0);
            device_   = o.device_;
            handles_  = std::move(o.handles_);
            begins_   = std::move(o.begins_);
            o.handles_.clear();
            o.begins_.clear();
        }
        return *this;
    }

    /// @brief The first address; nullptr for no range.
    [[nodiscard]] void* base() const noexcept
    {
        return base_;
    }

    /// @brief Bytes of addresses reserved (a multiple of granule()).
    [[nodiscard]] std::size_t reserved() const noexcept
    {
        return reserved_;
    }

    /// @brief Bytes mapped from base(): [base(), base() + mapped()) is usable memory.
    [[nodiscard]] std::size_t mapped() const noexcept
    {
        return mapped_;
    }

    /// @brief The granule this range maps by.
    [[nodiscard]] std::size_t granule() const noexcept
    {
        return granule_;
    }

    /// @brief Pieces mapped so far; piece_begin(i): the byte offset where piece i starts (the
    ///        next one's begin, or mapped(), where it ends).
    [[nodiscard]] std::size_t pieces() const noexcept
    {
        return begins_.size();
    }
    [[nodiscard]] std::size_t piece_begin(std::size_t i) const noexcept
    {
        return begins_[i];
    }

    /// @brief Maps [mapped(), @p bytes rounded up to granule()) as one new piece; nothing if
    ///        that much is mapped already. Throws std::runtime_error past reserved() or when
    ///        the device has no memory left; nothing changes then.
    void map_to(std::size_t bytes);

    /// @brief Waits for the device, then unmaps and frees the newest pieces while they start at
    ///        or past @p bytes. Returns mapped(). Never throws.
    std::size_t unmap_to(std::size_t bytes) noexcept;

  private:
    void reset() noexcept; ///< every piece unmapped, the addresses freed

    void*                           base_     = nullptr;
    std::size_t                     reserved_ = 0;
    std::size_t                     mapped_   = 0;
    std::size_t                     granule_  = 0;
    int                             device_   = 0;
    std::vector<unsigned long long> handles_; ///< a physical allocation per piece, as opaque words
    std::vector<std::size_t>        begins_;  ///< where each piece starts
};

// ---------------------------------------------------------------------------

inline void check(Error e, const char* what)
{
#if defined(CHUNK_DEVICE_HIP)
    if (e != hipSuccess)
    {
        throw std::runtime_error(std::string("shrink_array::device: ") + what + ": " + hipGetErrorString(e));
    }
#else
    if (e != cudaSuccess)
    {
        throw std::runtime_error(std::string("shrink_array::device: ") + what + ": " + cudaGetErrorString(e));
    }
#endif
}

#if defined(CHUNK_DEVICE_ALLOC_HOOK)
/**
 * @brief Test hook (device_resize_validation, built with CHUNK_DEVICE_ALLOC_HOOK; no other
 *        build has it): allocate() and allocate_pinned() counted, the one numbered fail_at
 *        made to throw as a failed cudaMalloc would, and the blocks not given back counted
 *        in live (a block given back twice brings it below its start).
 */
struct AllocHook
{
    long long count   = 0;  ///< allocations asked for (n > 0)
    long long fail_at = -1; ///< the count that throws; -1: none
    long long live    = 0;  ///< blocks allocated and not yet given back
};

inline AllocHook& alloc_hook() noexcept
{
    static AllocHook h;
    return h;
}

/// @brief Before an allocation of n > 0: throws if it is the one to fail.
inline void alloc_hook_take()
{
    AllocHook& h = alloc_hook();
    if (h.count++ == h.fail_at)
    {
        throw std::runtime_error("shrink_array::device: allocation failure (test hook)");
    }
}
    #define CHUNK_ALLOC_HOOK_TAKE() alloc_hook_take()
    #define CHUNK_ALLOC_HOOK_LIVE(d) (alloc_hook().live += (d))
#else
    #define CHUNK_ALLOC_HOOK_TAKE() (void)0
    #define CHUNK_ALLOC_HOOK_LIVE(d) (void)0
#endif

template <typename T>
[[nodiscard]] T* allocate(std::size_t n)
{
    void* p = nullptr;
    if (n == 0)
    {
        return nullptr;
    }
    CHUNK_ALLOC_HOOK_TAKE();
#if defined(CHUNK_DEVICE_HIP)
    check(hipMalloc(&p, n * sizeof(T)), "hipMalloc");
#else
    check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
#endif
    CHUNK_ALLOC_HOOK_LIVE(1);
    return static_cast<T*>(p);
}

inline bool host_direct_managed_access() noexcept
{
    int dev    = 0;
    int direct = 0;
#if defined(CHUNK_DEVICE_HIP)
    (void)hipGetDevice(&dev);
    (void)hipDeviceGetAttribute(&direct, hipDeviceAttributeDirectManagedMemAccessFromHost, dev);
    (void)hipGetLastError();
#else
    (void)cudaGetDevice(&dev);
    (void)cudaDeviceGetAttribute(&direct, cudaDevAttrDirectManagedMemAccessFromHost, dev);
    (void)cudaGetLastError();
#endif
    return direct != 0;
}

inline bool concurrent_managed_access() noexcept
{
    int dev        = 0;
    int concurrent = 0;
#if defined(CHUNK_DEVICE_HIP)
    (void)hipGetDevice(&dev);
    (void)hipDeviceGetAttribute(&concurrent, hipDeviceAttributeConcurrentManagedAccess, dev);
    (void)hipGetLastError();
#else
    (void)cudaGetDevice(&dev);
    (void)cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess, dev);
    (void)cudaGetLastError();
#endif
    return concurrent != 0;
}

template <typename T>
[[nodiscard]] T* allocate(std::size_t n, Memory where)
{
    if (where == Memory::device)
    {
        return allocate<T>(n);
    }
    void* p = nullptr;
    if (n == 0)
    {
        return nullptr;
    }
    // Where the host reaches managed memory without migrating it (DirectManagedMemAccessFromHost:
    // the GH200 through NVLink-C2C), the pages stay in the GPU's memory and the host maps them:
    // it reads and writes HBM in place, instead of each page migrating to it and the GPU faulting
    // it back at its next kernel (device_hybrid_bench, GH200: the GPU read of a shared array 640x
    // the device one's without these hints). Elsewhere (PCIe) the host would read GPU memory
    // across the bus: the driver's default, migration, is kept. Hints only: no failure.
    const std::size_t bytes = n * sizeof(T);
    CHUNK_ALLOC_HOOK_TAKE();
#if defined(CHUNK_DEVICE_HIP)
    check(hipMallocManaged(&p, bytes), "hipMallocManaged");
    int dev = 0;
    (void)hipGetDevice(&dev);
    if (host_direct_managed_access())
    {
        (void)hipMemAdvise(p, bytes, hipMemAdviseSetPreferredLocation, dev);
        (void)hipMemAdvise(p, bytes, hipMemAdviseSetAccessedBy, hipCpuDeviceId);
    }
    (void)hipGetLastError();
#else
    check(cudaMallocManaged(&p, bytes), "cudaMallocManaged");
    int dev = 0;
    (void)cudaGetDevice(&dev);
    if (host_direct_managed_access())
    {
    #if CUDART_VERSION >= 13000
        cudaMemLocation gpu{};
        gpu.type = cudaMemLocationTypeDevice;
        gpu.id   = dev;
        cudaMemLocation host{};
        host.type = cudaMemLocationTypeHost;
        (void)cudaMemAdvise(p, bytes, cudaMemAdviseSetPreferredLocation, gpu);
        (void)cudaMemAdvise(p, bytes, cudaMemAdviseSetAccessedBy, host);
    #else
        (void)cudaMemAdvise(p, bytes, cudaMemAdviseSetPreferredLocation, dev);
        (void)cudaMemAdvise(p, bytes, cudaMemAdviseSetAccessedBy, cudaCpuDeviceId);
    #endif
    }
    (void)cudaGetLastError();
#endif
    CHUNK_ALLOC_HOOK_LIVE(1);
    return static_cast<T*>(p);
}

inline void release(void* p) noexcept
{
    if (p == nullptr)
    {
        return; // no call: a destructor gives back members it never allocated (pattern's, the lost list's)
    }
    CHUNK_ALLOC_HOOK_LIVE(-1);
#if defined(CHUNK_DEVICE_HIP)
    (void)hipFree(p);
#else
    (void)cudaFree(p);
#endif
}

template <typename T>
void zero(T* p, std::size_t n)
{
    if (n == 0)
    {
        return; // allocate(0) gave nullptr
    }
#if defined(CHUNK_DEVICE_HIP)
    check(hipMemset(p, 0, n * sizeof(T)), "hipMemset");
#else
    check(cudaMemset(p, 0, n * sizeof(T)), "cudaMemset");
#endif
}

template <typename T>
void copy(T* dst, const T* src, std::size_t n)
{
#if defined(CHUNK_DEVICE_HIP)
    check(hipMemcpy(dst, src, n * sizeof(T), hipMemcpyDefault), "hipMemcpy");
#else
    check(cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyDefault), "cudaMemcpy");
#endif
}

template <typename T>
[[nodiscard]] T* allocate_pinned(std::size_t n)
{
    void* p = nullptr;
    if (n == 0)
    {
        return nullptr;
    }
    CHUNK_ALLOC_HOOK_TAKE();
#if defined(CHUNK_DEVICE_HIP)
    check(hipHostMalloc(&p, n * sizeof(T), hipHostMallocDefault), "hipHostMalloc");
#else
    check(cudaMallocHost(&p, n * sizeof(T)), "cudaMallocHost");
#endif
    CHUNK_ALLOC_HOOK_LIVE(1);
    return static_cast<T*>(p);
}

inline void release_pinned(void* p) noexcept
{
    if (p == nullptr)
    {
        return;
    }
    CHUNK_ALLOC_HOOK_LIVE(-1);
#if defined(CHUNK_DEVICE_HIP)
    (void)hipHostFree(p);
#else
    (void)cudaFreeHost(p);
#endif
}

namespace vm_detail
{

#if !defined(CHUNK_DEVICE_HIP)
/// @brief The driver's virtual memory functions, through cudaGetDriverEntryPoint (no libcuda to
///        link); ok false when one is missing.
struct Driver
{
    decltype(&::cuDeviceGet)                   device_get   = nullptr;
    decltype(&::cuDeviceGetAttribute)          attribute    = nullptr;
    decltype(&::cuMemGetAllocationGranularity) granularity  = nullptr;
    decltype(&::cuMemAddressReserve)           reserve      = nullptr;
    decltype(&::cuMemAddressFree)              address_free = nullptr;
    decltype(&::cuMemCreate)                   create       = nullptr;
    decltype(&::cuMemRelease)                  release      = nullptr;
    decltype(&::cuMemMap)                      map          = nullptr;
    decltype(&::cuMemUnmap)                    unmap        = nullptr;
    decltype(&::cuMemSetAccess)                set_access   = nullptr;
    bool                                       ok           = false;
};

template <typename F>
inline bool entry_point(const char* name, F& fn) noexcept
{
    void* p = nullptr;
    #if CUDART_VERSION >= 12050
    cudaDriverEntryPointQueryResult q{};
    const cudaError_t               e     = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
    const bool                      found = e == cudaSuccess && q == cudaDriverEntryPointSuccess;
    #elif CUDART_VERSION >= 12000
    cudaDriverEntryPointQueryResult q{};
    const cudaError_t               e     = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
    const bool                      found = e == cudaSuccess && q == cudaDriverEntryPointSuccess;
    #else
    const bool found = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault) == cudaSuccess;
    #endif
    (void)cudaGetLastError();
    fn = found ? reinterpret_cast<F>(p) : nullptr;
    return fn != nullptr;
}

inline const Driver& driver() noexcept
{
    static const Driver d = []
    {
        Driver r;
        r.ok = entry_point("cuDeviceGet", r.device_get) && entry_point("cuDeviceGetAttribute", r.attribute) &&
               entry_point("cuMemGetAllocationGranularity", r.granularity) &&
               entry_point("cuMemAddressReserve", r.reserve) && entry_point("cuMemAddressFree", r.address_free) &&
               entry_point("cuMemCreate", r.create) && entry_point("cuMemRelease", r.release) &&
               entry_point("cuMemMap", r.map) && entry_point("cuMemUnmap", r.unmap) &&
               entry_point("cuMemSetAccess", r.set_access);
        return r;
    }();
    return d;
}

inline CUmemAllocationProp props(int device) noexcept
{
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = device;
    return prop;
}

inline void cu_check(CUresult r, const char* what)
{
    if (r != CUDA_SUCCESS)
    {
        throw std::runtime_error(std::string("shrink_array::device: ") + what + " failed (CUresult " +
                                 std::to_string(static_cast<int>(r)) + ")");
    }
}
#else
inline hipMemAllocationProp props(int device) noexcept
{
    hipMemAllocationProp prop{};
    prop.type          = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id   = device;
    return prop;
}
#endif

/// @brief The granule of @p device, 0 where the API is missing or the device lacks it.
inline std::size_t granule(int device) noexcept
{
    std::size_t g = 0;
#if defined(CHUNK_DEVICE_HIP)
    int vmm = 0;
    if (hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, device) != hipSuccess ||
        vmm == 0)
    {
        (void)hipGetLastError();
        return 0;
    }
    hipMemAllocationProp prop = props(device);
    if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityRecommended) != hipSuccess)
    {
        g = 0;
    }
    (void)hipGetLastError();
#else
    const Driver& d = driver();
    CUdevice      dev{};
    int           vmm = 0;
    if (!d.ok || d.device_get(&dev, device) != CUDA_SUCCESS ||
        d.attribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS || vmm == 0)
    {
        return 0;
    }
    CUmemAllocationProp prop = props(device);
    if (d.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS)
    {
        g = 0;
    }
#endif
    return g;
}

} // namespace vm_detail

inline std::size_t VmRange::granularity() noexcept
{
    int dev = 0;
#if defined(CHUNK_DEVICE_HIP)
    if (hipGetDevice(&dev) != hipSuccess || hipFree(nullptr) != hipSuccess) // the runtime up
    {
        (void)hipGetLastError();
        return 0;
    }
#else
    if (cudaGetDevice(&dev) != cudaSuccess || cudaFree(nullptr) != cudaSuccess) // the primary context up
    {
        (void)cudaGetLastError();
        return 0;
    }
#endif
    return vm_detail::granule(dev);
}

inline VmRange::VmRange(std::size_t bytes)
{
#if defined(CHUNK_DEVICE_HIP)
    check(hipGetDevice(&device_), "hipGetDevice");
#else
    check(cudaGetDevice(&device_), "cudaGetDevice");
#endif
    granule_ = granularity();
    if (granule_ == 0)
    {
        throw std::runtime_error("shrink_array::device::VmRange: no virtual memory management on this device");
    }
    const std::size_t want = (bytes > 0 ? bytes : 1) + granule_ - 1;
    reserved_              = want / granule_ * granule_;
#if defined(CHUNK_DEVICE_HIP)
    void* p = nullptr;
    check(hipMemAddressReserve(&p, reserved_, granule_, nullptr, 0), "hipMemAddressReserve");
    base_ = p;
#else
    CUdeviceptr p{};
    vm_detail::cu_check(vm_detail::driver().reserve(&p, reserved_, granule_, 0, 0), "cuMemAddressReserve");
    base_ = reinterpret_cast<void*>(p);
#endif
}

inline void VmRange::map_to(std::size_t bytes)
{
    if (base_ == nullptr)
    {
        throw std::runtime_error("shrink_array::device::VmRange::map_to: no range");
    }
    const std::size_t want = (bytes + granule_ - 1) / granule_ * granule_;
    if (want <= mapped_)
    {
        return;
    }
    if (want > reserved_)
    {
        throw std::runtime_error("shrink_array::device::VmRange::map_to: past the reservation");
    }
    const std::size_t len = want - mapped_;
    char* const       at  = static_cast<char*>(base_) + mapped_;
    begins_.reserve(begins_.size() + 1); // no throw after the memory is made
    handles_.reserve(handles_.size() + 1);
#if defined(CHUNK_DEVICE_HIP)
    hipMemAllocationProp            prop = vm_detail::props(device_);
    hipMemGenericAllocationHandle_t h{};
    check(hipMemCreate(&h, len, &prop, 0), "hipMemCreate");
    hipMemAccessDesc acc{};
    acc.location = prop.location;
    acc.flags    = hipMemAccessFlagsProtReadWrite;
    hipError_t e = hipMemMap(at, len, 0, h, 0);
    if (e == hipSuccess)
    {
        e = hipMemSetAccess(at, len, &acc, 1);
        if (e != hipSuccess)
        {
            (void)hipMemUnmap(at, len);
        }
    }
    if (e != hipSuccess)
    {
        (void)hipMemRelease(h);
        check(e, "hipMemMap");
    }
    handles_.push_back(reinterpret_cast<unsigned long long>(h));
#else
    const vm_detail::Driver&     d    = vm_detail::driver();
    CUmemAllocationProp          prop = vm_detail::props(device_);
    CUmemGenericAllocationHandle h{};
    vm_detail::cu_check(d.create(&h, len, &prop, 0), "cuMemCreate");
    CUmemAccessDesc acc{};
    acc.location   = prop.location;
    acc.flags      = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    const auto ptr = reinterpret_cast<CUdeviceptr>(at);
    CUresult   r   = d.map(ptr, len, 0, h, 0);
    if (r == CUDA_SUCCESS)
    {
        r = d.set_access(ptr, len, &acc, 1);
        if (r != CUDA_SUCCESS)
        {
            (void)d.unmap(ptr, len);
        }
    }
    if (r != CUDA_SUCCESS)
    {
        (void)d.release(h);
        vm_detail::cu_check(r, "cuMemMap");
    }
    handles_.push_back(static_cast<unsigned long long>(h));
#endif
    begins_.push_back(mapped_);
    mapped_ = want;
}

inline std::size_t VmRange::unmap_to(std::size_t bytes) noexcept
{
    if (begins_.empty() || begins_.back() < bytes)
    {
        return mapped_;
    }
#if defined(CHUNK_DEVICE_HIP)
    (void)hipDeviceSynchronize(); // no kernel still on the pieces
#else
    (void)cudaDeviceSynchronize();
#endif
    while (!begins_.empty() && begins_.back() >= bytes)
    {
        char* const       at  = static_cast<char*>(base_) + begins_.back();
        const std::size_t len = mapped_ - begins_.back();
#if defined(CHUNK_DEVICE_HIP)
        (void)hipMemUnmap(at, len);
        (void)hipMemRelease(reinterpret_cast<hipMemGenericAllocationHandle_t>(handles_.back()));
#else
        const vm_detail::Driver& d = vm_detail::driver();
        (void)d.unmap(reinterpret_cast<CUdeviceptr>(at), len);
        (void)d.release(static_cast<CUmemGenericAllocationHandle>(handles_.back()));
#endif
        mapped_ = begins_.back();
        begins_.pop_back();
        handles_.pop_back();
    }
#if defined(CHUNK_DEVICE_HIP)
    (void)hipGetLastError();
#else
    (void)cudaGetLastError();
#endif
    return mapped_;
}

inline void VmRange::reset() noexcept
{
    if (base_ == nullptr)
    {
        return;
    }
    (void)unmap_to(0);
#if defined(CHUNK_DEVICE_HIP)
    (void)hipMemAddressFree(base_, reserved_);
    (void)hipGetLastError();
#else
    (void)vm_detail::driver().address_free(reinterpret_cast<CUdeviceptr>(base_), reserved_);
#endif
    base_     = nullptr;
    reserved_ = 0;
    mapped_   = 0;
}

inline void synchronize()
{
#if defined(CHUNK_DEVICE_HIP)
    check(hipGetLastError(), "kernel launch");
    check(hipDeviceSynchronize(), "hipDeviceSynchronize");
#else
    check(cudaGetLastError(), "kernel launch");
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
#endif
}

} // namespace shrink_array::device
