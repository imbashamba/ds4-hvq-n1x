// Windows ARM64, compile with cl /O2 /EHsc /I"%CUDA_PATH%\include" hvq_vmm_probe.cpp
// /link /LIBPATH:"%CUDA_PATH%\lib\arm64" cuda.lib
// Reads the local GGUF without buffering. Does not launch or modify the server.
#define NOMINMAX
#include <windows.h>
#include <cuda.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cwchar>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(CUresult result, const char *call) {
    if (result == CUDA_SUCCESS) return;
    const char *error = nullptr;
    cuGetErrorString(result, &error);
    fprintf(stderr, "%s: %s\n", call, error ? error : "CUDA error");
    exit(1);
}
#define CUDA(call) check((call), #call)
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b-a).count();
}

// Same expert, same file offset and balanced execution order. "span" is
// an optimistic lower bound: fixed slots would also need kernel indirection.
static void compare_slots(HANDLE file, uint64_t base, unsigned seed, size_t page, char *buf,
                          const CUmemAllocationProp &prop, const CUmemAccessDesc &access) {
    constexpr uint64_t stride = 6655096, first = 42000;
    auto read = [&](OVERLAPPED &op, uint64_t offset, size_t bytes) {
        const uint64_t start = offset & ~uint64_t(4095);
        op.Offset = DWORD(start);
        op.OffsetHigh = DWORD(start >> 32);
        const DWORD want = DWORD((bytes + offset - start + 4095) & ~uint64_t(4095));
        if (!ReadFile(file, buf, want, nullptr, &op) && GetLastError() != ERROR_IO_PENDING) {
            fprintf(stderr, "ReadFile failed (%lu)\n", GetLastError());
            exit(1);
        }
        return want;
    };
    auto finish = [&](OVERLAPPED &op, DWORD want) {
        DWORD got = 0;
        if (!GetOverlappedResult(file, &op, &got, TRUE) || got != want) {
            fprintf(stderr, "Short read or completion failed (%lu)\n", GetLastError());
            exit(1);
        }
    };
    OVERLAPPED meta{};
    finish(meta, read(meta, base, 16 + 24*384));
    const char *hdr = buf + (base & 4095);
    uint32_t head[4];
    memcpy(head, hdr, sizeof head);
    if (memcmp(hdr, "DQVL", 4) || head[1] != 3 || head[2] != 24 || head[3] != 384) {
        fprintf(stderr, "Expected the 1214 hVQ layer 24 DQVL header\n");
        exit(1);
    }
    std::vector<int> order;
    for (int e = 0; e < 384; ++e) {
        uint64_t start;
        memcpy(&start, hdr + 16 + e*24, 8);
        if (start != first + e*stride) {
            fprintf(stderr, "Unexpected layer geometry\n");
            exit(1);
        }
        if (e) order.push_back(e);  // expert zero stays resident
    }
    std::mt19937 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    CUdeviceptr slot;
    CUDA(cuMemAlloc(&slot, stride));
    std::vector<char> copy(stride);
    printf("mode,pass,expert,span_mib,payload,io_bytes,ready_ms,upload_ms,total_ms\n");
    for (size_t bytes : {2*page, 3*page}) {
        CUdeviceptr va;
        CUmemGenericAllocationHandle handle;
        CUDA(cuMemAddressReserve(&va, bytes*2, page, 0, 0));
        CUDA(cuMemCreate(&handle, bytes, &prop, 0));
        CUdeviceptr current = va;
        CUDA(cuMemMap(current, bytes, 0, handle, 0));
        auto move = [&]() {
            CUDA(cuMemUnmap(current, bytes));
            current = current == va ? va + bytes : va;
            CUDA(cuMemMap(current, bytes, 0, handle, 0));
            CUDA(cuMemSetAccess(current, bytes, &access, 1));
        };
        const char *names[] = {"serial", "overlap", "span", "whole"};
        for (int pass = -1; pass < 2; ++pass) {
            int count = 0;
            for (int e : order) {
                const uint64_t start = first + e*stride;
                const uint64_t inner = (start + page - 1) / page * page;
                if ((start + stride) / page * page - inner != bytes) continue;
                for (int j = 0; j < 4; ++j) {
                    const int mode = (count + (pass == 1 ? 3-j : j)) % 4;
                    const uint64_t off = base + (mode == 3 ? start : inner);
                    const size_t size = mode == 3 ? stride : bytes;
                    OVERLAPPED op{};
                    const auto t0 = Clock::now();
                    const DWORD want = read(op, off, size);
                    if (mode == 1) move();
                    finish(op, want);
                    if (mode == 0) move();
                    const auto t1 = Clock::now();
                    const CUdeviceptr dst = mode < 2 ? current : slot;
                    const char *src = buf + (off & 4095);
                    CUDA(cuMemcpyHtoD(dst, src, size));
                    CUDA(cuCtxSynchronize());
                    const auto t2 = Clock::now();
                    CUDA(cuMemcpyDtoH(copy.data(), dst, size));
                    if (memcmp(copy.data(), src, size)) {
                        fprintf(stderr, "Readback mismatch\n");
                        exit(1);
                    }
                    if (pass >= 0)
                        printf("%s,%d,%d,%zu,%zu,%lu,%.6f,%.6f,%.6f\n", names[mode], pass, e,
                               bytes >> 20, size, want, ms(t0,t1), ms(t1,t2), ms(t0,t2));
                }
                if (++count == 8 && pass < 0) break;
            }
        }
        CUDA(cuMemUnmap(current, bytes));
        CUDA(cuMemRelease(handle));
        CUDA(cuMemAddressFree(va, bytes*2));
    }
    CUDA(cuMemFree(slot));
}

int wmain(int argc, wchar_t **argv) {
    const bool compare = (argc == 4 || argc == 5) && !wcscmp(argv[2], L"--compare-slots");
    if (argc != 2 && !compare) {
        fprintf(stderr, "Expected GGUF [--compare-slots LAYER24_BYTE_OFFSET [SEED]]\n");
        return 1;
    }
    HANDLE file = CreateFileW(argv[1], GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS | (compare ? FILE_FLAG_OVERLAPPED : 0), nullptr);
    LARGE_INTEGER size;
    if (file == INVALID_HANDLE_VALUE || !GetFileSizeEx(file, &size) || size.QuadPart < (1LL<<30)) {
        fprintf(stderr, "Cannot open input or unexpected file size\n"); return 1;
    }
    CUDA(cuInit(0));
    CUdevice dev;
    CUcontext ctx;
    CUDA(cuDeviceGet(&dev, 0));
    CUDA(cuDevicePrimaryCtxRetain(&ctx, dev));
    CUDA(cuCtxSetCurrent(ctx));
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    CUmemAccessDesc access = {};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    size_t page;
    CUDA(cuMemGetAllocationGranularity(&page, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    if (page != 2*1024*1024) { fprintf(stderr, "Expected N1X 2 MiB pages\n"); return 1; }
    void *buf;
    CUDA(cuMemAllocHost(&buf, (compare ? 4 : 3)*page + 8192));
    char *aligned = (char *)(((uintptr_t)buf + 4095) & ~uintptr_t(4095));
    if (compare) {
        wchar_t *end;
        const uint64_t base = wcstoull(argv[3], &end, 10);
        if (!*argv[3] || *end || base > uint64_t(size.QuadPart) || uint64_t(size.QuadPart) - base < 2555598864ull)
            return 1;
        const unsigned long seed = argc == 5 ? wcstoul(argv[4], &end, 10) : 41;
        if (argc == 5 && (!*argv[4] || *end)) return 1;
        compare_slots(file, base, seed, page, aligned, prop, access);
        CUDA(cuMemFreeHost(buf));
        CUDA(cuDevicePrimaryCtxRelease(dev));
        CloseHandle(file);
        return 0;
    }
    std::vector<char> copy(3*page);
    printf("mib,sample,read_ms,remap_ms,upload_ms,total_ms\n");
    for (int np : {2, 3}) {
        const size_t bytes = page * np;
        // One contiguous allocation per private span. Recycle the physical
        // handle across two addresses, preserving the reservation for each.
        CUdeviceptr va;
        CUDA(cuMemAddressReserve(&va, bytes * 2, page, 0, 0));
        CUmemGenericAllocationHandle handle;
        CUDA(cuMemCreate(&handle, bytes, &prop, 0));
        CUdeviceptr current = va;
        CUDA(cuMemMap(current, bytes, 0, handle, 0));
        std::mt19937_64 rng(41);
        for (int i = -8; i < 192; ++i) {
            LARGE_INTEGER off;
            off.QuadPart = (rng() % ((size.QuadPart - bytes - 4096) / 4096)) * 4096;
            DWORD got = 0;
            const DWORD want = (DWORD)bytes + 4096; // include a sector for non-aligned file payloads
            const auto t0 = Clock::now();
            if (!SetFilePointerEx(file, off, nullptr, FILE_BEGIN) ||
                !ReadFile(file, aligned, want, &got, nullptr) || got != want) {
                fprintf(stderr, "Unbuffered read failed (%lu)\n", GetLastError()); return 1;
            }
            const auto t1 = Clock::now();
            CUDA(cuMemUnmap(current, bytes));
            current = current == va ? va + bytes : va;
            CUDA(cuMemMap(current, bytes, 0, handle, 0));
            CUDA(cuMemSetAccess(current, bytes, &access, 1));
            const auto t2 = Clock::now();
            CUDA(cuMemcpyHtoD(current, aligned + 32, bytes));
            CUDA(cuCtxSynchronize());
            const auto t3 = Clock::now();
            if (i < 0 || i % 32 == 0) {
                CUDA(cuMemcpyDtoH(copy.data(), current, bytes));
                if (memcmp(copy.data(), aligned + 32, bytes)) { fprintf(stderr, "Readback mismatch\n"); return 1; }
            }
            if (i >= 0) printf("%d,%d,%.6f,%.6f,%.6f,%.6f\n", 2*np, i, ms(t0,t1), ms(t1,t2), ms(t2,t3), ms(t0,t3));
        }
        CUDA(cuMemUnmap(current, bytes));
        CUDA(cuMemRelease(handle));
        CUDA(cuMemAddressFree(va, bytes * 2));
    }
    CUDA(cuMemFreeHost(buf));
    CUDA(cuDevicePrimaryCtxRelease(dev));
    CloseHandle(file);
    return 0;
}
