#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static cudaStream_t ds4_current_stream() { return nullptr; }
static int cuda_ok(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        exit(1);
    }
    return 1;
}
#define CHECK(expr) cuda_ok((expr), #expr)
struct ds4_gpu_tensor { void *ptr; };
static bool g_cublas_ready = false;
static double cuda_wall_sec() { return 0; }
#include "ds41_vq_probe.cuh"
#include "ds41_vq_decode.cuh"
#include "ds41_vq_prefill.cuh"
#include "ds41_vq_prefill_fused.cuh"
#include "ds41_vq_prefill_mma.cuh"

// The direct vqm_run_impl test never enters the FP8 scheduler.
static bool vqf_takes(uint32_t, const uint8_t *, const vqp_slot_hdr *, uint32_t, uint32_t,
                      uint32_t, uint32_t, const float *) { abort(); }
static int vqf_run(float *, const uint8_t *, const vqp_slot_hdr *, const uint32_t *, const uint32_t *,
                   uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, const float *,
                   const int32_t *, const int32_t *, const float *, uint32_t, uint32_t, uint32_t) { abort(); }

template<class T> static T *upload(const std::vector<T>& src) {
    T *dst;
    CHECK(cudaMalloc(&dst, src.size() * sizeof(T)));
    CHECK(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    return dst;
}

constexpr unsigned IN = 5120, MID = 2304;

static uint8_t *load_experts(char **argv, unsigned experts) {
    const int bits = atoi(argv[2]);
    const auto offset = strtoull(argv[3], nullptr, 10);
    const size_t length = strtoull(argv[4], nullptr, 10);
    if ((bits != 12 && bits != 13) || length < 9232 || length > (3ull<<30)) return nullptr;
    FILE *f = fopen(argv[1], "rb");
#ifdef _WIN32
    if (!f || _fseeki64(f,offset,SEEK_SET)) return nullptr;
#else
    if (!f || fseeko(f,offset,SEEK_SET)) return nullptr;
#endif
    std::vector<uint8_t> raw(length);
    const size_t read = fread(raw.data(),1,length,f);
    fclose(f);
    if (read != length) return nullptr;
    if (!ds4vq_blob_ok(raw.data(),length) || ds4vq_blob_ver(raw.data()) != 3 || ds4vq_blob_nexp(raw.data()) != 384) return nullptr;
    for (unsigned e = 0; e < experts; e++) for (int w = 0; w < 3; w++) {
        const auto pos = ds4vq_slot(raw.data(),e,w);
        const unsigned rows = w == 2 ? IN : MID, cols = w == 2 ? MID : IN;
        if (!pos || pos % 8 || pos > length || 32 + rows * 2 + rows * cols / 8 * bits / 8 > length - pos) return nullptr;
        uint32_t h[8];
        memcpy(h,raw.data()+pos,32);
        if (h[0]!=DS4VQ_MAT3_MAGIC || h[1]!=(8u | (1u<<(16+bits))) || h[2]!=rows || h[3]!=cols ||
            h[4]!=(bits==13 ? 3u : 1u) || h[5]!=12 || h[6]!=9232 || h[7]!=0) return nullptr;
    }
    return upload(raw);
}
