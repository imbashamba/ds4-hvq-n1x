// Include the exact scalar kernels extracted by stage_ds41_scalar_attention.py.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>
#define DS4_V41_CKV_NIB 256u
#define DS4_V41_CKV_BYTES 288u
#define V41_ATTN_HEADS_PER_BLOCK 8u
#define V41_ATTN_KTILE 8u
#include "scalar_attention.inc"

static void check(cudaError_t error) {
    if (error == cudaSuccess) return;
    fprintf(stderr, "%s\n", cudaGetErrorString(error));
    exit(2);
}

template<typename T> static T *upload(const std::vector<T>& x) {
    T *ptr;
    check(cudaMalloc(&ptr, x.size() * sizeof(T)));
    check(cudaMemcpy(ptr, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
    return ptr;
}

int main() {
    cudaFuncAttributes attr{};
    for (int i = 0; i < 2; ++i) {
        if (i) check(cudaFuncGetAttributes(&attr, v41_sparse_attn_kernel));
        else check(cudaFuncGetAttributes(&attr, original));
        fprintf(stderr, "kernel %d registers %d local %zu\n", i, attr.numRegs, attr.localSizeBytes);
    }
    std::mt19937 rng(1729);
    constexpr uint32_t ng = 1024, win = 128;
    std::vector<float> q(64*64*512), kv((win+64)*512), sink(64);
    for (auto v : {&q, &kv, &sink}) for (auto& x : *v) x = (int(rng()%257)-128)/128.f;
    std::vector<uint8_t> c(ng*288);
    for (unsigned i = 0; i < c.size(); ++i) c[i] = i%288 < 256 ? rng()%256 : 35+rng()%26;
    std::vector<int32_t> idx(64*1024);
    // Include holes and out-of-range keys among valid compressed rows.
    for (auto& i : idx) i = rng()%11 ? int(rng()%ng) : rng()%2 ? -1 : int(ng);
    auto Q = upload(q), K = upload(kv), S = upload(sink), A = upload(q), B = upload(q);
    auto C = upload(c);
    auto I = upload(idx);
    cudaEvent_t t0, t1;
    check(cudaEventCreate(&t0));
    check(cudaEventCreate(&t1));
    puts("rows,topk,original_ms,bank_ms");
    for (unsigned n : {9, 14, 24, 48, 63}) for (unsigned top : {0, 31, 256, 1024}) {
        unsigned pos = top ? 17002 : 0, lo = top == 31 ? pos-37 : 0;
        auto run = [&](int which) {
            if (which) v41_sparse_attn_kernel<<<dim3(n,8),128>>>(
                B,Q,K,C,I,S,pos,win,ng,top,64,0.04419417f,0,1,lo);
            else original<<<dim3(n,8),128>>>(
                A,Q,K,C,I,S,pos,win,ng,top,64,512,0.04419417f,0,1,lo);
            check(cudaGetLastError());
        };
        check(cudaMemset(A, 0xff, n*64*512*sizeof(float)));
        check(cudaMemset(B, 0x00, n*64*512*sizeof(float)));
        run(0);
        run(1);
        std::vector<float> a(n*64*512), b(a.size());
        check(cudaMemcpy(a.data(), A, a.size()*sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), B, b.size()*sizeof(float), cudaMemcpyDeviceToHost));
        for (unsigned i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || memcmp(&a[i], &b[i], sizeof(float))) {
                fprintf(stderr, "mismatch rows=%u top=%u index=%u %f vs %f\n", n, top, i, a[i], b[i]);
                return 1;
            }
        }
        std::vector<float> ms[2];
        for (int rep = 0; rep < 3; ++rep) for (int i : {0,1,1,0}) {
            check(cudaEventRecord(t0));
            run(i);
            check(cudaEventRecord(t1));
            check(cudaEventSynchronize(t1));
            float t;
            check(cudaEventElapsedTime(&t, t0, t1));
            ms[i].push_back(t);
        }
        for (auto &m : ms) std::sort(m.begin(), m.end());
        printf("%u,%u,%.4f,%.4f\n", n, top, (ms[0][2]+ms[0][3])/2, (ms[1][2]+ms[1][3])/2);
    }
    check(cudaEventDestroy(t0));
    check(cudaEventDestroy(t1));
    for (void *ptr : std::vector<void *>{Q,K,S,A,B,C,I}) check(cudaFree(ptr));
}
