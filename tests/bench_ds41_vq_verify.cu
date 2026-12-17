// Compare V4.1 gate/up staging, or grouped gate/up and down verification.
// Run via native/windows/hvq_verify.py with a local GGUF.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <numeric>
#include <random>
#include <cstring>
#include <type_traits>
#include <cmath>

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
#include "ds41_vq_probe.cuh"
#include "ds41_vq_persist.cuh"

constexpr int IN = 5120, MID = 2304, K = 6, SETS = 4, MAX_TOK = 6, PAIRS = K * MAX_TOK;

template<class T>
static T *device_copy(const std::vector<T> &src) {
    T *out;
    CHECK(cudaMalloc(&out, src.size() * sizeof(T)));
    CHECK(cudaMemcpy(out, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    return out;
}

enum Trial { STAGING, GROUPS, DOWN };

// Exercise partial warps, odd runs, negative selections and the serial
// fallback above 32 pairs with permutations of the actual pair order.
__global__ void check_groups(const int *sel, const int *order, unsigned *errors) {
    __shared__ unsigned q[2][64], size[2][64], count[2];
    const unsigned n = blockIdx.x % 64 + 1, i = threadIdx.x;
    sel += blockIdx.x * 64;
    order += blockIdx.x * 64;
    v41_vqpn_groups<false>(sel, order, n, q[0], size[0], &count[0]);
    v41_vqpn_groups<true>(sel, order, n, q[1], size[1], &count[1]);
    __syncthreads();
    if (count[0] != count[1] || (i < count[0] && (q[0][i] != q[1][i] || size[0][i] != size[1][i])))
        atomicAdd(errors, 1u);
}

static void test_groups() {
    constexpr int cases = 64 * 64;
    std::vector<int> sel(cases * 64), order(sel.size());
    std::mt19937 rng(1214);
    for (int i = 0; i < cases; ++i) {
        const int n = i % 64 + 1;
        int *ids = sel.data() + i * 64, *ord = order.data() + i * 64;
        for (int j = 0; j < n; ++j) ids[j] = int(rng() % (1 + i / 64)) - 1;
        std::iota(ord, ord + n, 0);
        std::stable_sort(ord, ord + n, [ids](int a, int b) { return ids[a] < ids[b]; });
    }
    auto *ds = device_copy(sel), *dorder = device_copy(order);
    unsigned errors = 0, *de = device_copy(std::vector<unsigned>{0});
    check_groups<<<cases,64>>>(ds,dorder,de);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(&errors, de, sizeof(errors), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(de));
    CHECK(cudaFree(ds));
    CHECK(cudaFree(dorder));
    if (errors) { fprintf(stderr, "Group table mismatches: %u\n", errors); exit(4); }
    fprintf(stderr, "VQ group tables: %d cases passed\n", cases);
}

template<int BITS, Trial T>
static void run(const uint8_t *blob, int sm, int tokens, int common) {
    constexpr int EXT = BITS - 12, CB = (1 << BITS) * 8;
    const int pairs = tokens * K;
    constexpr bool down = T == DOWN;
    using Value = std::conditional_t<down, float, uint16_t>;
    if (down && sm < pairs) exit(3);
    std::vector<int> sel(SETS * pairs), order(SETS * pairs);
    std::vector<uint16_t> x(SETS * (down ? pairs * MID : tokens * IN));
    std::mt19937 rng(1214 + 10 * tokens + common);
    for (auto &v : x) {
        // Signed values with moderate magnitudes, already on the BF16 grid.
        v = uint16_t((rng() & 0x8000u) | (0x3c00u + rng() % 1024u));
    }
    for (int s = 0; s < SETS; s++) {
        int *ids = sel.data() + s * pairs, *ord = order.data() + s * pairs;
        for (int p = 0; p < pairs; p++)
            ids[p] = s * PAIRS + (p % K < common ? p % K : p);
        std::iota(ord, ord + pairs, 0);
        std::stable_sort(ord, ord + pairs, [ids](int a, int b) { return ids[a] < ids[b]; });
    }
    auto *ds = device_copy(sel), *dorder = device_copy(order);
    auto *dx = device_copy(x);
    const size_t count = SETS * pairs * (down ? IN : MID);
    const size_t bytes = count * sizeof(Value);
    Value *out;
    CHECK(cudaMalloc(&out, bytes));
    const int extra = down ? 4 * MID * 2 : tokens * IN * 2;
    const int base_bytes = CB + (T == GROUPS ? extra : 0);
    const void *kernels[2];
    if constexpr (down) {
        kernels[0] = (const void *)v41_vq_dn_persist_n_kernel<BITS,EXT,2,32>;
        kernels[1] = (const void *)v41_vq_dn_persist_n_kernel<BITS,EXT,2,32,true>;
    } else {
        kernels[0] = (const void *)v41_vq_gu_persist_n_kernel<BITS,EXT,2,32,T == GROUPS>;
        kernels[1] = (const void *)v41_vq_gu_persist_n_kernel<BITS,EXT,2,32,true,T == GROUPS>;
    }
    CHECK(cudaFuncSetAttribute(kernels[0], cudaFuncAttributeMaxDynamicSharedMemorySize, base_bytes));
    CHECK(cudaFuncSetAttribute(kernels[1], cudaFuncAttributeMaxDynamicSharedMemorySize, CB + extra));
    auto launch = [&](int variant, int s) {
        const int *ids = ds + s * pairs, *ord = dorder + s * pairs;
        if constexpr (down) {
            auto *part = out + s * pairs * IN;
            const auto *h = (const uint32_t *)(dx + s * pairs * MID);
            if (variant)
                v41_vq_dn_persist_n_kernel<BITS,EXT,2,32,true><<<sm,1024,CB+extra>>>(part,blob,ids,ord,h,MID,IN,pairs,CB,nullptr);
            else
                v41_vq_dn_persist_n_kernel<BITS,EXT,2,32><<<sm,1024,CB>>>(part,blob,ids,ord,h,MID,IN,pairs,CB,nullptr);
        } else {
            auto *h = out + s * pairs * MID;
            const auto *xb = (const uint32_t *)(dx + s * tokens * IN);
            if (variant)
                v41_vq_gu_persist_n_kernel<BITS,EXT,2,32,true,T == GROUPS><<<sm,1024,CB+extra>>>(h,blob,ids,ord,xb,IN,MID,K,pairs,10.f,CB);
            else
                v41_vq_gu_persist_n_kernel<BITS,EXT,2,32,T == GROUPS><<<sm,1024,base_bytes>>>(h,blob,ids,ord,xb,IN,MID,K,pairs,10.f,CB);
        }
    };
    std::vector<Value> ref(count), got(count);
    cudaFuncAttributes attr[2];
    for (int variant : {0, 1}) {
        CHECK(cudaFuncGetAttributes(&attr[variant], kernels[variant]));
        CHECK(cudaMemset(out, variant ? 0xaa : 0x55, bytes));
        for (int s = 0; s < SETS; s++) launch(variant, s);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy((variant ? got : ref).data(), out, bytes, cudaMemcpyDeviceToHost));
    }
    auto invalid = [](Value v) {
        if constexpr (down) {
            uint32_t bits;
            memcpy(&bits, &v, sizeof bits);
            return (bits & 0x7f800000u) == 0x7f800000u;
        } else return (v & 0x7f80u) == 0x7f80u;
    };
    if (attr[1].localSizeBytes || memcmp(ref.data(), got.data(), bytes) ||
        std::none_of(ref.begin(), ref.end(), [](Value a) { return a != 0; }) ||
        std::any_of(ref.begin(), ref.end(), invalid)) {
        fprintf(stderr, "Local memory or invalid/mismatched BF16 values for %d bits, %d tokens, %d shared\n", BITS,tokens,common);
        exit(2);
    }
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    constexpr int REPS = 96;
    for (int round = -1; round < 6; ++round) {
        for (int variant : {0,1,1,0}) {
            CHECK(cudaEventRecord(start));
            for (int i = 0; i < REPS; i++) launch(variant, i % SETS);
            CHECK(cudaGetLastError());
            CHECK(cudaEventRecord(stop));
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,start,stop));
            if (round >= 0)
                printf("%d,%d,%d,%d,%d,%d,%zu,%zu,%.6f\n", BITS,tokens,common,round,variant,
                       attr[variant].numRegs,attr[variant].localSizeBytes,count,ms*1000/REPS);
        }
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(out));
    CHECK(cudaFree(dx));
    CHECK(cudaFree(ds));
    CHECK(cudaFree(dorder));
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "check-groups")) {
        test_groups();
        return 0;
    }
    if (argc != 5 && argc != 6) return 1;
    const bool down = argc == 6 && !strcmp(argv[5], "down");
    if (argc == 6 && !down && strcmp(argv[5], "gate")) return 1;
    const int bits = atoi(argv[2]);
    const auto offset = strtoull(argv[3], nullptr, 10);
    const size_t length = strtoull(argv[4], nullptr, 10);
    if ((bits != 12 && bits != 13) || length < 9232 || length > (1ull<<30)) return 1;
    FILE *f = fopen(argv[1], "rb");
#ifdef _WIN32
    if (!f || _fseeki64(f,offset,SEEK_SET)) return 1;
#else
    if (!f || fseeko(f,offset,SEEK_SET)) return 1;
#endif
    std::vector<uint8_t> raw(length);
    if (fread(raw.data(),1,length,f) != length) return 1;
    fclose(f);
    if (!ds4vq_blob_ok(raw.data(),length) || ds4vq_blob_ver(raw.data()) != 3 || ds4vq_blob_nexp(raw.data()) != 384) return 1;
    for (int e = 0; e < SETS * PAIRS; e++) for (int w = down ? 2 : 0; w < (down ? 3 : 2); w++) {
        const auto off = ds4vq_slot(raw.data(),e,w);
        const size_t size = 32 + (down ? IN : MID) * 2 + MID * IN / 8 * bits / 8;
        if (!off || off % 8 || off > length || size > length-off) return 1;
        uint32_t h[8];
        memcpy(h,raw.data()+off,32);
        if (h[0]!=DS4VQ_MAT3_MAGIC || h[1]!=(8u | (1u<<(16+bits))) || h[2]!=(down ? IN : MID) || h[3]!=(down ? MID : IN) ||
            h[4]!=(bits==13 ? 3u : 1u) || h[5]!=12 || h[6]!=9232 || h[7]!=0) return 1;
    }
    int sm;
    CHECK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,0));
    auto *blob = device_copy(raw);
    for (int tokens = 2; tokens <= (bits == 13 && !down ? 3 : 6); tokens++) for (int common : {0,3,6}) {
        auto run_bits = [&]<int B>() {
            if (down) run<B,DOWN>(blob,sm,tokens,common);
            else if (argc == 6) run<B,GROUPS>(blob,sm,tokens,common);
            else run<B,STAGING>(blob,sm,tokens,common);
        };
        if (bits == 13) run_bits.template operator()<13>();
        else run_bits.template operator()<12>();
    }
    CHECK(cudaFree(blob));
    return 0;
}
