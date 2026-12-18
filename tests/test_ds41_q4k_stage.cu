// Windows N1X standalone decode GEMV parity and CUDA graph latency test.
// Build with -DDS41_TEST_PIPE or -DDS41_TEST_FP8 for the other families.
// Build with the same nvcc flags as ds4_cuda.cu. No model load is needed.
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>
#include "../cuda/ds41_primitives.cuh"
#define DS4_Q4K_STAGE_TEST
#include "../cuda/ds41_q4k.cuh"
#ifdef DS41_TEST_FP8
#include <cuda_bf16.h>
#include "../cuda/ds41_fp8blk.cuh"
#endif

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(status));
        exit(1);
    }
}

#ifdef DS41_TEST_FP8
constexpr unsigned layers = 2, replays = 4;
#else
constexpr unsigned layers = 12, replays = 6;
#endif

template <unsigned K, unsigned M, unsigned G>
static void weights(std::vector<uint8_t> &data, const char *dir, const char *name) {
    if (dir) {
        const std::string file = std::string(dir) + "/" + name + ".bin";
        FILE *fp = fopen(file.c_str(), "rb");
        if (!fp || fread(data.data(), 1, data.size(), fp) != data.size() || fgetc(fp) != EOF) {
            fprintf(stderr, "Expected %zu bytes from %s\n", data.size(), file.c_str());
            exit(1);
        }
        fclose(fp);
        return;
    }
    // Randomize every scale and nibble bit. Keep d and dmin finite.
    uint32_t state = 1;
    for (auto &b : data) {
        state = state * 1664525u + 1013904223u;
        b = state >> 24;
    }
#ifdef DS41_TEST_FP8
    // Use bounded scales and finite weights for this synthetic fixture.
    constexpr unsigned plane = K * M * G;
    for (size_t i = 0; i < data.size(); ++i) {
        auto &b = data[i];
        if (i % (plane + plane / 1024) >= plane) b = 119u + b % 12u;
        else if ((b & 0x7fu) == 127) b ^= 1u;
    }
#else
    for (size_t i = 0; i < data.size(); i += V41_Q4K_BYTES) {
        data[i + 1] = 0x24;
        data[i + 3] = 0x20;
    }
#endif
}

template <unsigned NT, unsigned K, unsigned M, unsigned G, unsigned KS>
static void compare(const char *name, const char *dir, int passes) {
#ifdef DS41_TEST_FP8
    constexpr unsigned wg = K * M + K * M / 1024;
#else
    constexpr unsigned wg = K / V41_Q4K_BLK * M * V41_Q4K_BYTES;
    constexpr unsigned sm = V41_GEMV_WARPS / KS * (K / V41_Q4K_BLK) * V41_Q4K_BYTES;
#endif
    constexpr unsigned nx = NT * K * G, ny = NT * M * G;
    std::vector<uint8_t> host(wg * G * layers);
    std::vector<float> input(nx * layers), base(ny * layers), trial(ny * layers);
    weights<K, M, G>(host, dir, name);
    for (unsigned i = 0; i < input.size(); ++i)
        input[i] = float(int((i * 2654435761u + 123u) >> 10) - 2097152) / 1048576.f;

    uint8_t *w;
    float *x, *y;
    check(cudaMalloc(&w, host.size()));
    check(cudaMalloc(&x, input.size() * sizeof(float)));
    check(cudaMalloc(&y, base.size() * sizeof(float)));
    check(cudaMemcpy(w, host.data(), host.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(x, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
#ifdef DS41_TEST_FP8
    std::vector<__nv_bfloat16> input16(input.begin(), input.end());
    __nv_bfloat16 *x16;
    check(cudaMalloc(&x16, input16.size() * sizeof(*x16)));
    check(cudaMemcpy(x16, input16.data(), input16.size() * sizeof(*x16), cudaMemcpyHostToDevice));
#endif
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    auto launch = [&](bool fixed, int round) {
#ifdef DS41_TEST_PIPE
        const dim3 grid(192, 1);
#else
        const dim3 grid(M * KS / V41_GEMV_WARPS, G);
#endif
        for (unsigned i = 0; i < layers; ++i) {
#ifdef DS41_TEST_PIPE
            if (fixed)
                v41_q4k_fixed_pipe_kernel<NT, K, M, KS><<<grid, 256, 2 * sm, stream>>>(
                    y + i * ny, w + i * wg * G, x + i * nx, round);
            else
                v41_q4k_gemv1_pipe_kernel<NT><<<grid, 256, 2 * sm, stream>>>(
                    y + i * ny, w + i * wg * G, x + i * nx, K, M, KS, wg, K, M, round, K * G, M * G);
#elif defined(DS41_TEST_FP8)
            const uint8_t *weights = w + i * wg * G;
            const uint8_t *scales = weights + K * M * G;
            if (fixed)
                v41_fp8blk_gemv_kernel<NT, (NT > 1), true><<<grid, 256, 0, stream>>>(
                    y + i * ny, weights, scales, x + i * nx, x16 + i * nx, K, M, K / 32, KS, K * G, M * G, K, M);
            else
                v41_fp8blk_gemv_kernel<NT, (NT > 1)><<<grid, 256, 0, stream>>>(
                    y + i * ny, weights, scales, x + i * nx, x16 + i * nx, K, M, K / 32, KS, K * G, M * G, K, M);
#else
            if (fixed)
                v41_q4k_fixed_stage_kernel<NT, K, M, G, KS><<<grid, 256, sm, stream>>>(
                    y + i * ny, w + i * wg * G, x + i * nx, round);
            else
                v41_q4k_gemv1_stage_kernel<NT><<<grid, 256, sm, stream>>>(
                    y + i * ny, w + i * wg * G, x + i * nx, K, M, KS, wg, K, M, round, K * G, M * G);
#endif
        }
    };
#ifdef DS41_TEST_FP8
    constexpr int round_modes = 1;
#else
    constexpr int round_modes = 2;
#endif
    for (int round = 0; round < round_modes; ++round) {
        for (int fixed = 0; fixed <= 1; ++fixed) {
            check(cudaMemsetAsync(y, 0xff, base.size() * sizeof(float), stream));
            launch(fixed, round);
            check(cudaStreamSynchronize(stream));
            auto &dest = fixed ? trial : base;
            check(cudaMemcpy(dest.data(), y, dest.size() * sizeof(float), cudaMemcpyDeviceToHost));
        }
        for (size_t i = 0; i < base.size(); ++i) {
            if (!std::isfinite(base[i]) || memcmp(&base[i], &trial[i], sizeof(float))) {
                fprintf(stderr, "%s NT=%u round=%d mismatch at %zu\n", name, NT, round, i);
                exit(2);
            }
        }
    }

    cudaGraphExec_t exec[2];
    for (int fixed = 0; fixed <= 1; ++fixed) {
        cudaGraph_t graph;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch(fixed, 1);
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphInstantiate(&exec[fixed], graph, nullptr, nullptr, 0));
        check(cudaGraphDestroy(graph));
        check(cudaGraphLaunch(exec[fixed], stream));
        check(cudaStreamSynchronize(stream));
    }
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for (int pass = -3; pass < passes; ++pass) {
        for (int j = 0; j < 2; ++j) {
            const int fixed = (pass & 1) ^ j;
            check(cudaEventRecord(start, stream));
            for (unsigned i = 0; i < replays; ++i) check(cudaGraphLaunch(exec[fixed], stream));
            check(cudaEventRecord(stop, stream));
            check(cudaEventSynchronize(stop));
            float ms;
            check(cudaEventElapsedTime(&ms, start, stop));
            if (pass >= 0) printf("%s,%u,%d,%d,%.6f\n", name, NT, pass, fixed, ms * 1000 / (replays * layers));
        }
    }
    fflush(stdout);
    for (auto graph : exec) check(cudaGraphExecDestroy(graph));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaStreamDestroy(stream));
    check(cudaFree(w));
#ifdef DS41_TEST_FP8
    check(cudaFree(x16));
#endif
    check(cudaFree(x));
    check(cudaFree(y));
}

template <unsigned NT>
static void test_width(const char *dir, int passes) {
#ifdef DS41_TEST_PIPE
    if (!v41_q4k_fixed_pipe<NT>(1280, 32768, 1) ||
        !v41_q4k_fixed_pipe<NT>(2304, 5120, 2) ||
        bool(v41_q4k_fixed_pipe<NT>(5120, 2304, 4)) != (NT <= 4 || NT == 8) ||
        v41_q4k_fixed_pipe<NT>(5120, 2304, 8) ||
        v41_q4k_fixed_pipe<NT>(1280, 32767, 1)) {
        fprintf(stderr, "Unexpected pipeline dispatch for NT=%u\n", NT);
        exit(3);
    }
    compare<NT, 1280, 32768, 1, 1>("attn_q_b", dir, passes);
    compare<NT, 5120, 2304, 1, 4>("ffn_gate_shexp", dir, passes);
    compare<NT, 2304, 5120, 1, 2>("ffn_down_shexp", dir, passes);
#elif defined(DS41_TEST_FP8)
    compare<NT, 6144, 25600, 1, 2>("engram_wkv", dir, passes);
    compare<NT, 1280, 32768, 1, 1>("mtp_q_b", dir, passes);
    compare<NT, 4096, 1024, 8, 4>("mtp_output_a", dir, passes);
    compare<NT, 8192, 5120, 1, 8>("mtp_output_b", dir, passes);
    compare<NT, 5120, 2304, 1, 8>("mtp_gate", dir, passes);
#else
    if (!v41_q4k_fixed_stage<NT>(5120, 1280, 1, 8) ||
        bool(v41_q4k_fixed_stage<NT>(4096, 1024, 8, 1)) != (NT <= 2 || NT >= 6) ||
        bool(v41_q4k_fixed_stage<NT>(8192, 5120, 1, 2)) != (NT != 4) ||
        v41_q4k_fixed_stage<NT>(5120, 1280, 1, 4) ||
        v41_q4k_fixed_stage<NT>(5120, 1279, 1, 8) ||
        v41_q4k_fixed_stage<NT>(4096, 1024, 1, 1)) {
        fprintf(stderr, "Unexpected dispatch for NT=%u\n", NT);
        exit(3);
    }
    compare<NT, 5120, 1280, 1, 8>("attn_q_a", dir, passes);
    compare<NT, 4096, 1024, 8, 1>("attn_output_a", dir, passes);
    compare<NT, 8192, 5120, 1, 2>("attn_output_b", dir, passes);
#endif
}

int main(int argc, char **argv) {
    const int passes = argc > 1 ? atoi(argv[1]) : 12;
    const char *dir = argc > 2 ? argv[2] : nullptr;
    printf("name,nt,pass,mode,us\n");
    test_width<1>(dir, passes);
    test_width<2>(dir, passes);
    test_width<3>(dir, passes);
    test_width<4>(dir, passes);
    test_width<5>(dir, passes);
    test_width<6>(dir, passes);
    test_width<7>(dir, passes);
    test_width<8>(dir, passes);
    return 0;
}
