// Compile against the header staged by stage_ds41_vq_order.py.
#include "ds41_vq_fixture.cuh"
#include <chrono>

using Clock = std::chrono::steady_clock;
constexpr unsigned N = 384, PAIRS = 2048 * 6;

static bool measure(const uint8_t *blob, int bits, const char *shape,
                    const std::vector<uint32_t> &cnt, float *x, int32_t *perm, float *out) {
    std::vector<uint32_t> off(N+1);
    std::partial_sum(cnt.begin(), cnt.end(), off.begin()+1);
    if (off.back() != PAIRS) return false;
    uint16_t order[N];
    if (!vqm_order(order, cnt.data(), N)) return false;
    std::vector<unsigned> expected(N);
    std::iota(expected.begin(), expected.end(), 0);
    std::stable_sort(expected.begin(), expected.end(), [&](unsigned a, unsigned b) { return cnt[a] > cnt[b]; });
    if (!std::equal(expected.begin(), expected.end(), order)) return false;
    const auto before = Clock::now();
    volatile uint16_t sample = 0;
    for (unsigned j = 0; j < 10000; ++j) {
        if (!vqm_order(order, cnt.data(), N)) return false;
        sample = order[j % N];
    }
    double host_us = std::chrono::duration<double,std::micro>(Clock::now()-before).count() / 10000;
    if (sample != expected[9999 % N]) return false;
    auto run = [&](bool busy, bool capture) {
        vqm_busy_first = busy;
        float *gate = out + PAIRS * IN, *up = gate + PAIRS * MID;
        auto *hidden = (uint16_t *)(up + PAIRS * MID);
        if (!vqm_run_impl(blob, cnt.data(), off.data(), N, PAIRS, IN, MID, IN, 1u<<bits,
                          10.f, x, perm, 6, 0, out, nullptr, capture ? gate : nullptr,
                          capture ? hidden : nullptr, capture ? up : nullptr)) exit(1);
        CHECK(cudaDeviceSynchronize());
    };
    const size_t bytes = PAIRS * (IN * 4 + MID * 10);
    std::vector<uint8_t> ref(bytes), got(bytes);
    for (bool capture : {true, false}) for (bool busy : {false, true}) {
        const size_t checked = capture ? bytes : PAIRS * IN * 4;
        CHECK(cudaMemset(out, busy ? 0xaa : 0x55, checked));
        run(busy, capture);
        // Verify which list was uploaded, including the split points.
        std::vector<vqp_item> items;
        for (unsigned j = 0; j < N; ++j) {
            unsigned e = busy ? expected[j] : j;
            for (unsigned t = 0; t < cnt[e]; t += VQS_NTM)
                items.push_back({int(e), int(t), int(std::min(unsigned(VQS_NTM), cnt[e]-t))});
        }
        std::vector<vqp_item> actual(items.size());
        CHECK(cudaMemcpy(actual.data(), g_vqm.d.p, items.size()*sizeof(vqp_item), cudaMemcpyDeviceToHost));
        for (size_t j = 0; j < items.size(); ++j)
            if (items[j].e != actual[j].e || items[j].t0 != actual[j].t0 || items[j].nt != actual[j].nt)
                return false;
        CHECK(cudaMemcpy(got.data(), out, checked, cudaMemcpyDeviceToHost));
        if (capture && !busy) ref.swap(got);
        else if (memcmp(got.data(), ref.data(), checked)) return false;
    }
    for (unsigned r = 0; r < 6; ++r) for (bool busy : {false, true, true, false}) {
        auto start = Clock::now();
        run(busy, false);
        double us = std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        printf("%d,%s,%u,%d,%.2f,%zu,%.3f\n", bits, shape, r, int(busy), us, bytes, host_us);
    }
    return true;
}

int main(int argc, char **argv) {
    if (argc != 5 || !vqp_pack_mma(IN,MID,IN)) return 1;
    const int bits = atoi(argv[2]);
    auto *blob = load_experts(argv, N);
    if (!blob || vqs_blob_alignment(0,blob,N,IN,MID,IN)!=8) return 1;
    std::mt19937 rng(1214);
    std::vector<float> x(2048 * IN);
    for (float &v : x) v = (int(rng()%511) - 255) / 128.f;
    std::vector<int32_t> perm(PAIRS);
    std::iota(perm.begin(),perm.end(),0);
    std::shuffle(perm.begin(),perm.end(),rng);
    auto *dx = upload(x);
    auto *dp = upload(perm);
    float *out;
    CHECK(cudaMalloc(&out, PAIRS * (IN * 4 + MID * 10)));
    std::vector<uint32_t> cnt(N,32);
    if (!measure(blob,bits,"even",cnt,dx,dp,out)) return 1;
    // 64 experts take half the pairs. Include empty experts and partial items.
    for (unsigned i=0; i<N; ++i)
        cnt[i] = i<64 ? 96 : i<256 ? 24 : i<352 ? 16 : 0;
    std::shuffle(cnt.begin(),cnt.end(),rng);
    if (!measure(blob,bits,"skew",cnt,dx,dp,out)) return 1;
    std::fill(cnt.begin(),cnt.end(),0);
    for (unsigned i=0; i<PAIRS; ++i) ++cnt[rng()%N];
    if (!measure(blob,bits,"random",cnt,dx,dp,out)) return 1;
    CHECK(cudaFree(out));
    CHECK(cudaFree(dp));
    CHECK(cudaFree(dx));
    CHECK(cudaFree(blob));
    return 0;
}
