// Exercise both BF16 paths with the same flat GGUF rows, including split
// experts and both 8-byte offsets. Run via hvq_verify.py --check-flat.
#include "ds41_vq_fixture.cuh"

int main(int argc, char **argv) {
    if (argc != 5) return 1;
    const std::vector<uint32_t> cnt{1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 63, 64, 65, 127, 128, 129};
    const int bits = atoi(argv[2]);
    auto *blob = load_experts(argv, (unsigned)cnt.size());
    if (!blob) return 1;
    const unsigned experts = (unsigned)cnt.size();
    auto alignment = [&] {
        g_vqs_fit[0] = {};
        return vqs_blob_alignment(0,blob,experts,IN,MID,IN);
    };
    if (alignment() != 8 || vqs_blob_fits(0,blob,experts,IN,MID,IN)) return 1;
    // Change only the host metadata. Even the last down matrix must pass
    // both alignment checks before any register kernel can use the blob.
    auto &tail = g_vqp_hdr[0][experts*3-1];
    tail.off += 4;
    if (alignment() != 0) return 1;
    tail.off -= 4;
    tail.cb_off += 4;
    if (alignment() != 0) return 1;
    tail.cb_off -= 4;
    if (alignment() != 8) return 1;
    std::vector<uint32_t> off(cnt.size()+1);
    std::partial_sum(cnt.begin(),cnt.end(),off.begin()+1);
    const unsigned n = off.back();
    std::vector<float> x(n * IN);
    std::vector<int32_t> perm(n);
    std::mt19937 rng(1214);
    for (float& v : x) v = ((int)(rng() % 511) - 255) / 128.f;
    std::iota(perm.begin(),perm.end(),0);
    std::shuffle(perm.begin(),perm.end(),rng);
    auto *dx = upload(x);
    auto *dp = upload(perm);
    const size_t bytes = n * (IN * 4 + MID * 10);
    uint8_t *out;
    CHECK(cudaMalloc(&out,bytes));
    std::vector<uint8_t> ref(bytes), got(bytes);
    for (int pass = 0; pass < 2; pass++) {
        // Force only the reference to use the tile path. Confirm the candidate
        // used the 32-token register path through its work item count.
        g_vqs_fit[0].alignment = pass ? 8 : 0;
        CHECK(cudaMemset(out,pass ? 0x55 : 0xaa,bytes));
        float *ys = (float *)out, *gate = ys+n*IN, *up = gate+n*MID;
        uint16_t *hidden = (uint16_t *)(up+n*MID);
        if (!vqm_run_impl(blob,cnt.data(),off.data(),experts,n,IN,MID,IN,1u<<bits,10.f,
                          dx,dp,1,0,ys,nullptr,gate,hidden,up)) return 1;
        const unsigned width = pass ? VQS_NTM : VQM_BN;
        unsigned items = 0;
        for (auto c : cnt) items += (c + width - 1)/width;
        if (g_vqm.d.cap != items*sizeof(vqp_item)) return 1;
        CHECK(cudaMemcpy((pass ? got : ref).data(),out,bytes,cudaMemcpyDeviceToHost));
    }
    const auto mismatch = std::mismatch(ref.begin(),ref.end(),got.begin());
    if (mismatch.first != ref.end()) {
        fprintf(stderr,"First different byte at %zu\n",size_t(mismatch.first-ref.begin()));
        return 1;
    }
    printf("PASS %d-bit: %u pairs, %zu bytes (down, gate, up, SwiGLU)\n",bits,n,bytes);
    // Without capture outputs, the gather and gate must fit inside ys.
    // Poison the rest of the allocation to detect any overwrite past ys.
    if (!vqp_pack_mma(IN,MID,IN) || !vqp_pack_mma(IN,MID,IN/2+MID) ||
        vqp_pack_mma(IN,MID,IN/2+MID-1) || vqp_pack_mma(IN-1,MID,IN)) return 1;
    CHECK(cudaFree(g_vqm.xs16.p));
    g_vqm.xs16 = {};
    const size_t result_bytes = n * IN * sizeof(float);
    for (int alignment : {0, 8}) {
        g_vqs_fit[0].alignment = alignment;
        CHECK(cudaMemset(out,0x55,bytes));
        if (!vqm_run(blob,cnt.data(),off.data(),experts,n,IN,MID,IN,1u<<bits,10.f,
                     dx,dp,1,0,(float *)out,nullptr)) return 1;
        CHECK(cudaMemcpy(got.data(),out,bytes,cudaMemcpyDeviceToHost));
        if (g_vqm.xs16.p || g_vqm.g32.p ||
            memcmp(got.data(),ref.data(),result_bytes) ||
            !std::all_of(got.begin()+result_bytes,got.end(),[](uint8_t b) { return b == 0x55; })) {
            fprintf(stderr,"Packed %d-bit output or scratch mismatch, alignment %d\n",bits,alignment);
            return 1;
        }
    }
    printf("PASS %d-bit: packed tile and register outputs, %zu bytes each\n",bits,result_bytes);
    CHECK(cudaFree(out));
    CHECK(cudaFree(dx));
    CHECK(cudaFree(dp));
    CHECK(cudaFree(blob));
    return 0;
}
