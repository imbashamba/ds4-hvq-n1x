/* Step-60 sushi-dsv41-loop-v1 device layout. Pack order matches the Rust
 * loader. A is transposed for contiguous dot products, B is row-major. */
#pragma once
enum {
    V41_LORA_ENTRY = 2 * (10240 * 128 + 128 * 5120 + 2 * 4 * 5120),
    V41_LORA_LAYER = 1961984,
    V41_LORA_PARAMS = V41_LORA_ENTRY + 14 * V41_LORA_LAYER,
    V41_LORA_TMP = 4 * (128 + 2),
    V41_LORA_KV = 0, V41_LORA_QA, V41_LORA_QB, V41_LORA_OA, V41_LORA_OB,
    V41_LORA_GATE, V41_LORA_UP, V41_LORA_DOWN
};

#ifdef __cplusplus
extern "C" {
#endif
int ds4_gpu_v41_lora_add(ds4_gpu_tensor *out, const ds4_gpu_tensor *in, const ds4_gpu_tensor *weights,
                         ds4_gpu_tensor *tmp, uint32_t il, int site, uint32_t n);
int ds4_gpu_v41_lora_entry(ds4_gpu_tensor *hc, const ds4_gpu_tensor *anchor, const ds4_gpu_tensor *weights,
                           ds4_gpu_tensor *tmp, uint32_t pass, uint32_t n);
int ds4_gpu_v41_lora_cd(ds4_gpu_tensor *hc, const ds4_gpu_tensor *ref, float omega, uint32_t n);
#ifdef __cplusplus
}
#endif
