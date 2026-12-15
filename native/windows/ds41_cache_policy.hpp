#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

struct n1x_checkpoint {
    uint32_t split;
    int32_t pos_min, pos_max;
    std::vector<uint8_t> bytes;
};
extern thread_local n1x_checkpoint * n1x_pending;

enum class n1x_snapshot_class : uint8_t { recent, frequent };
struct n1x_snapshot_history;
struct n1x_prefill_controller { int32_t target_ms; uint32_t short_turns; double rows_per_ms; };
struct n1x_loop_window { int32_t first, count; };
extern "C" {
int32_t n1x_qfn_depth(float * omega);
int64_t n1x_gpu_free_mib();
struct n1x_pressure;
n1x_pressure * n1x_pressure_open();
void n1x_pressure_close(n1x_pressure *);
int32_t n1x_pressure_step(n1x_pressure *, int32_t level, int32_t ceiling, uint32_t * stable, int64_t * gpu);
int32_t n1x_bank_shift(size_t index, size_t layers, size_t bytes);
int32_t n1x_cache_next(int32_t level, int32_t ceiling, int64_t free_mib, uint32_t * stable);
n1x_prefill_controller n1x_prefill_init();
int32_t n1x_checkpoint_offset(int32_t remaining, int32_t batch, int32_t ubatch);
int32_t n1x_join_rows(int32_t pos, int32_t remaining, int32_t cap);
void n1x_prefill_observe(n1x_prefill_controller *, uint64_t rows, uint64_t us);
int32_t n1x_prefill_share(n1x_prefill_controller *, int32_t cap, int32_t active, int32_t shortest, int32_t n_decoding);
n1x_loop_window n1x_loop_range(int32_t layers);
int32_t n1x_loop_extra_layers(int32_t width, int32_t room);
int32_t n1x_seed_quota(size_t layer, int32_t slots, size_t layers, size_t stride);
n1x_snapshot_history * n1x_history_new();
void n1x_history_free(n1x_snapshot_history *);
n1x_snapshot_class n1x_victim_class(const n1x_snapshot_history *, size_t recent_bytes, size_t budget);
void n1x_record_eviction(n1x_snapshot_history *, const uint8_t * key, size_t bytes, n1x_snapshot_class cls, size_t budget);
bool n1x_revisit(n1x_snapshot_history *, const uint8_t * key, size_t budget);
}
