#pragma once

#include "ds41_expert_read.hpp"

// Two unbuffered requests share the CUDA upload ring. The caller fences
// the destination slot before submit. Destruction drains pending I/O even
// when a later CUDA operation fails.
class ds41_weight_reads {
    HANDLE file;
    ds41_expert_read pending[2];
    const char *payload[2]{};

public:
    explicit ds41_weight_reads(HANDLE source)
        : file(ReOpenFile(source, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                          FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)) {}

    ~ds41_weight_reads() {
        if (file != INVALID_HANDLE_VALUE) {
            for (auto &op : pending) op.finish();
            CloseHandle(file);
        }
    }

    void submit(uint64_t index, char *dst, uint64_t capacity, uint64_t offset,
                uint64_t bytes, uint64_t alignment, uint64_t file_bytes) {
        const unsigned slot = index % 2u;
        if (file == INVALID_HANDLE_VALUE || !alignment || !bytes || bytes > MAXDWORD) return;
        const uint64_t skip = offset % alignment;
        const uint64_t start = offset - skip;
        const uint64_t length = (skip + bytes + alignment - 1) / alignment * alignment;
        if (length > MAXDWORD || length > capacity || start > file_bytes || length > file_bytes - start) return;
        if (pending[slot].start(file, start, dst, (DWORD)length, (size_t)length))
            payload[slot] = dst + skip;
    }

    // An unsubmitted, failed or short read takes the synchronous path.
    const char *take(uint64_t index) {
        const unsigned slot = index % 2u;
        const char *src = payload[slot];
        payload[slot] = nullptr;
        return pending[slot].finish() ? src : nullptr;
    }
};
