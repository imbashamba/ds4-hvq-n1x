// Windows ARM64. Pass the flat 1214 GGUF as the sole argument.
#include "ds41_weight_reads.hpp"
#include <array>
#include <cstdio>
#include <cstring>

int wmain(int argc, wchar_t **argv) {
    if (argc != 2) return 1;
    const DWORD share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    HANDLE src = CreateFileW(argv[1], GENERIC_READ, share, nullptr, OPEN_EXISTING,
                             FILE_FLAG_NO_BUFFERING, nullptr);
    if (src == INVALID_HANDLE_VALUE) return 1;
    LARGE_INTEGER bytes;
    if (!GetFileSizeEx(src, &bytes) || bytes.QuadPart < (1LL << 33)) return 1;
    const uint64_t size = bytes.QuadPart;
    constexpr DWORD page = 4096, chunk = page * 17, cap = chunk + page;
    constexpr uint64_t base = (1ULL << 32) - 127;
    auto *buf = static_cast<char *>(VirtualAlloc(nullptr, 4 * cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!buf) return 1;
    FILE *reference = _wfopen(argv[1], L"rb");
    if (!reference) return 1;
    std::array<char,chunk> expected{};
    {
        ds41_weight_reads queue(src);
        // Repeated four-slot wraparound, an unaligned start spanning 4 GiB,
        // and a partial last chunk. Check every byte before slot reuse.
        constexpr unsigned count = 31;
        auto length = [&](unsigned i) -> DWORD { return i + 1 == count ? 1027 : chunk; };
        auto submit = [&](unsigned i) {
            queue.submit(i, buf + (i%4)*cap, cap, base + uint64_t(i)*chunk, length(i), page, size);
        };
        if (_fseeki64(reference, base, SEEK_SET)) return 1;
        submit(0);
        for (unsigned i = 0; i < count; ++i) {
            if (i+1 < count) submit(i+1);
            auto *p = queue.take(i);
            if (!p || fread(expected.data(),1,length(i),reference) != length(i) ||
                memcmp(p,expected.data(),length(i)) || queue.take(i)) return 1;
        }
        // Insufficient padding, past EOF, a real short read and a 4 GiB
        // DWORD overflow must all fall back without publishing stale data.
        queue.submit(0,buf,chunk,1,chunk,page,size);
        queue.submit(1,buf+cap,cap,size-8,9,page,size);
        if (queue.take(1) || queue.take(0)) return 1;
        queue.submit(0,buf,cap,size-1,page,page,size+cap);
        queue.submit(1,buf+cap,cap,0,1ULL<<32,page,size);
        if (queue.take(1) || queue.take(0)) return 1;
        // Simulate early termination with both operations still outstanding.
        submit(0);
        submit(1);
    }
    fclose(reference);
    CloseHandle(src);
    VirtualFree(buf,0,MEM_RELEASE);
    puts("Weight reads passed: 31 chunks, high offsets, fallback and early exit");
    return 0;
}
