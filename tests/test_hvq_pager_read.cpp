// Standalone test from an ARM64 MSVC developer prompt at the repository root.
// cl /std:c++17 /O2 /MD /EHsc /I"%CUDA_PATH%\include" tests/test_hvq_pager_read.cpp /link /LIBPATH:"%CUDA_PATH%\lib\arm64" cuda.lib
// Run with DS41_N1X_PAGER_OVERLAP=0 and 1. "short" and "error" must exit 1.
#include "../native/windows/hvq_pager.cpp"

namespace {
DWORD caller;
HANDLE mapped;
const char *fault;
constexpr size_t skew = 32;
void require(bool condition) {
    if (!condition) std::exit(2);
}
}

extern "C" void n1x_pager_charge(int, uint64_t, int) {}
extern "C" int n1x_pager_read(void *stage, uint64_t capacity, uint64_t off, uint64_t size,
                               const char **payload) {
    require((GetCurrentThreadId() != caller) == config().overlap);
    if (config().overlap) require(WaitForSingleObject(mapped, 5000) == WAIT_OBJECT_0);
    require(!(uintptr_t(stage) & 4095) && capacity >= size + skew);
    if (fault && !std::strcmp(fault, "error")) return 0;
    char *data = static_cast<char *>(stage) + skew;
    *payload = data;
    bool short_read = fault && !std::strcmp(fault, "short");
    // Match cuda_pread_full's contract. A partial payload is a failed read.
    std::memset(data, int(off), size - unsigned(short_read));
    return !short_read;
}

int main(int argc, char **argv) {
    caller = GetCurrentThreadId();
    mapped = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    require(mapped != nullptr);
    std::vector<char> storage(6*MiB + 12288);
    buffer = storage.data();
    for (int epoch = 0; epoch < 2; ++epoch) {
        reader.open();
        for (unsigned i = 1; i <= 32; ++i) {
            Part p{};
            p.size = (i % 2 ? 4 : 6)*MiB;
            p.offset = i;
            fault = argc > 1 && i == 2 ? argv[1] : nullptr;
            reader.start(p);
            if (config().overlap) require(SetEvent(mapped) != 0);
            const char *data = reader.finish();
            require(!fault && data[0] == i && data[p.size-1] == i);
        }
        reader.close();
    }
    buffer = nullptr;
    CloseHandle(mapped);
    return 0;
}
