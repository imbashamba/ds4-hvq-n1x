// Serial, single-model 1214 hVQ experiment. Only linked into -ExpertPager.
// Stable virtual addresses keep captured kernels valid across replacements.
#define NOMINMAX
#include <windows.h>
#include <dxgi.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <cuda.h>
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "pdh.lib")
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <vector>

extern "C" int n1x_pager_read(void *, uint64_t, uint64_t, uint64_t, const char **);
extern "C" void n1x_pager_charge(int, uint64_t, int);

namespace {
constexpr uint64_t MiB = 1ull << 20, page = 2 * MiB;
constexpr unsigned first = 24, experts = 384;
using Clock = std::chrono::steady_clock;

[[noreturn]] void fail(const char *what) {
    // Once a page has moved, no fallback path may launch the next graph.
    std::fprintf(stderr, "[pager] fatal: %s\n", what);
    std::exit(1);
}
void check(CUresult result, const char *what) {
    if (result == CUDA_SUCCESS) return;
    const char *name = nullptr;
    cuGetErrorName(result, &name);
    std::fprintf(stderr, "[pager] %s: %d %s\n", what, int(result), name ? name : "");
    fail("CUDA mapping failed");
}
unsigned setting(const char *key, unsigned fallback, unsigned limit) {
    const char *s = std::getenv(key);
    if (!s) return fallback;
    char *end;
    auto val = std::strtoul(s, &end, 10);
    if (!*s || *end || val > limit) fail(key);
    return unsigned(val);
}
struct Config {
    bool enabled = std::getenv("DS41_N1X_RECLAIM_MIB") != nullptr;
    unsigned mib = setting("DS41_N1X_RECLAIM_MIB", 0, 16384);
    bool overlap = setting("DS41_N1X_PAGER_OVERLAP", 0, 1) != 0;
    unsigned reserve = setting("DS41_N1X_RESERVE_MIB", 0, 16384);
    unsigned gpu = setting("DS41_N1X_GPU_RESERVE_MIB", reserve, 16384);
    unsigned ram = setting("DS41_N1X_RAM_RESERVE_MIB", reserve, 32768);
    unsigned limit = setting("DS41_N1X_RECLAIM_LIMIT_MIB", mib, 16384);
    unsigned parking = setting("DS41_N1X_PARKING_MIB", 768, 4096);
    bool adaptive() const { return mib && (gpu || ram); }
    unsigned layers = setting("DS41_N1X_PAGER_LAYERS", 4, 15);
    // Nested layer ranges isolate allocation layout from the router split.
    unsigned mapped = setting("DS41_N1X_VMM_LAYERS", mib ? layers : 0, 15);
    unsigned splits = setting("DS41_N1X_SPLIT_LAYERS", layers, 15);
    bool pageable(unsigned il) const { return mib && il >= first && il < first + layers; }
    Config() {
        if (enabled && (layers < 2 || limit < mib || limit > (layers - 1) * 1024))
            fail("require at least two layers and reclaim <= limit <= 1024 MiB per layer after the first");
        if (enabled && (splits < layers || mapped > splits || (mib && mapped < layers)))
            fail("require paged layers <= VMM layers <= split layers");
        if (enabled)
            std::fprintf(stderr, "[pager] paged=%u mapped=%u splits=%u\n", mib ? layers : 0, mapped, splits);
    }
};
const Config &config() {
    static const Config c;
    return c;
}
struct Layer;
struct Part {
    Layer *owner;
    CUdeviceptr va;
    uint64_t size, offset, visit;
    CUmemGenericAllocationHandle handle;
    std::list<Part *>::iterator link;
};
struct Layer {
    CUdeviceptr base;
    uint64_t span, charged;
    int source;
    Part expert[experts];
    std::vector<Part> fixed;
};
Layer blobs[40];
std::list<Part *> pool[2];
CUmemAccessDesc access;
void *buffer;
uint64_t visit;
struct Stats {
    uint64_t calls, misses, bytes;
    double ms;
} stats;

auto &queue_for(const Part &p) { return pool[p.size == 6 * MiB]; }

void attach(Part &p, CUmemGenericAllocationHandle h) {
    check(cuMemMap(p.va, p.size, 0, h, 0), "map");
    p.handle = h;
}
void allocate(Part &p, CUdeviceptr va, uint64_t bytes, const CUmemAllocationProp &prop) {
    p.va = va;
    p.size = bytes;
    CUmemGenericAllocationHandle h;
    check(cuMemCreate(&h, bytes, &prop, 0), "create");
    attach(p, h);
}
void discard(Part &p) {
    if (!p.handle) return;
    check(cuMemUnmap(p.va, p.size), "unmap");
    check(cuMemRelease(p.handle), "release");
    p.handle = 0;
}

// Sampling is independent of model execution. Only the inference owner
// consumes a decision, either after router synchronization or while idle.
struct Reading {
    Clock::time_point at{};
    uint64_t used{}, available{};
    int64_t margin{};
    bool complete{true};
};

struct BudgetMonitor {
    PDH_HQUERY query{};
    PDH_HCOUNTER dedicated{}, shared{};
    uint64_t ceiling{};
    HANDLE wake{}, thread{};
    CUdevice device{};
    CUasyncCallbackHandle subscription{};
    decltype(&cuDeviceUnregisterAsyncNotification) unsubscribe{};
    SRWLOCK lock = SRWLOCK_INIT;
    std::atomic<bool> stopping{false}, pending{false};
    Reading latest{};

    // Never call the driver, read counters or wait in the callback.
    static void notify(CUasyncNotificationInfo *info, void *arg, CUasyncCallbackHandle) {
        if (!info || info->type != CU_ASYNC_NOTIFICATION_TYPE_OVER_BUDGET) return;
        auto &self = *static_cast<BudgetMonitor *>(arg);
        if (TryAcquireSRWLockShared(&self.lock)) {
            if (self.wake) SetEvent(self.wake);
            ReleaseSRWLockShared(&self.lock);
        }
    }

    void start() {
        if (thread) return;
        check(cuCtxGetDevice(&device), "device");
        if (config().gpu) init_adapter();
        wake = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!wake) fail("budget monitor event");
        HMODULE driver = GetModuleHandleW(L"nvcuda.dll");
        if (driver && config().gpu && setting("DS4_N1X_BUDGET_NOTIFY", 1, 1)) {
            auto reg = reinterpret_cast<decltype(&cuDeviceRegisterAsyncNotification)>(
                GetProcAddress(driver, "cuDeviceRegisterAsyncNotification"));
            unsubscribe = reinterpret_cast<decltype(unsubscribe)>(
                GetProcAddress(driver, "cuDeviceUnregisterAsyncNotification"));
            if (reg && unsubscribe && reg(device, notify, this, &subscription) != CUDA_SUCCESS)
                subscription = nullptr;
        }
        stopping.store(false);
        thread = CreateThread(nullptr, 0, watch, this, 0, nullptr);
        if (!thread) fail("budget monitor thread");
        std::fprintf(stderr, "[pager] monitor=500ms notify=%d gpu_reserve_mib=%u ram_reserve_mib=%u limit_mib=%u\n",
                     int(subscription != nullptr), config().gpu, config().ram, config().limit);
    }
    void close() {
        if (!thread) return;
        stopping.store(true);
        SetEvent(wake);
        if (WaitForSingleObject(thread, INFINITE) != WAIT_OBJECT_0) fail("monitor join");
        CloseHandle(thread);
        thread = nullptr;
        if (subscription && unsubscribe(device, subscription) != CUDA_SUCCESS)
            fail("budget notification unsubscribe");
        subscription = nullptr;
        AcquireSRWLockExclusive(&lock);
        CloseHandle(wake);
        wake = nullptr;
        ReleaseSRWLockExclusive(&lock);
        if (query) PdhCloseQuery(query);
        query = nullptr;
        pending.store(false);
    }

    void init_adapter() {
        LUID luid{};
        unsigned mask;
        check(cuDeviceGetLuid(reinterpret_cast<char *>(&luid), &mask, device), "LUID");
        IDXGIFactory1 *factory = nullptr;
        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) fail("DXGI factory");
        uint64_t total = 0;
        for (UINT i = 0; ; ++i) {
            IDXGIAdapter1 *adapter = nullptr;
            if (FAILED(factory->EnumAdapters1(i, &adapter))) break;
            DXGI_ADAPTER_DESC1 desc{};
            if (SUCCEEDED(adapter->GetDesc1(&desc)) && !std::memcmp(&desc.AdapterLuid, &luid, sizeof luid))
                total = desc.DedicatedVideoMemory + desc.SharedSystemMemory;
            adapter->Release();
        }
        factory->Release();
        if (!total || total <= config().gpu * MiB) fail("DXGI capacity");
        ceiling = total - config().gpu * MiB;
        if (PdhOpenQueryW(nullptr, 0, &query)) fail("adapter counters");
        auto add = [&](const wchar_t *name, PDH_HCOUNTER *counter) {
            wchar_t path[256];
            swprintf_s(path, L"\\GPU Adapter Memory(luid_0x%08x_0x%08x_phys_0)\\%s",
                       unsigned(luid.HighPart), unsigned(luid.LowPart), name);
            if (PdhAddEnglishCounterW(query, path, 0, counter)) fail("add GPU counter");
        };
        add(L"Dedicated Usage", &dedicated);
        add(L"Shared Usage", &shared);
        std::fprintf(stderr, "[pager] capacity_mib=%llu reserve_mib=%u ceiling_mib=%llu\n",
                     total/MiB, config().gpu, ceiling/MiB);
    }
    static DWORD WINAPI watch(void *arg) {
        auto &self = *static_cast<BudgetMonitor *>(arg);
        while (!self.stopping.load()) {
            self.sample();
            DWORD status = WaitForSingleObject(self.wake, 500);
            if (status == WAIT_FAILED) return 1; // a stale reading never authorizes growth
        }
        return 0;
    }

    void sample() {
        Reading value{};
        value.at = Clock::now();
        value.margin = INT64_MAX;
        auto read = [](PDH_HCOUNTER c, uint64_t &bytes) {
            PDH_FMT_COUNTERVALUE v{};
            if (PdhGetFormattedCounterValue(c, PDH_FMT_LARGE, nullptr, &v) ||
                (v.CStatus != PDH_CSTATUS_VALID_DATA && v.CStatus != PDH_CSTATUS_NEW_DATA) ||
                v.largeValue < 0) return false;
            bytes = uint64_t(v.largeValue);
            return true;
        };
        if (config().gpu) {
            uint64_t local, system;
            if (PdhCollectQueryData(query) || !read(dedicated, local) || !read(shared, system)) {
                value.complete = false;
                value.margin = 0;
            } else {
                value.used = local + system;
                value.margin = int64_t(ceiling) - int64_t(value.used);
            }
        }
        if (config().ram) {
            MEMORYSTATUSEX mem{};
            mem.dwLength = sizeof mem;
            int64_t host = 0;
            if (GlobalMemoryStatusEx(&mem)) {
                value.available = mem.ullAvailPhys < mem.ullAvailPageFile ? mem.ullAvailPhys : mem.ullAvailPageFile;
                host = int64_t(value.available) - int64_t(config().ram * MiB);
            } else value.complete = false;
            if (host < value.margin) value.margin = host;
        }
        AcquireSRWLockExclusive(&lock);
        latest = value;
        pending.store(true);
        ReleaseSRWLockExclusive(&lock);
    }
    Reading snapshot() {
        // Parking runs only at request boundaries. Leave the sample queued
        // for the owner to consume at the next safe mapping boundary.
        AcquireSRWLockShared(&lock);
        Reading r = latest;
        ReleaseSRWLockShared(&lock);
        return r;
    }
    bool take(Reading &value) {
        if (!pending.load() || !TryAcquireSRWLockExclusive(&lock)) return false;
        value = latest;
        pending.store(false);
        ReleaseSRWLockExclusive(&lock);
        return true;
    }
} monitor;

struct Pressure {
    uint64_t freed{}, growth{}, parked_extra{};
    Clock::time_point last{}, quiet{}, next_growth{};
    bool limited{};

    // An existing parked tensor is already in the live usage counters.
    // Only charge the *increase* against headroom. The tighter enabled
    // reserve wins on UMA. Never add GPU headroom to host headroom.
    uint64_t parking_budget(uint64_t base, uint64_t host_room, const Reading &r,
                            Clock::time_point now) const {
        uint64_t cap = config().parking * MiB;
        if (host_room < cap) cap = host_room;
        if (cap <= base || !r.complete || r.at == Clock::time_point{} ||
            now - r.at > std::chrono::seconds(1)) return base;
        const uint64_t limit = config().limit * MiB;
        const uint64_t spare = freed < limit ? limit - freed : 0;
        const int64_t room = r.margin + int64_t(spare + parked_extra) - int64_t(128*MiB);
        if (room <= 0) return base;
        const uint64_t allowed = base + uint64_t(room) / MiB * MiB;
        return allowed < cap ? allowed : cap;
    }
    void note_parking(uint64_t base, uint64_t used) {
        uint64_t extra = used > base ? used - base : 0;
        if (extra > parked_extra) {
            // Do not spend the same headroom restoring weights. Require a
            // new quiet period after retaining additional checkpoints.
            growth = 0;
            quiet = {};
        }
        parked_extra = extra;
    }

    void update(bool idle = false) {
        Reading r;
        if (!monitor.take(r)) return;
        apply(r, Clock::now(), idle);
    }
    void apply(const Reading &r, Clock::time_point now, bool idle) {
        using namespace std::chrono;
        if (r.at - last > seconds(1)) {
            quiet = {};
            growth = 0;
        }
        last = r.at;
        if (now - r.at > seconds(1)) {
            quiet = {};
            growth = 0;
            return;
        }
        if (r.margin > int64_t(512*MiB)) {
            if (quiet == Clock::time_point{}) quiet = r.at;
            if (r.at - quiet >= seconds(3) && r.at >= next_growth) {
                growth = 128*MiB;
                next_growth = r.at + milliseconds(500);
            }
            limited = false;
            return;
        }
        quiet = {};
        growth = 0;
        if (r.margin >= 0) {
            limited = false;
            return;
        }

        // Never evict the current router's selections. Keep capacity for a
        // full layer even when a pressure spike outlasts the reclaim budget.
        uint64_t before = freed;
        uint64_t goal = freed + uint64_t(-r.margin) + 128*MiB;
        while (freed < goal && freed < config().limit*MiB) {
            Part *victim = nullptr;
            for (auto &q : pool) {
                if (q.size() <= experts) continue;
                for (auto *p : q) {
                    if (!idle && p->visit == visit) continue;
                    if (!victim || p->visit < victim->visit) victim = p;
                    break;
                }
            }
            if (!victim) break;
            queue_for(*victim).erase(victim->link);
            discard(*victim);
            freed += victim->size;
            victim->owner->charged -= victim->size;
            n1x_pager_charge(victim->owner->source, victim->size, 1);
        }
        if (before != freed || !limited)
            std::fprintf(stderr, "[pager] gpu_mib=%llu ram_mib=%llu reclaimed_mib=%llu limit=%d idle=%d\n",
                         r.used/MiB, r.available/MiB, freed/MiB, int(freed < goal), int(idle));
        limited = freed < goal;
    }
} pressure;

// One reader, one pinned buffer. The serial server cannot submit the next
// miss until the upload completes. Keep CUDA calls on the inference thread.
struct PagerRead {
    PTP_WORK work{};
    uint64_t offset{}, bytes{};
    const char *payload{};
    bool ok{};

    void read() {
        void *stage = reinterpret_cast<void *>((uintptr_t(buffer) + 4095) & ~uintptr_t(4095));
        ok = n1x_pager_read(stage, 6 * MiB + 8192, offset, bytes, &payload) != 0;
    }
    static void CALLBACK run(PTP_CALLBACK_INSTANCE, void *context, PTP_WORK) {
        static_cast<PagerRead *>(context)->read();
    }
    void open() {
        if (config().overlap) {
            work = CreateThreadpoolWork(run, this, nullptr);
            if (!work) fail("create GGUF reader");
        }
        std::fprintf(stderr, "[pager] overlap=%d\n", int(work != nullptr));
    }
    void start(const Part &p) {
        offset = p.offset;
        bytes = p.size;
        payload = nullptr;
        ok = false;
        if (work) SubmitThreadpoolWork(work);
        else read();
    }
    const char *finish() {
        if (work) WaitForThreadpoolWorkCallbacks(work, FALSE);
        if (!ok || !payload) fail("GGUF read");
        return payload;
    }
    void close() {
        if (!work) return;
        WaitForThreadpoolWorkCallbacks(work, FALSE);
        CloseThreadpoolWork(work);
        work = nullptr;
    }
} reader;

void refill(Part &p) {
    auto &q = queue_for(p);
    auto it = q.begin();
    while (it != q.end() && (*it)->visit == visit) ++it;
    if (it == q.end()) fail("no unprotected victim");
    Part &old = **it;
    reader.start(p);
    const char *data = config().overlap ? nullptr : reader.finish();
    CUmemGenericAllocationHandle fresh{};
    if (pressure.growth >= p.size && Clock::now() - pressure.last <= std::chrono::seconds(1)) {
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location = access.location;
        if (cuMemCreate(&fresh, p.size, &prop, 0) != CUDA_SUCCESS) {
            pressure.growth = 0;
            pressure.quiet = {};
        }
    }
    if (fresh) {
        attach(p, fresh);
        p.owner->charged += p.size;
        n1x_pager_charge(p.owner->source, p.size, 0);
        pressure.freed -= p.size;
        pressure.growth -= p.size;
        p.link = q.insert(q.end(), &p);
    } else {
        check(cuMemUnmap(old.va, old.size), "evict");
        attach(p, old.handle);
        old.handle = 0;
        old.owner->charged -= old.size;
        p.owner->charged += p.size;
        *it = &p;
        p.link = it;
    }
    check(cuMemSetAccess(p.va, p.size, &access, 1), "restore access");
    if (!data) data = reader.finish();
    check(cuMemcpyHtoD(p.va, data, p.size), "upload");
    stats.misses++;
    stats.bytes += p.size;
}
} // namespace

extern "C" uint64_t n1x_pager_chat_budget(uint64_t base, uint64_t host_room) {
    if (!monitor.thread || config().parking * MiB <= base) return base;
    const auto r = monitor.snapshot();
    return pressure.parking_budget(base, host_room, r, Clock::now());
}

extern "C" void n1x_pager_parked(uint64_t base, uint64_t used) {
    pressure.note_parking(base, used);
}

extern "C" int n1x_pager_enabled() { return config().enabled; }
extern "C" int n1x_pager_layer(uint32_t il) {
    return config().enabled && il >= first && il < first + config().splits;
}

extern "C" char *n1x_pager_alloc(const void *map, uint64_t offset, uint64_t bytes, int src) {
    if (!config().enabled || !config().mapped || bytes < 2048 * MiB || bytes > 3072 * MiB) return nullptr;
    const char *raw = static_cast<const char *>(map) + offset;
    uint32_t header[4];
    std::memcpy(header, raw, sizeof header);
    unsigned il = header[2];
    if (std::memcmp(raw, "DQVL", 4) || header[1] != 3 || header[3] != experts ||
        il < first || il >= first + config().mapped) return nullptr;
    auto &l = blobs[il];
    if (l.base) fail("duplicate layer");
    uint64_t table[experts * 3 + 1];
    std::memcpy(table, raw + 16, experts * 24);
    table[experts * 3] = bytes;
    if (table[0] < 16 + experts * 24) fail("DQVL offsets");
    for (unsigned i = 0; i < experts * 3; ++i)
        if (table[i] >= table[i+1]) fail("DQVL layout");

    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    check(cuCtxGetDevice(&prop.location.id), "device");
    size_t granularity;
    check(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "granularity");
    if (page % granularity) fail("unsupported page size");
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (!buffer && config().mib) {
        check(cuMemAllocHost(&buffer, 6 * MiB + 12288), "staging buffer");
        reader.open();
    }
    l.source = src;
    l.span = (bytes + page - 1) / page * page;
    check(cuMemAddressReserve(&l.base, l.span, page, 0, 0), "reserve");
    uint64_t cursor = 0;
    auto permanent = [&](uint64_t end) {
        if (cursor < end) allocate(l.fixed.emplace_back(), l.base + cursor, end - cursor, prop);
    };
    for (unsigned e = 0; e < experts; ++e) {
        auto &p = l.expert[e];
        uint64_t begin = (table[e*3] + page - 1) / page * page;
        uint64_t end = table[e*3+3] / page * page;
        if (end - begin != 4 * MiB && end - begin != 6 * MiB) fail("expert size");
        permanent(begin);
        allocate(p, l.base + begin, end - begin, prop);
        p.owner = &l;
        p.offset = offset + begin;
        cursor = end;
    }
    permanent(l.span);
    check(cuMemSetAccess(l.base, l.span, &access, 1), "initial access");
    return reinterpret_cast<char *>(l.base);
}

extern "C" uint64_t n1x_pager_commit(char *base) {
    for (unsigned il = first; il < first + config().mapped; ++il) {
        auto &l = blobs[il];
        if (l.base != reinterpret_cast<CUdeviceptr>(base)) continue;
        uint64_t released = 0;
        // The persistent decode kernels read the codebooks in expert zero
        // before consulting the router. Keep all its matrices permanently mapped.
        // Fully backed control layers have identical VMM geometry but never
        // donate a handle to the pager or participate in replacement.
        if (config().pageable(il)) for (unsigned i = 1; i < experts; ++i) {
            auto &p = l.expert[i];
            if (released * config().layers < config().mib * MiB) {
                discard(p);
                released += p.size;
            } else {
                auto &q = queue_for(p);
                p.link = q.insert(q.end(), &p);
            }
        }
        pressure.freed += released;
        l.charged = l.span - released;
        n1x_pager_charge(l.source, l.charged, 0);
        std::fprintf(stderr, "[pager] layer=%u released_mib=%llu backed_mib=%llu\n",
                     il, released / MiB, l.charged / MiB);
        if (config().adaptive() && !monitor.thread) {
            bool ready = true;
            for (unsigned k = first; k < first + config().layers; ++k)
                if (!blobs[k].charged) ready = false;
            if (ready) monitor.start();
        }
        return released;
    }
    fail("unknown allocation");
}

extern "C" int n1x_pager_ensure(uint32_t il, const int32_t *ids, uint32_t rows) {
    if (!config().pageable(il)) return 1;
    auto start = Clock::now();
    auto &l = blobs[il];
    if (!l.charged) fail("selected layer missing from flat GGUF staging");
    ++visit;
    Part *selected[experts];
    unsigned n = 0;
    for (uint64_t i = 0; i < uint64_t(rows)*6; ++i) {
        if (unsigned(ids[i]) >= experts) fail("router ID");
        auto &p = l.expert[ids[i]];
        if (!ids[i] || p.visit == visit) continue;
        p.visit = visit;
        selected[n++] = &p;
    }
    if (config().adaptive()) pressure.update();
    for (unsigned i = 0; i < n; ++i) {
        Part &p = *selected[i];
        if (!p.handle) refill(p);
        auto &q = queue_for(p);
        q.splice(q.end(), q, p.link);
    }
    ++stats.calls;
    stats.ms += std::chrono::duration<double, std::milli>(Clock::now()-start).count();
    return 1;
}

extern "C" void n1x_pager_report(const char *phase) {
    if (!stats.calls) return;
    std::fprintf(stderr, "[pager] phase=%s calls=%llu misses=%llu mib=%llu service_ms=%.2f\n",
                 phase, stats.calls, stats.misses, stats.bytes/MiB, stats.ms);
    if (config().adaptive()) std::fprintf(stderr, "[pager] current_reclaim_mib=%llu\n", pressure.freed / MiB);
    stats = {};
}

// The Rust serial owner calls this after all request work has drained.
extern "C" uint32_t n1x_pager_idle(uint32_t wait_ms) {
    if (!monitor.thread) return wait_ms;
    pressure.update(true);
    return wait_ms && wait_ms < 500 ? wait_ms : 500;
}

extern "C" void n1x_pager_release() {
    monitor.close();
    reader.close();
    for (auto &q : pool) q.clear();
    for (auto &l : blobs) {
        if (!l.base) continue;
        for (auto &p : l.expert) discard(p);
        for (auto &p : l.fixed) discard(p);
        check(cuMemAddressFree(l.base, l.span), "free");
        if (l.charged) n1x_pager_charge(l.source, l.charged, 1);
        l = {};
    }
    if (buffer) check(cuMemFreeHost(buffer), "free staging");
    buffer = nullptr;
    pressure = {};
}
