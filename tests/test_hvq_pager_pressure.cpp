// Standalone ARM64 MSVC test. Same build command as test_hvq_pager_read.cpp,
// substituting this filename. No model, CUDA context or memory pressure needed.
#include "../native/windows/hvq_pager.cpp"

namespace {
uint64_t released;
void require(bool ok) {
    if (!ok) std::exit(2);
}
}

extern "C" void n1x_pager_charge(int, uint64_t bytes, int release) {
    require(release);
    released += bytes;
}
extern "C" int n1x_pager_read(void *, uint64_t, uint64_t, uint64_t, const char **) {
    std::exit(2);
}

int main() {
    using namespace std::chrono;
    _putenv_s("DS41_N1X_RECLAIM_MIB", "1024");
    _putenv_s("DS41_N1X_RECLAIM_LIMIT_MIB", "1032");
    _putenv_s("DS41_N1X_PAGER_LAYERS", "4");
    _putenv_s("DS41_N1X_RESERVE_MIB", "3584");
    _putenv_s("DS41_N1X_RAM_RESERVE_MIB", "0");
    _putenv_s("DS41_N1X_PARKING_MIB", "1280");
    require(config().ram == 0 && config().gpu == 3584 && config().adaptive());
    require(n1x_pager_idle(0) == 0 && n1x_pager_idle(25) == 25);
    pressure.freed = config().mib * MiB;
    auto time = Clock::now();
    const uint64_t base = 768*MiB;
    Reading current{};
    current.at = time;
    current.margin = 800*MiB;
    require(pressure.parking_budget(base, 2048*MiB, current, time) == 1280*MiB);
    require(pressure.parking_budget(base, 900*MiB, current, time) == 900*MiB);
    require(pressure.parking_budget(base, 2048*MiB, current, time + seconds(2)) == base);
    current.complete = false;
    require(pressure.parking_budget(base, 2048*MiB, current, time) == base);
    current.complete = true;
    current.margin = 128*MiB;
    // Only eight MiB of additional reclaim is permitted in this fixture.
    require(pressure.parking_budget(base, 2048*MiB, current, time) == base + 8*MiB);
    pressure.growth = 128*MiB;
    pressure.quiet = time;
    pressure.note_parking(base, 900*MiB);
    require(!pressure.growth && pressure.quiet == Clock::time_point{});
    require(pressure.parking_budget(base, 2048*MiB, current, time) == 908*MiB);
    current.margin = -int64_t(256*MiB);
    require(pressure.parking_budget(base, 2048*MiB, current, time) == base);
    pressure.note_parking(base, 0);
    require(!pressure.parked_extra);
    auto sample = [&](int margin, int delta, bool idle = false) {
        time += milliseconds(delta);
        Reading r{};
        r.margin = int64_t(margin) * int64_t(MiB);
        r.at = time;
        pressure.apply(r, time, idle);
    };
    for (int i = 0; i < 6; ++i) sample(513, 500);
    require(!pressure.growth);
    sample(513, 500);
    require(pressure.growth == 128*MiB);
    pressure.growth -= 4*MiB;
    sample(513, 10);
    require(pressure.growth == 124*MiB);
    sample(513, 1500); // Lost readings must invalidate unused growth.
    require(!pressure.growth);
    for (int i = 0; i < 6; ++i) sample(513, 500);
    require(pressure.growth == 128*MiB);
    sample(512, 500);
    require(!pressure.growth);

    // Empty handles make discard a no-op while exercising real victim selection.
    Layer owner{};
    std::vector<Part> parts(experts + 3);
    for (auto &p : parts) {
        p.size = 4*MiB;
        p.owner = &owner;
        owner.charged += p.size;
        auto &q = queue_for(p);
        p.link = q.insert(q.end(), &p);
    }
    parts.front().visit = ++visit;
    Reading old{};
    old.margin = -int64_t(64*MiB);
    old.at = time;
    pressure.apply(old, time + seconds(2), true);
    require(!released);
    sample(-64, 500);
    require(pressure.limited && !pressure.growth && released == 8*MiB);
    require(pressure.freed == 1032*MiB && pool[0].front() == &parts.front());
    sample(-64, 500, true);
    require(released == 8*MiB);
    // Simulate a page restored on demand. An idle owner can now evict it.
    pressure.freed -= 4*MiB;
    sample(-64, 500, true);
    require(released == 12*MiB && pool[0].front() != &parts.front());
    require(owner.charged + released == parts.size()*4*MiB);
    sample(0, 500);
    require(!pressure.limited && !pressure.growth);
    return 0;
}
