#include "../native/windows/n1x_schedule.h"
#include <assert.h>

int main(void) {
    double ms[6] = {0};
    n1x_schedule s = {0};
    assert(n1x_pick(&s, ms, 1, 1, 1) == 3);
    n1x_observe(&s, 3, 3);
    assert(n1x_pick(&s, ms, 1, 1, 1) == 5);
    assert(n1x_pick(&s, ms, 1, 0, 0) == 3);
    n1x_observe(&s, 5, 4);
    assert(n1x_pick(&s, ms, 1, 1, 1) == 5);
    n1x_observe(&s, 5, 1);
    assert(n1x_pick(&s, ms, 1, 1, 1) == 3);
    n1x_observe(&s, 3, 0);
    assert(n1x_pick(&s, ms, 1, 1, 1) == 2);
    n1x_observe(&s, 2, 2);
    assert(n1x_pick(&s, ms, 1, 1, 1) == 2);
    n1x_observe(&s, 2, 2);
    assert(n1x_pick(&s, ms, 1, 1, 1) == 3);
    assert(n1x_pick(&s, ms, 0, 1, 1) == 2);
    assert(s.rounds[2] == 2 && s.rounds[3] == 2 && s.rounds[5] == 2);

    n1x_replay(ms, 3, NAN);
    n1x_replay(ms, 3, -1);
    n1x_replay(ms, 4, 80);
    assert(ms[3] == 0 && ms[4] == 0);
    n1x_replay(ms, 2, 10000);
    assert(ms[2] == 66);
    for (int i = 0; i < 32; ++i) n1x_replay(ms, 3, 110);
    assert(n1x_pick(&s, ms, 1, 1, 1) == 2);
    n1x_schedule next = {0};
    assert(n1x_pick(&next, ms, 1, 1, 1) == 3);
    return 0;
}
