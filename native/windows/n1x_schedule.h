/* Windows hVQ sampled text. Only replay times survive a request, on the
 * owning serial engine. Never carry acceptance or token data across prompts. */
#ifndef DS4_N1X_SCHEDULE_H
#define DS4_N1X_SCHEDULE_H

#include <math.h>
#include <stdint.h>

typedef struct {
    uint32_t width, full, missed;
    uint32_t rounds[6];
} n1x_schedule;

/* Approximate round times (draft included) from the N1X width controls.
 * A replay replaces 1/8 of the estimate. Limit the effect of I/O stalls. */
static double n1x_price(const double ms[6], uint32_t k) {
    if (ms[k] > 0) return ms[k];
    return 40.0 + 12.0 * k;
}

static void n1x_replay(double ms[6], uint32_t k, double elapsed) {
    if ((k != 2 && k != 3 && k != 5) || !(elapsed > 0) || !isfinite(elapsed)) return;
    const double old = n1x_price(ms, k);
    const double delta = fmin(old * 0.25, fmax(-old * 0.25, elapsed - old));
    ms[k] = old + delta * 0.125;
}

static void n1x_observe(n1x_schedule *s, uint32_t k, uint32_t accepted) {
    s->rounds[k]++;
    s->width = k;
    s->full = accepted == k ? s->full + 1 : 0;
    s->missed = accepted < 2 ? s->missed + 1 : 0;
}

/* Start in the middle. Keep a graph hot through isolated misses. Widen
 * only if the predicted extra tokens repay the extra time per round. */
static uint32_t n1x_pick(const n1x_schedule *s, const double ms[6], float p3, float p4, float p5) {
    if (!s->width) return 3;
    if (s->missed >= 2) return 2;
    if (s->width == 2) {
        if (s->full >= 2 && (3.0 + p3) * n1x_price(ms, 2) > 3.0 * n1x_price(ms, 3)) return 3;
        return 2;
    }
    if (s->width == 5 && !s->missed && p4 >= 0.5f) return 5;
    if (s->full && (4.0 + p4 * (1.0 + p5)) * n1x_price(ms, 3) > 4.0 * n1x_price(ms, 5)) return 5;
    return 3;
}

#endif
