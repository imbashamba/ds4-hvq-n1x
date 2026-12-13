// Policy for splittable text completions on the native Windows CUDA endpoint.
#[repr(C)]
pub struct PrefillController {
    target_ms: i32,
    short_turns: u32,
    rows_per_ms: f64,
}

#[no_mangle]
pub extern "C" fn n1x_prefill_init() -> PrefillController {
    PrefillController {
        target_ms: std::env::var("DS4_N1X_PREFILL_TARGET_MS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0),
        short_turns: 0,
        rows_per_ms: 0.0,
    }
}

#[no_mangle]
pub extern "C" fn n1x_prefill_observe(state: &mut PrefillController, rows: u64, us: u64) {
    // Short cache hits and the last few rows of a prompt mostly measure fixed costs.
    if rows >= 128 && us > 0 {
        let rate = rows as f64 * 1000.0 / us as f64;
        state.rows_per_ms = if state.rows_per_ms == 0.0 {
            rate
        } else {
            (3.0 * state.rows_per_ms + rate) / 4.0
        };
    }
}

#[no_mangle]
pub extern "C" fn n1x_prefill_share(
    state: &mut PrefillController,
    cap: i32,
    active: i32,
    shortest: i32,
    n_decoding: i32,
) -> i32 {
    const MAX_SHORT_TURNS: u32 = 8;
    if cap <= 1 || active < 2 || shortest == i32::MAX || state.target_ms <= 0 {
        state.short_turns = 0;
        return cap;
    }
    let budget = if state.rows_per_ms > 0.0 {
        (state.target_ms as f64 * state.rows_per_ms) as i32
    } else {
        512
    };
    let share = (budget.clamp(1, cap) / active).max(1);
    if (n_decoding == 0 && shortest > share) || state.short_turns >= MAX_SHORT_TURNS {
        state.short_turns = 0;
        return cap;
    }
    state.short_turns += 1;
    // Small batches reuse each expert read across fewer rows. Match the
    // short peer so its turn adds little work to the next wide prefill.
    if n_decoding > 0 {
        1
    } else {
        shortest.clamp(1, share)
    }
}

// Keep the earlier rollback point near the end on 4K sweeps. Moving it
// must not split a prompt that already fits or add another expert sweep.
#[no_mangle]
pub extern "C" fn n1x_checkpoint_offset(remaining: i32, batch: i32, ubatch: i32) -> i32 {
    const WIDE: i32 = 4096;
    const HALF: i32 = WIDE / 2;
    const LAST: i32 = 4;
    let default = batch.min(ubatch.saturating_add(LAST));
    if batch != WIDE || ubatch != WIDE || remaining <= WIDE {
        return default;
    }
    let tail = remaining % WIDE;
    if (LAST + 1..=HALF).contains(&tail) {
        HALF
    } else {
        default
    }
}

// Admit one complete prefix sweep followed by the original rollback tile.
// Keep the same minimum tail and mask budget as a normal layer sweep.
#[no_mangle]
pub extern "C" fn n1x_join_rows(pos: i32, remaining: i32, cap: i32) -> i32 {
    const TILE: i32 = 2048;
    const MAX_END: i32 = 12 * TILE;
    const MIN_TAIL: i32 = 128;
    if pos < 0 || remaining < 2 * TILE || pos.saturating_add(remaining) > MAX_END {
        return 0;
    }
    let prefix = remaining - TILE;
    if prefix > cap || (1..MIN_TAIL).contains(&(prefix % TILE)) {
        return 0;
    }
    prefix
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_preserves_rollback_tile() {
        assert_eq!(n1x_join_rows(1, 9112, 8192), 7064);
        assert_eq!(n1x_join_rows(16385, 4250, 4096), 2202);
        assert_eq!(n1x_join_rows(16385, 4250, 2048), 0);
        assert_eq!(n1x_join_rows(1, 4095, 8192), 0);
        assert_eq!(n1x_join_rows(1, 4096, 8192), 2048);
        assert_eq!(n1x_join_rows(1, 4223, 8192), 0);
        assert_eq!(n1x_join_rows(1, 4224, 8192), 2176);
        assert_eq!(n1x_join_rows(1, 10241, 8192), 0);
        assert_eq!(n1x_join_rows(20481, 4096, 4096), 0);
    }

    #[test]
    fn rollback_keeps_sweep_count() {
        assert_eq!(n1x_checkpoint_offset(5693, 4096, 4096), 2048);
        assert_eq!(n1x_checkpoint_offset(3985, 4096, 4096), 4096);
        assert_eq!(n1x_checkpoint_offset(5693, 2048, 2048), 2048);
        assert_eq!(n1x_checkpoint_offset(5693, 4096, 1024), 1028);
        for rows in 4097..=16384 {
            let offset = n1x_checkpoint_offset(rows, 4096, 4096);
            let sweeps = (rows - offset + 4095) / 4096 + 1;
            assert_eq!(sweeps, (rows + 4095) / 4096);
        }
    }

    #[test]
    fn shares_only_when_a_peer_can_finish_or_is_decoding() {
        let mut state = PrefillController {
            target_ms: 2000,
            short_turns: 0,
            rows_per_ms: 0.0,
        };
        assert_eq!(n1x_prefill_share(&mut state, 8192, 2, 16, 0), 16);
        n1x_prefill_observe(&mut state, 8192, 64_000_000);
        n1x_prefill_observe(&mut state, 1, 1);
        assert_eq!(n1x_prefill_share(&mut state, 8192, 2, 16, 0), 16);
        assert_eq!(n1x_prefill_share(&mut state, 8192, 2, 5000, 0), 8192);
        assert_eq!(n1x_prefill_share(&mut state, 8192, 2, 5000, 1), 1);
        assert_eq!(n1x_prefill_share(&mut state, 8192, 1, 1, 1), 8192);
        for _ in 0..8 {
            assert_eq!(n1x_prefill_share(&mut state, 8192, 2, 5000, 1), 1);
        }
        assert_eq!(n1x_prefill_share(&mut state, 8192, 2, 5000, 1), 8192);
        assert_eq!(n1x_prefill_share(&mut state, 8192, 2, 129, 0), 8192);
        state.target_ms = 1;
        assert_eq!(n1x_prefill_share(&mut state, 8192, 4, 0, 1), 1);
    }
}
