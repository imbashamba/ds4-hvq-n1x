// One step maps about 3328 MiB. The 4 GiB gap avoids a resize loop.
const LOW_MIB: i64 = 4096;
const HIGH_MIB: i64 = 8192;
const STABLE_POLLS: u32 = 5;

// (layers, bytes per expert triplet, slot change). Fitted on Guide and Rust.
// Apply as a set only to the seven 1017 UD-IQ2_XXS banks.
const BANKS: [(usize, usize, i32); 7] = [
    (1, 8_478_720, 100),
    (6, 8_017_920, 30),
    (3, 7_649_280, 60),
    (10, 9_861_120, 100),
    (5, 10_598_400, -50),
    (10, 12_072_960, -242),
    (5, 11_335_680, 80),
];

#[no_mangle]
extern "C" fn n1x_bank_shift(index: usize, layers: usize, bytes: usize) -> i32 {
    match BANKS.get(index) {
        Some(&(count, stride, delta)) if count == layers && stride == bytes => delta,
        _ => 0,
    }
}

#[no_mangle]
unsafe extern "C" fn n1x_cache_next(
    level: i32,
    ceiling: i32,
    free_mib: i64,
    stable: *mut u32,
) -> i32 {
    // A null counter rechecks a pending transition after waiting for decode.
    let mut pending = STABLE_POLLS - 1;
    let stable = stable.as_mut().unwrap_or(&mut pending);
    if free_mib < HIGH_MIB || level >= ceiling {
        *stable = 0;
        return if (0..=LOW_MIB).contains(&free_mib) {
            (level - 1).max(0)
        } else {
            level
        };
    }
    *stable += 1;
    if *stable < STABLE_POLLS {
        return level;
    }
    *stable = 0;
    level + 1
}

// WDDM reports a larger CUDA budget that did not track VMM releases.
// Read device-wide dedicated memory from the system NVML driver instead.
#[cfg(windows)]
mod nvml {
    use std::ffi::{c_char, c_void};
    use std::sync::OnceLock;

    #[repr(C)]
    #[derive(Default)]
    struct Memory {
        total: u64,
        free: u64,
        used: u64,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExA(path: *const c_char, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    type Init = unsafe extern "C" fn() -> i32;
    type Device = unsafe extern "C" fn(u32, *mut usize) -> i32;
    type Query = unsafe extern "C" fn(usize, *mut Memory) -> i32;

    // The dedicated server owns one NVML reference for its process lifetime.
    unsafe fn open() -> Option<(usize, Query)> {
        const SYSTEM32: u32 = 0x800;
        let lib = LoadLibraryExA(c"nvml.dll".as_ptr(), std::ptr::null_mut(), SYSTEM32);
        if lib.is_null() {
            return None;
        }
        let init = GetProcAddress(lib, c"nvmlInit_v2".as_ptr());
        let device = GetProcAddress(lib, c"nvmlDeviceGetHandleByIndex_v2".as_ptr());
        let query = GetProcAddress(lib, c"nvmlDeviceGetMemoryInfo".as_ptr());
        if init.is_null() || device.is_null() || query.is_null() {
            return None;
        }
        let mut handle = 0;
        if std::mem::transmute::<_, Init>(init)() != 0
            || std::mem::transmute::<_, Device>(device)(0, &mut handle) != 0
        {
            return None;
        }
        Some((handle, std::mem::transmute::<_, Query>(query)))
    }

    #[no_mangle]
    extern "C" fn n1x_gpu_free_mib() -> i64 {
        static DRIVER: OnceLock<Option<(usize, Query)>> = OnceLock::new();
        let Some((device, query)) = *DRIVER.get_or_init(|| unsafe { open() }) else {
            return -1;
        };
        let mut memory = Memory::default();
        if unsafe { query(device, &mut memory) } != 0 || memory.free > memory.total {
            return -1;
        }
        (memory.free >> 20) as i64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_other_bank_shapes() {
        for (i, &(layers, bytes, delta)) in BANKS.iter().enumerate() {
            assert_eq!(n1x_bank_shift(i, layers, bytes), delta);
            assert_eq!(n1x_bank_shift(i, layers + 1, bytes), 0);
            assert_eq!(n1x_bank_shift(i, layers, bytes + 1), 0);
        }
        assert_eq!(n1x_bank_shift(BANKS.len(), 1, 8_478_720), 0);
    }

    #[test]
    fn shifted_banks_fit_all_levels() {
        // One spare after the last slot. Each projection rounds independently.
        const MIB: usize = 1 << 20;
        const PAGE: usize = 2 * MIB;
        let total: usize = BANKS
            .iter()
            .map(|(layers, stride, _)| layers * stride)
            .sum();
        let mut previous = [0; BANKS.len()];
        for budget in [48640, 51968, 55296, 58624] {
            let mut before = 0;
            let mut after = 0;
            for (i, &(layers, stride, delta)) in BANKS.iter().enumerate() {
                let slots = budget * MIB * layers / total - 1;
                let shifted = (slots as i32 + delta) as usize;
                assert!(shifted >= slots.min(384) && shifted <= layers * 384);
                let gate = [50, 50, 50, 66, 66, 82, 82][i] * 46080;
                for size in [gate, gate, stride - 2 * gate] {
                    let pages = |n: usize| ((n + 1) * size).div_ceil(PAGE);
                    before += pages(slots);
                    after += pages(shifted);
                    assert!(pages(shifted) > pages(previous[i]));
                }
                previous[i] = shifted;
            }
            assert!(after <= before && after * PAGE <= budget * MIB);
        }
    }

    #[test]
    fn pressure_releases_one_step() {
        let mut stable = 3;
        for (level, free, want) in [(2, 4097, 2), (2, 4096, 1), (1, 0, 0), (0, 0, 0), (2, -1, 2)] {
            assert_eq!(unsafe { n1x_cache_next(level, 2, free, &mut stable) }, want);
            assert_eq!(stable, 0);
        }
    }

    #[test]
    fn growth_requires_stable_headroom() {
        let mut stable = 0;
        let mut level = 1;
        for free in [8192, 9000, 8191, 8192, 8192, 8192, 8192] {
            level = unsafe { n1x_cache_next(level, 2, free, &mut stable) };
            assert_eq!(level, 1);
        }
        assert_eq!(
            unsafe { n1x_cache_next(level, 2, HIGH_MIB, &mut stable) },
            2
        );
        assert_eq!(stable, 0);
        assert_eq!(unsafe { n1x_cache_next(2, 2, HIGH_MIB, &mut stable) }, 2);
    }

    #[test]
    fn extended_cache_keeps_floor() {
        let mut stable = 0;
        let mut level = 3;
        for want in [2, 1, 0, 0] {
            level = unsafe { n1x_cache_next(level, 3, LOW_MIB, &mut stable) };
            assert_eq!(level, want);
        }
        for poll in 1..=4 * STABLE_POLLS {
            level = unsafe { n1x_cache_next(level, 3, HIGH_MIB, &mut stable) };
            assert_eq!(level, (poll / STABLE_POLLS).min(3) as i32);
        }
    }

    #[test]
    fn recheck_cancels_stale_pressure() {
        let check = |level, free| unsafe { n1x_cache_next(level, 2, free, std::ptr::null_mut()) };
        assert_eq!(check(2, LOW_MIB + 1), 2);
        assert_eq!(check(1, HIGH_MIB - 1), 1);
        assert_eq!(check(1, HIGH_MIB), 2);
        assert_eq!(check(2, LOW_MIB), 1);
        assert_eq!(check(1, -1), 1);
    }
}
