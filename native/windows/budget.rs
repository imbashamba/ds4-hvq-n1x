//! Wake the adaptive N1X cache worker on CUDA trim requests.
//! NVML tracks dedicated VMM releases even when the WDDM budget does not.
use super::{n1x_cache_next, HIGH_MIB, LOW_MIB};
use std::ffi::{c_char, c_void};
use std::io::Write;
use std::ptr;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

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
    fn GetModuleHandleA(name: *const c_char) -> *mut c_void;
    fn GlobalMemoryStatusEx(info: *mut MemoryStatus) -> i32;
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

#[repr(C)]
#[derive(Default)]
struct MemoryStatus {
    size: u32,
    load: u32,
    total_phys: u64,
    available_phys: u64,
    total_commit: u64,
    available_commit: u64,
    virtual_memory: [u64; 3],
}

// Windows SDK d3dkmthk.h. Query this process on CUDA's adapter, not
// whichever display Windows happens to enumerate first.
#[repr(C)]
#[derive(Default)]
struct Adapter {
    luid: [u32; 2],
    handle: u32,
}

#[repr(C)]
#[derive(Default)]
struct Segment {
    process: usize,
    adapter: u32,
    group: u32,
    budget: u64,
    usage: u64,
    reserved: u64,
    reservable: u64,
    node: u32,
}

#[link(name = "gdi32")]
extern "system" {
    fn D3DKMTOpenAdapterFromLuid(adapter: *mut Adapter) -> i32;
    fn D3DKMTCloseAdapter(adapter: *const u32) -> i32;
    fn D3DKMTQueryVideoMemoryInfo(info: *mut Segment) -> i32;
}

impl Adapter {
    unsafe fn open(driver: *mut c_void) -> Option<Self> {
        type Luid = unsafe extern "system" fn(*mut u32, *mut u32, i32) -> i32;
        let get = GetProcAddress(driver, c"cuDeviceGetLuid".as_ptr());
        let mut adapter = Self::default();
        let mut mask = 0;
        if get.is_null()
            || std::mem::transmute::<_, Luid>(get)(adapter.luid.as_mut_ptr(), &mut mask, 0) != 0
            || mask != 1
            || D3DKMTOpenAdapterFromLuid(&mut adapter) != 0
        {
            return None;
        }
        Some(adapter)
    }

    fn free(&self, group: u32) -> Option<i64> {
        let mut info = Segment {
            adapter: self.handle,
            group,
            ..Segment::default()
        };
        if unsafe { D3DKMTQueryVideoMemoryInfo(&mut info) } != 0 {
            return None;
        }
        // UMA may account for both kinds of allocation in the local group.
        if info.budget == 0 && info.usage == 0 {
            return None;
        }
        Some((info.budget.saturating_sub(info.usage) >> 20) as i64)
    }
}

impl Drop for Adapter {
    fn drop(&mut self) {
        if self.handle != 0 {
            unsafe {
                D3DKMTCloseAdapter(&self.handle);
            }
        }
    }
}

// CUDA 13 driver ABI. A callback must return promptly and cannot borrow
// the model or its worker. A full channel already has a wake pending.
type Callback = unsafe extern "C" fn(*const i32, *mut c_void, *mut c_void);
type Register = unsafe extern "system" fn(i32, Callback, *mut c_void, *mut *mut c_void) -> i32;
type Unregister = unsafe extern "system" fn(i32, *mut c_void) -> i32;
const OVER_BUDGET: i32 = 1;
static WAKE: Mutex<Option<SyncSender<()>>> = Mutex::new(None);

unsafe extern "C" fn notify(info: *const i32, _: *mut c_void, _: *mut c_void) {
    if info.as_ref() != Some(&OVER_BUDGET) {
        return;
    }
    if let Ok(slot) = WAKE.try_lock() {
        if let Some(tx) = slot.as_ref() {
            let _ = tx.try_send(());
        }
    }
}

struct Subscription {
    rx: Receiver<()>,
    handle: *mut c_void,
    unregister: Unregister,
}

impl Subscription {
    unsafe fn open(driver: *mut c_void) -> Option<Self> {
        let reg = GetProcAddress(driver, c"cuDeviceRegisterAsyncNotification".as_ptr());
        let unreg = GetProcAddress(driver, c"cuDeviceUnregisterAsyncNotification".as_ptr());
        if reg.is_null() || unreg.is_null() {
            return None;
        }
        Self::subscribe(
            std::mem::transmute::<_, Register>(reg),
            std::mem::transmute::<_, Unregister>(unreg),
        )
    }

    unsafe fn subscribe(register: Register, unregister: Unregister) -> Option<Self> {
        let mut slot = WAKE.lock().ok()?;
        if slot.is_some() {
            return None;
        }
        let (tx, rx) = sync_channel(1);
        *slot = Some(tx);
        drop(slot);
        let mut handle = ptr::null_mut();
        if register(0, notify, ptr::null_mut(), &mut handle) != 0 {
            *WAKE.lock().ok()? = None;
            return None;
        }
        Some(Self {
            rx,
            handle,
            unregister,
        })
    }
}

impl Drop for Subscription {
    fn drop(&mut self) {
        let rc = unsafe { (self.unregister)(0, self.handle) };
        if rc != 0 {
            let _ = writeln!(
                std::io::stderr(),
                "ds41: CUDA notification unregister failed ({rc})"
            );
        }
        if let Ok(mut slot) = WAKE.lock() {
            *slot = None;
        }
    }
}

#[derive(Debug)]
struct Headroom {
    gpu: i64,
    local: Option<i64>,
    shared: Option<i64>,
    host: Option<i64>,
}

impl Headroom {
    fn sample(adapter: Option<&Adapter>) -> Self {
        let mut mem = MemoryStatus {
            size: std::mem::size_of::<MemoryStatus>() as u32,
            ..MemoryStatus::default()
        };
        let host = (unsafe { GlobalMemoryStatusEx(&mut mem) } != 0)
            .then(|| (mem.available_phys.min(mem.available_commit) >> 20) as i64);
        Self {
            gpu: n1x_gpu_free_mib(),
            local: adapter.and_then(|a| a.free(0)),
            shared: adapter.and_then(|a| a.free(1)),
            host,
        }
    }

    fn available(&self) -> i64 {
        let mut free = [self.local, self.shared, self.host]
            .into_iter()
            .flatten()
            .min()
            .unwrap_or(i64::MAX);
        if self.gpu >= 0 {
            free = free.min(self.gpu);
        }
        // Missing primary counters block growth. Other counters can still
        // confirm pressure even if the GPU query failed.
        if free > LOW_MIB && (self.host.is_none() || self.gpu < 0) {
            return -1;
        }
        free
    }
}

const PERIOD: Duration = Duration::from_secs(1);
struct Monitor {
    subscription: Option<Subscription>,
    adapter: Option<Adapter>,
    deadline: Instant,
    logged_wake: bool,
}

impl Monitor {
    fn wait(&mut self) -> bool {
        let wait = self.deadline.saturating_duration_since(Instant::now());
        let notified = if let Some(s) = &self.subscription {
            s.rx.recv_timeout(wait).is_ok()
        } else {
            std::thread::sleep(wait);
            false
        };
        let now = Instant::now();
        if now >= self.deadline {
            self.deadline = now + PERIOD;
            return false;
        }
        notified
    }
}

#[no_mangle]
extern "C" fn n1x_pressure_open() -> *mut Monitor {
    // The CUDA backend owns the loaded driver until the worker joins.
    let driver = unsafe { GetModuleHandleA(c"nvcuda.dll".as_ptr()) };
    let mut subscription = None;
    let mut adapter = None;
    if !driver.is_null() {
        adapter = unsafe { Adapter::open(driver) };
        if std::env::var_os("DS4_N1X_BUDGET_NOTIFY").as_deref() != Some("0".as_ref()) {
            subscription = unsafe { Subscription::open(driver) };
        }
    }
    let _ = writeln!(
        std::io::stderr(),
        "ds41: CUDA budget notifications {}, polling every second, MiB {:?}",
        if subscription.is_some() { "on" } else { "off" },
        Headroom::sample(adapter.as_ref())
    );
    Box::into_raw(Box::new(Monitor {
        subscription,
        adapter,
        deadline: Instant::now() + PERIOD,
        logged_wake: false,
    }))
}

#[no_mangle]
unsafe extern "C" fn n1x_pressure_close(monitor: *mut Monitor) {
    drop(Box::from_raw(monitor));
}

#[no_mangle]
unsafe extern "C" fn n1x_pressure_step(
    monitor: *mut Monitor,
    level: i32,
    ceiling: i32,
    stable: *mut u32,
    gpu: *mut i64,
) -> i32 {
    let monitor = &mut *monitor;
    // A null counter means the bank lock was acquired. Discard queued
    // hints and restart the poll interval after a long prefill.
    let notified = if stable.is_null() {
        if let Some(s) = &monitor.subscription {
            let _ = s.rx.try_recv();
        }
        monitor.deadline = Instant::now() + PERIOD;
        false
    } else {
        monitor.wait()
    };
    let sample = Headroom::sample(monitor.adapter.as_ref());
    *gpu = sample.gpu;
    if notified && !monitor.logged_wake {
        monitor.logged_wake = true;
        let _ = writeln!(
            std::io::stderr(),
            "ds41: first CUDA budget wake, MiB {sample:?}"
        );
    }
    let next = if notified {
        // Only the one-second deadline advances the stable poll count.
        early_step(&sample, level, ceiling, &mut *stable)
    } else {
        n1x_cache_next(level, ceiling, sample.available(), stable)
    };
    if next != level && !stable.is_null() {
        let _ = writeln!(
            std::io::stderr(),
            "ds41: pending cache level {next}, MiB {sample:?}"
        );
    }
    next
}

fn early_step(sample: &Headroom, level: i32, ceiling: i32, stable: &mut u32) -> i32 {
    let free = sample.available();
    if free >= HIGH_MIB {
        return level;
    }
    unsafe { n1x_cache_next(level, ceiling, free, stable) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn healthy() -> Headroom {
        Headroom {
            gpu: HIGH_MIB,
            local: Some(HIGH_MIB),
            shared: None,
            host: Some(HIGH_MIB),
        }
    }

    #[test]
    fn any_limit_can_release() {
        for sample in [
            Headroom {
                gpu: LOW_MIB,
                ..healthy()
            },
            Headroom {
                local: Some(LOW_MIB),
                ..healthy()
            },
            Headroom {
                shared: Some(LOW_MIB),
                ..healthy()
            },
            Headroom {
                host: Some(LOW_MIB),
                gpu: -1,
                ..healthy()
            },
        ] {
            let mut stable = 4;
            assert_eq!(early_step(&sample, 2, 3, &mut stable), 1);
            assert_eq!(stable, 0);
            // Pressure disappeared while the worker waited for prefill.
            assert_ne!(
                unsafe { n1x_cache_next(2, 3, healthy().available(), ptr::null_mut()) },
                1
            );
        }
    }

    #[test]
    fn wakes_never_speed_growth() {
        let mut stable = 4;
        for _ in 0..20 {
            assert_eq!(early_step(&healthy(), 2, 3, &mut stable), 2);
        }
        assert_eq!(stable, 4);
        assert_eq!(
            unsafe { n1x_cache_next(2, 3, healthy().available(), &mut stable) },
            3
        );
        for sample in [
            Headroom {
                gpu: -1,
                ..healthy()
            },
            Headroom {
                host: None,
                ..healthy()
            },
        ] {
            assert_eq!(sample.available(), -1);
        }
    }

    #[test]
    fn optional_notifications() {
        unsafe extern "system" fn unsupported(
            _: i32,
            _: Callback,
            _: *mut c_void,
            _: *mut *mut c_void,
        ) -> i32 {
            const CUDA_ERROR_NOT_SUPPORTED: i32 = 801;
            CUDA_ERROR_NOT_SUPPORTED
        }
        unsafe extern "system" fn supported(
            _: i32,
            callback: Callback,
            _: *mut c_void,
            _: *mut *mut c_void,
        ) -> i32 {
            callback(&OVER_BUDGET, ptr::null_mut(), ptr::null_mut());
            0
        }
        unsafe extern "system" fn unregister(_: i32, _: *mut c_void) -> i32 {
            0
        }
        let send = |event| unsafe { notify(&event, ptr::null_mut(), ptr::null_mut()) };
        let mut monitor = Monitor {
            subscription: unsafe { Subscription::subscribe(unsupported, unregister) },
            adapter: None,
            deadline: Instant::now(),
            logged_wake: false,
        };
        assert!(monitor.subscription.is_none());
        assert!(!monitor.wait());
        let deadline = monitor.deadline;
        monitor.subscription = unsafe { Subscription::subscribe(supported, unregister) };
        assert!(monitor.wait());
        send(0);
        assert!(monitor
            .subscription
            .as_ref()
            .unwrap()
            .rx
            .try_recv()
            .is_err());
        send(OVER_BUDGET);
        send(OVER_BUDGET);
        assert!(monitor.wait());
        assert_eq!(monitor.deadline, deadline);
        let driver = std::thread::spawn(move || send(OVER_BUDGET));
        assert!(monitor.wait());
        driver.join().unwrap();
        assert!(monitor
            .subscription
            .as_ref()
            .unwrap()
            .rx
            .try_recv()
            .is_err());
        drop(monitor);
        send(OVER_BUDGET);
        assert!(WAKE.lock().unwrap().is_none());
    }
}
