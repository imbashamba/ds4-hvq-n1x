//! N1X cold expert reads. As in ds41_expert_read.hpp, each OVERLAPPED owns
//! its event and remains alive until completion, including on short reads.
use std::ffi::{c_void, OsString};
use std::fs::OpenOptions;
use std::os::windows::{ffi::OsStringExt, fs::OpenOptionsExt, io::IntoRawHandle};
use std::slice;

type Handle = *mut c_void;
const PAGE: usize = 4096;
const BLOCKS: usize = 3 * 5120 * 2304 / 256;
const PENDING: u32 = 997;
const NO_BUFFERING: u32 = 0x20000000;
const OVERLAPPED: u32 = 0x40000000;

#[repr(C)]
#[derive(Default)]
struct Read {
    internal: usize,
    high: usize,
    offset: u64,
    event: Handle,
}
#[link(name = "kernel32")]
extern "system" {
    fn CreateEventW(attr: Handle, manual: i32, initial: i32, name: *const u16) -> Handle;
    fn CloseHandle(h: Handle) -> i32;
    fn GetLastError() -> u32;
    fn ReadFile(h: Handle, p: *mut u8, len: u32, actual: *mut u32, op: *mut Read) -> i32;
    fn GetOverlappedResult(h: Handle, op: *mut Read, actual: *mut u32, wait: i32) -> i32;
}

#[no_mangle]
unsafe extern "C" fn stc_open(path: *const u16, n: usize) -> Handle {
    if path.is_null() || n == 0 || n > 32767 {
        return std::ptr::null_mut();
    }
    let name = OsString::from_wide(slice::from_raw_parts(path, n));
    OpenOptions::new()
        .read(true)
        .custom_flags(NO_BUFFERING | OVERLAPPED)
        .open(name)
        .map_or(std::ptr::null_mut(), |f| f.into_raw_handle())
}
#[no_mangle]
unsafe extern "C" fn stc_close(h: Handle) {
    CloseHandle(h);
}

// Two aligned spans per cold expert: the three slot arrays and the three
// scale arrays. Return their payload offsets inside the pinned stage.
#[no_mangle]
unsafe extern "C" fn stc_read(
    h: Handle,
    n: usize,
    offsets: *const u64,
    stage: *mut u8,
    capacity: usize,
    payload: *mut usize,
) -> i32 {
    // Keep the original two-span ABI for the Python reference.
    stc_read_spans(
        h,
        n,
        [BLOCKS * 57, BLOCKS * 2].as_ptr(),
        2,
        offsets,
        stage,
        capacity,
        payload,
    )
}

#[no_mangle]
unsafe extern "C" fn stc_read_spans(
    h: Handle,
    n: usize,
    lengths: *const usize,
    planes: usize,
    offsets: *const u64,
    stage: *mut u8,
    capacity: usize,
    payload: *mut usize,
) -> i32 {
    if !(2..=3).contains(&planes)
        || lengths.is_null()
        || n == 0
        || n > 6
        || h.is_null()
        || stage.is_null()
        || offsets.is_null()
        || payload.is_null()
    {
        return -1;
    }
    let lengths = slice::from_raw_parts(lengths, planes);
    if lengths
        .iter()
        .any(|&len| len == 0 || len > u32::MAX as usize - 2 * PAGE)
    {
        return -1;
    }
    let mut ops: [Read; 18] = std::array::from_fn(|_| Read::default());
    let mut sizes = [0; 18];
    let mut next = (stage as usize).wrapping_neg() & (PAGE - 1);
    let mut submitted = 0;
    let mut rc = 0;
    for j in 0..planes * n {
        let pos = *offsets.add(j);
        let pad = pos as usize & (PAGE - 1);
        let bytes = lengths[j % planes];
        let size = (pad + bytes).next_multiple_of(PAGE);
        if next + size > capacity {
            rc = -2;
            break;
        }
        let op = &mut ops[j];
        op.offset = pos - pad as u64;
        op.event = CreateEventW(std::ptr::null_mut(), 1, 0, std::ptr::null());
        if op.event.is_null() {
            rc = -3;
            break;
        }
        if ReadFile(h, stage.add(next), size as u32, std::ptr::null_mut(), op) == 0 {
            let error = GetLastError();
            if error != PENDING {
                rc = error as i32;
                CloseHandle(op.event);
                break;
            }
        }
        *payload.add(j) = next + pad;
        sizes[j] = pad + bytes;
        next += size;
        submitted += 1;
    }
    for j in 0..submitted {
        let mut got = 0;
        if GetOverlappedResult(h, &mut ops[j], &mut got, 1) == 0 || (got as usize) < sizes[j] {
            rc = -4
        }
        CloseHandle(ops[j].event);
    }
    rc
}
