// Pointers belong to the one CUDA device thread. No captures or concurrent launches.
use std::ffi::c_void;
type Ptr = *mut c_void;
type Row = Vec<f32>;
const H: usize = 5120;
const VOCAB: usize = 129280;
const GIB: usize = 1 << 30;
const CHUNK: usize = 1024;
const WINDOW: usize = 128;
const RAW_ROWS: usize = WINDOW + CHUNK;
// 1214 publishes one set of compressed rows per source. Consumers share
// the same device addresses. Only the raw window is replaced per layer.
const SOURCES: [usize; 4] = [2, 8, 14, 20];
struct Bank {
    kv: Dev,
    keys: Dev,
}
impl Bank {
    fn new(source: usize) -> Self {
        let capacity = LIMIT / ratio(source);
        Self {
            kv: Dev::new((RAW_ROWS + capacity) * 512 * 4),
            keys: Dev::new(capacity * 128 * 4),
        }
    }
}
const BLOCK: usize = H * 2304 / 256;
const SLOTS: usize = 3 * BLOCK * 57;
const PACK: usize = SLOTS + 3 * BLOCK * 2;
const STAGE: usize = 6 * PACK + 25 * 4096;

extern "C" {
    fn cudaMalloc(p: *mut Ptr, n: usize) -> i32;
    fn cudaFree(p: Ptr) -> i32;
    fn cudaMallocHost(p: *mut Ptr, n: usize) -> i32;
    fn cudaFreeHost(p: Ptr) -> i32;
    fn cudaMemcpy(d: Ptr, s: Ptr, n: usize, k: i32) -> i32;
    fn cudaMemcpyAsync(d: Ptr, s: Ptr, n: usize, k: i32, stream: Ptr) -> i32;
    fn cudaMemGetInfo(f: *mut usize, t: *mut usize) -> i32;
    fn cudaDeviceSynchronize() -> i32;
    fn cudaEventCreateWithFlags(event: *mut Ptr, flags: u32) -> i32;
    fn cudaEventRecord(event: Ptr, stream: Ptr) -> i32;
    fn cudaEventSynchronize(event: Ptr) -> i32;
    fn cudaEventDestroy(event: Ptr) -> i32;
    fn cublasCreate_v2(h: *mut Ptr) -> i32;
    fn cublasDestroy_v2(h: Ptr) -> i32;
    fn stc_open(p: *const u16, n: usize) -> Ptr;
    fn stc_close(p: Ptr);
    fn stc_read(
        h: Ptr,
        n: usize,
        offsets: *const u64,
        stage: Ptr,
        cap: usize,
        dst: *mut usize,
    ) -> i32;
    fn stc_tables(t: *mut u32, s: *mut f32);
    fn stc_rows(
        n: usize,
        w: usize,
        data: *const u8,
        sc: *const f32,
        state: *const u8,
        out: *mut f32,
    ) -> i32;
    fn configure(t: *const u32, s: *const f32) -> i32;
    fn unpack(slot: Ptr, sc: Ptr, w: i32, n: i32, out: Ptr, bad: Ptr) -> i32;
    fn project(h: Ptr, w: Ptr, x: Ptr, y: Ptr, c: i32, r: i32, g: i32, n: i32) -> i32;
    fn gather_rows(x: Ptr, rows: Ptr, index: Ptr, count: i32) -> i32;
    fn sum_rows(out: Ptr, rows: Ptr, map: Ptr, top: i32, count: i32) -> i32;
    fn verify_routes(
        p: *const Ptr,
        weights: *const f32,
        x: Ptr,
        tmp: Ptr,
        out: Ptr,
        bad: Ptr,
        k: i32,
        n: i32,
    ) -> i32;
    fn route_n(
        p: *const Ptr,
        weights: *const f32,
        x: Ptr,
        tmp: Ptr,
        out: Ptr,
        bad: Ptr,
        k: i32,
    ) -> i32;
    fn expert_group(
        h: Ptr,
        p: Ptr,
        x: Ptr,
        y: Ptr,
        tmp: Ptr,
        n: i32,
        bad: Ptr,
        small: i32,
        forward: i32,
    ) -> i32;
    fn shared_ffn(
        h: Ptr,
        w1: Ptr,
        w2: Ptr,
        w3: Ptr,
        x: Ptr,
        y: Ptr,
        tmp: Ptr,
        n: i32,
        mid: i32,
    ) -> i32;
    fn attention_rows(q: Ptr, kv: Ptr, sink: Ptr, idx: Ptr, out: Ptr, n: i32, parallel: i32)
        -> i32;
    fn ranking(q: Ptr, k: Ptr, w: Ptr, s: Ptr, n: i32, c: i32) -> i32;
}
extern "system" {
    fn GlobalMemoryStatusEx(p: *mut u64) -> i32;
}
fn ck(code: i32) {
    assert_eq!(code, 0, "STC native call failed ({code})");
}
fn memory() -> (usize, usize) {
    let (mut free, mut total) = (0, 0);
    let mut s = [0u64; 8];
    s[0] = 64;
    unsafe {
        ck(cudaMemGetInfo(&mut free, &mut total));
        assert_ne!(GlobalMemoryStatusEx(s.as_mut_ptr()), 0);
    }
    (free, s[2] as usize)
}
fn guard() {
    let (dev, host) = memory();
    assert!(
        dev > 4 * GIB && host > 2 * GIB,
        "memory reserve reached GPU={dev}, host={host}"
    );
}
struct Dev(Ptr, usize);
impl Dev {
    fn new(bytes: usize) -> Self {
        let mut p = std::ptr::null_mut();
        unsafe { ck(cudaMalloc(&mut p, bytes)) };
        Self(p, bytes)
    }
    fn from<T: Copy>(v: &[T]) -> Self {
        let d = Self::new(std::mem::size_of_val(v));
        d.put(v);
        d
    }
    fn put<T: Copy>(&self, v: &[T]) {
        self.put_at(0, v);
    }
    fn put_at<T: Copy>(&self, offset: usize, v: &[T]) {
        let n = std::mem::size_of_val(v);
        assert!(offset <= self.1 && n <= self.1 - offset);
        unsafe { ck(cudaMemcpy(self.0.add(offset), v.as_ptr() as Ptr, n, 1)) }
    }
    fn get(&self, n: usize) -> Row {
        assert!(4 * n <= self.1);
        let mut v = vec![0f32; n];
        unsafe { ck(cudaMemcpy(v.as_mut_ptr() as Ptr, self.0, n * 4, 2)) };
        v
    }
}
impl Drop for Dev {
    fn drop(&mut self) {
        unsafe {
            cudaFree(self.0);
        }
    }
}
struct Matrix {
    w: Dev,
    c: usize,
    r: usize,
}
struct Gpu {
    paths: Paths,
    h: Ptr,
    x: Dev,
    y: Dev,
    tmp: Dev,
    bad: Dev,
    banks: [Bank; SOURCES.len()],
}
// Read diagnostic controls once, outside the measured layer loop.
#[derive(Debug, Default, Clone, Copy)]
struct Paths {
    small: i32,
    resident: bool,
    verify: bool,
    parallel: bool,
    forward: bool,
}
impl Paths {
    fn load() -> Self {
        let enabled = |k| std::env::var(k).as_deref() != Ok("0");
        // Two 8-row tiles still beat expanded SGEMM on N1X. Three lose.
        let small = std::env::var("DS4_STC_SMALL").map_or(16, |s| s.parse().unwrap());
        assert!((0..=24).contains(&small));
        Self {
            small,
            resident: enabled("DS4_STC_RESIDENT"),
            verify: enabled("DS4_STC_VERIFY"),
            // Faster in isolation, mixed across both 8K run orders.
            parallel: std::env::var("DS4_STC_PARALLEL").as_deref() == Ok("1"),
            forward: enabled("DS4_STC_FORWARD"),
        }
    }
}
impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            cublasDestroy_v2(self.h);
        }
    }
}
impl Gpu {
    fn new() -> Self {
        guard();
        let mut h = std::ptr::null_mut();
        let mut t = [0u32; 512];
        let mut signs = [0f32; 512];
        unsafe {
            stc_tables(t.as_mut_ptr(), signs.as_mut_ptr());
            ck(configure(t.as_ptr(), signs.as_ptr()));
            ck(cublasCreate_v2(&mut h));
        }
        Self {
            paths: Paths::load(),
            h,
            x: Dev::new(CHUNK * 32768 * 4),
            y: Dev::new(CHUNK * 32768 * 4),
            tmp: Dev::new((BLOCK * 256 + 2 * CHUNK * 2304) * 4),
            bad: Dev::from(&[0i32]),
            banks: SOURCES.map(Bank::new),
        }
    }
    fn check(&self) {
        assert_eq!(self.bad.get(1)[0].to_bits(), 0, "corrupt STC block")
    }
    fn run(&self, w: &Matrix, x: &[f32], g: usize) -> Row {
        let n = x.len() / (g * w.c);
        assert!(
            n > 0
                && n <= CHUNK
                && n * g * w.c == x.len()
                && w.r.is_multiple_of(g)
                && n * w.r * 4 <= self.y.1
        );
        self.x.put(x);
        unsafe {
            ck(project(
                self.h,
                w.w.0,
                self.x.0,
                self.y.0,
                w.c as i32,
                (w.r / g) as i32,
                g as i32,
                n as i32,
            ))
        }
        self.y.get(n * w.r)
    }
    fn attend(&self, q: &[f32], kv: &[f32], sink: &[f32], ids: &[i32], sh: &Shared) -> Row {
        let n = q.len() / 32768;
        assert!(
            q.len() == n * 32768
                && kv.len() <= RAW_ROWS * 512
                && ids.len() == 641 * n
                && sink.len() == 64
                && q.len() * 4 <= self.y.1
        );
        for block in ids.chunks_exact(641) {
            assert!(
                (1..=640).contains(&block[0])
                    && block[1..=block[0] as usize]
                        .iter()
                        .all(|&i| (i as usize) < kv.len() / 512
                            || (RAW_ROWS..RAW_ROWS + sh.rows).contains(&(i as usize)))
            );
        }
        let bank = &self.banks[sh.bank];
        bank.kv.put(kv);
        // FFN scratch is idle until attention has copied the result back.
        let offset = std::mem::size_of_val(sink);
        self.tmp.put(sink);
        self.tmp.put_at(offset, ids);
        self.x.put(q);
        unsafe {
            ck(attention_rows(
                self.x.0,
                bank.kv.0,
                self.tmp.0,
                self.tmp.0.add(offset),
                self.y.0,
                n as i32,
                self.paths.parallel as i32,
            ))
        }
        self.y.get(q.len())
    }
    fn rank(&self, q: &[f32], sh: &Shared, weights: &[f32]) -> Row {
        let n = q.len() / 4096;
        let c = sh.rows;
        assert!(weights.len() == n * 32 && n * c * 4 <= self.y.1);
        let k = &self.banks[sh.bank].keys;
        assert!(c * 128 * 4 <= k.1);
        self.tmp.put(weights);
        self.x.put(q);
        unsafe {
            ck(ranking(
                self.x.0, k.0, self.tmp.0, self.y.0, n as i32, c as i32,
            ))
        }
        self.y.get(n * c)
    }
}
