// Pointers belong to the one CUDA device thread. No captures or concurrent launches.
use std::ffi::c_void;
type Ptr = *mut c_void;
type Row = Vec<f32>;
const H: usize = 5120;
const VOCAB: usize = 129280;
const GIB: usize = 1 << 30;
const CHUNK: usize = 1024;
// Three tiles fit the input, shared result and route map in 128 MiB.
const FFN_TILES: usize = 3;
const PREFILL_TOP: usize = 6;
const PROJECTION_BYTES: usize = CHUNK * 32768 * 4;
const WINDOW: usize = 128;
// Each attention row starts with the number of raw and compressed IDs.
const ATTENTION_IDS: usize = 1 + WINDOW + INDEX_TOP;
const RAW_ROWS: usize = WINDOW + CHUNK;
// 1214 publishes one set of compressed rows per source. Consumers share
// the same device addresses. Only the raw window is replaced per layer.
const SOURCES: [usize; 4] = [2, 8, 14, 20];
struct Bank {
    kv: Dev,
    keys: Dev,
}
impl Bank {
    fn new(source: usize, ctx: usize) -> Self {
        let capacity = ctx.div_ceil(ratio(source));
        Self {
            kv: Dev::new((RAW_ROWS + capacity) * 512 * 4),
            keys: Dev::new(capacity * 128 * 4),
        }
    }
}
const BLOCK: usize = H * 2304 / 256;
const FIXED_BLOCKS: usize = H * 2304 / 128;
const SHAPE_BYTES: usize = 2 * size_of::<i32>();
const READ_GROUP: usize = 6;
const MAX_SPANS: usize = 3;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Quant {
    Rans,
    Fixed,
}
impl Quant {
    fn folder(self) -> &'static str {
        match self {
            Self::Rans => "stc-1.5",
            Self::Fixed => "stc2-2.19",
        }
    }
    fn profile(self) -> &'static str {
        match self {
            Self::Rans => "ds41f-1214",
            Self::Fixed => "ds41f-1214-2.19",
        }
    }
    fn model(self) -> &'static str {
        match self {
            Self::Rans => "DeepSeek-V4.1-Flash-1214-STC-1.5",
            Self::Fixed => "DeepSeek-V4.1-Flash-1214-STC2-2.19",
        }
    }
    // Read all three matrices per plane. Fixed codes have a two-int
    // shape between matrices. Keep those gaps to avoid CPU repacking.
    fn spans(self) -> &'static [usize] {
        match self {
            Self::Rans => &[3 * BLOCK * 57, 3 * BLOCK * 2],
            Self::Fixed => &[
                3 * FIXED_BLOCKS * 32 + 2 * SHAPE_BYTES,
                3 * FIXED_BLOCKS * 2,
                3 * FIXED_BLOCKS,
            ],
        }
    }
    fn bytes(self) -> usize {
        self.spans().iter().sum()
    }
    fn stage_bytes(self) -> usize {
        READ_GROUP * self.bytes() + (2 * READ_GROUP * self.spans().len() + 1) * 4096
    }
}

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
    #[cfg(test)]
    fn cublasSetMathMode(h: Ptr, mode: i32) -> i32;
    fn cublasDestroy_v2(h: Ptr) -> i32;
    fn stc_open(p: *const u16, n: usize) -> Ptr;
    fn stc_close(p: Ptr);
    fn stc_read_spans(
        h: Ptr,
        n: usize,
        lengths: *const usize,
        planes: usize,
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
    fn fixed_routes(
        p: *const Ptr,
        weights: *const f32,
        x: Ptr,
        tmp: Ptr,
        out: Ptr,
        bad: Ptr,
        k: i32,
        n: i32,
    ) -> i32;
    fn fixed_split(
        p: *const Ptr,
        weights: *const f32,
        x: Ptr,
        tmp: Ptr,
        out: Ptr,
        bad: Ptr,
        k: i32,
        n: i32,
        ready: u64,
        finish: i32,
    ) -> i32;
    fn fixed_group(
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
    #[cfg(test)]
    fn fixed_unpack(p: Ptr, matrix: i32, y: Ptr, bad: Ptr) -> i32;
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
    fn rank_blocks(
        q: Ptr,
        k: Ptr,
        w: Ptr,
        s: Ptr,
        n: i32,
        c: i32,
        blocks: Ptr,
        capacity: i32,
    ) -> i32;
    fn select_index(
        scores: Ptr,
        out: Ptr,
        n: i32,
        cols: i32,
        pos: i32,
        ratio: i32,
        blocks: Ptr,
    ) -> i32;
    fn greedy_tokens(logits: Ptr, bias: Ptr, width: i32, n: i32, ids: Ptr) -> i32;
    fn gate_shortlist(gate: Ptr, bias: Ptr, out: Ptr, n: i32) -> i32;
    fn head_rope(x: Ptr, angles: Ptr, n: i32, inverse: i32) -> i32;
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
        self.get_at(0, n)
    }
    fn get_at(&self, start: usize, n: usize) -> Row {
        let capacity = self.1 / size_of::<f32>();
        assert!(start <= capacity && n <= capacity - start);
        let mut v = vec![0f32; n];
        unsafe {
            ck(cudaMemcpy(
                v.as_mut_ptr() as Ptr,
                self.0.add(start * size_of::<f32>()),
                n * size_of::<f32>(),
                2,
            ));
        }
        v
    }
    fn get_ids(&self, ids: &mut [u32]) {
        let bytes = std::mem::size_of_val(ids);
        assert!(bytes <= self.1);
        unsafe { ck(cudaMemcpy(ids.as_mut_ptr() as Ptr, self.0, bytes, 2)) };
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
    engram: EngramMode,
    mix_overlap: bool,
    prune: bool,
    batch: bool,
    copy_draft: bool,
    adaptive: bool,
    shortlist: bool,
    greedy: bool,
    defer_shared: bool,
    ready: bool,
    #[cfg(test)]
    test_tf32: bool,
    sweep: bool,
    prefix_sweep: Prefix,
    ffn_batch: bool,
    select: bool,
    heads: bool,
    small: i32,
    resident: bool,
    verify: bool,
    parallel: bool,
    forward: bool,
}
impl Paths {
    fn load(quant: Quant) -> Self {
        let fixed = quant == Quant::Fixed;
        let enabled = |k| std::env::var(k).as_deref() != Ok("0");
        let opt_in = |k| std::env::var(k).as_deref() == Ok("1");
        let fixed_default = |k| std::env::var(k).map_or(fixed, |s| s == "1");
        // The fixed-width path crosses over to expanded SGEMM earlier.
        let cutoff = match quant {
            Quant::Rans => 16,
            Quant::Fixed => 12,
        };
        let small = std::env::var("DS4_STC_SMALL").map_or(cutoff, |s| s.parse().unwrap());
        assert!((0..=24).contains(&small));
        let resident = enabled("DS4_STC_RESIDENT");
        Self {
            small,
            engram: EngramMode::configured(
                quant,
                std::env::var("DS4_STC_ENGRAM_AHEAD").ok().as_deref(),
                std::env::var("DS4_STC_ENGRAM_PIPELINE").ok().as_deref(),
            ),
            ffn_batch: fixed && resident && opt_in("DS4_STC_FFN_BATCH"),
            // Qualified on STC2 only. Keep the rANS schedules unchanged.
            mix_overlap: fixed && enabled("DS4_STC_MIX"),
            prune: fixed && enabled("DS4_STC_PRUNE"),
            batch: fixed && enabled("DS4_STC_BATCH"),
            copy_draft: fixed && opt_in("DS4_STC_COPY"),
            adaptive: fixed && opt_in("DS4_STC_ADAPTIVE"),
            shortlist: enabled("DS4_STC_SHORTLIST"),
            greedy: enabled("DS4_STC_GREEDY"),
            #[cfg(test)]
            test_tf32: false,
            heads: enabled("DS4_STC_HEADS"),
            // At 48 GiB only the larger fixed-width slots thrash on the
            // 8K tail. Avoid extra host activations for rANS by default.
            sweep: fixed_default("DS4_STC_SWEEP"),
            prefix_sweep: Prefix::configured(
                quant,
                std::env::var("DS4_STC_PREFIX_SWEEP").ok().as_deref(),
            ),
            select: fixed_default("DS4_STC_SELECT"),
            ready: fixed && enabled("DS4_STC_READY"),
            defer_shared: enabled("DS4_STC_DEFER_SHARED"),
            resident,
            verify: enabled("DS4_STC_VERIFY"),
            // Faster in isolation, mixed across both 8K run orders.
            parallel: opt_in("DS4_STC_PARALLEL"),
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
    #[cfg(test)]
    fn new(quant: Quant) -> Self {
        Self::for_context(quant, 16384)
    }
    fn for_context(quant: Quant, ctx: usize) -> Self {
        guard();
        let mut h = std::ptr::null_mut();
        let mut t = [0u32; 512];
        let mut signs = [0f32; 512];
        unsafe {
            stc_tables(t.as_mut_ptr(), signs.as_mut_ptr());
            ck(configure(t.as_ptr(), signs.as_ptr()));
            ck(cublasCreate_v2(&mut h));
        }
        let paths = Paths::load(quant);
        let gathered = if paths.ffn_batch {
            FFN_TILES * CHUNK * PREFILL_TOP * H * 4
        } else {
            PROJECTION_BYTES
        };
        Self {
            paths,
            h,
            x: Dev::new(PROJECTION_BYTES),
            y: Dev::new(gathered),
            tmp: Dev::new((BLOCK * 256 + 2 * CHUNK * 2304) * 4),
            bad: Dev::from(&[0i32]),
            banks: SOURCES.map(|id| Bank::new(id, ctx)),
        }
    }
    fn check(&self) {
        assert_eq!(self.bad.get(1)[0].to_bits(), 0, "corrupt STC block")
    }
    fn run(&self, w: &Matrix, x: &[f32], g: usize) -> Row {
        let len = self.project_rows(w, x, g);
        self.y.get(len)
    }
    fn project_rows(&self, w: &Matrix, x: &[f32], g: usize) -> usize {
        let n = x.len() / (g * w.c);
        assert!(
            n > 0
                && (n <= CHUNK
                    || (self.paths.ffn_batch
                        && n <= FFN_TILES * CHUNK
                        && (w.c, w.r, g) == (H, 384, 1)))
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
        n * w.r
    }
    // y still owns the logits. The optional Markov matrix produces a
    // single bias row in scratch without overwriting later proposals.
    fn greedy_ids(
        &self,
        rows: std::ops::Range<usize>,
        markov: Option<(&Matrix, &[f32])>,
    ) -> Vec<u32> {
        let n = rows.len();
        assert!(n > 0 && rows.end * VOCAB * 4 <= self.y.1 && n * 4 <= self.x.1);
        let mut ids = vec![0u32; n];
        unsafe {
            let bias = if let Some((w, input)) = markov {
                assert_eq!((n, w.c, w.r), (1, input.len(), VOCAB));
                self.x.put(input);
                ck(project(
                    self.h,
                    w.w.0,
                    self.x.0,
                    self.tmp.0,
                    w.c as i32,
                    VOCAB as i32,
                    1,
                    1,
                ));
                self.tmp.0
            } else {
                std::ptr::null_mut()
            };
            ck(greedy_tokens(
                self.y.0.add(rows.start * VOCAB * 4),
                bias,
                VOCAB as i32,
                n as i32,
                self.x.0,
            ));
        }
        self.x.get_ids(&mut ids);
        ids
    }
    fn stage_attention(&self, kv: &[f32], sink: &[f32], ids: &[i32], sh: &Shared) {
        let (rows, remainder) = ids.as_chunks::<ATTENTION_IDS>();
        let n = rows.len();
        assert!(
            (1..=CHUNK).contains(&n)
                && kv.len() <= RAW_ROWS * 512
                && remainder.is_empty()
                && sink.len() == 64
                && n * 32768 * 4 <= self.y.1
        );
        for block in rows {
            assert!(
                (1..ATTENTION_IDS as i32).contains(&block[0])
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
    }
    fn attend(&self, q: &[f32], kv: &[f32], sink: &[f32], ids: &[i32], sh: &Shared) -> Row {
        let n = q.len() / 32768;
        assert_eq!(ids.len(), n * ATTENTION_IDS);
        self.stage_attention(kv, sink, ids, sh);
        self.x.put(q);
        unsafe {
            ck(attention_rows(
                self.x.0,
                self.banks[sh.bank].kv.0,
                self.tmp.0,
                self.tmp.0.add(64 * 4),
                self.y.0,
                n as i32,
                self.paths.parallel as i32,
            ))
        }
        self.y.get(q.len())
    }
    // Scores stay in y. The candidate map in tmp lives until the next
    // projection. Both kernels use the same stream.
    fn rank(&self, q: &[f32], sh: &Shared, weights: &[f32], blocks: &[i32]) -> Ptr {
        let n = q.len() / 4096;
        let c = if blocks.is_empty() {
            sh.rows
        } else {
            CANDIDATE_KEYS
        };
        assert!(weights.len() == n * 32 && n * c * 4 <= self.y.1);
        let k = &self.banks[sh.bank].keys;
        assert!(sh.rows * 128 * 4 <= k.1);
        self.tmp.put(weights);
        self.x.put(q);
        unsafe {
            let mask = if blocks.is_empty() {
                std::ptr::null_mut()
            } else {
                assert_eq!(blocks.len(), n * CANDIDATE_BLOCKS);
                let offset = std::mem::size_of_val(weights);
                self.tmp.put_at(offset, blocks);
                self.tmp.0.add(offset)
            };
            ck(rank_blocks(
                self.x.0,
                k.0,
                self.tmp.0,
                self.y.0,
                n as i32,
                c as i32,
                mask,
                sh.rows as i32,
            ));
            mask
        }
    }
    fn top_keys(&self, n: usize, cols: usize, pos: usize, ratio: usize, blocks: Ptr) -> Vec<u32> {
        // The query in x has been consumed. Reuse its storage for sorted IDs.
        let count = n * INDEX_TOP;
        assert!(count * 4 <= self.x.1 && n * cols * 4 <= self.y.1);
        assert!((pos + n) / ratio <= cols || !blocks.is_null());
        let mut ids = vec![0u32; count];
        unsafe {
            ck(select_index(
                self.y.0,
                self.x.0,
                n as i32,
                cols as i32,
                pos as i32,
                ratio as i32,
                blocks,
            ));
        }
        self.x.get_ids(&mut ids);
        ids
    }
}
