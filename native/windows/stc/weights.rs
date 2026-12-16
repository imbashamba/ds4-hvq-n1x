use half::f16;
use memmap2::Mmap;
use serde_json::{json, Value};
use std::{
    collections::{BTreeSet, HashMap},
    fs::File,
    os::windows::ffi::OsStrExt,
    path::Path,
    time::Instant,
};
struct Shard {
    map: Mmap,
    meta: Value,
    start: usize,
    base: String,
}
fn file(root: &Path, i: usize, quant: Quant) -> std::path::PathBuf {
    root.join(quant.folder())
        .join(format!("model-{i:05}-of-00048.safetensors"))
}
impl Shard {
    fn open(root: &Path, i: usize, base: String, quant: Quant) -> Self {
        let f = File::open(file(root, i, quant)).expect("missing STC shard");
        let map = unsafe { Mmap::map(&f).unwrap() };
        let start = 8 + u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
        assert!((9..100_000_008).contains(&start));
        let meta = serde_json::from_slice(&map[8..start]).expect("invalid safetensors header");
        Self {
            map,
            meta,
            start,
            base,
        }
    }
    fn info(&self, k: &str) -> &Value {
        &self.meta[format!("{}{k}", self.base)]
    }
    fn span(&self, k: &str) -> std::ops::Range<usize> {
        let t = &self.info(k)["data_offsets"];
        let offset = |i: usize| {
            self.start
                .checked_add(
                    t[i].as_u64()
                        .unwrap_or_else(|| panic!("missing {}{k}", self.base))
                        as usize,
                )
                .unwrap()
        };
        let r = offset(0)..offset(1);
        assert!(r.end <= self.map.len() && r.end >= r.start);
        r
    }
    fn data(&self, k: &str) -> &[u8] {
        &self.map[self.span(k)]
    }
    fn plain(&self, k: &str) -> Row {
        let data = self.data(k);
        match self.info(k)["dtype"].as_str().unwrap() {
            "F32" => data
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect(),
            "BF16" => bf(data),
            _ => panic!("unsupported {k}"),
        }
    }
    // Native E4M3 weights use one E8M0 scale per 32 x 32 tile.
    // The 1214 Engram projection has the same layout as the STC2 trunk.
    fn fp8(&self, k: &str, r: usize, c: usize) -> Matrix {
        let raw = self.data(&format!("{k}.weight"));
        let key = format!("{k}.scale");
        let scales = self.data(&key);
        assert!(r.is_multiple_of(32) && c.is_multiple_of(32));
        assert_eq!(self.info(&key)["dtype"], "F8_E8M0");
        assert_eq!(self.info(&key)["shape"], json!([r / 32, c / 32]));
        assert_eq!(raw.len(), r * c);
        assert_eq!(scales.len(), r * c / 1024);
        let data = expand_fp8(raw, scales, c);
        Matrix {
            w: Dev::from(&data),
            c,
            r,
        }
    }
    fn matrix(&self, gpu: &Gpu, k: &str) -> Matrix {
        let shape = format!("{k}.shape");
        if self.info(&shape).is_null() {
            let key = format!("{k}.weight");
            let t = &self.info(&key)["shape"];
            let r = t[0].as_u64().unwrap() as usize;
            let c = t[1].as_u64().unwrap() as usize;

            assert!(r > 0 && c > 0 && r <= VOCAB && c <= 32768);
            if self.info(&key)["dtype"] == "F8_E4M3" {
                return self.fp8(k, r, c);
            }
            let v = self.plain(&key);
            assert_eq!(v.len(), r * c);
            return Matrix {
                w: Dev::from(&v),
                r,
                c,
            };
        }
        let dims = self.data(&shape);
        let r = u32::from_le_bytes(dims[..4].try_into().unwrap()) as usize;
        let c = u32::from_le_bytes(dims[4..].try_into().unwrap()) as usize;
        let n = r * c / 256;
        let a = self.data(&format!("{k}.rans_slots"));
        let b = self.data(&format!("{k}.rans_scale"));
        assert!(n > 0 && n <= 1048576 && n * 256 == r * c && a.len() == n * 95 && b.len() == n * 2);
        let (a, b, w) = (Dev::from(a), Dev::from(b), Dev::new(r * c * 4));
        unsafe { ck(unpack(a.0, b.0, 95, n as i32, w.0, gpu.bad.0)) };
        gpu.check();
        Matrix { w, r, c }
    }
}
fn expand_fp8(raw: &[u8], scales: &[u8], cols: usize) -> Row {
    let table: Row = (0..256usize)
        .map(|v| {
            let exp = (v >> 3) & 15;
            (if v >= 128 { -1. } else { 1. })
                * 2f32.powi(exp.max(1) as i32 - 7)
                * (if exp == 0 { 0. } else { 1. } + (v & 7) as f32 / 8.)
        })
        .collect();
    let mut data = vec![0.; raw.len()];
    let (blocks, _) = raw.as_chunks::<32>();
    let (output, _) = data.as_chunks_mut::<32>();
    for (j, (a, b)) in blocks.iter().zip(output).enumerate() {
        let scale = 2f32.powi(scales[j / cols * (cols / 32) + j % (cols / 32)] as i32 - 127);
        for (x, &v) in b.iter_mut().zip(a) {
            *x = table[v as usize] * scale;
        }
    }
    data
}
fn bf(bytes: &[u8]) -> Row {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| f32::from_bits((u16::from_le_bytes(b) as u32) << 16))
        .collect()
}
struct Source {
    h: Ptr,
    offsets: Vec<[u64; MAX_SPANS]>,
}
impl Drop for Source {
    fn drop(&mut self) {
        unsafe { stc_close(self.h) }
    }
}
impl Source {
    fn open(root: &Path, i: usize, s: &Shard, n: usize, quant: Quant) -> Self {
        let fields: &[(&str, &str, usize)] = match quant {
            Quant::Rans => &[
                ("rans_slots", "U8", BLOCK * 57),
                ("rans_scale", "F16", BLOCK * 2),
            ],
            Quant::Fixed => &[
                ("stc2_m", "I32", FIXED_BLOCKS * 32),
                ("stc2_scale", "F16", FIXED_BLOCKS * 2),
                ("stc2_s0", "U8", FIXED_BLOCKS),
            ],
        };
        let offsets = (0..n)
            .map(|id| {
                let mut offsets = [0; MAX_SPANS];
                for w in 1..=3 {
                    let name = format!("ffn.experts.{id}.w{w}");
                    for (plane, &(suffix, dtype, bytes)) in fields.iter().enumerate() {
                        let key = format!("{name}.{suffix}");
                        let r = s.span(&key);
                        assert_eq!(s.info(&key)["dtype"], dtype, "{key}");
                        if quant == Quant::Fixed {
                            let expected = if plane == 0 {
                                json!([8, FIXED_BLOCKS])
                            } else {
                                json!([FIXED_BLOCKS])
                            };
                            assert_eq!(s.info(&key)["shape"], expected, "{key}");
                        }
                        let stride = if quant == Quant::Fixed && plane == 0 {
                            let shape = s.span(&format!("{name}.shape"));
                            assert_eq!(shape.len(), SHAPE_BYTES);
                            assert_eq!(shape.end, r.start);
                            bytes + SHAPE_BYTES
                        } else {
                            bytes
                        };
                        if w == 1 {
                            offsets[plane] = r.start as u64;
                        }
                        assert_eq!(r.len(), bytes, "{key}");
                        assert_eq!(r.start, offsets[plane] as usize + (w - 1) * stride, "{key}");
                    }
                }
                offsets
            })
            .collect();
        let path: Vec<_> = file(root, i, quant).as_os_str().encode_wide().collect();
        let h = unsafe { stc_open(path.as_ptr(), path.len()) };
        assert!(!h.is_null(), "cannot open direct reader");
        Self { h, offsets }
    }
}
#[derive(Default, Debug)]
struct Work {
    // Wall times are nested. Expert time includes staging and the direct reader.
    attention_us: u64,
    mix_us: u64,
    coeff_us: u64,
    copied: usize,
    copy_hits: usize,
    experts_us: u64,
    decoder_us: u64,
    // Lookup measures the exposed wait. Worker time sums overlapping jobs.
    engram_lookup_us: u64,
    engram_worker_us: u64,
    engram_mix_us: u64,
    // Nested in attention. Ranking includes score production and readback.
    rank_us: u64,
    select_us: u64,
    index_bytes: usize,
    groups: [usize; 7],
    // Count repeated expert visits within a batch and full SGEMM expansions.
    tile_groups: usize,
    expansions: usize,
    routes: usize,
    duplicates: usize,
    split_calls: usize,
    ready_routes: usize,
}

struct Stage {
    ptr: Ptr,
    done: Ptr,
}
impl Stage {
    fn new(bytes: usize) -> Self {
        let mut ptr = std::ptr::null_mut();
        let mut done = std::ptr::null_mut();
        const DISABLE_TIMING: u32 = 2;
        unsafe {
            ck(cudaMallocHost(&mut ptr, bytes));
            let status = cudaEventCreateWithFlags(&mut done, DISABLE_TIMING);
            if status != 0 {
                cudaFreeHost(ptr);
                ck(status);
            }
        }
        Self { ptr, done }
    }
}
impl Drop for Stage {
    fn drop(&mut self) {
        unsafe {
            cudaEventDestroy(self.done);
            cudaFreeHost(self.ptr);
        }
    }
}

struct Pool {
    #[cfg(test)]
    forecast: Option<perf::Forecast>,
    #[cfg(test)]
    audit: Option<Vec<u16>>,
    quant: Quant,
    work: Option<Work>,
    slots: HashMap<usize, (usize, Dev)>,
    age: BTreeSet<(usize, usize)>,
    tick: usize,
    stages: Vec<Stage>,
    next: usize,
    limit: usize,
    ceiling: usize,
    miss: usize,
    read: f64,
    wait: f64,
}
impl Drop for Pool {
    fn drop(&mut self) {
        unsafe {
            cudaDeviceSynchronize();
        }
    }
}
impl Pool {
    fn new(gib: usize, quant: Quant) -> Self {
        assert!((1..=54).contains(&gib));
        // A second event-protected stage lets STC2 issue the next group
        // before the previous upload completes. Keep rANS single-stage.
        let overlap = std::env::var("DS4_STC_OVERLAP").map_or(quant == Quant::Fixed, |s| s == "1");
        let stages = (0..if overlap { 2 } else { 1 })
            .map(|_| Stage::new(quant.stage_bytes()))
            .collect();
        let ceiling = gib * GIB / quant.bytes();
        Self {
            quant,
            #[cfg(test)]
            forecast: None,
            #[cfg(test)]
            audit: None,
            work: (std::env::var("DS4_STC_PROFILE").as_deref() == Ok("1")).then(Work::default),
            slots: HashMap::new(),
            age: BTreeSet::new(),
            tick: 0,
            stages,
            next: 0,
            limit: ceiling,
            ceiling,
            miss: 0,
            read: 0.,
            wait: 0.,
        }
    }
    fn pop(&mut self) -> Dev {
        let (_, k) = self.age.pop_first().unwrap();
        self.slots.remove(&k).unwrap().1
    }
    fn pressure(&mut self) {
        let (free, host) = memory();
        assert!(host > 2 * GIB, "low host memory");
        if free <= 7 * GIB {
            unsafe { ck(cudaDeviceSynchronize()) }
            self.limit = self
                .slots
                .len()
                .saturating_sub((8 * GIB - free).div_ceil(self.quant.bytes()))
                .max(6);
            while self.slots.len() > self.limit {
                drop(self.pop())
            }
            guard();
        } else if free > 10 * GIB {
            self.limit = self.ceiling;
        }
    }
    fn fetch(&mut self, source: &Source, layer: usize, ids: &[usize]) -> Vec<Ptr> {
        assert!(!ids.is_empty() && ids.len() <= 6);
        let keys: Vec<_> = ids.iter().map(|i| layer * 384 + i).collect();
        let lengths = self.quant.spans();
        let mut cold = vec![];
        let mut offsets = vec![];
        for (&key, &id) in keys.iter().zip(ids) {
            if let Some((stamp, _)) = self.slots.get_mut(&key) {
                self.age.remove(&(*stamp, key));
                self.tick += 1;
                *stamp = self.tick;
                self.age.insert((*stamp, key));
            } else {
                cold.push(key);
                offsets.extend_from_slice(&source.offsets[id][..lengths.len()]);
            }
        }
        #[cfg(test)]
        if let Some(log) = &mut self.audit {
            log.extend([keys.len() as u16, cold.len() as u16]);
            log.extend(keys.iter().map(|&k| k as u16));
        }
        if !cold.is_empty() {
            let mut dst = [0usize; READ_GROUP * MAX_SPANS];
            self.miss += cold.len();
            let t = Instant::now();
            // An unrecorded event is already complete. Wait only for the
            // previous upload from this stage, never for later kernels.
            let Stage { ptr, done } = self.stages[self.next];
            self.next = (self.next + 1) % self.stages.len();
            if self.stages.len() > 1 {
                unsafe { ck(cudaEventSynchronize(done)) };
            }
            let read = Instant::now();
            unsafe {
                ck(stc_read_spans(
                    source.h,
                    cold.len(),
                    lengths.as_ptr(),
                    lengths.len(),
                    offsets.as_ptr(),
                    ptr,
                    self.quant.stage_bytes(),
                    dst.as_mut_ptr(),
                ))
            }
            self.read += read.elapsed().as_secs_f64();
            for (j, key) in cold.into_iter().enumerate() {
                let slot = if self.slots.len() >= self.limit {
                    self.pop()
                } else {
                    Dev::new(self.quant.bytes())
                };
                let mut pos = 0;
                for (plane, &len) in lengths.iter().enumerate() {
                    unsafe {
                        ck(cudaMemcpyAsync(
                            slot.0.add(pos),
                            ptr.add(dst[j * lengths.len() + plane]),
                            len,
                            1,
                            std::ptr::null_mut(),
                        ));
                    }
                    pos += len;
                }
                self.tick += 1;
                self.age.insert((self.tick, key));
                self.slots.insert(key, (self.tick, slot));
            }
            unsafe {
                if self.stages.len() > 1 {
                    ck(cudaEventRecord(done, std::ptr::null_mut()));
                } else {
                    ck(cudaDeviceSynchronize());
                }
            }
            self.wait += t.elapsed().as_secs_f64();
        }
        keys.iter().map(|k| self.slots[k].1 .0).collect()
    }
}
