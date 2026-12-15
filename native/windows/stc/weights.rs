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
fn file(root: &Path, i: usize) -> std::path::PathBuf {
    root.join(if i >= 47 { "stc2-2.19" } else { "stc-1.5" })
        .join(format!("model-{i:05}-of-00048.safetensors"))
}
impl Shard {
    fn open(root: &Path, i: usize, base: String) -> Self {
        let f = File::open(file(root, i)).expect("missing STC shard");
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
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect(),
            "BF16" => bf(data),
            _ => panic!("unsupported {k}"),
        }
    }
    fn matrix(&self, gpu: &Gpu, k: &str) -> Matrix {
        let shape = format!("{k}.shape");
        if self.info(&shape).is_null() {
            let key = format!("{k}.weight");
            let t = &self.info(&key)["shape"];
            let r = t[0].as_u64().unwrap() as usize;
            let c = t[1].as_u64().unwrap() as usize;
            let v = self.plain(&key);
            assert!(r > 0 && c > 0 && r <= VOCAB && c <= 32768);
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
fn bf(bytes: &[u8]) -> Row {
    bytes
        .chunks_exact(2)
        .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
        .collect()
}
struct Source {
    h: Ptr,
    offsets: Vec<[u64; 2]>,
}
impl Drop for Source {
    fn drop(&mut self) {
        unsafe { stc_close(self.h) }
    }
}
impl Source {
    fn open(root: &Path, i: usize, s: &Shard, n: usize) -> Self {
        let offsets = (0..n)
            .map(|id| {
                let mut pair = [0; 2];
                for (j, (suffix, stride)) in [("slots", 57), ("scale", 2)].iter().enumerate() {
                    for w in 1..=3 {
                        let r = s.span(&format!("ffn.experts.{id}.w{w}.rans_{suffix}"));
                        if w == 1 {
                            pair[j] = r.start as u64;
                        }
                        assert!(
                            r.len() == BLOCK * stride
                                && r.start == pair[j] as usize + (w - 1) * r.len()
                        );
                    }
                }
                pair
            })
            .collect();
        let path: Vec<_> = file(root, i).as_os_str().encode_wide().collect();
        let h = unsafe { stc_open(path.as_ptr(), path.len()) };
        assert!(!h.is_null(), "cannot open direct reader");
        Self { h, offsets }
    }
}
#[derive(Default, Debug)]
struct Work {
    // Wall times are nested. Expert time includes staging and the direct reader.
    attention_us: u64,
    experts_us: u64,
    decoder_us: u64,
    groups: [usize; 7],
    routes: usize,
    duplicates: usize,
}

struct Stage {
    ptr: Ptr,
    done: Ptr,
}
impl Stage {
    fn new() -> Self {
        let mut ptr = std::ptr::null_mut();
        let mut done = std::ptr::null_mut();
        const DISABLE_TIMING: u32 = 2;
        unsafe {
            ck(cudaMallocHost(&mut ptr, STAGE));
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
    fn new(gib: usize) -> Self {
        assert!((1..=54).contains(&gib));
        // Reserve the extra 46.77 MiB only when testing overlap.
        let overlap = std::env::var("DS4_STC_OVERLAP").as_deref() == Ok("1");
        let stages = (0..if overlap { 2 } else { 1 })
            .map(|_| Stage::new())
            .collect();
        let ceiling = gib * GIB / PACK;
        Self {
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
                .saturating_sub((8 * GIB - free).div_ceil(PACK))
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
                offsets.extend(source.offsets[id]);
            }
        }
        if !cold.is_empty() {
            let mut dst = [0usize; 12];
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
                ck(stc_read(
                    source.h,
                    cold.len(),
                    offsets.as_ptr(),
                    ptr,
                    STAGE,
                    dst.as_mut_ptr(),
                ))
            }
            self.read += read.elapsed().as_secs_f64();
            for (j, key) in cold.into_iter().enumerate() {
                let slot = if self.slots.len() >= self.limit {
                    self.pop()
                } else {
                    Dev::new(PACK)
                };
                unsafe {
                    ck(cudaMemcpyAsync(
                        slot.0,
                        ptr.add(dst[2 * j]),
                        SLOTS,
                        1,
                        std::ptr::null_mut(),
                    ));
                    ck(cudaMemcpyAsync(
                        slot.0.add(SLOTS),
                        ptr.add(dst[2 * j + 1]),
                        PACK - SLOTS,
                        1,
                        std::ptr::null_mut(),
                    ));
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
