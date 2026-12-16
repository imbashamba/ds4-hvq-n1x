#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum EngramMode {
    #[default]
    Inline,
    Layer,
    Pipeline,
}

impl EngramMode {
    fn configured(quant: Quant, ahead: Option<&str>, pipeline: Option<&str>) -> Self {
        match (quant, ahead, pipeline) {
            (Quant::Rans, _, _) | (_, Some("0"), _) => Self::Inline,
            (_, _, Some("0")) => Self::Layer,
            _ => Self::Pipeline,
        }
    }
}

const ENGRAM_HISTORY: usize = 3;
const ENGRAM_LAYERS: [usize; 2] = [1, 14];
const HEADS_PER_NGRAM: usize = 8;
const ENGRAM_HEADS: usize = ENGRAM_HISTORY * HEADS_PER_NGRAM;
const ENGRAM_HEAD_WIDTH: usize = 256;
const ENGRAM_WIDTH: usize = ENGRAM_HEADS * ENGRAM_HEAD_WIDTH;

struct Engram {
    slot: usize,
    table: Arc<EngramTable>,
    proj: Matrix,
    qk: Row,
}
// Workers share immutable CPU data. The CUDA owner keeps the projection.
struct EngramTable {
    shard: Shard,
    primes: Vec<usize>,
    mult: [u64; ENGRAM_HISTORY + 1],
}
impl Engram {
    fn load(root: &Path, i: usize) -> Self {
        let slot = ENGRAM_LAYERS.iter().position(|&l| l == i).unwrap();
        let shard = Shard::open(root, 47 + slot, format!("layers.{i}.engram."), Quant::Fixed);
        let mut qk = shard.plain("q_weight");
        for (x, k) in qk.iter_mut().zip(shard.plain("k_weight")) {
            *x *= k;
        }
        let proj = shard.fp8("wkv", 5 * H, ENGRAM_WIDTH);
        let primes = (16000001usize..)
            .filter(|&n| (2..=n.isqrt()).all(|d| n % d != 0))
            .skip(slot * ENGRAM_HEADS)
            .take(ENGRAM_HEADS)
            .collect();
        // Official Engram multipliers for these two layers, verified against inference/engram.py.
        let mult = [
            [
                76632096046245,
                4839876093313,
                35959672319349,
                73987337458391,
            ],
            [
                67716810739261,
                51510806800915,
                30921347202721,
                82619226485591,
            ],
        ][slot];
        Self {
            slot,
            table: Arc::new(EngramTable {
                shard,
                primes,
                mult,
            }),
            proj,
            qk,
        }
    }
}
impl EngramTable {
    fn gather(&self, ids: &[u32], lookup: &[u64], n: usize) -> Row {
        let mut values = vec![0.; ENGRAM_WIDTH * n];
        let data = self.shard.data("embed.stc2_m");
        let sc = self.shard.data("embed.stc2_scale");
        let state = self.shard.data("embed.stc2_s0");
        for (row, pos) in (ids.len() - n..ids.len()).enumerate() {
            let mut hash = 0u64;
            let mut offset = 0;
            for j in 0..=ENGRAM_HISTORY {
                let id = pos.checked_sub(j).map_or(2, |t| ids[t]);
                hash ^= lookup[id as usize] * self.mult[j];
                if j == 0 {
                    continue;
                }
                for a in 0..HEADS_PER_NGRAM {
                    let head = (j - 1) * HEADS_PER_NGRAM + a;
                    let p = self.primes[head];
                    let k = offset + hash as usize % p;
                    offset += p;
                    let scale =
                        |i: usize| f16::from_le_bytes(sc[i..i + 2].try_into().unwrap()).to_f32();
                    let scales = [scale(k * 4), scale(k * 4 + 2)];
                    unsafe {
                        ck(stc_rows(
                            2,
                            32,
                            data[k * 64..k * 64 + 64].as_ptr(),
                            scales.as_ptr(),
                            state[k * 2..k * 2 + 2].as_ptr(),
                            values[row * ENGRAM_WIDTH + head * ENGRAM_HEAD_WIDTH..].as_mut_ptr(),
                        ))
                    }
                }
            }
        }
        values
    }
}

// Each worker owns one tile, at most 24 MiB. Consume in token order
// even when the OS services mapped-page faults out of order.
const ENGRAM_AHEAD: usize = 4;
type EngramQueues = [EngramAhead; ENGRAM_LAYERS.len()];
#[derive(Default)]
struct EngramAhead {
    jobs: std::collections::VecDeque<std::thread::JoinHandle<(usize, Row, u64)>>,
}
impl EngramAhead {
    fn take(&mut self, end: usize, rows: usize) -> Option<(Row, u64)> {
        let (at, values, elapsed) = self.jobs.pop_front()?.join().unwrap();
        assert_eq!((at, values.len()), (end, rows * ENGRAM_WIDTH));
        Some((values, elapsed))
    }

    fn fill(&mut self, eg: &Engram, ids: &[u32], lookup: &Arc<[u64]>, start: usize) {
        for tile in self.jobs.len()..ENGRAM_AHEAD {
            let pos = start + tile * CHUNK;
            if pos >= ids.len() {
                break;
            }
            let end = (pos + CHUNK).min(ids.len());
            // The longest n-gram needs three prior IDs, including those
            // before a cached prefix. Never copy the entire conversation.
            let history = ids[pos.saturating_sub(ENGRAM_HISTORY)..end].to_vec();
            let lookup = Arc::clone(lookup);
            let table = Arc::clone(&eg.table);
            let task = std::thread::Builder::new().spawn(move || {
                let t = Instant::now();
                let values = table.gather(&history, &lookup, end - pos);
                (end, values, t.elapsed().as_micros() as u64)
            });
            // Fall back to synchronous lookup if workers are unavailable.
            let Ok(job) = task else { break };
            self.jobs.push_back(job);
        }
    }
}
impl Drop for EngramAhead {
    fn drop(&mut self) {
        // No mapped reads may outlive a failed or cancelled pass.
        for job in self.jobs.drain(..) {
            let _ = job.join();
        }
    }
}

impl Engram {
    fn apply(
        &self,
        gpu: &Gpu,
        ids: &[u32],
        lookup: &[u64],
        hidden: &mut [f32],
        mut work: Option<&mut Work>,
        pending: &mut EngramAhead,
    ) {
        let start = work.as_ref().map(|_| Instant::now());
        let n = hidden.len() / HC;
        let values = if let Some((values, elapsed)) = pending.take(ids.len(), n) {
            if let Some(w) = work.as_deref_mut() {
                w.engram_worker_us += elapsed;
            }
            values
        } else {
            self.table.gather(ids, lookup, n)
        };
        let mix = work.as_deref_mut().zip(start).map(|(w, t)| {
            let now = Instant::now();
            w.engram_lookup_us += (now - t).as_micros() as u64;
            now
        });
        let kv = gpu.run(&self.proj, &values, 1);
        let (states, _) = hidden.as_chunks_mut::<HC>();
        let (values, _) = kv.as_chunks::<{ 5 * H }>();
        for (x, v) in states.iter_mut().zip(values) {
            for (i, h) in x.as_chunks_mut::<H>().0.iter_mut().enumerate() {
                let k = &v[i * H..(i + 1) * H];
                let dot = h
                    .iter()
                    .zip(k)
                    .zip(&self.qk[i * H..])
                    .map(|((&x, &w), a)| x * w * a)
                    .sum::<f32>()
                    * rms(h)
                    * rms(k)
                    / (H as f32).sqrt();
                let gate = sig(dot.abs().max(1e-6).sqrt().copysign(dot));
                for (a, &b) in h.iter_mut().zip(&v[HC..]) {
                    *a += gate * b
                }
            }
        }
        if let (Some(w), Some(t)) = (work, mix) {
            w.engram_mix_us += t.elapsed().as_micros() as u64;
        }
    }
}
