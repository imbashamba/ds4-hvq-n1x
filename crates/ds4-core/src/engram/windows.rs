//! Bounded buffered reads for the short V4.1 verification batches.
//! The shard owns its file handles and workers across requests.

use super::{EngramShard, File, FileExt};
use std::sync::mpsc::{self, Sender};
use std::thread::{self, JoinHandle};

#[derive(Clone, Copy, PartialEq, Eq)]
struct Layout {
    weight: u64,
    scale: u64,
    width: usize,
}

impl Layout {
    fn stride(self) -> usize {
        self.width + self.width / 32
    }

    fn read(self, file: &File, row: u64, dst: &mut [u8]) -> std::io::Result<()> {
        let (weights, scales) = dst.split_at_mut(self.width);
        file.read_exact_at(weights, self.weight + row * self.width as u64)?;
        file.read_exact_at(scales, self.scale + row * (self.width / 32) as u64)
    }
}

// Jobs own their data. Failed reads cannot leave writes to GPU staging
// slots in flight when the caller retries or drops the feed.
struct Job {
    rows: Vec<u64>,
    layout: Layout,
    reply: Sender<std::io::Result<Vec<u8>>>,
}

struct Pool {
    senders: Vec<Sender<Job>>,
    handles: Vec<JoinHandle<()>>,
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.senders.clear();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

impl Pool {
    fn open(shard: &EngramShard, count: usize) -> Option<Self> {
        let mut pool = Self {
            senders: Vec::new(),
            handles: Vec::new(),
        };
        for _ in 0..count {
            let file = shard.random_reader()?;
            let (tx, rx) = mpsc::channel::<Job>();
            let handle = thread::Builder::new()
                .name("ds41-row".into())
                .spawn(move || {
                    for job in rx {
                        let stride = job.layout.stride();
                        let mut data = vec![0; job.rows.len() * stride];
                        let result = job
                            .rows
                            .iter()
                            .zip(data.chunks_exact_mut(stride))
                            .try_for_each(|(&row, dst)| job.layout.read(&file, row, dst));
                        let _ = job.reply.send(result.map(|_| data));
                    }
                })
                .ok()?;
            pool.senders.push(tx);
            pool.handles.push(handle);
        }
        Some(pool)
    }

    fn gather(&self, layout: Layout, rows: &[u64]) -> Option<Vec<u8>> {
        let chunk = rows.len().div_ceil(self.senders.len()).max(1);
        let mut pending = Vec::new();
        for (tx, part) in self.senders.iter().zip(rows.chunks(chunk)) {
            let (reply, rx) = mpsc::channel();
            tx.send(Job {
                rows: part.to_vec(),
                layout,
                reply,
            })
            .ok()?;
            pending.push(rx);
        }
        let mut data = Vec::with_capacity(rows.len() * layout.stride());
        // Read in submission order, regardless of completion order.
        for rx in pending {
            data.extend(rx.recv().ok()?.ok()?);
        }
        Some(data)
    }
}

// Direct mapped by immutable shard row. Budget includes the row tags.
#[derive(Default)]
struct Cache {
    layout: Option<Layout>,
    tags: Vec<u64>,
    data: Vec<u8>,
}

impl Cache {
    fn gather(
        &mut self,
        layout: Layout,
        rows: &[u64],
        budget: usize,
        file: &File,
        pool: Option<&Pool>,
    ) -> Option<Vec<u8>> {
        let stride = layout.stride();
        if self.layout != Some(layout) {
            let slots = budget / (stride + std::mem::size_of::<u64>());
            self.tags = vec![u64::MAX; slots];
            self.data = vec![0; slots * stride];
            self.layout = Some(layout);
        }
        let slots = self.tags.len();
        let mut output = vec![0; rows.len() * stride];
        let mut missing = Vec::new();
        let mut positions = Vec::new();
        for (i, &row) in rows.iter().enumerate() {
            if slots != 0 && self.tags[row as usize % slots] == row {
                let src = row as usize % slots * stride;
                output[i * stride..(i + 1) * stride].copy_from_slice(&self.data[src..src + stride]);
            } else {
                missing.push(row);
                positions.push(i);
            }
        }
        let bytes = if let Some(pool) = pool {
            pool.gather(layout, &missing)?
        } else {
            let mut data = vec![0; missing.len() * stride];
            for (&row, dst) in missing.iter().zip(data.chunks_exact_mut(stride)) {
                layout.read(file, row, dst).ok()?;
            }
            data
        };
        for (&i, src) in positions.iter().zip(bytes.chunks_exact(stride)) {
            output[i * stride..(i + 1) * stride].copy_from_slice(src);
            if slots != 0 {
                let slot = rows[i] as usize % slots;
                self.tags[slot] = rows[i];
                self.data[slot * stride..(slot + 1) * stride].copy_from_slice(src);
            }
        }
        if trace() {
            eprintln!(
                "ds41: rows={} hits={} reads={}",
                rows.len(),
                rows.len() - missing.len(),
                2 * missing.len()
            );
        }
        Some(output)
    }
}

pub(super) struct Decode {
    count: usize,
    budget: usize,
    pool: Option<Pool>,
    cache: Cache,
}

fn trace() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("DS41_N1X_IO_TRACE").is_some())
}

impl Decode {
    pub(super) fn configured() -> Option<Self> {
        let value = |key| {
            std::env::var(key)
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0)
        };
        let count = value("DS41_N1X_READERS").clamp(1, 8);
        let budget = value("DS41_N1X_CACHE_MIB").min(32) << 20;
        (count > 1 || budget > 0).then(|| Self {
            count,
            budget,
            pool: None,
            cache: Cache::default(),
        })
    }
}

impl EngramShard {
    pub(crate) fn decode_enabled(&self) -> bool {
        self.decode.is_some()
    }

    pub(crate) fn decode_rows(
        &mut self,
        rows: &[u64],
        weight: u64,
        scale: u64,
        width: u32,
    ) -> Option<Vec<u8>> {
        let state = self.decode.as_ref()?;
        if state.count > 1 && state.pool.is_none() {
            let pool = Pool::open(self, state.count);
            if pool.is_none() {
                self.decode = None;
                return None;
            }
            self.decode.as_mut()?.pool = pool;
        }
        let state = self.decode.as_mut()?;
        let layout = Layout {
            weight,
            scale,
            width: width as usize,
        };
        if state.budget == 0 {
            let data = state.pool.as_ref()?.gather(layout, rows)?;
            if trace() {
                eprintln!("ds41: rows={} hits=0 reads={}", rows.len(), 2 * rows.len());
            }
            return Some(data);
        }
        state
            .cache
            .gather(layout, rows, state.budget, &self.file, state.pool.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_reads_and_collisions() {
        let path = std::env::temp_dir().join(format!("ds41-pool-{}", std::process::id()));
        let bytes: Vec<_> = (0..4096).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let mut shard = EngramShard::open(&path).unwrap();
        for (count, budget) in [(4, 0), (1, 82), (4, 82)] {
            // Two cache lines force collisions even within a single batch.
            shard.decode = Some(Decode {
                count,
                budget,
                pool: None,
                cache: Cache::default(),
            });
            for (off, ids) in [(0, &[5, 3, 3, 8, 9, 2, 2][..]), (0, &[9, 2]), (1, &[9, 2])] {
                let rows = shard.decode_rows(ids, off, 3000, 32).unwrap();
                for (&row, got) in ids.iter().zip(rows.chunks_exact(33)) {
                    let start = (off + row * 32) as usize;
                    assert_eq!(&got[..32], &bytes[start..start + 32]);
                    assert_eq!(got[32], bytes[3000 + row as usize]);
                }
            }
            assert!(shard.decode_rows(&[2, 1], 1, 4096, 32).is_none());
            assert!(shard.decode_rows(&[1], 1, 3000, 32).is_some());
        }
        drop(shard);
        std::fs::remove_file(path).unwrap();
    }
}
