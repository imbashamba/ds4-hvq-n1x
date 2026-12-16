fn identity(n: usize) -> Row {
    [1., 0., 0., 0.].repeat(n)
}
fn best(x: &[f32]) -> u32 {
    assert!(x.iter().all(|v| v.is_finite()), "nonfinite logits");
    x.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32
}
const TARGET_LAYERS: usize = 40;
const LAST_SOURCE: usize = SOURCES[SOURCES.len() - 1];
// Once layer 20 has compressed a row, later layers only propagate its
// local dependencies through 20 causal windows. Keep another full window
// for the three DSpark taps and a pending final token for identical resends.
const FULL_TAIL: usize = (TARGET_LAYERS - LAST_SOURCE) * (WINDOW - 1) + WINDOW;
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Pass {
    Full,
    Compress,
    Joined(usize),
}
fn prompt_pass(end: usize, len: usize) -> Pass {
    if len - end > FULL_TAIL {
        Pass::Compress
    } else {
        Pass::Full
    }
}
// Each additional tile holds 80 MiB of host activations through layer 19.
// The long sweep bounds the entire pass, including a partial fourth tail tile.
const PREFIX_TILES: usize = 6;
const MIN_JOIN_TILES: usize = 5;
const SWEEP_TILES: usize = 3;
const MAX_TILES: usize = 17;

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
enum Prefix {
    #[default]
    Off,
    Separate,
    Joined,
    Wide,
}
impl Prefix {
    fn configured(quant: Quant, control: Option<&str>) -> Self {
        match (quant, control) {
            (Quant::Fixed, Some("1")) => Self::Separate,
            (Quant::Fixed, Some("2") | None) => Self::Joined,
            (Quant::Fixed, Some("3")) => Self::Wide,
            _ => Self::Off,
        }
    }

    fn step(self, pos: usize, len: usize, tail_tiles: usize) -> (usize, Pass) {
        let cut = prefix_stop(pos, len);
        let tiles = (cut - pos) / CHUNK;
        // A split tail revisits all 40 layers and can evict the prefix's
        // experts. Keep the same per-tile work and visit each layer once.
        if self == Self::Wide
            && tail_tiles == SWEEP_TILES
            && tiles >= MIN_JOIN_TILES
            && len - pos <= MAX_TILES * CHUNK
        {
            return (len, Pass::Joined(cut));
        }
        if self == Self::Joined
            && (MIN_JOIN_TILES..=PREFIX_TILES).contains(&tiles)
            && len - cut <= tail_tiles * CHUNK
        {
            return (len, Pass::Joined(cut));
        }
        if self == Self::Separate && tiles != 0 {
            return (prefix_end(pos, len), Pass::Compress);
        }
        let end = prefill_end(pos, len, tail_tiles);
        (end, prompt_pass(end, len))
    }

    // Only queue whole, single-tile compression passes. Drain both layers
    // before a wider pass takes the entire four-tile budget.
    fn engram_end(self, start: usize, len: usize, tail_tiles: usize) -> usize {
        let mut pos = start;
        for _ in 0..ENGRAM_AHEAD / ENGRAM_LAYERS.len() {
            if self.step(pos, len, tail_tiles) != (pos + CHUNK, Pass::Compress) {
                break;
            }
            pos += CHUNK;
        }
        pos
    }
}
// Leave strictly more than FULL_TAIL rows, including the pending token.
fn prefix_stop(pos: usize, len: usize) -> usize {
    let rows = (len - pos).saturating_sub(FULL_TAIL + 1);
    pos + rows / CHUNK * CHUNK
}

fn prefix_end(pos: usize, len: usize) -> usize {
    let tiles = (prefix_stop(pos, len) - pos) / CHUNK;
    // A lone last tile would refill every layer just before the full tail.
    let width = if tiles == PREFIX_TILES + 1 {
        PREFIX_TILES - 1
    } else {
        tiles.min(PREFIX_TILES)
    };
    pos + width * CHUNK
}

fn prefill_end(pos: usize, len: usize, tiles: usize) -> usize {
    let next = (pos + CHUNK).min(len);
    if len - pos <= tiles * CHUNK && prompt_pass(next, len) == Pass::Full {
        return len;
    }
    next
}
fn reusable(history: &[u32], prompt: &[u32], floor: usize) -> usize {
    let matched = history
        .iter()
        .zip(prompt)
        .take_while(|(a, b)| a == b)
        .count()
        .min(prompt.len() - 1);
    // Earlier branches would read windows whose inputs were pruned.
    if matched < floor {
        0
    } else {
        matched
    }
}
// At the earliest reusable position the drafter reads WINDOW prior taps.
// Each preceding target layer needs WINDOW - 1 more rows. The complete
// compressed history is still produced at LAST_SOURCE for every tile.
fn decoder_start(layer: usize, floor: usize) -> usize {
    if layer <= LAST_SOURCE {
        return 0;
    }
    let earlier = (TARGET_LAYERS - 1 - layer) * (WINDOW - 1);
    floor.saturating_sub(WINDOW + earlier)
}

struct Model {
    g: Gpu,
    pool: Pool,
    embed: Shard,
    head: Matrix,
    norm: Row,
    layers: Vec<Layer>,
    draft: Vec<Layer>,
    inputs: Inputs,
    history: Vec<u32>,
    reuse_floor: usize,
    #[cfg(test)]
    replay: Option<Replay>,
    #[cfg(test)]
    trace: Option<std::collections::BTreeMap<usize, Row>>,
}
impl Model {
    fn load(
        root: &Path,
        inputs: Inputs,
        gib: usize,
        depth: usize,
        quant: Quant,
        ctx: usize,
    ) -> Self {
        eprintln!(
            "{} | {gib} GiB expert cache, {} bytes per expert",
            quant.model(),
            quant.bytes()
        );
        let start = Instant::now();
        let g = Gpu::for_context(quant, ctx);
        let pool = Pool::new(gib, quant);
        if pool.work.is_some() {
            eprintln!("STC {:?}, pinned stages {}", g.paths, pool.stages.len());
        }
        let embed = Shard::open(root, 2, String::new(), quant);
        let shard = Shard::open(root, 43, String::new(), quant);
        let head = shard.matrix(&g, "head");
        let norm = shard.plain("norm.weight");
        let layers = (0..TARGET_LAYERS)
            .map(|i| Layer::load(root, &g, i, quant))
            .collect();
        let draft = if depth > 0 {
            (40..43).map(|i| Layer::load(root, &g, i, quant)).collect()
        } else {
            vec![]
        };
        eprintln!(
            "loaded in {:.2}s, {:.2} GiB CUDA free",
            start.elapsed().as_secs_f32(),
            memory().0 as f64 / GIB as f64
        );
        Self {
            g,
            pool,
            embed,
            head,
            norm,
            layers,
            draft,
            inputs,
            history: vec![],
            reuse_floor: 0,
            #[cfg(test)]
            replay: None,
            #[cfg(test)]
            trace: None,
        }
    }
    fn embed(&self, ids: &[u32]) -> Row {
        let w = self.embed.data("embed.weight");
        let mut h = Vec::with_capacity(ids.len() * HC);
        for &id in ids {
            let j = id as usize * H * 2;
            let e = bf(&w[j..j + H * 2]);
            for _ in 0..4 {
                h.extend(&e)
            }
        }
        h
    }
    fn target(
        &mut self,
        ids: &[u32],
        pos: usize,
        outputs: usize,
        pass: Pass,
        sampler: &mut Sampler,
    ) -> (Vec<u32>, Row) {
        self.target_pass(ids, pos, outputs, pass, sampler, None)
    }
    fn target_pass(
        &mut self,
        ids: &[u32],
        pos: usize,
        outputs: usize,
        pass: Pass,
        sampler: &mut Sampler,
        mut pipeline: Option<&mut EngramQueues>,
    ) -> (Vec<u32>, Row) {
        let n = ids.len() - pos;
        let mut h = self.embed(&ids[pos..]);
        let mut pre = identity(n);
        let mut shared: [Shared; MAX_TILES] = std::array::from_fn(|_| Shared::default());
        assert!(n <= shared.len() * CHUNK);
        let cut = match pass {
            Pass::Full => pos,
            Pass::Compress => ids.len(),
            Pass::Joined(end) => {
                assert_eq!(end, prefix_stop(pos, ids.len()));
                end
            }
        };
        let tail = ids.len() - cut;
        assert!(outputs <= tail);
        let mut taps = if self.draft.is_empty() {
            vec![]
        } else {
            vec![0.; tail * 3 * H]
        };
        let mut first = 0;
        let ahead = pipeline.is_none() && self.g.paths.engram_ahead && n >= CHUNK;
        let mut pending = EngramAhead::default();
        for index in 0..TARGET_LAYERS {
            // Engram depends on token IDs alone. Start its CPU lookup
            // while the preceding layer runs on the GPU.
            if ahead {
                if let Some(eg) = self.layers.get(index + 1).and_then(|l| l.eg.as_ref()) {
                    assert!(pending.jobs.is_empty());
                    pending.fill(eg, ids, &self.inputs.lookup, pos);
                }
            }
            if index == LAST_SOURCE && cut > pos {
                // Publish the skipped rows before the tail reads their keys.
                // Keep one causal selection and one CUDA tile per step.
                first = cut - pos;
                let source = &mut self.layers[LAST_SOURCE];
                for (tile, (hidden, mix)) in h[..first * HC]
                    .chunks(CHUNK * HC)
                    .zip(pre[..first * 4].chunks(CHUNK * 4))
                    .enumerate()
                {
                    let mut x = Mix::split(hidden, mix);
                    normalize(&mut x, &source.att.norm);
                    source.compress(&self.g, &x, pos + tile * CHUNK, &mut shared[tile]);
                }
                for layer in self.layers[LAST_SOURCE..].iter_mut().chain(&mut self.draft) {
                    layer.state.skip_to(cut);
                }
                self.reuse_floor = cut + FULL_TAIL;
                if tail == 0 {
                    return (vec![], taps);
                }
            }
            // Keep requested logits, including teacher-forced rows.
            let floor = self.reuse_floor.min(ids.len() - outputs);
            let l = &mut self.layers[index];
            // Keep this layer's experts hot across tiles. Each tile has its
            // own causal selection and sees only its own prefix of Engram IDs.
            let mut inputs = Row::new();
            let mut mixes = Row::new();
            for row in (first..n).step_by(CHUNK) {
                let offset = row - first;
                let at = pos + row;
                let until = (row + CHUNK).min(n);
                let end = pos + until;
                if self.g.paths.prune && end <= decoder_start(index, floor) {
                    l.state.skip_to(end);
                    continue;
                }
                let hidden = &mut h[row * HC..until * HC];
                let mix = &mut pre[row * 4..until * 4];
                if let Some(eg) = &l.eg {
                    let queue = match &mut pipeline {
                        Some(queues) => {
                            let slot = ENGRAM_LAYERS.iter().position(|&i| i == index).unwrap();
                            &mut queues[slot]
                        }
                        None => &mut pending,
                    };
                    eg.apply(
                        &self.g,
                        &ids[..end],
                        &self.inputs.lookup,
                        hidden,
                        self.pool.work.as_mut(),
                        queue,
                    );
                    if ahead {
                        pending.fill(eg, ids, &self.inputs.lookup, end);
                    }
                }
                // 1214 DSpark consumes the HC mean before attention at layers 37..39.
                if l.id >= 37 && !taps.is_empty() {
                    for (r, a) in hidden.chunks_exact(HC).enumerate() {
                        let j = ((offset + r) * 3 + l.id - 37) * H;
                        for i in 0..H {
                            taps[j + i] = (a[i] + a[i + H] + a[i + 2 * H] + a[i + 3 * H]) * 0.25
                        }
                    }
                }
                let sh = &mut shared[row / CHUNK];
                if !self.g.paths.ffn_batch || (inputs.is_empty() && until == n) {
                    l.step(&self.g, &mut self.pool, hidden, mix, sh, at);
                    continue;
                }
                // Only attention advances this layer's KV. Defer the row-local
                // FFN until adjacent tiles can share each expert expansion.
                let start = self.pool.work.as_ref().map(|_| Instant::now());
                let (x, m) = l.prepare_ffn(&self.g, &mut self.pool, hidden, mix, sh, at);
                if inputs.is_empty() {
                    inputs.reserve((n - row).min(FFN_TILES * CHUNK) * H);
                }
                inputs.extend_from_slice(&x);
                mixes.extend_from_slice(&m);
                if until == n || inputs.len() == FFN_TILES * CHUNK * H {
                    let begin = until - inputs.len() / H;
                    let y = l.ffn(&self.g, &inputs, &mut self.pool);
                    Mix::after(&mut h[begin * HC..until * HC], &mixes, &y);
                    inputs.clear();
                    mixes.clear();
                }
                if let (Some(t), Some(work)) = (start, &mut self.pool.work) {
                    if index >= LAST_SOURCE {
                        work.decoder_us += t.elapsed().as_micros() as u64;
                    }
                }
            }
            if n >= 32 && (l.id + 1).is_multiple_of(10) {
                eprintln!(
                    "positions {}..{} layer {} misses {}",
                    pos + first,
                    ids.len(),
                    l.id + 1,
                    self.pool.miss
                )
            }
            #[cfg(test)]
            if index == LAST_REPLAY {
                if let Some(replay) = &mut self.replay {
                    replay.visits += 1;
                    // Both visits use layer 14's KV and selection. Only the
                    // raw windows differ. Carry the final visit's pre-mix.
                    let previous = (replay.strength != 0.).then(|| h.clone());
                    for (layer, state) in self.layers[FIRST_REPLAY..=LAST_REPLAY]
                        .iter_mut()
                        .zip(&mut replay.state)
                    {
                        assert!(
                            !layer.w.contains_key("attn.compressor.wkv")
                                && !layer.w.contains_key("attn.indexer.wq_b")
                                && layer.eg.is_none()
                        );
                        std::mem::swap(&mut layer.state, state);
                        assert!(n <= CHUNK);
                        layer.step(
                            &self.g,
                            &mut self.pool,
                            &mut h,
                            &mut pre,
                            &mut shared[0],
                            pos,
                        );
                        std::mem::swap(&mut layer.state, state);
                    }
                    if let Some(first) = previous {
                        guide(&mut h, &first, replay.strength);
                    }
                }
            }
        }
        let mut x = Mix::split(&h[(n - outputs) * HC..], &pre[(n - outputs) * 4..]);
        normalize(&mut x, &self.norm);
        let next = if outputs == 0 {
            vec![]
        } else {
            let greedy = self.g.paths.greedy && sampler.is_greedy();
            #[cfg(test)]
            let greedy = greedy && self.trace.is_none();
            assert_eq!(self.g.project_rows(&self.head, &x, 1), outputs * VOCAB);
            if greedy && self.pool.work.is_none() {
                return (self.g.greedy_ids(0..outputs, None), taps);
            }
            let logits = self.g.y.get(outputs * VOCAB);
            #[cfg(test)]
            if let Some(rows) = &mut self.trace {
                for (i, row) in logits.chunks_exact(VOCAB).enumerate() {
                    rows.insert(ids.len() - outputs + 1 + i, row.to_vec());
                }
            }
            if self.pool.work.is_some() {
                let mut digest = Sha256::new();
                for v in &logits {
                    digest.update(v.to_le_bytes());
                }
                eprintln!(
                    "target {}..{} logits {:x}",
                    pos,
                    ids.len(),
                    digest.finalize()
                );
            }
            if greedy {
                let ids = self.g.greedy_ids(0..outputs, None);
                assert!(ids.iter().copied().eq(logits.chunks_exact(VOCAB).map(best)));
                return (ids, taps);
            }
            logits
                .chunks_exact(VOCAB)
                .map(|v| sampler.sample(v))
                .collect()
        };
        (next, taps)
    }
}
