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
}
fn prompt_pass(end: usize, len: usize) -> Pass {
    if len - end > FULL_TAIL {
        Pass::Compress
    } else {
        Pass::Full
    }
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
}
impl Model {
    fn load(root: &Path, inputs: Inputs, gib: usize, depth: usize) -> Self {
        let start = Instant::now();
        let g = Gpu::new();
        let pool = Pool::new(gib);
        let embed = Shard::open(root, 2, String::new());
        let shard = Shard::open(root, 43, String::new());
        let head = shard.matrix(&g, "head");
        let norm = shard.plain("norm.weight");
        let layers = (0..TARGET_LAYERS)
            .map(|i| Layer::load(root, &g, i))
            .collect();
        let draft = if depth > 0 {
            (40..43).map(|i| Layer::load(root, &g, i)).collect()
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
        let n = ids.len() - pos;
        let mut h = self.embed(&ids[pos..]);
        let mut pre = identity(n);
        let mut sh = Shared::default();
        let mut taps = vec![];
        let stop = match pass {
            Pass::Full => {
                if !self.draft.is_empty() {
                    taps.resize(n * 3 * H, 0.)
                }
                TARGET_LAYERS
            }
            Pass::Compress => LAST_SOURCE,
        };
        for l in &mut self.layers[..stop] {
            if let Some(eg) = &l.eg {
                eg.apply(&self.g, ids, &self.inputs.lookup, &mut h);
            }
            // 1214 DSpark consumes the HC mean before attention at layers 37..39.
            if l.id >= 37 && !taps.is_empty() {
                for (r, a) in h.chunks_exact(HC).enumerate() {
                    let j = (r * 3 + l.id - 37) * H;
                    for i in 0..H {
                        taps[j + i] = (a[i] + a[i + H] + a[i + 2 * H] + a[i + 3 * H]) * 0.25
                    }
                }
            }
            l.step(&self.g, &mut self.pool, &mut h, &mut pre, &mut sh, pos);
            if n >= 32 && (l.id + 1) % 10 == 0 {
                eprintln!(
                    "positions {pos}..{} layer {} misses {}",
                    ids.len(),
                    l.id + 1,
                    self.pool.miss
                )
            }
        }
        if pass == Pass::Compress {
            assert_eq!(outputs, 0);
            // The last compressor consumes the input to attention. Its shared
            // keys survive even when the source layer's own output is unused.
            let source = &mut self.layers[LAST_SOURCE];
            let mut x = Mix::split(&h, &pre);
            normalize(&mut x, &source.att.norm);
            source.compress(&self.g, &x, pos, &mut sh);
            for layer in self.layers[LAST_SOURCE..].iter_mut().chain(&mut self.draft) {
                layer.state.skip_to(ids.len());
            }
            self.reuse_floor = ids.len() + FULL_TAIL;
            return (vec![], taps);
        }
        let mut x = Mix::split(&h[(n - outputs) * HC..], &pre[(n - outputs) * 4..]);
        normalize(&mut x, &self.norm);
        let next = if outputs == 0 {
            vec![]
        } else {
            let logits = self.g.run(&self.head, &x, 1);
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
            logits
                .chunks_exact(VOCAB)
                .map(|v| sampler.sample(v))
                .collect()
        };
        (next, taps)
    }
}
