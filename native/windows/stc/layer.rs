const STREAMS: usize = 4;
const HC: usize = STREAMS * H;
// Pre and post weights followed by the stream mixing matrix.
const MIX_WIDTH: usize = 2 * STREAMS + STREAMS * STREAMS;
fn normalize(v: &mut [f32], scale: &[f32]) {
    for row in v.chunks_exact_mut(scale.len()) {
        let r = rms(row);
        for (a, b) in row.iter_mut().zip(scale) {
            *a *= r * b
        }
    }
}
#[derive(Clone, Copy)]
enum Rotation {
    Forward,
    Inverse,
}
fn rotate_rows(
    v: &mut [f32],
    width: usize,
    heads: usize,
    pos: usize,
    stride: usize,
    ratio: usize,
    direction: Rotation,
) {
    let theta = if ratio > 0 { 160000f64 } else { 10000. };
    let corr = |n: f64| 32. * (65536. / (std::f64::consts::TAU * n)).ln() / theta.ln();
    let lo = corr(32.).floor();
    let hi = corr(1.).ceil();
    for j in 0..32 {
        let mut freq = theta.powf(-(j as f64) / 32.);
        if ratio > 0 {
            freq *= 1. - ((j as f64 - lo) / (hi - lo)).clamp(0., 1.) * 15. / 16.;
        }
        for (i, b) in v.chunks_exact_mut(width * heads).enumerate() {
            let (sin, cos) = ((pos + i * stride) as f64 * freq).sin_cos();
            let (s, c) = (
                if matches!(direction, Rotation::Inverse) {
                    -sin as f32
                } else {
                    sin as f32
                },
                cos as f32,
            );
            for h in b.chunks_exact_mut(width) {
                let k = width - 64 + 2 * j;
                let (a, b) = (h[k], h[k + 1]);
                h[k] = a * c - b * s;
                h[k + 1] = a * s + b * c;
            }
        }
    }
}
const MIX_ROWS: usize = 256;
struct Mix {
    w: Matrix,
    base: Row,
    scale: Row,
    norm: Row,
}
impl Mix {
    fn load(s: &Shard, name: &str) -> Self {
        let v = s.plain(&format!("hc_{name}_fn"));
        assert_eq!(v.len(), MIX_WIDTH * HC);
        Self {
            w: Matrix {
                w: Dev::from(&v),
                c: HC,
                r: MIX_WIDTH,
            },
            base: s.plain(&format!("hc_{name}_base")),
            scale: s.plain(&format!("hc_{name}_scale")),
            norm: s.plain(&format!("{name}_norm.weight")),
        }
    }
    fn split(h: &[f32], pre: &[f32]) -> Row {
        let mut x = vec![0.; h.len() / STREAMS];
        let (hidden, _) = h.as_chunks::<HC>();
        let (weights, _) = pre.as_chunks::<STREAMS>();
        let (output, _) = x.as_chunks_mut::<H>();
        for ((a, b), c) in hidden.iter().zip(weights).zip(output) {
            for (row, scale) in a.as_chunks::<H>().0.iter().zip(b) {
                for (u, v) in c.iter_mut().zip(row) {
                    *u += v * scale
                }
            }
        }
        x
    }
    fn coefficients(&self, g: &Gpu, h: &[f32], work: Option<&mut Work>) -> Row {
        let start = work.as_ref().map(|_| Instant::now());
        let mut norm = h.to_vec();
        let scale = |rows: &mut [f32]| {
            for v in rows.as_chunks_mut::<HC>().0 {
                let r = rms(v);
                for a in v {
                    *a *= r;
                }
            }
        };
        if g.paths.mix_overlap && h.len() >= MIX_ROWS * HC {
            // Split between rows to preserve each FP32 reduction.
            let (left, right) = norm.split_at_mut((h.len() / HC / 2) * HC);
            std::thread::scope(|s| {
                s.spawn(|| scale(left));
                scale(right);
            });
        } else {
            scale(&mut norm);
        }
        let mix = g.run(&self.w, &norm, 1);
        if let (Some(t), Some(w)) = (start, work) {
            w.coeff_us += t.elapsed().as_micros() as u64;
        }
        mix
    }

    fn before(
        &self,
        g: &Gpu,
        h: &[f32],
        pre: &mut [f32],
        mut work: Option<&mut Work>,
    ) -> (Row, Row) {
        let begin = work.as_ref().map(|_| Instant::now());
        let norm = &self.norm;
        let input = || {
            let mut x = Self::split(h, pre);
            normalize(&mut x, norm);
            x
        };
        // The input consumes the previous sublayer's pre weights. The new
        // coefficients only need h. CUDA stays on the owner thread.
        let (x, mut mix) = if g.paths.mix_overlap && h.len() >= MIX_ROWS * HC {
            std::thread::scope(|s| {
                let x = s.spawn(input);
                let m = self.coefficients(g, h, work.as_deref_mut());
                (x.join().unwrap(), m)
            })
        } else {
            (input(), self.coefficients(g, h, work.as_deref_mut()))
        };
        let (coeffs, _) = mix.as_chunks_mut::<MIX_WIDTH>();
        let (weights, _) = pre.as_chunks_mut::<STREAMS>();
        for (m, p) in coeffs.iter_mut().zip(weights) {
            for (j, a) in m.iter_mut().enumerate() {
                *a = *a * self.scale[(j / STREAMS).min(2)] + self.base[j];
            }
            for j in 0..STREAMS {
                p[j] = sig(m[j]) + 1e-6;
                m[STREAMS + j] = 2. * sig(m[STREAMS + j])
            }
            let (c, _) = m[2 * STREAMS..].as_chunks_mut::<STREAMS>();
            for row in &mut *c {
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                for a in &mut *row {
                    *a = (*a - mx).exp()
                }
                let den = row.iter().sum::<f32>();
                for a in row {
                    *a = *a / den + 1e-6
                }
            }
            for t in 0..20 {
                if t > 0 {
                    for r in &mut *c {
                        let den = r.iter().sum::<f32>() + 1e-6;
                        for a in r {
                            *a /= den
                        }
                    }
                }
                for j in 0..STREAMS {
                    let den = c[0][j] + c[1][j] + c[2][j] + c[3][j] + 1e-6;
                    for row in &mut *c {
                        row[j] /= den
                    }
                }
            }
        }
        if let (Some(t), Some(w)) = (begin, work) {
            w.mix_us += t.elapsed().as_micros() as u64;
        }
        (x, mix)
    }
    fn after(h: &mut [f32], mix: &[f32], out: &[f32]) {
        let mut old = vec![0.; HC];
        let (hidden, _) = h.as_chunks_mut::<HC>();
        let (coeffs, _) = mix.as_chunks::<MIX_WIDTH>();
        let (output, _) = out.as_chunks::<H>();
        for ((a, m), y) in hidden.iter_mut().zip(coeffs).zip(output) {
            old.copy_from_slice(a);
            let (matrix, _) = m[2 * STREAMS..].as_chunks::<STREAMS>();
            for (j, row) in a.as_chunks_mut::<H>().0.iter_mut().enumerate() {
                for k in 0..H {
                    row[k] = old[k] * matrix[0][j]
                        + old[H + k] * matrix[1][j]
                        + old[2 * H + k] * matrix[2][j]
                        + old[3 * H + k] * matrix[3][j]
                        + y[k] * m[STREAMS + j];
                }
            }
        }
    }
}
#[derive(Default)]
struct State {
    kv: Row,
    // Raw rows before this absolute position were omitted in an old chunk.
    base: usize,
    // Device rows beyond this frontier may belong to a rejected suffix.
    complete: usize,
    pairs: Row,
}
#[derive(Default)]
#[cfg_attr(test, derive(Clone))]
struct Shared {
    bank: usize,
    rows: usize,
    selected: Vec<Vec<usize>>,
    candidates: Vec<i32>,
}
const CANDIDATE_BLOCKS: usize = 2048;
const KEYS_PER_BLOCK: usize = 8;
const CANDIDATE_KEYS: usize = CANDIDATE_BLOCKS * KEYS_PER_BLOCK;
const INDEX_TOP: usize = 512;
const INDEX_MIN_ROWS: usize = 32;

// Official 1214 inference/model.py:570–612. Rank each visible block
// by its maximum and always include the most recent partial block.
fn candidate_blocks(scores: &[f32], out: &mut Vec<i32>) {
    let start = out.len();
    let last = (scores.len() - 1) / KEYS_PER_BLOCK;
    let mut blocks: Vec<_> = scores
        .chunks(KEYS_PER_BLOCK)
        .enumerate()
        .map(|(i, row)| {
            (
                i,
                if i == last {
                    f32::INFINITY
                } else {
                    row.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                },
            )
        })
        .collect();
    if blocks.len() > CANDIDATE_BLOCKS {
        blocks.select_nth_unstable_by(CANDIDATE_BLOCKS, |a, b| {
            b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))
        });
        blocks.truncate(CANDIDATE_BLOCKS);
    }
    blocks.sort_unstable_by_key(|x| x.0);
    out.extend(blocks.into_iter().map(|x| x.0 as i32));
    out.resize(start + CANDIDATE_BLOCKS, -1);
}

fn select_keys(scores: &[f32], visible: usize, blocks: &[i32]) -> Vec<usize> {
    let position =
        |i: usize| blocks[i / KEYS_PER_BLOCK] as usize * KEYS_PER_BLOCK + i % KEYS_PER_BLOCK;
    let mut ids: Vec<_> = if blocks.is_empty() {
        (0..visible).collect()
    } else {
        (0..scores.len())
            .take_while(|&i| blocks[i / KEYS_PER_BLOCK] >= 0 && position(i) < visible)
            .collect()
    };
    if ids.len() > INDEX_TOP {
        ids.select_nth_unstable_by(INDEX_TOP, |&u, &v| {
            scores[v].total_cmp(&scores[u]).then(u.cmp(&v))
        });
        ids.truncate(INDEX_TOP);
        ids.sort_unstable();
    }
    if !blocks.is_empty() {
        for id in &mut ids {
            *id = position(*id);
        }
    }
    ids
}

impl State {
    // Keep a rewindable tail on the host. The complete compressed history
    // stays on the device. Trim at even boundaries to retain pair alignment.
    fn trim(&mut self, base: usize) {
        if base <= self.base {
            return;
        }
        let drop_rows = base - self.base;
        assert!(drop_rows * 512 <= self.kv.len());
        self.kv.drain(..drop_rows * 512);
        if !self.pairs.is_empty() {
            assert!(drop_rows.is_multiple_of(2));
            self.pairs.drain(..drop_rows / 2 * 1024);
        }
        self.base = base;
    }
    fn skip_to(&mut self, end: usize) {
        self.base = end;
        self.kv.clear();
    }
    fn rewind(&mut self, pos: usize, ratio: usize) {
        if pos == 0 {
            self.base = 0;
        }
        assert!(pos >= self.base);
        let len = (pos - self.base) * 512;
        assert!(len <= self.kv.len());
        self.kv.truncate(len);
        if let Some(complete) = pos.checked_div(ratio) {
            // Only compressor sources own complete rows. A source checks its
            // write offset against this frontier before publishing again.
            self.complete = self.complete.min(complete);
            self.pairs
                .truncate((pos - self.base).div_ceil(ratio) * 1024);
        }
    }
}
fn ratio(id: usize) -> usize {
    match id {
        2..=19 => 2,
        // Selector 36 serves the last three target layers as well. Only
        // the following DSpark layers return to window-only attention.
        20..TARGET_LAYERS => 1,
        _ => 0,
    }
}
struct Layer {
    id: usize,
    ratio: usize,
    w: HashMap<String, Matrix>,
    v: HashMap<String, Row>,
    att: Mix,
    ff: Mix,
    src: Source,
    eg: Option<Engram>,
    state: State,
}
impl Layer {
    fn load(root: &Path, g: &Gpu, id: usize, quant: Quant) -> Self {
        guard();
        let draft = id >= 40;
        let i = if draft { id + 4 } else { id + 3 };
        let s = Shard::open(
            root,
            i,
            if draft {
                format!("mtp.{}.", id - 40)
            } else {
                format!("layers.{id}.")
            },
            quant,
        );
        let ratio = ratio(id);
        let mut w = HashMap::new();
        let mut v = HashMap::new();
        for k in [
            "attn.wq_a",
            "attn.wq_b",
            "attn.wkv",
            "attn.wo_a",
            "attn.wo_b",
            "ffn.gate",
            "ffn.shared_experts.w1",
            "ffn.shared_experts.w2",
            "ffn.shared_experts.w3",
            "attn.compressor.wkv",
            "attn.compressor.wgate",
            "attn.indexer.wq_b",
            "attn.indexer.wk",
            "attn.indexer.weights_proj",
            "main_proj",
            "markov_head.head",
        ] {
            if !s.info(&format!("{k}.shape")).is_null() || !s.info(&format!("{k}.weight")).is_null()
            {
                w.insert(k.to_string(), s.matrix(g, k));
            }
        }
        for k in [
            "attn.q_norm.weight",
            "attn.kv_norm.weight",
            "attn.attn_sink",
            "ffn.gate.bias",
            "attn.compressor.norm.weight",
            "attn.indexer.k_norm.weight",
            "main_norm.weight",
            "norm.weight",
            "markov_head.embed.weight",
            "confidence_head.proj.weight",
        ] {
            if !s.info(k).is_null() {
                v.insert(k.to_string(), s.plain(k));
            }
        }
        assert_eq!(w.contains_key("attn.compressor.wkv"), SOURCES.contains(&id));
        let src = Source::open(root, i, &s, if draft { 128 } else { 384 }, quant);
        let eg = ENGRAM_LAYERS.contains(&id).then(|| Engram::load(root, id));
        Self {
            id,
            ratio,
            w,
            v,
            src,
            eg,
            att: Mix::load(&s, "attn"),
            ff: Mix::load(&s, "ffn"),
            state: State::default(),
        }
    }
    fn key(&self, g: &Gpu, x: &[f32], pos: usize) -> Row {
        let mut k = g.run(&self.w["attn.wkv"], x, 1);
        normalize(&mut k, &self.v["attn.kv_norm.weight"]);
        rotate_rows(&mut k, 512, 1, pos, 1, self.ratio, Rotation::Forward);
        k
    }
    // Only source layers publish compressed KV. Retain the even half of
    // each pair so a rejected draft can resume on either side of a boundary.
    fn compress(&mut self, g: &Gpu, x: &[f32], pos: usize, sh: &mut Shared) {
        let r = self.ratio;
        let first = pos / r;
        let n = x.len() / H;
        let mut v = g.run(&self.w["attn.compressor.wkv"], x, 1);
        if r == 2 {
            let gate = g.run(&self.w["attn.compressor.wgate"], x, 1);
            let pairs = &mut self.state.pairs;
            pairs.truncate((pos - self.state.base).div_ceil(2) * 1024);
            let mut joined = vec![];
            for j in 0..n {
                let a = &v[j * 512..(j + 1) * 512];
                let b = &gate[j * 512..(j + 1) * 512];
                if (pos + j).is_multiple_of(2) {
                    pairs.extend(a);
                    pairs.extend(b)
                } else {
                    let p = &pairs[pairs.len() - 1024..];
                    for t in 0..512 {
                        let d = p[512 + t] - b[t];
                        joined.push(p[t] * sig(d) + a[t] * sig(-d))
                    }
                }
            }
            v = joined;
        }
        assert!(first <= self.state.complete);
        sh.bank = SOURCES.iter().position(|&id| id == self.id).unwrap();
        sh.rows = (pos + n) / r;
        sh.selected.clear();
        assert_eq!(v.len(), (sh.rows - first) * 512);
        if !v.is_empty() {
            normalize(&mut v, &self.v["attn.compressor.norm.weight"]);
            let mut keys = g.run(&self.w["attn.indexer.wk"], &v, 1);
            normalize(&mut keys, &self.v["attn.indexer.k_norm.weight"]);
            rotate_rows(
                &mut keys,
                128,
                1,
                first * r,
                r,
                self.ratio,
                Rotation::Forward,
            );
            rotate_rows(&mut v, 512, 1, first * r, r, self.ratio, Rotation::Forward);
            // Append only complete pairs. A rewind overwrites the stale suffix
            // in stream order before any consumer can select those positions.
            let bank = &g.banks[sh.bank];
            assert_eq!(keys.len(), (sh.rows - first) * 128);
            bank.keys.put_at(first * 128 * 4, &keys);
            bank.kv.put_at((RAW_ROWS + first) * 512 * 4, &v);
        }
        self.state.complete = sh.rows;
    }
    fn select(
        &self,
        g: &Gpu,
        x: &[f32],
        qr: &[f32],
        pos: usize,
        sh: &mut Shared,
        mut work: Option<&mut Work>,
    ) {
        let c = sh.rows;
        let n = x.len() / H;
        sh.selected.clear();
        if c <= INDEX_TOP {
            sh.selected
                .extend((0..n).map(|i| (0..(pos + i + 1) / self.ratio).collect()));
            return;
        }
        let source = self.id == LAST_SOURCE && c > CANDIDATE_KEYS;
        let filtered = self.id > LAST_SOURCE && c > CANDIDATE_KEYS;
        if source {
            sh.candidates.clear();
        }
        let mut q = g.run(&self.w["attn.indexer.wq_b"], qr, 1);
        rotate_rows(&mut q, 128, 32, pos, 1, self.ratio, Rotation::Forward);
        let w = g.run(&self.w["attn.indexer.weights_proj"], x, 1);
        // Bound scores to existing projection scratch even at 256K.
        let cols = if filtered { CANDIDATE_KEYS } else { c };
        let tile = PROJECTION_BYTES / (4 * cols);
        for begin in (0..n).step_by(tile) {
            let end = (begin + tile).min(n);
            let blocks = if filtered {
                &sh.candidates[begin * CANDIDATE_BLOCKS..end * CANDIDATE_BLOCKS]
            } else {
                &[][..]
            };
            let start = work.as_ref().map(|_| Instant::now());
            let mask = g.rank(
                &q[begin * 4096..end * 4096],
                sh,
                &w[begin * 32..end * 32],
                blocks,
            );
            let mut readback = |elements: usize| {
                work.as_deref_mut().zip(start).map(|(w, t)| {
                    let now = Instant::now();
                    w.rank_us += (now - t).as_micros() as u64;
                    w.index_bytes += elements * 4;
                    now
                })
            };
            // Layer 20 also builds the shared block shortlist from full
            // scores. Keep that reduction and narrow decode on the host.
            let selection;
            if g.paths.select && !source && end - begin >= INDEX_MIN_ROWS {
                let ids = g.top_keys(end - begin, cols, pos + begin, self.ratio, mask);
                selection = readback(ids.len());
                for (j, row) in ids.as_chunks::<INDEX_TOP>().0.iter().enumerate() {
                    let visible = (pos + begin + j + 1) / self.ratio;
                    sh.selected.push(
                        row[..visible.min(INDEX_TOP)]
                            .iter()
                            .map(|&id| id as usize)
                            .collect(),
                    );
                }
            } else {
                let scores = g.y.get((end - begin) * cols);
                selection = readback(scores.len());
                for (j, row) in scores.chunks_exact(cols).enumerate() {
                    let visible = (pos + begin + j + 1) / self.ratio;
                    if source {
                        candidate_blocks(&row[..visible], &mut sh.candidates);
                    }
                    let shortlist = if filtered {
                        &sh.candidates
                            [(begin + j) * CANDIDATE_BLOCKS..(begin + j + 1) * CANDIDATE_BLOCKS]
                    } else {
                        &[][..]
                    };
                    sh.selected.push(select_keys(row, visible, shortlist));
                }
            }
            if let (Some(w), Some(t)) = (work.as_deref_mut(), selection) {
                w.select_us += t.elapsed().as_micros() as u64;
            }
        }
    }
    // The host table uses the same f64 frequencies and rounding as raw KV.
    // Drafts can look four positions beyond the last valid target position.
    fn angles(&self, pos: usize, n: usize) -> &'static [f32] {
        use std::sync::OnceLock;
        static TABLES: [OnceLock<Row>; 2] = [OnceLock::new(), OnceLock::new()];
        let table = TABLES[usize::from(self.ratio > 0)].get_or_init(|| {
            let mut v = [0., 1.].repeat(32 * (LIMIT + 5));
            rotate_rows(&mut v, 64, 1, 0, 1, self.ratio, Rotation::Inverse);
            v
        });
        &table[pos * 64..(pos + n) * 64]
    }
    fn device_heads(&self, g: &Gpu, qr: &[f32], pos: usize, bank: usize) -> Row {
        let q = &self.w["attn.wq_b"];
        let a = &self.w["attn.wo_a"];
        let b = &self.w["attn.wo_b"];
        let n = qr.len() / q.c;
        assert_eq!((q.r, a.c * 8, a.r, b.r), (32768, 32768, b.c, H));
        assert!(n * q.c == qr.len() && n * a.r * 4 <= g.tmp.1 && q.c <= q.r);
        // The angle table follows the index rows. Align float2 loads.
        let offset = (64 + n * ATTENTION_IDS).next_multiple_of(2) * 4;
        g.tmp.put_at(offset, self.angles(pos, n));
        g.x.put(qr);
        unsafe {
            let count = n as i32;
            let angles = g.tmp.0.add(offset);
            ck(project(
                g.h, q.w.0, g.x.0, g.y.0, q.c as i32, q.r as i32, 1, count,
            ));
            ck(head_rope(g.y.0, angles, count, 0));
            ck(attention_rows(
                g.y.0,
                g.banks[bank].kv.0,
                g.tmp.0,
                g.tmp.0.add(64 * 4),
                g.x.0,
                count,
                g.paths.parallel as i32,
            ));
            ck(head_rope(g.x.0, angles, count, 1));
            // The output projection may now overwrite angles, sink and indices.
            #[cfg(test)]
            if g.paths.test_tf32 && n >= 32 {
                ck(cublasSetMathMode(g.h, 3));
            }
            ck(project(
                g.h,
                a.w.0,
                g.x.0,
                g.tmp.0,
                a.c as i32,
                (a.r / 8) as i32,
                8,
                count,
            ));
            ck(project(
                g.h, b.w.0, g.tmp.0, g.y.0, b.c as i32, b.r as i32, 1, count,
            ));
            #[cfg(test)]
            if g.paths.test_tf32 && n >= 32 {
                ck(cublasSetMathMode(g.h, 0));
            }
        }
        g.y.get(n * H)
    }
    fn attention(
        &mut self,
        g: &Gpu,
        x: &[f32],
        pos: usize,
        sh: &mut Shared,
        work: Option<&mut Work>,
    ) -> Row {
        let n = x.len() / H;
        let draft = self.id >= 40;
        let mut qr = g.run(&self.w["attn.wq_a"], x, 1);
        normalize(&mut qr, &self.v["attn.q_norm.weight"]);
        let k = self.key(g, x, pos);
        self.state.rewind(pos, self.ratio);
        if self.w.contains_key("attn.compressor.wkv") {
            self.compress(g, x, pos, sh)
        }
        if self.w.contains_key("attn.indexer.wq_b") {
            self.select(g, x, &qr, pos, sh, work)
        }
        let start = pos.saturating_sub(WINDOW).max(self.state.base);
        let mut kv = self.state.kv[(start - self.state.base) * 512..].to_vec();
        kv.extend_from_slice(&k);
        if !draft {
            self.state.kv.extend(k)
        }
        if let Some(rows) = (pos + n).checked_div(self.ratio) {
            assert_eq!(sh.rows, rows);
            assert_eq!(sh.selected.len(), n);
        }
        let mut ids = vec![0; ATTENTION_IDS * n];
        for (j, row) in ids
            .as_chunks_mut::<ATTENTION_IDS>()
            .0
            .iter_mut()
            .enumerate()
        {
            let end = if draft { pos + n } else { pos + j + 1 };
            let begin = if draft {
                start
            } else {
                end.saturating_sub(WINDOW).max(start)
            };
            let mut count = 0;
            for p in begin..end {
                count += 1;
                row[count] = (p - start) as i32;
            }
            if self.ratio > 0 {
                for &p in &sh.selected[j] {
                    count += 1;
                    row[count] = (RAW_ROWS + p) as i32;
                }
            }
            row[0] = count as i32;
        }
        if g.paths.heads && g.paths.resident {
            g.stage_attention(&kv, &self.v["attn.attn_sink"], &ids, sh);
            return self.device_heads(g, &qr, pos, sh.bank);
        }
        let mut q = g.run(&self.w["attn.wq_b"], &qr, 1);
        rotate_rows(&mut q, 512, 64, pos, 1, self.ratio, Rotation::Forward);
        let mut o = g.attend(&q, &kv, &self.v["attn.attn_sink"], &ids, sh);
        rotate_rows(&mut o, 512, 64, pos, 1, self.ratio, Rotation::Inverse);
        let a = &self.w["attn.wo_a"];
        let b = &self.w["attn.wo_b"];
        if !g.paths.resident {
            return g.run(b, &g.run(a, &o, 8), 1);
        }
        // Keep the grouped projection in scratch through the second GEMM.
        assert!(o.len() == n * 8 * a.c && a.r.is_multiple_of(8) && a.r == b.c);
        assert!(n * a.r * 4 <= g.tmp.1 && n * b.r * 4 <= g.y.1);
        g.x.put(&o);
        unsafe {
            ck(project(
                g.h,
                a.w.0,
                g.x.0,
                g.tmp.0,
                a.c as i32,
                (a.r / 8) as i32,
                8,
                n as i32,
            ));
            ck(project(
                g.h, b.w.0, g.tmp.0, g.y.0, b.c as i32, b.r as i32, 1, n as i32,
            ));
        }
        g.y.get(n * b.r)
    }
}
