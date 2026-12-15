const HC: usize = 4 * H;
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
struct Mix {
    w: Matrix,
    base: Row,
    scale: Row,
    norm: Row,
}
impl Mix {
    fn load(s: &Shard, name: &str) -> Self {
        let v = s.plain(&format!("hc_{name}_fn"));
        assert_eq!(v.len(), 24 * HC);
        Self {
            w: Matrix {
                w: Dev::from(&v),
                c: HC,
                r: 24,
            },
            base: s.plain(&format!("hc_{name}_base")),
            scale: s.plain(&format!("hc_{name}_scale")),
            norm: s.plain(&format!("{name}_norm.weight")),
        }
    }
    fn split(h: &[f32], pre: &[f32]) -> Row {
        let mut x = vec![0.; h.len() / 4];
        for ((a, b), c) in h
            .chunks_exact(HC)
            .zip(pre.chunks_exact(4))
            .zip(x.chunks_exact_mut(H))
        {
            for (row, scale) in a.chunks_exact(H).zip(b) {
                for (u, v) in c.iter_mut().zip(row) {
                    *u += v * scale
                }
            }
        }
        x
    }
    fn before(&self, g: &Gpu, h: &[f32], pre: &mut [f32]) -> (Row, Row) {
        let mut x = Self::split(h, pre);
        normalize(&mut x, &self.norm);
        let mut norm = h.to_vec();
        for v in norm.chunks_exact_mut(HC) {
            let r = rms(v);
            for a in v {
                *a *= r
            }
        }
        let mut mix = g.run(&self.w, &norm, 1);
        for (m, p) in mix.chunks_exact_mut(24).zip(pre.chunks_exact_mut(4)) {
            for j in 0..24 {
                m[j] = m[j] * self.scale[(j / 4).min(2)] + self.base[j];
            }
            for j in 0..4 {
                p[j] = sig(m[j]) + 1e-6;
                m[4 + j] = 2. * sig(m[4 + j])
            }
            let c = &mut m[8..];
            for row in c.chunks_exact_mut(4) {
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
                    for r in c.chunks_exact_mut(4) {
                        let den = r.iter().sum::<f32>() + 1e-6;
                        for a in r {
                            *a /= den
                        }
                    }
                }
                for j in 0..4 {
                    let den = c[j] + c[j + 4] + c[j + 8] + c[j + 12] + 1e-6;
                    for i in 0..4 {
                        c[4 * i + j] /= den
                    }
                }
            }
        }
        (x, mix)
    }
    fn after(h: &mut [f32], mix: &[f32], out: &[f32]) {
        let mut old = vec![0.; HC];
        for ((a, m), y) in h
            .chunks_exact_mut(HC)
            .zip(mix.chunks_exact(24))
            .zip(out.chunks_exact(H))
        {
            old.copy_from_slice(a);
            for j in 0..4 {
                let row = &mut a[j * H..(j + 1) * H];
                for k in 0..H {
                    row[k] = old[k] * m[8 + j]
                        + old[H + k] * m[12 + j]
                        + old[2 * H + k] * m[16 + j]
                        + old[3 * H + k] * m[20 + j]
                        + y[k] * m[4 + j];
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
}
impl State {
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
            self.pairs.truncate(pos.div_ceil(ratio) * 1024);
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
    fn load(root: &Path, g: &Gpu, id: usize) -> Self {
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
        let src = Source::open(root, i, &s, if draft { 128 } else { 384 });
        let eg = matches!(id, 1 | 14).then(|| Engram::load(root, id));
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
            pairs.truncate(pos.div_ceil(2) * 1024);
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
    fn select(&self, g: &Gpu, x: &[f32], qr: &[f32], pos: usize, sh: &mut Shared) {
        let c = sh.rows;
        // At <=16K all candidate blocks fit. Restrict every row to its own
        // causal frontier before top-k, then restore chronological order.
        let scores = if c > 512 {
            let mut q = g.run(&self.w["attn.indexer.wq_b"], qr, 1);
            rotate_rows(&mut q, 128, 32, pos, 1, self.ratio, Rotation::Forward);
            let w = g.run(&self.w["attn.indexer.weights_proj"], x, 1);
            g.rank(&q, sh, &w)
        } else {
            vec![]
        };
        sh.selected.clear();
        for i in 0..x.len() / H {
            let count = (pos + i + 1) / self.ratio;
            let mut ids: Vec<_> = (0..count).collect();
            if count > 512 {
                let a = &scores[i * c..(i + 1) * c];
                ids.select_nth_unstable_by(512, |&u, &v| a[v].total_cmp(&a[u]).then(u.cmp(&v)));
                ids.truncate(512);
                ids.sort_unstable();
            }
            sh.selected.push(ids);
        }
    }
    fn attention(&mut self, g: &Gpu, x: &[f32], pos: usize, sh: &mut Shared) -> Row {
        let n = x.len() / H;
        let draft = self.id >= 40;
        let mut qr = g.run(&self.w["attn.wq_a"], x, 1);
        normalize(&mut qr, &self.v["attn.q_norm.weight"]);
        let mut q = g.run(&self.w["attn.wq_b"], &qr, 1);
        rotate_rows(&mut q, 512, 64, pos, 1, self.ratio, Rotation::Forward);
        let k = self.key(g, x, pos);
        self.state.rewind(pos, self.ratio);
        if self.w.contains_key("attn.compressor.wkv") {
            self.compress(g, x, pos, sh)
        }
        if self.w.contains_key("attn.indexer.wq_b") {
            self.select(g, x, &qr, pos, sh)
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
        let mut ids = vec![0; 641 * n];
        for (j, row) in ids.chunks_exact_mut(641).enumerate() {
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
