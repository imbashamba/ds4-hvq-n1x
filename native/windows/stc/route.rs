impl Layer {
    fn ffn(&self, g: &Gpu, x: &[f32], pool: &mut Pool) -> Row {
        pool.pressure();
        let bias = &self.v["ffn.gate.bias"];
        let experts = bias.len();
        assert_eq!(experts, self.src.offsets.len());
        let k = if self.id < 40 { 6 } else { 3 };
        let mut gate = g.run(&self.w["ffn.gate"], x, 1);
        assert_eq!(gate.len(), x.len() / H * experts);
        let mut routes = vec![];
        for row in gate.chunks_exact_mut(experts) {
            let mut ids: Vec<_> = (0..experts).collect();
            for s in &mut *row {
                *s = (s.max(0.) + (-s.abs()).exp().ln_1p()).sqrt()
            }
            let cmp = |&a: &usize, &b: &usize| {
                (row[b] + bias[b])
                    .total_cmp(&(row[a] + bias[a]))
                    .then(a.cmp(&b))
            };
            ids.select_nth_unstable_by(k, cmp);
            ids.truncate(k);
            ids.sort_unstable_by(cmp);
            let scale = 1.5 / ids.iter().map(|&i| row[i]).sum::<f32>();
            let weights: Row = ids.iter().map(|&i| row[i] * scale).collect();
            routes.push((ids, weights));
        }
        let mut h = g.run(&self.w["ffn.shared_experts.w1"], x, 1);
        let up = g.run(&self.w["ffn.shared_experts.w3"], x, 1);
        for (a, b) in h.iter_mut().zip(up) {
            let v = a.min(10.);
            *a = v * sig(v) * b.clamp(-10., 10.)
        }
        let mut out = g.run(&self.w["ffn.shared_experts.w2"], &h, 1);
        let begin = pool.work.as_ref().map(|_| Instant::now());
        if routes.len() < 32 {
            for (i, (ids, weights)) in routes.iter().enumerate() {
                let ptrs = pool.fetch(&self.src, self.id, ids);
                g.x.put(&x[i * H..(i + 1) * H]);
                unsafe {
                    ck(route_n(
                        ptrs.as_ptr(),
                        weights.as_ptr(),
                        g.x.0,
                        g.tmp.0,
                        g.y.0,
                        g.bad.0,
                        k as i32,
                    ))
                }
                for (a, v) in out[i * H..].iter_mut().zip(g.y.get(H)) {
                    *a += v
                }
            }
        } else {
            // Pack each expert's activation rows together. The last queued matmul
            // of a group can run while the CPU waits for the following SSD reads.
            let mut work = vec![vec![]; experts];
            for (r, (ids, weights)) in routes.iter().enumerate() {
                for (&id, &w) in ids.iter().zip(weights) {
                    work[id].push((r, w))
                }
            }
            let mut used: Vec<_> = (0..experts).filter(|&j| !work[j].is_empty()).collect();
            if let Some(profile) = &mut pool.work {
                for &j in &used {
                    let bin = work[j].len().next_power_of_two().ilog2() as usize;
                    profile.groups[bin.min(profile.groups.len() - 1)] += 1;
                }
            }
            used.sort_by_key(|&j| !pool.slots.contains_key(&(self.id * 384 + j)));
            let mut cursor = 0;
            let mut order = vec![];
            assert!(routes.len() * k * H * 4 <= g.y.1);
            for group in used.chunks(6) {
                let ptrs = pool.fetch(&self.src, self.id, group);
                for (&j, p) in group.iter().zip(ptrs) {
                    let mut input = Vec::with_capacity(work[j].len() * H);
                    for &(i, w) in &work[j] {
                        input.extend_from_slice(&x[i * H..(i + 1) * H]);
                        order.push((i, w));
                    }
                    g.x.put(&input);
                    unsafe {
                        ck(expert_batch(
                            g.h,
                            p,
                            g.x.0,
                            g.y.0.add(cursor * 4),
                            g.tmp.0,
                            work[j].len() as i32,
                            g.bad.0,
                        ))
                    }
                    cursor += input.len();
                }
            }
            for ((i, w), row) in order.into_iter().zip(g.y.get(cursor).chunks_exact(H)) {
                for (u, v) in out[i * H..].iter_mut().zip(row) {
                    *u += v * w
                }
            }
        }
        g.check();
        if let (Some(t), Some(profile)) = (begin, &mut pool.work) {
            profile.experts_us += t.elapsed().as_micros() as u64;
        }
        out
    }
    fn step(
        &mut self,
        g: &Gpu,
        pool: &mut Pool,
        h: &mut [f32],
        pre: &mut [f32],
        sh: &mut Shared,
        pos: usize,
    ) {
        let start = pool.work.as_ref().map(|_| Instant::now());
        let (x, m) = self.att.before(g, h, pre);
        let y = self.attention(g, &x, pos, sh);
        Mix::after(h, &m, &y);
        if let (Some(t), Some(profile)) = (start, &mut pool.work) {
            profile.attention_us += t.elapsed().as_micros() as u64;
        }
        let (x, m) = self.ff.before(g, h, pre);
        let y = self.ffn(g, &x, pool);
        Mix::after(h, &m, &y);
        if (LAST_SOURCE..TARGET_LAYERS).contains(&self.id) {
            if let (Some(t), Some(profile)) = (start, &mut pool.work) {
                profile.decoder_us += t.elapsed().as_micros() as u64;
            }
        }
    }
}
