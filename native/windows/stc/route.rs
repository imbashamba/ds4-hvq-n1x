#[derive(Default, Copy, Clone)]
#[repr(C)]
struct Contribution {
    row: i32,
    weight: f32,
}

fn routing_map(order: &[(usize, f32)], n: usize, top: usize) -> Vec<Contribution> {
    assert_eq!(order.len(), n * top);
    let mut map = vec![Contribution::default(); n * top];
    let mut counts = vec![0; n];
    for (row, &(i, weight)) in order.iter().enumerate() {
        assert!(counts[i] < top);
        map[i * top + counts[i]] = Contribution {
            row: row as i32,
            weight,
        };
        counts[i] += 1;
    }
    map
}

type Route = (Vec<usize>, Row);
const GROUP_MIN: usize = 32;
const VERIFY_MAX: usize = 6;
enum Destination {
    Host,
    Device,
}
impl Layer {
    fn shared_ffn(&self, g: &Gpu, x: &[f32], dst: Destination) -> Row {
        let w1 = &self.w["ffn.shared_experts.w1"];
        let w2 = &self.w["ffn.shared_experts.w2"];
        let w3 = &self.w["ffn.shared_experts.w3"];
        if g.paths.resident {
            // The router just uploaded x. No other projection has run since.
            let n = x.len() / H;
            let mid = w1.r;
            assert_eq!((w1.c, w2.r, w2.c, w3.c, w3.r), (H, H, mid, H, mid));
            assert!(mid.is_multiple_of(256) && n * mid * 8 <= g.tmp.1);
            assert!(n * H * 4 <= g.y.1);
            let grouped = matches!(dst, Destination::Device);
            assert!(2 * n * H * 4 <= g.x.1);
            unsafe {
                let out = if grouped { g.x.0.add(n * H * 4) } else { g.y.0 };
                ck(shared_ffn(
                    g.h, w1.w.0, w2.w.0, w3.w.0, g.x.0, out, g.tmp.0, n as i32, mid as i32,
                ));
            }
            if grouped {
                // sum_rows consumes the shared result in the second x span.
                return vec![];
            }
            return g.y.get(n * H);
        }
        let mut h = g.run(w1, x, 1);
        let up = g.run(w3, x, 1);
        for (a, b) in h.iter_mut().zip(up) {
            let v = a.min(10.);
            *a = v * sig(v) * b.clamp(-10., 10.)
        }
        g.run(w2, &h, 1)
    }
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
        let dst = if g.paths.resident && routes.len() >= GROUP_MIN {
            Destination::Device
        } else {
            Destination::Host
        };
        let mut out = self.shared_ffn(g, x, dst);
        let begin = pool.work.as_ref().map(|_| Instant::now());
        if g.paths.verify && routes.len() <= VERIFY_MAX && pool.limit >= k * routes.len() {
            self.verify(g, pool, x, &routes, &mut out);
        } else if routes.len() < GROUP_MIN {
            self.serial(g, pool, x, &routes, &mut out);
        } else {
            out = self.grouped(g, pool, x, &routes, out);
        }
        g.check();
        if let (Some(t), Some(profile)) = (begin, &mut pool.work) {
            profile.experts_us += t.elapsed().as_micros() as u64;
        }
        out
    }

    fn verify(&self, g: &Gpu, pool: &mut Pool, x: &[f32], routes: &[Route], out: &mut [f32]) {
        let k = routes[0].0.len();
        // Each unique slot is touched once and stays newer than every
        // eviction candidate until this launch is queued. Subsequent
        // overwrites use the same stream as the final slot consumer.
        let mut unique = vec![];
        let mut indices = vec![];
        let mut weights = vec![];
        for (ids, w) in routes {
            for &id in ids {
                let i = unique.iter().position(|&j| j == id).unwrap_or_else(|| {
                    unique.push(id);
                    unique.len() - 1
                });
                indices.push(i);
            }
            weights.extend_from_slice(w);
        }
        if let Some(work) = &mut pool.work {
            work.routes += indices.len();
            work.duplicates += indices.len() - unique.len();
        }
        let mut slots = Vec::with_capacity(unique.len());
        for group in unique.chunks(6) {
            slots.extend(pool.fetch(&self.src, self.id, group));
        }
        let ptrs: Vec<_> = indices.into_iter().map(|i| slots[i]).collect();
        if !g.paths.resident {
            g.x.put(x);
        }
        unsafe {
            ck(verify_routes(
                ptrs.as_ptr(),
                weights.as_ptr(),
                g.x.0,
                g.tmp.0,
                g.y.0,
                g.bad.0,
                k as i32,
                routes.len() as i32,
            ));
        }
        for (a, v) in out.iter_mut().zip(g.y.get(x.len())) {
            *a += v;
        }
    }

    fn serial(&self, g: &Gpu, pool: &mut Pool, x: &[f32], routes: &[Route], out: &mut [f32]) {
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
                    ids.len() as i32,
                ))
            }
            for (a, v) in out[i * H..].iter_mut().zip(g.y.get(H)) {
                *a += v
            }
        }
    }

    fn grouped(&self, g: &Gpu, pool: &mut Pool, x: &[f32], routes: &[Route], mut out: Row) -> Row {
        let k = routes[0].0.len();
        let experts = self.src.offsets.len();
        // Group activations by expert. Issue hot work before cold reads so
        // that the GPU can make progress while the next group is fetched.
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
        let order: Vec<_> = used.iter().flat_map(|&j| work[j].iter().copied()).collect();
        assert!(routes.len() * k * H * 4 <= g.y.1);
        if g.paths.resident {
            // x still holds the router input. Keep indices in idle
            // scratch until the gather, then reuse scratch per expert.
            let ids: Vec<_> = order.iter().map(|&(r, _)| r as i32).collect();
            g.tmp.put(&ids);
            unsafe { ck(gather_rows(g.x.0, g.y.0, g.tmp.0, ids.len() as i32)) };
            let map = routing_map(&order, routes.len(), k);
            g.x.put_at(2 * std::mem::size_of_val(x), &map);
        }
        for group in used.chunks(6) {
            let ptrs = pool.fetch(&self.src, self.id, group);
            for (&j, p) in group.iter().zip(ptrs) {
                let dst = unsafe { g.y.0.add(cursor * 4) };
                if !g.paths.resident {
                    let mut input = Vec::with_capacity(work[j].len() * H);
                    for &(i, _) in &work[j] {
                        input.extend_from_slice(&x[i * H..(i + 1) * H]);
                    }
                    g.x.put(&input);
                }
                unsafe {
                    ck(expert_group(
                        g.h,
                        p,
                        if g.paths.resident { dst } else { g.x.0 },
                        dst,
                        g.tmp.0,
                        work[j].len() as i32,
                        g.bad.0,
                        g.paths.small,
                        g.paths.forward as i32,
                    ))
                }
                cursor += work[j].len() * H;
            }
        }
        if g.paths.resident {
            unsafe {
                ck(sum_rows(
                    g.x.0,
                    g.y.0,
                    g.x.0.add(2 * std::mem::size_of_val(x)),
                    k as i32,
                    routes.len() as i32,
                ));
            }
            out = g.x.get(x.len());
        } else {
            for ((i, w), row) in order.into_iter().zip(g.y.get(cursor).chunks_exact(H)) {
                for (u, v) in out[i * H..].iter_mut().zip(row) {
                    *u += v * w
                }
            }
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
