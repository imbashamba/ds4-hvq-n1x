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

#[repr(i32)]
enum RoutePass {
    Cached,
    Fetched,
}

impl Gpu {
    fn split_routes(&self, ptrs: &[Ptr], weights: &[f32], k: usize, ready: u64, pass: RoutePass) {
        let rows = ptrs.len() / k;
        assert_eq!(ptrs.len(), weights.len());
        assert_eq!(ptrs.len(), rows * k);
        let scratch = rows * H + ptrs.len() * (2304 + 3 * FIXED_BLOCKS);
        assert!(scratch * size_of::<f32>() <= self.tmp.1);
        unsafe {
            ck(fixed_split(
                ptrs.as_ptr(),
                weights.as_ptr(),
                self.x.0,
                self.tmp.0,
                self.y.0,
                self.bad.0,
                k as i32,
                rows as i32,
                ready,
                pass as i32,
            ));
        }
    }
}

enum Destination {
    Host,
    Device,
    Deferred,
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
            if !matches!(dst, Destination::Host) {
                // Grouped work sums from x. Verification can fetch experts
                // while the shared projection is still writing y.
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
    fn score(s: f32) -> f32 {
        (s.max(0.) + (-s.abs()).exp().ln_1p()).sqrt()
    }
    fn choose(row: &mut [f32], bias: &[f32], k: usize) -> Route {
        let mut ids: Vec<_> = (0..row.len()).collect();
        for s in &mut *row {
            *s = Self::score(*s)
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
        (ids, weights)
    }
    fn route(&self, g: &Gpu, x: &[f32], k: usize) -> Vec<Route> {
        let bias = &self.v["ffn.gate.bias"];
        let experts = bias.len();
        assert_eq!(experts, self.src.offsets.len());
        let n = x.len() / H;
        assert_eq!(g.project_rows(&self.w["ffn.gate"], x, 1), n * experts);
        if !g.paths.shortlist || n < GROUP_MIN || (experts, k) != (384, 6) {
            return g
                .y
                .get(n * experts)
                .chunks_exact_mut(experts)
                .map(|row| Self::choose(row, bias, k))
                .collect();
        }
        // Keep x intact for the shared FFN. The extra candidate lets the
        // host detect a close cutoff before using the compact result.
        let width = 2 * (k + 1);
        g.tmp.put(bias);
        let offset = std::mem::size_of_val(bias.as_slice());
        assert!(offset + n * width * 4 <= g.tmp.1);
        unsafe {
            ck(gate_shortlist(
                g.y.0,
                g.tmp.0,
                g.tmp.0.add(offset),
                n as i32,
            ));
        }
        let packed = g.tmp.get(experts + n * width);
        packed[experts..]
            .chunks_exact(width)
            .enumerate()
            .map(|(i, p)| {
                let mut items = [(0usize, 0f32); 7];
                for (item, pair) in items.iter_mut().zip(p.as_chunks::<2>().0) {
                    *item = (pair[0] as usize, Self::score(pair[1]));
                }
                let score = |(j, s): (usize, f32)| s + bias[j];
                items.sort_unstable_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.0.cmp(&b.0)));
                let margin = score(items[k - 1]) - score(items[k]);
                let scale = items[k - 1].1.max(items[k].1).max(1.);
                if !margin.is_finite() || margin <= 32. * f32::EPSILON * scale {
                    let mut row = g.y.get_at(i * experts, experts);
                    return Self::choose(&mut row, bias, k);
                }
                let scale = 1.5 / items[..k].iter().map(|p| p.1).sum::<f32>();
                items[..k].iter().map(|&(j, s)| (j, s * scale)).unzip()
            })
            .collect()
    }
    fn ffn(&self, g: &Gpu, x: &[f32], pool: &mut Pool) -> Row {
        pool.pressure();
        // The cache trace records one header per fetch sequence, even
        // when multiple attention tiles feed a single routed batch.
        #[cfg(test)]
        if let Some(log) = &mut pool.audit {
            log.extend([0, self.id as u16, (x.len() / H) as u16]);
        }
        let k = if self.id < TARGET_LAYERS {
            PREFILL_TOP
        } else {
            3
        };
        #[cfg(test)]
        let guesses = if let Some(forecast) = &mut pool.forecast {
            forecast.predict(self, g, x)
        } else {
            Vec::new()
        };
        let routes = self.route(g, x, k);
        #[cfg(test)]
        if let Some(forecast) = &mut pool.forecast {
            forecast.observe(self.id, &guesses, &routes, &pool.slots);
        }
        let verify = g.paths.verify && routes.len() <= VERIFY_MAX && pool.limit >= k * routes.len();
        let dst = if verify && g.paths.resident && g.paths.defer_shared {
            Destination::Deferred
        } else if g.paths.resident && routes.len() >= GROUP_MIN {
            Destination::Device
        } else {
            Destination::Host
        };
        let mut out = self.shared_ffn(g, x, dst);
        let begin = pool.work.as_ref().map(|_| Instant::now());
        if verify {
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

    fn verify(&self, g: &Gpu, pool: &mut Pool, x: &[f32], routes: &[Route], out: &mut Row) {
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
        // Queue resident work before fetch waits for the SSD. The shared
        // FFN result in y remains live until the original readback below.
        let mut ready = 0u64;
        if g.paths.ready && g.paths.resident && pool.quant == Quant::Fixed {
            let mut hot = [std::ptr::null_mut(); VERIFY_MAX * PREFILL_TOP];
            for (slot, &i) in indices.iter().enumerate() {
                if let Some((_, dev)) = pool.slots.get(&(self.id * 384 + unique[i])) {
                    hot[slot] = dev.0;
                    ready |= 1 << slot;
                }
            }
            if ready.count_ones() as usize == indices.len() {
                ready = 0;
            }
            if ready != 0 {
                if let Some(work) = &mut pool.work {
                    work.split_calls += 1;
                    work.ready_routes += ready.count_ones() as usize;
                }
                g.split_routes(&hot[..indices.len()], &weights, k, ready, RoutePass::Cached);
            }
        }
        let slots = if g.paths.batch && unique.len() > READ_GROUP {
            // Touch resident slots before any eviction. Each slot stays
            // newer than every possible victim until this launch.
            let mut slots = vec![std::ptr::null_mut(); unique.len()];
            let mut order: Vec<_> = (0..unique.len()).collect();
            order.sort_by_key(|&i| !pool.slots.contains_key(&(self.id * 384 + unique[i])));
            let hot =
                order.partition_point(|&i| pool.slots.contains_key(&(self.id * 384 + unique[i])));
            for part in [&order[..hot], &order[hot..]] {
                for batch in part.chunks(READ_GROUP) {
                    let ids: Vec<_> = batch.iter().map(|&i| unique[i]).collect();
                    for (&index, ptr) in batch.iter().zip(pool.fetch(&self.src, self.id, &ids)) {
                        slots[index] = ptr;
                    }
                }
            }
            slots
        } else {
            unique
                .chunks(READ_GROUP)
                .flat_map(|group| pool.fetch(&self.src, self.id, group))
                .collect()
        };
        let ptrs: Vec<_> = indices.into_iter().map(|i| slots[i]).collect();
        if out.is_empty() {
            // The staging buffers never alias y. Finish its readback before
            // the routed kernel reuses it on the same stream.
            *out = g.y.get(x.len());
        }
        if !g.paths.resident {
            g.x.put(x);
        }
        if ready != 0 {
            g.split_routes(&ptrs, &weights, k, ready, RoutePass::Fetched);
        } else {
            unsafe {
                let launch = match pool.quant {
                    Quant::Fixed => fixed_routes,
                    Quant::Rans => verify_routes,
                };
                ck(launch(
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
                if pool.quant == Quant::Fixed {
                    ck(fixed_routes(
                        ptrs.as_ptr(),
                        weights.as_ptr(),
                        g.x.0,
                        g.tmp.0,
                        g.y.0,
                        g.bad.0,
                        ids.len() as i32,
                        1,
                    ));
                } else {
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
                profile.tile_groups += 1 + work[j]
                    .windows(2)
                    .filter(|pair| pair[0].0 / CHUNK != pair[1].0 / CHUNK)
                    .count();
                if pool.quant == Quant::Fixed {
                    profile.expansions += work[j]
                        .chunks(CHUNK)
                        .filter(|rows| rows.len() > g.paths.small as usize)
                        .count();
                }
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
                if !g.paths.resident {
                    assert!(work[j].len() <= CHUNK);
                    let mut input = Vec::with_capacity(work[j].len() * H);
                    for &(i, _) in &work[j] {
                        input.extend_from_slice(&x[i * H..(i + 1) * H]);
                    }
                    g.x.put(&input);
                }
                let launch = match pool.quant {
                    Quant::Fixed => fixed_group,
                    Quant::Rans => expert_group,
                };
                // A popular expert can receive a row from every token.
                // Keep the native expansion scratch bounded to one tile.
                for part in work[j].chunks(CHUNK) {
                    unsafe {
                        let dst = g.y.0.add(cursor * 4);
                        ck(launch(
                            g.h,
                            p,
                            if g.paths.resident { dst } else { g.x.0 },
                            dst,
                            g.tmp.0,
                            part.len() as i32,
                            g.bad.0,
                            g.paths.small,
                            g.paths.forward as i32,
                        ))
                    }
                    cursor += part.len() * H;
                }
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
            for ((i, w), row) in order.into_iter().zip(g.y.get(cursor).as_chunks::<H>().0) {
                for (u, v) in out[i * H..].iter_mut().zip(row) {
                    *u += v * w
                }
            }
        }
        out
    }

    fn prepare_ffn(
        &mut self,
        g: &Gpu,
        pool: &mut Pool,
        h: &mut [f32],
        pre: &mut [f32],
        sh: &mut Shared,
        pos: usize,
    ) -> (Row, Row) {
        let start = pool.work.as_ref().map(|_| Instant::now());
        let (x, m) = self.att.before(g, h, pre, pool.work.as_mut());
        let y = self.attention(g, &x, pos, sh, pool.work.as_mut());
        Mix::after(h, &m, &y);
        if let (Some(t), Some(profile)) = (start, &mut pool.work) {
            profile.attention_us += t.elapsed().as_micros() as u64;
        }
        self.ff.before(g, h, pre, pool.work.as_mut())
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
        let (x, m) = self.prepare_ffn(g, pool, h, pre, sh, pos);
        let y = self.ffn(g, &x, pool);
        Mix::after(h, &m, &y);
        if (LAST_SOURCE..TARGET_LAYERS).contains(&self.id) {
            if let (Some(t), Some(profile)) = (start, &mut pool.work) {
                profile.decoder_us += t.elapsed().as_micros() as u64;
            }
        }
    }
}
