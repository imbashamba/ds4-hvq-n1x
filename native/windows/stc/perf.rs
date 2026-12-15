//! Opt-in N1X probes. Use a single GPU owner and real packed experts.
use super::*;

fn compare(reference: &[f32], actual: &[f32]) -> f64 {
    assert_eq!(reference.len(), actual.len());
    let mut diff = 0.;
    let mut norm = 0.;
    for (&a, &b) in reference.iter().zip(actual) {
        diff += (a as f64 - b as f64).powi(2);
        norm += (a as f64).powi(2);
    }
    let rel = (diff / norm).sqrt();
    assert!(rel < 0.0001, "relative L2 {rel}");
    rel
}

fn rows(len: usize) -> Row {
    (0..len)
        .map(|i| ((i * 997 % 8191) as f32 / 4096.) - 1.)
        .collect()
}

fn time_us(reps: usize, mut run: impl FnMut()) -> f64 {
    run();
    unsafe { ck(cudaDeviceSynchronize()) };
    let start = Instant::now();
    for _ in 0..reps {
        run();
    }
    unsafe { ck(cudaDeviceSynchronize()) };
    start.elapsed().as_secs_f64() * 1e6 / reps as f64
}

// Use one fixed continuation, even when greedy answers diverge. Compare
// frontier KL, mean teacher-forced NLL and top-1 across execution widths.
fn teacher(m: &mut Model, ids: &[u32], prompt: usize, chunk: usize, width: usize) -> Vec<Row> {
    m.trace = Some(Default::default());
    let mut start = 0;
    while start < prompt {
        let end = (start + chunk).min(prompt);
        m.target(
            &ids[..end],
            start,
            usize::from(end == prompt),
            Pass::Full,
            &mut Sampler::greedy(),
        );
        start = end;
    }
    while start < ids.len() - 1 {
        let end = (start + width).min(ids.len() - 1);
        m.target(
            &ids[..end],
            start,
            end - start,
            Pass::Full,
            &mut Sampler::greedy(),
        );
        start = end;
    }
    let scores = m.trace.take().unwrap();
    assert!(scores.keys().copied().eq(prompt..ids.len()));
    scores.into_values().collect()
}

fn log_z(x: &[f32]) -> f64 {
    let max = x[best(x) as usize] as f64;
    max + x.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln()
}

fn report(name: &str, reference: &[Row], test: &[Row], ids: &[u32]) {
    assert_eq!(reference.len(), ids.len());
    assert_eq!(test.len(), ids.len());
    let mut delta = 0.;
    let mut changed = 0;
    let mut kl = 0.;
    let mut frontier = 0.;
    for (i, ((a, b), &id)) in reference.iter().zip(test).zip(ids).enumerate() {
        let (za, zb) = (log_z(a), log_z(b));
        let gap = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| {
                let p = x as f64 - za;
                p.exp() * (p - (y as f64 - zb))
            })
            .sum::<f64>();
        if i == 0 {
            frontier = gap;
        }
        kl += gap;
        delta += (zb - b[id as usize] as f64) - (za - a[id as usize] as f64);
        changed += usize::from(best(a) != best(b));
    }
    let n = ids.len() as f64;
    println!(
        "{name} frontier={frontier:.5e} meanKL={:.5e} deltaNLL={:.5e} flips={changed}/{n}",
        kl / n,
        delta / n
    );
}

#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn forced_scores() -> Result<()> {
    let mut m = probe_model()?;
    let mut ids = m.inputs.render(&json!([{"role":"user","content":concat!(
        "A shipping ledger contains an incorrect subtotal. A clerk recorded three separate payments ",
        "of 38, 47 and 42 dollars. A refund of 15 was then approved. Show how to reconcile the ",
        "payments against the refund and calculate the correct net payment in dollars.")}]))?;
    let prompt = ids.len();
    let answer = m.inputs.tok.encode("First add the payments: 38 + 47 + 42 = 127. Then subtract the refund of 15 dollars. The net payment is 112 dollars.", false).map_err(anyhow::Error::from_boxed)?;
    ids.extend_from_slice(answer.get_ids());
    let candidate = m.g.paths;
    m.g.paths = Paths::default();
    let base = teacher(&mut m, &ids, prompt, CHUNK, 4);
    let floor = teacher(&mut m, &ids, prompt, 16, 1);
    report("width", &base, &floor, &ids[prompt..]);
    m.g.paths = candidate;
    let test = teacher(&mut m, &ids, prompt, CHUNK, 4);
    report("candidate", &base, &test, &ids[prompt..]);
    Ok(())
}

#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn cold_groups() -> Result<()> {
    let root = std::env::var("STC_ROOT")?;
    let g = Gpu::new();
    let l = Layer::load(Path::new(&root), &g, 0);
    let mut pool = Pool::new(1);
    // Force repeated eviction while the previous consumer may be running.
    // A subsequent group reuses all six addresses in the default stream.
    pool.limit = 6;
    let x = rows(H);
    g.x.put(&x);
    let mut reference = vec![];
    for trial in 0..4 {
        let start = Instant::now();
        let wait = pool.wait;
        let read = pool.read;
        let before = pool.miss;
        for group in 0..24 {
            let ids: Vec<_> = (group * 6..group * 6 + 6).collect();
            let ptrs = pool.fetch(&l.src, 0, &ids);
            unsafe {
                ck(route_n(
                    ptrs.as_ptr(),
                    [0.25; 6].as_ptr(),
                    g.x.0,
                    g.tmp.0,
                    g.y.0.add(group * H * 4),
                    g.bad.0,
                    6,
                ));
            }
        }
        let y = g.y.get(24 * H);
        let elapsed = start.elapsed().as_secs_f64();
        g.check();
        assert_eq!(pool.miss - before, 144);
        if reference.is_empty() {
            reference = y.clone();
        }
        assert_eq!(y, reference);
        let digest = Sha256::digest(y.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        println!(
            "cold trial={trial} stages={} total={elapsed:.5} read={:.5} wait={:.5} hash={digest:x}",
            pool.stages.len(),
            pool.read - read,
            pool.wait - wait
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn kernel_screen() -> Result<()> {
    let root = std::env::var("STC_ROOT")?;
    let mut g = Gpu::new();
    let l = Layer::load(Path::new(&root), &g, 0);
    let mut pool = Pool::new(1);
    let experts = pool.fetch(&l.src, 0, &[0, 1, 2, 3, 4, 5]);
    let x = rows(H * CHUNK);
    let mut order = [(0, 0), (24, 0), (0, 1)];
    for trial in 0..3 {
        for n in [1, 2, 3, 4, 5, 7, 8, 9, 12, 13, 16, 17, 24, 32, 128, 512] {
            let mut reference = vec![];
            for &(small, forward) in &order {
                if n > 24 && small != 0 {
                    continue;
                }
                // Forward rotates its input in place. Compare before timing
                // and cycle through disjoint tiles for the timed launches.
                g.x.put(&x);
                let run = |offset: usize| unsafe {
                    ck(expert_group(
                        g.h,
                        experts[0],
                        g.x.0.add(offset * H * 4),
                        g.y.0,
                        g.tmp.0,
                        n as i32,
                        g.bad.0,
                        small,
                        forward,
                    ));
                };
                run(0);
                let y = g.y.get(H * n);
                if reference.is_empty() {
                    reference = y.clone()
                }
                let rel = compare(&reference, &y);
                let mut offset = 0;
                let us = time_us(8, || {
                    run(offset);
                    offset = (offset + n) % (CHUNK / n * n);
                });
                g.check();
                println!("expert trial={trial} n={n} small={small} forward={forward} us={us:.1} rel={rel:.3e}");
            }
        }
        order.reverse();
    }
    for (n, top) in [(1, 6), (4, 6), (5, 3), (6, 6)] {
        let ptrs: Vec<_> = experts.iter().copied().cycle().take(n * top).collect();
        let weights: Row = (1..=n * top).map(|i| (1. + (i % 7) as f32) / 20.).collect();
        g.x.put(&x[..n * H]);
        let serial = time_us(6, || unsafe {
            for r in 0..n {
                ck(route_n(
                    ptrs.as_ptr().add(r * top),
                    weights.as_ptr().add(r * top),
                    g.x.0.add(r * H * 4),
                    g.tmp.0,
                    g.y.0.add(r * H * 4),
                    g.bad.0,
                    top as i32,
                ));
            }
        });
        let y = g.y.get(n * H);
        let batch = time_us(6, || unsafe {
            ck(verify_routes(
                ptrs.as_ptr(),
                weights.as_ptr(),
                g.x.0,
                g.tmp.0,
                g.y.0,
                g.bad.0,
                top as i32,
                n as i32,
            ));
        });
        g.check();
        let rel = compare(&y, &g.y.get(n * H));
        println!("verify n={n} top={top} serial={serial:.1} batch={batch:.1} rel={rel:.3e}");
    }
    for n in [1, 4, 1024] {
        let data = &x[..n * H];
        g.paths.resident = false;
        let reference = l.shared_ffn(&g, data, Destination::Host);
        let host = time_us(5, || {
            l.shared_ffn(&g, data, Destination::Host);
        });
        g.x.put(data);
        g.paths.resident = true;
        let rel = compare(&reference, &l.shared_ffn(&g, data, Destination::Host));
        let device = time_us(5, || {
            l.shared_ffn(&g, data, Destination::Host);
        });
        println!("shared n={n} host={host:.1} device={device:.1} rel={rel:.3e}");
    }
    let kv = Dev::from(&rows(640 * 512));
    let sink = Dev::from(&rows(64));
    g.x.put(&rows(32768 * 128));
    for keys in [1, 128, 513, 640] {
        let mut row = vec![keys];
        row.extend(0..640);
        let idx = Dev::from(&row.repeat(128));
        for n in [1, 4, 128] {
            let run = |parallel| unsafe {
                ck(attention_rows(
                    g.x.0, kv.0, sink.0, idx.0, g.y.0, n, parallel,
                ));
            };
            let serial = time_us(8, || run(0));
            let reference = g.y.get(n as usize * 32768);
            let parallel = time_us(8, || run(1));
            let rel = compare(&reference, &g.y.get(reference.len()));
            println!(
                "softmax keys={keys} n={n} serial={serial:.1} parallel={parallel:.1} rel={rel:.3e}"
            );
        }
    }
    Ok(())
}

#[test]
fn route_order() {
    let order = [(1, 0.2), (0, 0.4), (0, 0.6), (1, 0.8)];
    let map = routing_map(&order, 2, 2);
    let pairs: Vec<_> = map.iter().map(|m| (m.row, m.weight)).collect();
    assert_eq!(pairs, [(1, 0.4), (2, 0.6), (0, 0.2), (3, 0.8)]);
}

// Reuse the same long prefix and warm expert pool while removing one
// optimization per arm. The cold reader is tested separately on misses.
#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn warm_tail() -> Result<()> {
    let mut m = probe_model()?;
    // Include the opt-in softmax in this screen, even on stock settings.
    m.g.paths.parallel = true;
    let all = m.g.paths;
    ensure!(
        all.small > 0 && all.resident && all.verify && all.parallel && all.forward,
        "enable the five compute paths before running the comparison"
    );
    let mut ids = long_fixture(&mut m, 3)?;
    let cached = reusable(&m.history, &ids, m.reuse_floor);
    ensure!(cached > 8100);
    let extra = ids[256..512].to_vec();
    ids.splice(cached..cached, extra);
    let mut arms = [
        ("all", all),
        ("expand", Paths { small: 0, ..all }),
        (
            "host",
            Paths {
                resident: false,
                ..all
            },
        ),
        (
            "serial",
            Paths {
                verify: false,
                ..all
            },
        ),
        (
            "softmax",
            Paths {
                parallel: false,
                ..all
            },
        ),
        (
            "inverse",
            Paths {
                forward: false,
                ..all
            },
        ),
        ("all", all),
    ];
    if std::env::var("DS4_STC_REVERSE").as_deref() == Ok("1") {
        arms.reverse();
    }
    let mut scores = None;
    let mut answer = None;
    for (name, paths) in std::iter::once(("warm", all)).chain(arms) {
        m.history.truncate(cached);
        m.g.paths = paths;
        m.trace = Some(Default::default());
        eprintln!("arm {name}");
        let out = m.generate(&ids, 32, 3, &mut Sampler::greedy(), |_| true);
        ensure!(out.cached == cached && out.tokens.len() == 32);
        let text = m.inputs.tok.decode(&out.tokens, true).unwrap();
        let trace = m.trace.take().unwrap();
        let row = &trace[&ids.len()];
        let reference = scores.get_or_insert_with(|| row.clone());
        let previous = answer.get_or_insert_with(|| out.tokens.clone());
        let common = previous
            .iter()
            .zip(&out.tokens)
            .take_while(|(a, b)| a == b)
            .count();
        println!(
            "arm={name} common={common} accepted={} proposed={} text={text:?}",
            out.accepted, out.proposed
        );
        report(
            name,
            std::slice::from_ref(reference),
            std::slice::from_ref(row),
            &out.tokens[..1],
        );
    }
    // Vary only the prefill chunk boundary on the same cached prefix.
    // Target-only scoring needs no drafter injection after this point.
    m.g.paths = all;
    m.trace = Some(Default::default());
    let split = cached + 128;
    m.target(&ids[..split], cached, 0, Pass::Full, &mut Sampler::greedy());
    m.target(&ids, split, 1, Pass::Full, &mut Sampler::greedy());
    let trace = m.trace.take().unwrap();
    report(
        "split",
        &[scores.unwrap()],
        std::slice::from_ref(&trace[&ids.len()]),
        &answer.unwrap()[..1],
    );
    Ok(())
}
