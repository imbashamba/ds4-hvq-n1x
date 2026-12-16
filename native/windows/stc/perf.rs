//! Opt-in N1X probes. Use a single GPU owner and real packed experts.
use super::*;

#[test]
fn fixed_layout() {
    assert_eq!(Quant::Fixed.bytes(), 9_676_816);
    assert_eq!(Quant::Rans.bytes(), 8_156_160);
    assert_ne!(Quant::Fixed.model(), Quant::Rans.model());
    assert_ne!(Quant::Fixed.profile(), Quant::Rans.profile());
    let mut raw = vec![0x38; 64 * 64];
    raw[0] = 0xb8;
    raw[1] = 0x01;
    let w = expand_fp8(&raw, &[127, 128, 126, 129], 64);
    assert_eq!(
        [w[0], w[1], w[32], w[32 * 64], w[32 * 64 + 32]],
        [-1., 1. / 512., 2., 0.5, 4.]
    );
}

#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn fixed_parity() -> Result<()> {
    let root = std::env::var("STC_ROOT")?;
    let g = Gpu::new(Quant::Fixed);
    let mut pool = Pool::new(1, Quant::Fixed);
    let root = Path::new(&root);
    for (layer, shard, base, count) in [(0, 3, "layers.0.", 384), (42, 46, "mtp.2.", 128)] {
        let s = Shard::open(root, shard, base.into(), Quant::Fixed);
        let src = Source::open(root, shard, &s, count, Quant::Fixed);
        let ids = [count - 1, 1, 2, 3, 4, 0];
        let ptrs = pool.fetch(&src, layer, &ids);
        for matrix in 0..3 {
            let name = format!("ffn.experts.{}.w{}.stc2_", ids[0], matrix + 1);
            let words = s.data(&format!("{name}m"));
            let scale = s.data(&format!("{name}scale"));
            let states = s.data(&format!("{name}s0"));
            const N: usize = 1025;
            // Transpose the publisher's eight word planes for the contiguous scalar oracle.
            let mut codes = Vec::with_capacity(N * 32);
            let mut scales = Vec::with_capacity(N);
            for i in 0..N {
                for j in 0..8 {
                    let k = (j * FIXED_BLOCKS + i) * 4;
                    codes.extend_from_slice(&words[k..k + 4]);
                }
                scales.push(f16::from_le_bytes([scale[2 * i], scale[2 * i + 1]]).to_f32());
            }
            let mut expected = vec![0.; N * 128];
            unsafe {
                ck(stc_rows(
                    N,
                    32,
                    codes.as_ptr(),
                    scales.as_ptr(),
                    states.as_ptr(),
                    expected.as_mut_ptr(),
                ));
                ck(fixed_unpack(ptrs[0], matrix, g.y.0, g.bad.0));
            }
            g.check();
            let rel = compare(&expected, &g.y.get(N * 128));
            println!("layer {layer} matrix {matrix} unpack rel {rel:e}");
        }
        if layer != 0 {
            continue;
        }
        let data = rows(H * 128);
        for n in [1, 2, 3, 4, 5, 8, 12, 16, 24, 128] {
            let mut reference = vec![];
            for (small, forward) in [(0, 0), (0, 1), (24, 1)] {
                if small != 0 && n > small {
                    continue;
                }
                let x = &data[..n as usize * H];
                let run = || unsafe {
                    g.x.put(x);
                    ck(fixed_group(
                        g.h, ptrs[0], g.x.0, g.y.0, g.tmp.0, n, g.bad.0, small, forward,
                    ));
                };
                let us = time_us(6, run);
                g.check();
                let actual = g.y.get(x.len());
                if reference.is_empty() {
                    reference = actual.clone();
                }
                let rel = compare(&reference, &actual);
                println!("rows={n} small={small} forward={forward} us={us:.1} rel={rel:.3e}");
            }
        }
        for (n, top) in [(1, 6), (4, 6), (5, 3), (6, 6)] {
            let ptrs: Vec<_> = ptrs.iter().copied().cycle().take(top * n).collect();
            let weights: Row = (0..top * n).map(|i| (i % 5 + 1) as f32 * 0.05).collect();
            g.x.put(&data[..n * H]);
            let run = |i: usize, width| unsafe {
                ck(fixed_routes(
                    ptrs.as_ptr().add(i * top),
                    weights.as_ptr().add(i * top),
                    g.x.0.add(i * H * 4),
                    g.tmp.0,
                    g.y.0.add(i * H * 4),
                    g.bad.0,
                    top as i32,
                    width,
                ));
            };
            for i in 0..n {
                run(i, 1);
            }
            let reference = g.y.get(n * H);
            let us = time_us(20, || run(0, n as i32));
            println!("fixed verify n={n} top={top} us={us:.1}");
            g.check();
            let full = g.y.get(n * H);
            compare(&reference, &full);
            let all = (1u64 << (n * top)) - 1;
            for mask in [1, all - 1, all & 0x555555555] {
                g.split_routes(&ptrs, &weights, top, mask, RoutePass::Cached);
                g.split_routes(&ptrs, &weights, top, mask, RoutePass::Fetched);
                g.check();
                assert_eq!(g.y.get(n * H), full, "split {n}x{top} mask={mask:x}");
            }
        }
    }
    Ok(())
}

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

#[test]
#[ignore = "requires exclusive N1X GPU"]
fn index_screen() {
    let g = Gpu::new(Quant::Fixed);
    // Same score tile for both paths. Include readback, allocation and
    // ascending key order. The production rank kernel is common to both.
    for (n, cols, ratio) in [
        (1024, 513, 2),
        (1024, 1024, 2),
        (1024, 4096, 2),
        (1024, 8192, 1),
        (1024, 16384, 1),
        (1024, 32768, 2),
        (512, 65536, 2),
        (256, 131072, 2),
        (4, 8192, 1),
        (32, 8192, 1),
    ] {
        let pos = cols * ratio - n;
        let data: Row = (0..n * cols)
            .map(|i: usize| {
                let k = (i as u32).wrapping_mul(0x9e3779b9);
                match (i / cols) % 13 {
                    0 => 1.,
                    1 => (k % 11) as f32 - 5.,
                    2 => f32::from_bits(k & 0x80000000),
                    3 => f32::from_bits(k),
                    _ => (k as i32) as f32 * 1e-9,
                }
            })
            .collect();
        g.y.put(&data);
        let host = || {
            g.y.get(data.len())
                .chunks_exact(cols)
                .enumerate()
                .map(|(i, row)| select_keys(row, (pos + i + 1) / ratio, &[]))
                .collect::<Vec<_>>()
        };
        let device = || {
            let ids = g.top_keys(n, cols, pos, ratio, std::ptr::null_mut());
            ids.as_chunks::<INDEX_TOP>()
                .0
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    row[..INDEX_TOP.min((pos + i + 1) / ratio)]
                        .iter()
                        .map(|&k| k as usize)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        let expected = host();
        for (i, (a, b)) in expected.iter().zip(device()).enumerate() {
            assert_eq!(*a, b, "row={i}, cols={cols}");
        }
        let reps = if data.len() > 8_000_000 { 2 } else { 5 };
        let cpu = time_us(reps, || {
            std::hint::black_box(host());
        });
        let gpu = time_us(reps, || {
            std::hint::black_box(device());
        });
        println!("rows={n} cols={cols} host={cpu:.1}us device={gpu:.1}us");
    }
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
    score_suffix(m, ids, prompt, width)
}

fn score_suffix(m: &mut Model, ids: &[u32], prompt: usize, width: usize) -> Vec<Row> {
    let mut start = prompt;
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
fn sweep_scores() -> Result<()> {
    let root = std::env::var("STC_ROOT")?;
    let root = Path::new(&root);
    let input = Inputs::load(root)?;
    let mut m = Model::load(root, input, 48, 0, Quant::Fixed, 16384);
    let mut text = String::from("Reconcile this shipping ledger.\n");
    for i in 0..174 {
        text.push_str(&format!(
            "The clerk recorded parcel {i} in bin {} and closed the ledger.\n",
            i % 19
        ));
    }
    text.push_str("Explain how to check the bins against the records.");
    let mut ids = m.inputs.render(&json!([{"role":"user","content":text}]))?;
    let prompt = ids.len();
    assert!((2 * CHUNK..=3 * CHUNK).contains(&prompt));
    let answer = m.inputs.tok.encode("Check the ledger against each bin in order. Count the physical parcels and compare each total with the expected count. Record the missing parcels and investigate every difference.",false).map_err(anyhow::Error::from_boxed)?;
    ids.extend_from_slice(answer.get_ids());
    let base = teacher(&mut m, &ids, prompt, CHUNK, 4);
    let floor = teacher(&mut m, &ids, prompt, CHUNK / 2, 4);
    report("width", &base, &floor, &ids[prompt..]);
    let sweep = teacher(&mut m, &ids, prompt, prompt, 4);
    report("sweep", &base, &sweep, &ids[prompt..]);
    m.g.paths.test_tf32 = true;
    let tf32 = teacher(&mut m, &ids, prompt, CHUNK, 4);
    report("tf32", &base, &tf32, &ids[prompt..]);
    Ok(())
}

// Code touches a wider expert set than the repeated ledger.
fn code_fixture() -> Result<(Model, Vec<u32>)> {
    const PROMPT: usize = 8192;
    let root = std::env::var("STC_ROOT")?;
    let root = Path::new(&root);
    let inputs = Inputs::load(root)?;
    let code = concat!(
        include_str!("layer.rs"),
        include_str!("route.rs"),
        include_str!("device.rs")
    );
    let text = format!("Review the following Rust implementation.\n{code}\nHow does the expert cache handle a miss?");
    let mut ids = inputs.render(&json!([{"role":"user","content":text}]))?;
    ids.drain(middle_cut(ids.len(), PROMPT)?);
    Ok((Model::load(root, inputs, 48, 0, Quant::Fixed, 16384), ids))
}

// Put the tracking number before the code and the question after it. The
// final 3,507 rows cross the three-tile tail boundary in the old schedule.
fn tool_fixture(inputs: &Inputs) -> Result<(Vec<u32>, Vec<u32>)> {
    let code = concat!(
        include_str!("layer.rs"),
        include_str!("route.rs"),
        include_str!("device.rs"),
        include_str!("inputs.rs"),
        include_str!("engram.rs"),
        include_str!("server.rs")
    );
    tool_turns(inputs, code, 16819)
}

fn tool_turns(inputs: &Inputs, code: &str, prompt: usize) -> Result<(Vec<u32>, Vec<u32>)> {
    let mut turns = json!([
        {"role":"user","content":"Read the attached review bundle."},
        {"role":"assistant","content":"","tool_calls":[{"id":"bundle","type":"function",
            "function":{"name":"read_bundle","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"bundle",
         "content":format!("The sapphire parcel tracking number is 72519.\n{code}")},
        {"role":"assistant","content":"I have the bundle."},
        {"role":"user","content":"What is the sapphire parcel tracking number? Reply with just the number."}
    ]);
    prepare_turns(&mut turns)?;
    let tools = [json!({"type":"function","function":{"name":"read_bundle",
        "description":"Read the review bundle.","parameters":{"type":"object","properties":{}}}})];
    let mut ids = inputs.render_turns(&turns, Effort::Off, &tools)?;
    let cut = middle_cut(ids.len(), prompt)?;
    turns.as_array_mut().unwrap().extend([
        json!({"role":"assistant","content":"72519"}),
        json!({"role":"user","content":"Write a detailed guide to handling expert cache misses in the supplied code."})
    ]);
    let mut follow = inputs.render_turns(&turns, Effort::Off, &tools)?;
    ids.drain(cut.clone());
    follow.drain(cut);
    ensure!(follow.starts_with(&ids));
    Ok((ids, follow))
}

#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn wide_session() -> Result<()> {
    let root = std::env::var("STC_ROOT")?;
    let root = Path::new(&root);
    let inputs = Inputs::load(root)?;
    let (ids, follow) = tool_fixture(&inputs)?;
    tool_session(root, inputs, ids, follow)
}

#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn engram_session() -> Result<()> {
    // Vary the manifest to touch new n-grams without flushing the OS cache.
    let root = std::env::var("STC_ROOT")?;
    let root = Path::new(&root);
    let inputs = Inputs::load(root)?;
    let seed = std::env::var("STC_MANIFEST_SEED")?;
    let mut code = String::new();
    let rows = std::env::var("STC_MANIFEST_ROWS").map_or(Ok(8192), |s| s.parse::<usize>())?;
    ensure!((8192..=32768).contains(&rows));
    for i in 0..160 * rows.div_ceil(8192) {
        let hash = Sha256::digest(format!("{seed}/{i}"));
        code.push_str(&format!("{hash:x}  part-{i}.bin\n"));
    }
    code.push_str(include_str!("route.rs"));
    code.push_str(include_str!("weights.rs"));
    let (ids, follow) = tool_turns(&inputs, &code, rows)?;
    tool_session(root, inputs, ids, follow)
}

fn tool_session(root: &Path, inputs: Inputs, ids: Vec<u32>, follow: Vec<u32>) -> Result<()> {
    let mut m = Model::load(root, inputs, 48, 3, Quant::Fixed, LIMIT);
    let prompt = ids.len();
    let mut ask = |ids: &[u32], max| {
        let start = Instant::now();
        let out = m.generate(ids, max, 3, &mut Sampler::greedy(), |_| true);
        let text = m.inputs.tok.decode(&out.tokens, true).unwrap();
        println!(
            "wall={:.3}s cached={} {text:?}",
            start.elapsed().as_secs_f64(),
            out.cached
        );
        (out, text)
    };
    let (answer, text) = ask(&ids, 10);
    ensure!(text == "72519" && answer.finished && answer.cached == 0);
    let (repeat, _) = ask(&ids, 10);
    ensure!(repeat.cached == prompt - 1 && repeat.finished && repeat.tokens == answer.tokens);
    let (more, _) = ask(&follow, 128);
    ensure!(more.cached == prompt + answer.tokens.len() && more.tokens.len() == 128);
    Ok(())
}

#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn engram_pipeline() -> Result<()> {
    let root = std::env::var("STC_ROOT")?;
    let root = Path::new(&root);
    let inputs = Inputs::load(root)?;
    let _gpu = Gpu::new(Quant::Fixed);
    let tables = ENGRAM_LAYERS.map(|layer| Engram::load(root, layer));
    let start = 4097;
    let ids: Vec<_> = (0..start + 18074)
        .map(|i| (i % 1723 + 5000) as u32)
        .collect();
    let mut queues = EngramQueues::default();
    let mut pos = start;
    loop {
        let stop = Prefix::Joined.engram_end(pos, ids.len(), SWEEP_TILES);
        if stop == pos {
            break;
        }
        for (queue, eg) in queues.iter_mut().zip(&tables) {
            queue.fill(eg, &ids[..stop], &inputs.lookup, pos);
        }
        assert!(queues.iter().map(|q| q.jobs.len()).sum::<usize>() <= ENGRAM_AHEAD);
        pos += CHUNK;
        for (queue, eg) in queues.iter_mut().zip(&tables) {
            let (values, _) = queue.take(pos, CHUNK).unwrap();
            let expected = eg.table.gather(&ids[..pos], &inputs.lookup, CHUNK);
            assert_eq!(values.len(), expected.len());
            assert!(values
                .iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
    assert_eq!(pos, start + 9 * CHUNK);
    assert!(queues.iter().all(|q| q.jobs.is_empty()));
    Ok(())
}

#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn engram_tiles() -> Result<()> {
    let root = std::env::var("STC_ROOT")?;
    let root = Path::new(&root);
    let inputs = Inputs::load(root)?;
    // Loading the projection needs initialized CUDA tables.
    let _gpu = Gpu::new(Quant::Fixed);
    for (layer, start) in [(1, 0), (14, 4097)] {
        let eg = Engram::load(root, layer);
        let ids: Vec<_> = (0..start + ENGRAM_AHEAD * CHUNK + 71)
            .map(|i| (i % 191 + 5000) as u32)
            .collect();
        let mut ahead = EngramAhead::default();
        for pos in (start..ids.len()).step_by(CHUNK) {
            ahead.fill(&eg, &ids, &inputs.lookup, pos);
            let end = (pos + CHUNK).min(ids.len());
            let (got, _) = ahead.take(end, end - pos).unwrap();
            let want = eg.table.gather(&ids[..end], &inputs.lookup, end - pos);
            assert_eq!(got.len(), want.len());
            assert!(got
                .iter()
                .zip(want)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        assert!(ahead.jobs.is_empty());
    }
    Ok(())
}

#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn prefix_profile() -> Result<()> {
    // Isolate the changed part of the prompt in a fresh process per arm.
    let (mut m, ids) = code_fixture()?;
    m.pool.work = Some(Work::default());
    let mut pos = 0;
    let start = Instant::now();
    while pos < prefix_stop(0, ids.len()) {
        let end = if m.g.paths.prefix_sweep != Prefix::Off {
            prefix_end(pos, ids.len())
        } else {
            pos + CHUNK
        };
        m.target(&ids[..end], pos, 0, Pass::Compress, &mut Sampler::greedy());
        pos = end;
    }
    unsafe { ck(cudaDeviceSynchronize()) };
    println!(
        "sweep={:?} rows={pos} elapsed={:.2}s misses={} read={:.2}s staging={:.2}s {:?}",
        m.g.paths.prefix_sweep,
        start.elapsed().as_secs_f64(),
        m.pool.miss,
        m.pool.read,
        m.pool.wait,
        m.pool.work
    );
    Ok(())
}

#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn prefix_scores() -> Result<()> {
    let (m, ids) = code_fixture()?;
    check_prefix(m, ids, "The cache looks up each requested expert. It loads missing weights from disk and reuses a slot when the pool is full.")
}

const FFN_PROMPT: usize = 9177;

fn ffn_prompt(inputs: &Inputs) -> Result<Vec<u32>> {
    let code = [
        include_str!("inputs.rs"),
        include_str!("engram.rs"),
        include_str!("tools.rs"),
        include_str!("server.rs"),
    ]
    .join("\n")
    .replace("\r\n", "\n");
    let text = format!("Review this Rust source.\n{code}\nWrite a detailed technical guide for maintainers with examples and tests. Focus on how requests turn into chat responses.");
    let mut ids = inputs.render(&json!([{"role":"user","content":text}]))?;
    ids.drain(middle_cut(ids.len(), FFN_PROMPT)?);
    Ok(ids)
}

#[test]
#[ignore = "needs the 1214 tokenizer and template under STC_ROOT"]
fn ffn_prompt_shape() -> Result<()> {
    let inputs = Inputs::load(Path::new(&std::env::var("STC_ROOT")?))?;
    let ids = ffn_prompt(&inputs)?;
    assert_eq!(ids.len(), FFN_PROMPT);
    assert_eq!(
        Prefix::Joined.step(0, ids.len(), SWEEP_TILES),
        (FFN_PROMPT, Pass::Joined(6144))
    );
    Ok(())
}

#[test]
#[ignore = "requires STC_ROOT, DS4_STC_FFN_BATCH=1 and exclusive N1X GPU"]
fn ffn_scores() -> Result<()> {
    let root = std::env::var("STC_ROOT")?;
    let root = Path::new(&root);
    let inputs = Inputs::load(root)?;
    let ids = ffn_prompt(&inputs)?;
    // Use the 128-token reply from the HTTP baseline in both arms.
    let answer = concat!(
        "# Maintainer's Guide: Request-to-Response Pipeline in the 1214 Chat Server\n",
        "\n",
        "This document walks through how an HTTP request becomes a chat completion response in this codebase. It is organized around the actual data flow: **request parsing → prompt rendering → generation → buffering/parsing → delivery**. Each stage is explained with the invariants it enforces, the failure modes it guards against, and concrete examples/tests you can run.\n",
        "\n",
        "---\n",
        "\n",
        "## 1. High-Level Architecture\n",
        "\n",
        "The server is a single-threaded HTTP loop (`serve`) backed by a `Model` (`m`) that owns:\n",
        "\n",
        "- `m",
    );
    let m = Model::load(root, inputs, 48, 0, Quant::Fixed, LIMIT);
    ensure!(m.g.paths.ffn_batch);
    check_prefix(m, ids, answer)
}

#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn wide_scores() -> Result<()> {
    let root = std::env::var("STC_ROOT")?;
    let root = Path::new(&root);
    let inputs = Inputs::load(root)?;
    let (_, follow) = tool_fixture(&inputs)?;
    let mut m = Model::load(root, inputs, 48, 0, Quant::Fixed, LIMIT);
    m.g.paths.prefix_sweep = Prefix::Wide;
    // Score the greedy answer from the control run at the matching turn.
    let guide = concat!(
        "# Guide to Handling Expert Cache Misses in the Supplied Code\n",
        "\n",
        "## 1. What an \"expert cache miss\" means here\n",
        "\n",
        "The code is a Rust inference engine for a sparse mixture-of-experts model. Each layer has:\n",
        "\n",
        "- a router (`ffn.gate`) that scores all experts and selects `k` of them;\n",
        "- a `Source` that owns the expert weights, stored in quantized blocks;\n",
        "- a `Gpu` with fixed-size scratch buffers (`x`, `y`, `tmp`) and a `bad` flag;\n",
        "- optional paths (`shortlist`, `greedy`, `batch",
    );
    check_prefix(m, follow, guide)
}

fn check_prefix(mut m: Model, mut ids: Vec<u32>, answer: &str) -> Result<()> {
    let prompt = ids.len();
    let reply = m
        .inputs
        .tok
        .encode(answer, false)
        .map_err(anyhow::Error::from_boxed)?;
    ids.extend_from_slice(reply.get_ids());

    let paths = m.g.paths;
    let candidate = paths.prefix_sweep;
    let single = Paths {
        ffn_batch: false,
        ..paths
    };
    let mut run = |chunk: usize, schedule: Prefix, config: Paths| {
        m.g.paths = config;
        // Start cold so the previous arm's LRU cannot change sum order.
        unsafe { ck(cudaDeviceSynchronize()) };
        m.pool.slots.clear();
        m.pool.age.clear();
        let misses = m.pool.miss;
        let read = m.pool.read;
        let started = Instant::now();
        let mut pos = 0;
        let mut sampler = Sampler::greedy();
        m.trace = Some(Default::default());
        // Fix the boundary before splitting into half-tiles for the control.
        let stop = prefix_stop(0, prompt);
        m.reuse_floor = 0;
        if matches!(schedule, Prefix::Joined | Prefix::Wide) {
            let (end, pass) = schedule.step(pos, prompt, SWEEP_TILES);
            assert_eq!(pass, Pass::Joined(stop));
            m.target(&ids[..end], pos, 1, pass, &mut sampler);
            pos = end;
        }
        while pos < stop {
            let end = stop.min(pos + chunk);
            m.target(&ids[..end], pos, 0, Pass::Compress, &mut sampler);
            pos = end;
        }
        assert_eq!(m.reuse_floor, stop + FULL_TAIL);
        while pos < prompt {
            let end = prefill_end(pos, prompt, SWEEP_TILES);
            m.target(
                &ids[..end],
                pos,
                usize::from(end == prompt),
                Pass::Full,
                &mut sampler,
            );
            pos = end;
        }
        println!(
            "prefix {schedule:?} chunk={chunk} batch={} prefill={:.2}s misses={} read={:.2}s",
            config.ffn_batch,
            started.elapsed().as_secs_f64(),
            m.pool.miss - misses,
            m.pool.read - read
        );
        score_suffix(&mut m, &ids, prompt, 4)
    };
    // Compare FFN grouping at the same prefix boundary. Keep the
    // 512-row reference free of both cross-tile scheduling changes.
    let base = if paths.ffn_batch {
        ensure!(matches!(candidate, Prefix::Joined | Prefix::Wide));
        run(prompt, candidate, single)
    } else {
        run(CHUNK, Prefix::Off, single)
    };
    let swept = if matches!(candidate, Prefix::Joined | Prefix::Wide) {
        run(prompt, candidate, paths)
    } else {
        run(PREFIX_TILES * CHUNK, Prefix::Separate, paths)
    };
    report(
        if paths.ffn_batch { "ffn" } else { "prefix" },
        &base,
        &swept,
        &ids[prompt..],
    );
    let floor = run(CHUNK / 2, Prefix::Off, single);
    report("width", &base, &floor, &ids[prompt..]);
    Ok(())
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
#[ignore = "requires STC_ROOT, DS4_STC_FFN_BATCH=1 and exclusive N1X GPU"]
fn ffn_tiles() -> Result<()> {
    let root = std::env::var("STC_ROOT")?;
    let g = Gpu::new(Quant::Fixed);
    ensure!(g.paths.ffn_batch);
    let layer = Layer::load(Path::new(&root), &g, 0, Quant::Fixed);
    let mut pool = Pool::new(4, Quant::Fixed);
    let input = rows(FFN_TILES * CHUNK * H);
    let mut run = |width: usize| {
        let misses = pool.miss;
        pool.work = Some(Work::default());
        let start = Instant::now();
        let mut output = Vec::with_capacity(input.len());
        for tile in input.chunks(width * H) {
            output.extend(layer.ffn(&g, tile, &mut pool));
        }
        let work = pool.work.take().unwrap();
        println!(
            "width={width} elapsed={:.3}s misses={} groups={} expansions={}",
            start.elapsed().as_secs_f64(),
            pool.miss - misses,
            work.groups.iter().sum::<usize>(),
            work.expansions
        );
        output
    };
    run(CHUNK);
    let reference = run(CHUNK);
    for width in [FFN_TILES * CHUNK, 2 * CHUNK, CHUNK] {
        let actual = run(width);
        println!("relative L2 {:.3e}", compare(&reference, &actual));
    }
    // A collapsed route must split at 1,024 rows even with a partial tail.
    let row = &input[..H];
    let repeated = row.repeat(CHUNK + 1);
    let reference = layer.ffn(&g, &repeated[..CHUNK * H], &mut pool);
    pool.audit = Some(Vec::new());
    let actual = layer.ffn(&g, &repeated, &mut pool);
    let trace = pool.audit.as_ref().unwrap();
    assert_eq!(&trace[..3], &[0, 0, (CHUNK + 1) as u16]);
    assert_eq!(trace[3], PREFILL_TOP as u16);
    compare(&reference, &actual[..CHUNK * H]);
    compare(&reference[..H], &actual[CHUNK * H..]);
    Ok(())
}

#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn cold_groups() -> Result<()> {
    let root = std::env::var("STC_ROOT")?;
    let g = Gpu::new(Quant::Rans);
    let l = Layer::load(Path::new(&root), &g, 0, Quant::Rans);
    let mut pool = Pool::new(1, Quant::Rans);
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
    let mut g = Gpu::new(Quant::Rans);
    let l = Layer::load(Path::new(&root), &g, 0, Quant::Rans);
    let mut pool = Pool::new(1, Quant::Rans);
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
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn attention_path() -> Result<()> {
    let root = std::env::var("STC_ROOT")?;
    let mut g = Gpu::new(Quant::Fixed);
    let data = rows(CHUNK * H);
    for id in [0, 2] {
        let mut l = Layer::load(Path::new(&root), &g, id, Quant::Fixed);
        let mut sh = Shared::default();
        let mut pos = 0;
        for n in [1024, 1, 4, 4, 6, 1] {
            let input = &data[..n * H];
            let mut run = |gpu: &Gpu| l.attention(gpu, input, pos, &mut sh, None);
            g.paths.heads = false;
            let reference = run(&g);
            let host = time_us(4, || {
                run(&g);
            });
            g.paths.heads = true;
            let rel = compare(&reference, &run(&g));
            let device = time_us(4, || {
                run(&g);
            });
            println!("layer {id} pos={pos} n={n} host={host:.1} device={device:.1} rel={rel:.3e}");
            pos += n;
        }
    }
    Ok(())
}

// Test capture only on the two fixed-address output projections. Every
// input is replaced before replay. No position or route is captured.
#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn dense_screen() -> Result<()> {
    extern "C" {
        fn cublasSetMathMode(h: Ptr, mode: i32) -> i32;
        fn cublasSetStream_v2(h: Ptr, s: Ptr) -> i32;
        fn cudaStreamCreateWithFlags(s: *mut Ptr, flags: u32) -> i32;
        fn cudaStreamDestroy(s: Ptr) -> i32;
        fn cudaStreamBeginCapture(s: Ptr, mode: i32) -> i32;
        fn cudaStreamEndCapture(s: Ptr, graph: *mut Ptr) -> i32;
        fn cudaGraphInstantiateWithFlags(exec: *mut Ptr, graph: Ptr, flags: u64) -> i32;
        fn cudaGraphLaunch(exec: Ptr, stream: Ptr) -> i32;
        fn cudaGraphDestroy(graph: Ptr) -> i32;
        fn cudaGraphExecDestroy(exec: Ptr) -> i32;
    }
    let root = std::env::var("STC_ROOT")?;
    let g = Gpu::new(Quant::Fixed);
    let l = Layer::load(Path::new(&root), &g, 0, Quant::Fixed);
    let a = &l.w["attn.wo_a"];
    let b = &l.w["attn.wo_b"];
    let null = std::ptr::null_mut();
    const NONBLOCKING: u32 = 1;
    const FP32: i32 = 0;
    const TF32: i32 = 3;
    const BF16X9: i32 = 4;
    let mut stream = null;
    unsafe {
        ck(cudaStreamCreateWithFlags(&mut stream, NONBLOCKING));
    }
    for n in [4, 5, 1024] {
        let mut input = rows(n * 8 * a.c);
        g.x.put(&input);
        let reps = if n == CHUNK { 8 } else { 120 };
        let project_pair = || unsafe {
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
        };
        unsafe {
            let mut graph = null;
            let mut exec = null;
            ck(cublasSetStream_v2(g.h, stream));
            project_pair();
            ck(cudaDeviceSynchronize());
            ck(cudaStreamBeginCapture(stream, 0));
            project_pair();
            ck(cudaStreamEndCapture(stream, &mut graph));
            ck(cudaGraphInstantiateWithFlags(&mut exec, graph, 0));
            ck(cublasSetStream_v2(g.h, null));
            input.reverse();
            g.x.put(&input);
            let replay = || ck(cudaGraphLaunch(exec, null));
            let base = time_us(reps, project_pair);
            let reference = g.y.get(n * H);
            let captured = time_us(reps, replay);
            let rel = compare(&reference, &g.y.get(n * H));
            let captured2 = time_us(reps, replay);
            let base2 = time_us(reps, project_pair);
            println!("wo n={n} eager {base:.1}/{base2:.1} graph {captured:.1}/{captured2:.1} us rel={rel:e}");
            ck(cudaGraphExecDestroy(exec));
            ck(cudaGraphDestroy(graph));
            for mode in [BF16X9, TF32, FP32] {
                ck(cublasSetMathMode(g.h, mode));
                let us = time_us(reps, project_pair);
                let actual = g.y.get(n * H);
                let diff: f64 = actual
                    .iter()
                    .zip(&reference)
                    .map(|(a, b)| f64::from(a - b).powi(2))
                    .sum();
                let norm: f64 = reference.iter().map(|&a| f64::from(a).powi(2)).sum();
                println!(
                    "wo n={n} math={mode} {us:.1} us rel={:.3e}",
                    (diff / norm).sqrt()
                );
            }
        }
    }
    unsafe {
        ck(cudaStreamDestroy(stream));
    }
    Ok(())
}

#[test]
#[ignore = "requires exclusive N1X GPU"]
fn token_selection() {
    let g = Gpu::new(Quant::Fixed);
    let mut scores = rows(6 * VOCAB);
    scores[..VOCAB].fill(-1.);
    scores[VOCAB - 1] = -0.;
    scores[1] = 0.;
    scores[VOCAB] = 100.;
    scores[2 * VOCAB - 1] = 100.;
    g.y.put(&scores);
    let expected: Vec<_> = scores
        .as_chunks::<VOCAB>()
        .0
        .iter()
        .map(|row| best(row))
        .collect();
    assert_eq!(expected[..2], [1, (VOCAB - 1) as u32]);
    assert_eq!(g.greedy_ids(0..6, None), expected);
    let markov = Matrix {
        w: Dev::from(&rows(VOCAB * 4)),
        c: 4,
        r: VOCAB,
    };
    let input = [1., 0.25, -1., -1.];
    let bias = g.run(&markov, &input, 1);
    g.y.put(&scores);
    for (i, row) in scores.as_chunks_mut::<VOCAB>().0.iter_mut().enumerate() {
        for (a, b) in row.iter_mut().zip(&bias) {
            *a += b;
        }
        assert_eq!(g.greedy_ids(i..i + 1, Some((&markov, &input))), [best(row)]);
    }
}

// Evaluate two speculative policies without changing the actual target or LRU.
#[derive(Default)]
pub(super) struct Forecast {
    last: Row,
    cold: usize,
    guesses: usize,
    hits: usize,
    confidence: Vec<f64>,
    skipped: usize,
    lost: usize,
    proposals: usize,
}
impl Forecast {
    pub(super) fn record(&mut self, row: &[f32], id: u32) {
        self.confidence
            .push((f64::from(row[id as usize]) - log_z(row)).exp());
    }
    pub(super) fn predict(&mut self, l: &Layer, g: &Gpu, x: &[f32]) -> Vec<usize> {
        if l.id >= TARGET_LAYERS || x.len() > 6 * H {
            self.last.clear();
            return vec![];
        }
        let old = std::mem::replace(&mut self.last, x.to_vec());
        if l.id == 0 || old.len() != x.len() {
            return vec![];
        }
        let bias = &l.v["ffn.gate.bias"];
        let mut scores = g.run(&l.w["ffn.gate"], &old, 1);
        let mut guesses = vec![];
        for row in scores.chunks_exact_mut(bias.len()) {
            for (s, b) in row.iter_mut().zip(bias) {
                *s = (s.max(0.) + (-s.abs()).exp().ln_1p()).sqrt() + b;
            }
            let mut order: Vec<_> = (0..row.len()).collect();
            order.select_nth_unstable_by(2, |&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            for &j in &order[..2] {
                if !guesses.contains(&j) {
                    guesses.push(j)
                }
            }
        }
        guesses
    }
    pub(super) fn observe(
        &mut self,
        id: usize,
        guesses: &[usize],
        routes: &[Route],
        slots: &HashMap<usize, (usize, Dev)>,
    ) {
        if guesses.is_empty() {
            return;
        }
        let cold = |j: &usize| !slots.contains_key(&(384 * id + j));
        let mut seen = vec![];
        for (ids, _) in routes {
            for &j in ids.iter().filter(|&j| cold(j)) {
                if !seen.contains(&j) {
                    seen.push(j)
                }
            }
        }
        self.cold += seen.len();
        for &j in guesses.iter().filter(|&j| cold(j)) {
            self.guesses += 1;
            self.hits += usize::from(seen.contains(&j));
        }
    }
    pub(super) fn tally(&mut self, keep: usize) {
        let cut = self.confidence.iter().take_while(|&&p| p >= 0.55).count();
        self.proposals += self.confidence.len();
        self.skipped += self.confidence.len() - cut;
        self.lost += keep.saturating_sub(cut);
        self.confidence.clear();
    }
}

#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn draft_costs() -> Result<()> {
    let root = std::env::var("STC_ROOT")?;
    let root = Path::new(&root);
    let mut m = Model::load(root, Inputs::load(root)?, 48, 3, Quant::Fixed, LIMIT);
    let ids = long_fixture(&mut m, 3)?;
    let cached = reusable(&m.history, &ids, m.reuse_floor);
    ensure!(cached > 8100);
    // Reuse the same branch point. Record cold and primed costs separately.
    let trace = std::env::var("DS4_STC_DRAFT_TRACE").as_deref() == Ok("1");
    let mut baseline = vec![];
    let mut arms = vec![("cold", 3, 128, None), ("warm", 3, 64, None)];
    if trace {
        arms.extend([("two", 2, 64, None), ("one", 1, 64, None)]);
    }
    arms.extend([("warm2", 3, 64, None), ("sample", 3, 96, Some(1214))]);
    if !trace {
        arms.extend([("seed17", 3, 96, Some(17)), ("seed42", 3, 96, Some(42))]);
    }
    for (name, depth, len, seed) in arms {
        m.history.truncate(cached);
        let mut sampler = match seed {
            Some(seed) => {
                Sampler::from_request(&json!({"temperature":1,"top_p":0.95,"seed":seed}))?
            }
            None => Sampler::greedy(),
        };
        eprintln!("cost arm={name}");
        let out = m.generate(&ids, len, depth, &mut sampler, |_| true);
        ensure!(out.cached == cached && out.tokens.len() == len);
        if baseline.is_empty() {
            baseline.clone_from(&out.tokens);
            println!("cold {:?}", m.inputs.tok.decode(&out.tokens, true).unwrap());
        }
        if sampler.is_greedy() {
            ensure!(baseline.starts_with(&out.tokens));
        } else {
            println!(
                "{name} {:?}",
                m.inputs.tok.decode(&out.tokens, true).unwrap()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn fixed_tail() -> Result<()> {
    let root = std::env::var("STC_ROOT")?;
    let root = Path::new(&root);
    let input = Inputs::load(root)?;
    let mut m = Model::load(root, input, 48, 3, Quant::Fixed, 16384);
    let ids = long_fixture(&mut m, 3)?;
    let cached = reusable(&m.history, &ids, m.reuse_floor);
    ensure!(cached > 8100);
    let fast = m.g.paths;
    let plain = Paths {
        greedy: false,
        defer_shared: false,
        ..fast
    };
    let mut baseline = None;
    for (name, paths, depth) in [
        ("warm", fast, 3),
        ("plain", plain, 3),
        (
            "defer",
            Paths {
                greedy: false,
                ..fast
            },
            3,
        ),
        ("gpu", fast, 3),
        ("short", fast, 2),
        ("gpu", fast, 3),
        (
            "defer",
            Paths {
                greedy: false,
                ..fast
            },
            3,
        ),
        ("plain", plain, 3),
    ] {
        m.history.truncate(cached);
        m.g.paths = paths;
        m.pool.work = None;
        eprintln!("arm {name}");
        let out = m.generate(&ids, 48, depth, &mut Sampler::greedy(), |_| true);
        ensure!(out.cached == cached && out.tokens.len() == 48);
        let answer = baseline.get_or_insert_with(|| out.tokens.clone());
        let common = out
            .tokens
            .iter()
            .zip(answer.iter())
            .take_while(|(a, b)| a == b)
            .count();
        println!(
            "arm={name} common={common} accepted={} proposed={}",
            out.accepted, out.proposed
        );
        if depth == 3 {
            ensure!(common == 48);
        }
    }
    m.history.truncate(cached);
    m.g.paths = plain;
    m.pool.forecast = Some(Forecast::default());
    let trial = m.generate(&ids, 128, 3, &mut Sampler::greedy(), |_| true);
    ensure!(trial.tokens.starts_with(&baseline.unwrap()));
    let f = m.pool.forecast.take().unwrap();
    println!("top2: {} hits / {} predictions, {} cold. cutoff: {} skipped / {} proposals, {} lost / {} accepted",f.hits,f.guesses,f.cold,f.skipped,f.proposals,f.lost,trial.accepted);
    Ok(())
}

#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn router_screen() -> Result<()> {
    let root = std::env::var("STC_ROOT")?;
    let data = rows(CHUNK * H);
    for quant in [Quant::Fixed, Quant::Rans] {
        let mut g = Gpu::new(quant);
        let mut l = Layer::load(Path::new(&root), &g, 0, quant);
        for n in [32, 128, 1024] {
            let x = &data[..n * H];
            g.paths.shortlist = false;
            let base = l.route(&g, x, 6);
            let cpu = time_us(6, || {
                l.route(&g, x, 6);
            });
            g.paths.shortlist = true;
            let fast = l.route(&g, x, 6);
            let gpu = time_us(6, || {
                l.route(&g, x, 6);
            });
            assert!(base == fast);
            println!("{quant:?} n={n} host {cpu:.1} device {gpu:.1} us");
        }
        // Equal scores must fall back to the original tie order.
        l.v.get_mut("ffn.gate.bias").unwrap().fill(0.);
        let x = vec![0.; GROUP_MIN * H];
        let result = l.route(&g, &x, 6);
        assert!(result.iter().all(|r| r.0 == [0, 1, 2, 3, 4, 5]));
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

// Reuse the exact compressed prefix. Rebuild each tail from empty slots
// to avoid giving the next schedule a warm expert set from the last one.
#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn decoder_scores() -> Result<()> {
    let root = std::env::var("STC_ROOT")?;
    let root = Path::new(&root);
    let mut m = Model::load(root, Inputs::load(root)?, 48, 3, Quant::Fixed, LIMIT);
    m.g.paths.batch = false;
    let mut ids = ledger(&m.inputs)?.ids;
    let prompt = ids.len();
    let reply=m.inputs.tok.encode("72519. Verify the sapphire parcel against the ledger and check that each numbered bin matches the corresponding parcel.",false)
        .map_err(anyhow::Error::from_boxed)?;
    ids.extend_from_slice(reply.get_ids());
    let stop = prefix_stop(0, prompt);
    let mut sampler = Sampler::greedy();
    for pos in (0..stop).step_by(CHUNK) {
        m.target(&ids[..pos + CHUNK], pos, 0, Pass::Compress, &mut sampler);
    }
    ensure!(m.reuse_floor == stop + FULL_TAIL);
    let mut run = |label: &str, chunk: usize| {
        unsafe { ck(cudaDeviceSynchronize()) };
        m.pool.slots.clear();
        m.pool.age.clear();
        m.g.paths.prune = label == "pruned";
        m.g.paths.mix_overlap = label == "pruned";
        for l in &mut m.layers[LAST_SOURCE..] {
            l.state.skip_to(stop);
        }
        m.trace = Some(Default::default());
        let start = Instant::now();
        let misses = m.pool.miss;
        let read = m.pool.read;
        for pos in (stop..prompt).step_by(chunk) {
            let end = (pos + chunk).min(prompt);
            m.target(
                &ids[..end],
                pos,
                usize::from(end == prompt),
                Pass::Full,
                &mut sampler,
            );
        }
        println!(
            "{label} tail={:.3}s misses={} read={:.3}s",
            start.elapsed().as_secs_f64(),
            m.pool.miss - misses,
            m.pool.read - read
        );
        assert_eq!(m.layers[LAST_SOURCE].state.complete, prompt);
        let kv = m.g.banks.last().unwrap().kv.get((RAW_ROWS + prompt) * 512);
        let mut digest = Sha256::new();
        for v in &kv[RAW_ROWS * 512..] {
            digest.update(v.to_le_bytes());
        }
        (digest.finalize(), score_suffix(&mut m, &ids, prompt, 4))
    };
    let (reference, base) = run("full", SWEEP_TILES * CHUNK);
    let (actual, candidate) = run("pruned", SWEEP_TILES * CHUNK);
    ensure!(reference == actual, "layer 20 compressed history changed");
    report("pruned", &base, &candidate, &ids[prompt..]);
    let (_, control) = run("width", CHUNK / 2);
    report("width", &base, &control, &ids[prompt..]);
    Ok(())
}
