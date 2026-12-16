//! Serial STC2 probes. Only expert IDs and batch boundaries enter a cache trace.
use super::*;

fn edit(inputs: &Inputs) -> Result<Vec<u32>> {
    let source = concat!(
        include_str!("tools.rs"),
        include_str!("replay.rs"),
        include_str!("server.rs"),
        include_str!("inputs.rs"),
        include_str!("engram.rs")
    );
    let text = format!("Review this module.\n{source}\nRewrite the complete impl Effort block exactly, changing only the HIGH budget from 75 to 80. Start with impl Effort and return Rust code only.");
    let mut ids = inputs.render(&json!([{"role":"user","content":text}]))?;
    ids.drain(middle_cut(ids.len(), 8192)?);
    Ok(ids)
}

fn time_call(inputs: &Inputs) -> Result<Vec<u32>> {
    let tool = json!({"type":"function","function":{"name":"get_local_time","description":"Return the current local time on the user's computer.","parameters":{"type":"object","properties":{},"additionalProperties":false}}});
    inputs.render_turns(
        &json!([{"role":"user","content":"what time is it"}]),
        Effort::Budget(90),
        &[tool],
    )
}

fn spans(ids: &[u32], answer: &[u32]) {
    let mut seq = ids.to_vec();
    seq.extend(answer);
    let mut repeated = [0; 4];
    for i in ids.len()..seq.len() {
        for (count, n) in repeated.iter_mut().zip([4, 8, 16, 32]) {
            if i >= n && seq[..i].windows(n).any(|w| w == &seq[i + 1 - n..=i]) {
                *count += 1;
            }
        }
    }
    println!("repeated 4/8/16/32 {repeated:?}");
}

#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn workload() -> Result<()> {
    let root = std::env::var("STC_ROOT")?;
    let root = Path::new(&root);
    let inputs = Inputs::load(root)?;
    let trace = std::env::var("DS4_STC_AUDIT").ok();
    let task = std::env::var("DS4_STC_TASK")?;
    let prompt = match task.as_str() {
        "edit" => Some(edit(&inputs)?),
        "tool" => Some(time_call(&inputs)?),
        "ledger" => None,
        _ => anyhow::bail!("unknown workload"),
    };
    let mut m = Model::load(root, inputs, 48, 3, Quant::Fixed, LIMIT);
    if trace.is_some() {
        m.pool.audit = Some(Vec::new());
    }
    let ids = match prompt {
        Some(ids) => ids,
        None => long_fixture(&mut m, 3)?,
    };
    let out = m.generate(&ids, 128, 3, &mut Sampler::greedy(), |_| true);
    let text = m.inputs.tok.decode(&out.tokens, false).unwrap();
    println!("{task} {text:?}");
    spans(&ids, &out.tokens);
    if let Some(path) = trace {
        let buf = m.pool.audit.take().unwrap();
        std::fs::write(
            path,
            buf.into_iter()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>(),
        )?;
    }
    if task != "ledger" && std::env::var("DS4_STC_COMPARE_COPY").is_ok() {
        // Prime both schedules before timing. Never compare a cold arm
        // against a warmed one. Rewind to exactly the same prompt frontier.
        for enabled in [true, false, true, true, false] {
            m.g.paths.copy_draft = enabled;
            eprintln!("copy={enabled}");
            let other = m.generate(&ids, 128, 3, &mut Sampler::greedy(), |_| true);
            ensure!(
                other.cached == ids.len() - 1
                    && other.tokens == out.tokens
                    && other.finished == out.finished
            );
        }
    }
    if task == "edit" {
        ensure!(text.contains("Self::Budget(80)"), "missing requested edit");
    }
    if task == "ledger" {
        ensure!(out.tokens.len() == 128 && text.contains("72519"));
    }
    if task == "tool" {
        ensure!(out.finished && text.contains("get_local_time"));
    }
    Ok(())
}

#[test]
#[ignore = "requires STC_ROOT and exclusive N1X GPU"]
fn mix_rows() -> Result<()> {
    let root = std::env::var("STC_ROOT")?;
    let mut g = Gpu::new(Quant::Fixed);
    let l = Layer::load(Path::new(&root), &g, 0, Quant::Fixed);
    for n in [4, MIX_ROWS, CHUNK] {
        let h: Row = (0..n * HC)
            .map(|i| ((i * 31 % 257) as f32 - 128.) / 32.)
            .collect();
        let mut reference = None;
        for enabled in [false, true, true, false] {
            g.paths.mix_overlap = enabled;
            let mut work = Work::default();
            let repeats = if n == 4 { 100 } else { 6 };
            let mut pre = identity(n);
            let (x, m) = l.att.before(&g, &h, &mut pre, None);
            let current = (x, m, pre);
            if let Some(base) = &reference {
                assert!(base == &current);
            } else {
                reference = Some(current);
            }
            let mut pre = identity(n);
            for _ in 0..repeats {
                std::hint::black_box(l.att.before(&g, &h, &mut pre, Some(&mut work)));
            }
            println!(
                "n={n} overlap={enabled} before={} coeff={} us",
                work.mix_us / repeats,
                work.coeff_us / repeats
            );
        }
    }
    Ok(())
}
