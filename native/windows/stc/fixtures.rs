// Keep the opening context and final question at a fixed token budget,
// even when a source file embedded in a benchmark changes length.
#[cfg(test)]
fn middle_cut(len: usize, keep: usize) -> Result<std::ops::Range<usize>> {
    ensure!(
        len >= keep,
        "fixture has {len} tokens, expected at least {keep}"
    );
    Ok(keep / 2..len - keep.div_ceil(2))
}

fn smoke(m: &mut Model, depth: usize) -> Result<()> {
    let cases = [
        ("2+2=", "4"),
        (
            "Capital of France?",
            match m.pool.quant {
                Quant::Rans => "Paris is the capital of France.",
                Quant::Fixed => "The capital of France is **Paris**.",
            },
        ),
        ("17+25=", "42"),
        (
            concat!(
                "The three measurements were 38, 47 and 42 seconds. ",
                "For a daily engineering report I need the median rather than the mean. ",
                "What is the median duration in seconds? Reply with just the integer."
            ),
            "42",
        ),
    ];
    for (q, expected) in cases {
        let ids = m.inputs.render(&json!([{"role":"user","content":q}]))?;
        m.history.clear();
        let out = m.generate(&ids, 16, depth, &mut Sampler::greedy(), |_| true);
        let answer = m.inputs.tok.decode(&out.tokens, true).unwrap();
        println!("{q} {answer}");
        ensure!(
            out.finished && answer == expected,
            "unexpected answer: {answer}"
        );
    }
    Ok(())
}
fn long_test(m: &mut Model, depth: usize) -> Result<()> {
    long_fixture(m, depth).map(drop)
}

struct Ledger {
    body: String,
    question: String,
    cut: std::ops::Range<usize>,
    ids: Vec<u32>,
}

fn ledger(inputs: &Inputs) -> Result<Ledger> {
    let first="The tracking number for the sapphire parcel is 72519. Remember this for the final question.\n";
    let mut body = String::new();
    for i in 0..650 {
        body.push_str(&format!(
            "The clerk recorded parcel {i} in bin {} and closed the ledger.\n",
            i % 19
        ));
    }
    let question =
        "What is the tracking number for the sapphire parcel? Reply with just the number.";
    let q = format!("{first}{body}{question}");
    let mut ids = inputs.render(&json!([{"role":"user","content":q}]))?;
    ensure!(ids.len() >= 8192);
    let cut = 128..128 + ids.len() - 8192;
    ids.drain(cut.clone());
    Ok(Ledger {
        body: format!("{first}{body}"),
        question: q,
        cut,
        ids,
    })
}

fn long_fixture(m: &mut Model, depth: usize) -> Result<Vec<u32>> {
    let Ledger {
        body,
        question: q,
        cut,
        ids,
    } = ledger(&m.inputs)?;
    m.history.clear();
    let out = m.generate(&ids, 10, depth, &mut Sampler::greedy(), |_| true);
    let answer = m.inputs.tok.decode(&out.tokens, true).unwrap();
    println!("8192 retrieval {answer}");
    ensure!(out.finished && answer == "72519", "retrieval failed");
    // Rewind to the last prompt token. Exercise the same window after
    // verification, then branch into a longer, multi-token continuation.
    let repeat = m.generate(&ids, 10, depth, &mut Sampler::greedy(), |_| true);
    ensure!(
        repeat.cached == 8191 && repeat.finished && repeat.tokens == out.tokens,
        "resend failed"
    );
    let mut follow = m.inputs.render(&json!([
        {"role":"user","content":q},
        {"role":"assistant","content":answer},
        {"role":"user","content":"Repeat the sapphire tracking number three times separated by spaces. No other text."}
    ]))?;
    follow.drain(cut.clone());
    ensure!(follow.starts_with(&ids));
    let more = m.generate(&follow, 16, depth, &mut Sampler::greedy(), |_| true);
    let text = m.inputs.tok.decode(&more.tokens, true).unwrap();
    println!("follow-up {text}");
    ensure!(
        more.cached == ids.len() + out.tokens.len() && more.finished && text == "72519 72519 72519",
        "continuation failed"
    );
    let task = "Write a 300-word procedure for reconciling this ledger against physical parcels. Include the sapphire number and explain how to handle missing bins.";
    let mut branch = m
        .inputs
        .render(&json!([{"role":"user","content":format!("{body}{task}")}]))?;
    branch.drain(cut);
    Ok(branch)
}

#[test]
#[ignore = "requires the 1214 checkpoint and exclusive N1X GPU"]
fn perf_long() -> Result<()> {
    bench_long(&mut probe_model()?, 3)
}

fn bench_long(model: &mut Model, depth: usize) -> Result<()> {
    // Branch at the final user question. Keep the original long context,
    // request a substantial answer and exercise rejected draft rewinds.
    let ids = long_fixture(model, depth)?;
    let answer = model.generate(&ids, 128, depth, &mut Sampler::greedy(), |_| true);
    let text = model.inputs.tok.decode(&answer.tokens, true).unwrap();
    println!("long decode {text:?}");
    ensure!(answer.cached > 8100 && answer.tokens.len() == 128 && text.contains("72519"));
    Ok(())
}
