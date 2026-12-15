fn smoke(m: &mut Model, depth: usize) -> Result<()> {
    let cases = [
        ("2+2=", "4"),
        ("Capital of France?", "Paris is the capital of France."),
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
    let first="The tracking number for the sapphire parcel is 72519. Remember this for the final question.\n";
    let mut body = String::new();
    for i in 0..650 {
        body.push_str(&format!(
            "The clerk recorded parcel {i} in bin {} and closed the ledger.\n",
            i % 19
        ));
    }
    let q=format!("{first}{body}What is the tracking number for the sapphire parcel? Reply with just the number.");
    let mut ids = m.inputs.render(&json!([{"role":"user","content":q}]))?;
    ensure!(ids.len() >= 8192);
    ids.drain(128..128 + ids.len() - 8192);
    m.history.clear();
    let out = m.generate(&ids, 10, depth, &mut Sampler::greedy(), |_| true);
    let answer = m.inputs.tok.decode(&out.tokens, true).unwrap();
    println!("8192 retrieval {answer}");
    ensure!(out.finished && answer == "72519", "retrieval failed");
    Ok(())
}
