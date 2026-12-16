// Test-only 1017 Hidden LoopCD screen. The 1214 weight owner stays single.
const FIRST_REPLAY: usize = 15;
const LAST_REPLAY: usize = 18;
const GUIDANCE: f32 = 0.15;
#[derive(Default)]
struct Replay {
    visits: usize,
    state: [State; LAST_REPLAY - FIRST_REPLAY + 1],
    strength: f32,
}

fn guide(last: &mut [f32], previous: &[f32], strength: f32) {
    assert_eq!(last.len(), previous.len());
    for (a, &b) in last.iter_mut().zip(previous) {
        *a += strength * (*a - b);
    }
}

#[test]
fn hidden_exit() {
    let mut h = [2., -2., 0., 1.];
    let first = [1., -1., 1., 1.];
    guide(&mut h, &first, 0.);
    assert_eq!(h, [2., -2., 0., 1.]);
    guide(&mut h, &first, GUIDANCE);
    assert_eq!(h, [2.15, -2.15, -0.15, 1.]);
}

fn probe_model() -> Result<Model> {
    let path = std::env::var("STC_ROOT")?;
    let root = Path::new(&path);
    Ok(Model::load(
        root,
        Inputs::load(root)?,
        48,
        3,
        Quant::Rans,
        16384,
    ))
}

#[test]
#[ignore = "requires the 1214 checkpoint and exclusive N1X GPU"]
fn replay_screen() -> Result<()> {
    let mut model = probe_model()?;
    // Rotate the first arm. Clear histories across modes, keeping only weights.
    for (i, (question, expected)) in QUESTIONS.iter().enumerate() {
        let ids = model
            .inputs
            .render(&json!([{"role":"user","content":question}]))?;
        for j in 0..3 {
            let strength = [None, Some(0.), Some(GUIDANCE)][(i + j) % 3];
            model.replay = strength.map(|strength| Replay {
                strength,
                ..Default::default()
            });
            model.history.clear();
            let answer = model.generate(&ids, 12, 3, &mut Sampler::greedy(), |_| true);
            let text = model.inputs.tok.decode(&answer.tokens, true).unwrap();
            eprintln!(
                "case={i} guidance={strength:?} expected={expected} actual={text:?} eos={}",
                answer.finished
            );
            ensure!(answer.cached == 0);
            if strength == Some(GUIDANCE) {
                let again = model.generate(&ids, 12, 3, &mut Sampler::greedy(), |_| true);
                ensure!(
                    again.cached == ids.len() - 1
                        && again.tokens == answer.tokens
                        && again.finished == answer.finished,
                    "replay resend differs"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the 1214 checkpoint and exclusive N1X GPU"]
fn replay_long() -> Result<()> {
    let mut model = probe_model()?;
    model.replay = Some(Replay {
        strength: GUIDANCE,
        ..Default::default()
    });
    long_test(&mut model, 3)
}

const QUESTIONS: [(&str, &str); 4] = [
        ("17+25=", "42"),
        ("A route costs 18 plus 7 in tolls. A second costs 26 including tolls. What is the cheaper total? Reply with only the integer.", "25"),
        ("A ledger starts at 100. Debit 18, credit 7, reverse the debit, then debit 14. Return only the final balance.", "93"),
        ("Jobs A and B start together and take 6 and 8 minutes. C takes 5 minutes after A. D takes 3 minutes after B and C. How many minutes until D finishes? Return only the number.", "14"),
    ];

// Inspect target scores only after the generation has finished. Later
// verification calls replace rows from discarded proposals at the same position.
#[test]
#[ignore = "requires the 1214 checkpoint and exclusive N1X GPU"]
fn trace_answers() -> Result<()> {
    let mut model = probe_model()?;
    for (question, expected) in QUESTIONS {
        let ids = model
            .inputs
            .render(&json!([{"role":"user","content":question}]))?;
        let key = model
            .inputs
            .tok
            .encode(expected, false)
            .map_err(anyhow::Error::from_boxed)?;
        let mut plain = None;
        for depth in [0, 3] {
            model.history.clear();
            model.trace = Some(Default::default());
            let answer = model.generate(&ids, 12, depth, &mut Sampler::greedy(), |_| true);
            let rows = model.trace.take().unwrap();
            let text = model.inputs.tok.decode(&answer.tokens, true).unwrap();
            eprintln!(
                "depth={depth} key={expected} output={text:?} eos={}",
                answer.finished
            );
            for (i, &token) in key.get_ids().iter().enumerate() {
                let row = &rows[&(ids.len() + i)];
                let top = best(row);
                let score = row[token as usize];
                let rank = 1 + row.iter().filter(|&&x| x > score).count();
                eprintln!(
                    "position={i} top={:?} expected={:?} rank={rank} gap={:.5}",
                    model.inputs.tok.decode(&[top], false).unwrap(),
                    model.inputs.tok.decode(&[token], false).unwrap(),
                    row[top as usize] - score
                );
                if top != token {
                    break;
                }
            }
            if let Some((tokens, eos)) = &plain {
                ensure!(
                    tokens == &answer.tokens && *eos == answer.finished,
                    "plain and speculative outputs differ for {question}"
                );
            } else {
                plain = Some((answer.tokens, answer.finished));
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the 1214 checkpoint and exclusive N1X GPU"]
fn worked_answers() -> Result<()> {
    let mut model = probe_model()?;
    for &(question, expected) in &QUESTIONS[1..3] {
        if question == QUESTIONS[2].0 {
            // The ledger case originally hit the short answer cap.
            let ids = model
                .inputs
                .render(&json!([{"role":"user","content":question}]))?;
            model.history.clear();
            let original = model.generate(&ids, 192, 3, &mut Sampler::greedy(), |_| true);
            eprintln!(
                "extended key={expected} answer={:?} eos={}",
                model.inputs.tok.decode(&original.tokens, true).unwrap(),
                original.finished
            );
        }
        let task = [
            " Reply with only the integer.",
            " Return only the final balance.",
        ]
        .iter()
        .find_map(|s| question.strip_suffix(s))
        .unwrap();
        let prompt = format!("{task} Show the calculation in a few short steps. Check your arithmetic. On the final line write only the integer result.");
        let ids = model
            .inputs
            .render(&json!([{"role":"user","content":prompt}]))?;
        model.history.clear();
        let answer = model.generate(&ids, 192, 3, &mut Sampler::greedy(), |_| true);
        let text = model.inputs.tok.decode(&answer.tokens, true).unwrap();
        eprintln!("key={expected} answer={text:?} eos={}", answer.finished);
        ensure!(
            answer.finished && text.trim().lines().last() == Some(expected),
            "wrong final line for {task}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the 1214 checkpoint and exclusive N1X GPU"]
fn serial_frontier() -> Result<()> {
    let mut model = probe_model()?;
    for (question, expected) in QUESTIONS {
        let ids = model
            .inputs
            .render(&json!([{"role":"user","content":question}]))?;
        let key = model
            .inputs
            .tok
            .encode(expected, false)
            .map_err(anyhow::Error::from_boxed)?
            .get_ids()[0];
        let mut first = None;
        for width in [1, CHUNK] {
            model.trace = Some(Default::default());
            for pos in (0..ids.len()).step_by(width) {
                let end = (pos + width).min(ids.len());
                model.target(
                    &ids[..end],
                    pos,
                    usize::from(end == ids.len()),
                    Pass::Full,
                    &mut Sampler::greedy(),
                );
            }
            let rows = model.trace.take().unwrap();
            let row = &rows[&ids.len()];
            let top = best(row);
            eprintln!(
                "width={width} expected={expected} actual={:?} rank={} gap={:.5}",
                model.inputs.tok.decode(&[top], false).unwrap(),
                1 + row.iter().filter(|x| **x > row[key as usize]).count(),
                row[top as usize] - row[key as usize]
            );
            ensure!(
                *first.get_or_insert(top) == top,
                "first token changed across prefill widths"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the 1214 checkpoint and exclusive N1X GPU"]
fn dependency_schedule() -> Result<()> {
    let mut model = probe_model()?;
    let task = concat!(
        "All jobs start immediately once their prerequisites finish. There are no other delays. ",
        "Jobs with no prerequisites start at minute zero.\n",
        "Job | Duration in minutes | Prerequisites\n",
        "A | 6 | none\nB | 8 | none\nC | 5 | A\nD | 3 | B and C\n",
        "For each job show start + duration = finish. On the last line give only the minute when D finishes."
    );
    let ids = model
        .inputs
        .render(&json!([{"role":"user","content":task}]))?;
    let answer = model.generate(&ids, 256, 3, &mut Sampler::greedy(), |_| true);
    let text = model.inputs.tok.decode(&answer.tokens, true).unwrap();
    eprintln!("schedule={text:?} eos={}", answer.finished);
    ensure!(
        answer.finished && text.trim().lines().last() == Some("14"),
        "incorrect schedule"
    );
    Ok(())
}

// First-token diagnostic only. Every suffix starts at position zero, so
// layers (including a repeated compressor) can overwrite their whole cache.
// Later cuts must run first: an earlier cut can republish a later source.
#[test]
#[ignore = "requires the 1214 checkpoint and exclusive N1X GPU"]
fn layer_sweep() -> Result<()> {
    const STARTS: [usize; 5] = [9, 15, 19, 24, 32];
    const WIDTH: usize = 4;
    let mut m = probe_model()?;
    for (question, expected) in QUESTIONS {
        let ids = m
            .inputs
            .render(&json!([{"role":"user","content":question}]))?;
        let key = m
            .inputs
            .tok
            .encode(expected, false)
            .map_err(anyhow::Error::from_boxed)?;
        ensure!(key.len() == 1 && ids.len() <= CHUNK);
        let expected_id = key.get_ids()[0] as usize;
        let mut h = m.embed(&ids);
        let mut pre = identity(ids.len());
        let mut sh = Shared::default();
        let mut cuts = vec![];
        let mut entry = None;
        let step = |m: &mut Model, i: usize, h: &mut Row, pre: &mut Row, sh: &mut Shared| {
            let l = &mut m.layers[i];
            if let Some(eg) = &l.eg {
                eg.apply(
                    &m.g,
                    &ids,
                    &m.inputs.lookup,
                    h,
                    None,
                    &mut EngramAhead::default(),
                );
            }
            l.step(&m.g, &mut m.pool, h, pre, sh, 0);
        };
        let report = |m: &Model, start: Option<usize>, strength: f32, h: &Row, pre: &Row| {
            let mut x = Mix::split(&h[h.len() - HC..], &pre[pre.len() - 4..]);
            normalize(&mut x, &m.norm);
            let y = m.g.run(&m.head, &x, 1);
            let top = best(&y);
            let rank = 1 + y.iter().filter(|&&x| x > y[expected_id]).count();
            eprintln!("cut={start:?} strength={strength} expected={expected} top={:?} rank={rank} gap={:.5}",m.inputs.tok.decode(&[top],false).unwrap(),y[top as usize]-y[expected_id]);
        };
        for i in 0..TARGET_LAYERS {
            if STARTS.contains(&i) {
                entry = Some(sh.clone());
            }
            step(&mut m, i, &mut h, &mut pre, &mut sh);
            if STARTS.contains(&i.saturating_sub(WIDTH - 1)) {
                cuts.push((i + 1 - WIDTH, h.clone(), pre.clone(), entry.take().unwrap()));
            }
        }
        report(&m, None, 0., &h, &pre);
        for (start, first, mut mix, mut shared) in cuts.into_iter().rev() {
            let mut second = first.clone();
            for i in start..start + WIDTH {
                step(&mut m, i, &mut second, &mut mix, &mut shared);
            }
            for strength in [0., GUIDANCE] {
                let (mut x, mut pre, mut sh) = (second.clone(), mix.clone(), shared.clone());
                guide(&mut x, &first, strength);
                for i in start + WIDTH..TARGET_LAYERS {
                    step(&mut m, i, &mut x, &mut pre, &mut sh);
                }
                report(&m, Some(start), strength, &x, &pre);
            }
        }
    }
    Ok(())
}

// Feed the same rendered turns, sampler and DSML parser as the JSON endpoint.
// Bound the experiment to local fixtures and emit no private reasoning.
#[test]
#[ignore = "requires STC_ROOT, STC_LOOP_INPUT and exclusive N1X GPU"]
fn loop_sampling() -> Result<()> {
    use std::io::Write;
    let input = std::env::var("STC_LOOP_INPUT")?;
    let cases: Vec<Value> = serde_json::from_slice(&std::fs::read(input)?)?;
    ensure!(!cases.is_empty());
    let root = std::env::var("STC_ROOT")?;
    let root = Path::new(&root);
    let mut model = Model::load(root, Inputs::load(root)?, 48, 3, Quant::Fixed, LIMIT);
    model.replay = Some(Replay {
        strength: GUIDANCE,
        ..Default::default()
    });
    for (i, mut case) in cases.into_iter().enumerate() {
        let before = model.replay.as_ref().unwrap().visits;
        let wall = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs_f64();
        let start = Instant::now();
        prepare_turns(&mut case["messages"])?;
        let tools = case["tools"].as_array().map_or(&[][..], Vec::as_slice);
        let ids = model.inputs.render_turns(
            &case["messages"],
            Effort::parse(&case["reasoning_effort"])?,
            tools,
        )?;
        let max = case["max_completion_tokens"]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("missing budget"))?;
        ensure!((1..=1024).contains(&max));
        let budget = reply_budget(LIMIT, ids.len(), Some(max as usize))?;
        let mut sampler = Sampler::from_request(&case)?;
        let mut buffer = CallBuffer::default();
        let mut text = String::new();
        let out = model.generate(&ids, budget, 3, &mut sampler, |delta| {
            if let Delta::Content(s) = delta {
                text.push_str(&buffer.push(s));
            }
            true
        });
        let visits = model.replay.as_ref().unwrap().visits - before;
        ensure!(visits > 0, "replay was inactive");
        let choice = match buffer.finish(
            tools,
            &format!("loop_{i}"),
            &out,
            &mut CallHistory::default(),
        ) {
            Ok((tail, calls, reason)) => {
                text.push_str(&tail);
                json!({"finish_reason":reason,"message":{"content":text,"tool_calls":calls}})
            }
            Err(_) => json!({"finish_reason":"invalid_tool_call","message":{}}),
        };
        let result = json!({"index":i,"seed":case["seed"],"top_p":case["top_p"],
            "choice":choice,"usage":usage(ids.len(),&out),"started":wall,
            "seconds":start.elapsed().as_secs_f64(),"replays":visits,
            "strength":GUIDANCE,"layers":[FIRST_REPLAY,LAST_REPLAY]});
        println!("loop-result {result}");
        std::io::stdout().flush()?;
    }
    Ok(())
}
