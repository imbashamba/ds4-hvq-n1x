#[cfg(test)]
mod checks {
    use super::*;
    #[test]
    fn fixture_boundaries() {
        assert_eq!(middle_cut(10, 6).unwrap(), 3..7);
        assert_eq!(middle_cut(10, 7).unwrap(), 3..6);
        assert!(middle_cut(7, 7).unwrap().is_empty());
        assert!(middle_cut(6, 7).is_err());
    }

    #[test]
    fn effort_values() {
        for (label, value) in [
            ("minimal", 50),
            ("low", 50),
            ("medium", 75),
            ("high", 75),
            ("xhigh", 75),
            ("max", 100),
        ] {
            assert_eq!(Effort::parse(&json!(label)).unwrap(), Effort::Budget(value));
        }
        assert_eq!(Effort::parse(&json!("none")).unwrap(), Effort::Off);
        for n in 1..=100 {
            assert_eq!(Effort::parse(&json!(n)).unwrap(), Effort::Budget(n));
        }
        for bad in [
            json!(false),
            json!(0),
            json!(101),
            json!(-1),
            json!(1.5),
            json!("invalid"),
            json!("42"),
        ] {
            assert!(Effort::parse(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    #[ignore = "needs the pinned 1214 tokenizer and template under STC_ROOT"]
    fn reasoning_template() -> Result<()> {
        let inputs = Inputs::load(Path::new(&std::env::var("STC_ROOT")?))?;
        let tok = &inputs.tok;
        let messages = json!([{"role":"system","content":"Answer directly."},
            {"role":"user","content":"First"},{"role":"assistant","content":"OK","reasoning_content":"prior note"},
            {"role":"user","content":"2+2="}]);
        for effort in [
            Effort::Off,
            Effort::Budget(1),
            Effort::Budget(50),
            Effort::HIGH,
            Effort::Budget(100),
        ] {
            let ids = inputs.render_chat(&messages, effort)?;
            let prompt = tok.decode(&ids, false).unwrap();
            assert!(!prompt.contains("prior note"));
            match effort {
                Effort::Off => {
                    assert!(!prompt.contains("Reasoning Effort:"));
                    assert_eq!(ids.last(), Some(&THINK_CLOSE));
                }
                Effort::Budget(n) => {
                    assert!(prompt.contains(&format!("Reasoning Effort: {n} (range 1-100")));
                    assert_eq!(ids.last(), Some(&THINK_OPEN));
                }
            }
        }

        // Force every split point, including a UTF-8 sequence and accepted draft
        // tokens on both sides of the transition.
        let ids = tok.encode("note\u{1f5fa}</think>42", false).unwrap();
        let ids = ids.get_ids();
        let boundary = ids.iter().position(|&id| id == THINK_CLOSE).unwrap();
        for split in 0..=ids.len() {
            let mut output = TextOutput::new(&[THINK_OPEN]);
            let (mut reasoning, mut answer) = (String::new(), String::new());
            let mut emit = |part: Delta<'_>| {
                match part {
                    Delta::Reasoning(s) => reasoning.push_str(s),
                    Delta::Content(s) => answer.push_str(s),
                }
                true
            };
            assert!(output.push(tok, &ids[..split], &mut emit));
            assert!(output.push(tok, &ids[split..], &mut emit));
            assert!(output.flush(tok, &mut emit));
            assert_eq!(reasoning, "note\u{1f5fa}");
            assert_eq!(answer, "42");
            assert_eq!(output.reasoning_tokens, boundary);
        }
        let mut output = TextOutput::new(&[THINK_OPEN]);
        let mut only_reasoning = |part: Delta<'_>| matches!(part, Delta::Reasoning(_));
        assert!(output.push(tok, &ids[..boundary], &mut only_reasoning));
        assert!(output.flush(tok, &mut only_reasoning));
        Ok(())
    }

    #[test]
    fn stream_survives_idle_prompt() {
        use std::io::{BufRead, BufReader};
        use std::net::TcpStream;

        let server = Arc::new(Server::http("127.0.0.1:0").unwrap());
        let addr = server.server_addr().to_ip().unwrap();
        let limit = Duration::from_secs(3);
        let request = |line: &str| {
            let mut s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(limit)).unwrap();
            write!(s, "{line} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: 0\r\n\r\n").unwrap();
            s
        };
        let (chats, pending) = channel();
        let listener = server.clone();
        let router = std::thread::spawn(move || {
            dispatch_http(&listener, json!({"data":[{"id":"fixture"}]}), chats)
        });

        let mut client = BufReader::new(request("POST /v1/chat/completions"));
        let req = pending.recv_timeout(limit).unwrap();
        let (tx, rx) = channel();
        let role = "data: {\"role\":\"assistant\"}\n\n";
        tx.send(role.to_owned()).unwrap();
        let writer = std::thread::spawn(move || stream_events(req, rx, Duration::from_millis(50)));

        // Require a flushed event and an idle comment before finishing generation.
        let mut line = String::new();
        loop {
            line.clear();
            assert_ne!(client.read_line(&mut line).unwrap(), 0);
            if line == "\r\n" {
                break;
            }
        }
        let mut chunks = chunked_transfer::Decoder::new(client);
        let expected = format!("{role}: keep-alive\n\n");
        let mut first = vec![0; expected.len()];
        chunks.read_exact(&mut first).unwrap();
        assert_eq!(first, expected.as_bytes());
        for (path, value) in [("/health", "\"ok\""), ("/v1/models", "\"fixture\"")] {
            let mut response = String::new();
            request(&format!("GET {path}"))
                .read_to_string(&mut response)
                .unwrap();
            assert!(response.starts_with("HTTP/1.1 200"));
            assert!(response.contains(value));
        }

        let done = "data: [DONE]\n\n";
        tx.send(done.to_owned()).unwrap();
        drop(tx);
        let mut tail = String::new();
        chunks.read_to_string(&mut tail).unwrap();
        assert!(tail.ends_with(done));
        writer.join().unwrap().unwrap();
        server.unblock();
        router.join().unwrap();
    }

    #[test]
    fn text_chat_options() {
        assert_eq!(chat_options(&json!({})).unwrap(), Delivery::Json);
        assert_eq!(
            chat_options(&json!({"stream":true})).unwrap(),
            Delivery::Stream
        );
        let request = json!({
            "stream":true,"stream_options":{"include_usage":true},
            "reasoning_effort":"medium","tool_choice":"auto",
            "tools":[{"type":"function","function":{"name":"lookup"}}]
        });
        assert_eq!(chat_options(&request).unwrap(), Delivery::StreamUsage);
        for bad in [
            json!({"tool_choice":"required"}),
            json!({"tool_choice":{"type":"function","function":{"name":"lookup"}}}),
            json!({"tools":[{}]}),
            json!({"stream_options":{"include_usage":true}}),
            json!({"stream":true,"stream_options":{"include_usage":1}}),
        ] {
            assert!(chat_options(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn reply_room() {
        assert_eq!(reply_budget(LIMIT, 8192, None).unwrap(), 253952);
        assert_eq!(reply_budget(LIMIT, LIMIT - 1, None).unwrap(), 1);
        assert_eq!(reply_budget(LIMIT, 17, Some(4096)).unwrap(), 4096);
        assert!(reply_budget(LIMIT, LIMIT, None).is_err());
        assert!(reply_budget(LIMIT, LIMIT - 1, Some(2)).is_err());
        assert!(reply_budget(32, 1, Some(0)).is_err());
    }
    #[test]
    fn trim_pair_rewind() {
        let mut state = State {
            kv: vec![0.; 512 * 20],
            pairs: vec![0.; 1024 * 10],
            complete: 10,
            base: 0,
        };
        state.pairs[1024 * 6] = 2.;
        state.trim(12);
        state.rewind(13, 2);
        assert_eq!(state.kv.len(), 512);
        assert_eq!(state.pairs.len(), 1024);
        assert_eq!(state.pairs[0], 2.);
        assert_eq!(state.complete, 6);
        state.rewind(0, 2);
        assert!(state.kv.is_empty() && state.pairs.is_empty());
    }
    #[test]
    fn causal_block_cut() {
        let mut scores = vec![0.; CANDIDATE_KEYS + 8];
        scores[8] = 1.;
        scores[CANDIDATE_KEYS] = -1.;
        scores[CANDIDATE_KEYS + 1] = 100.;
        let mut blocks = Vec::new();
        candidate_blocks(&scores[..CANDIDATE_KEYS + 1], &mut blocks);
        assert_eq!(blocks.len(), CANDIDATE_BLOCKS);
        assert_eq!(blocks[CANDIDATE_BLOCKS - 1], 2048);
        assert!(!blocks.contains(&2047));
        let mut packed = vec![0.; CANDIDATE_KEYS];
        packed[CANDIDATE_KEYS - 8] = 1.;
        packed[CANDIDATE_KEYS - 7] = 100.;
        let ids = select_keys(&packed, CANDIDATE_KEYS + 1, &blocks);
        assert_eq!(ids.len(), 512);
        assert_eq!(ids[511], CANDIDATE_KEYS);
        blocks.clear();
        candidate_blocks(&scores[..513], &mut blocks);
        assert_eq!(blocks[65], -1);
        assert_eq!(
            select_keys(&packed, 513, &blocks),
            (0..512).collect::<Vec<_>>()
        );
    }

    #[test]
    #[ignore = "requires exclusive N1X GPU"]
    fn filtered_selection() {
        let g = Gpu::new(Quant::Fixed);
        // Include the transition to sparse candidates, holes in the
        // shortlist, and partial last blocks that contain high future scores.
        const ROWS: usize = 32;
        let data: Row = (0..ROWS * CANDIDATE_KEYS)
            .map(|i| ((i * 37) % 317) as f32)
            .collect();
        g.y.put(&data);
        for pos in [CANDIDATE_KEYS - 17, LIMIT - ROWS] {
            let mut map = Vec::new();
            let scores: Row = (0..pos + ROWS)
                .map(|i| ((i / KEYS_PER_BLOCK * 13) % 97) as f32)
                .collect();
            for j in 0..ROWS {
                candidate_blocks(&scores[..pos + j + 1], &mut map);
            }
            g.tmp.put(&map);
            let ids = g.top_keys(ROWS, CANDIDATE_KEYS, pos, 1, g.tmp.0);
            for (j, row) in data.as_chunks::<CANDIDATE_KEYS>().0.iter().enumerate() {
                let blocks = &map[j * CANDIDATE_BLOCKS..(j + 1) * CANDIDATE_BLOCKS];
                let expected = select_keys(row, pos + j + 1, blocks);
                let got = &ids[j * INDEX_TOP..(j + 1) * INDEX_TOP];
                assert!(
                    got.iter().map(|&k| k as usize).eq(expected),
                    "pos={pos} row={j}"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires exclusive N1X GPU"]
    fn long_rank() {
        let g = Gpu::for_context(Quant::Fixed, LIMIT);
        let bank = SOURCES.len() - 1;
        let mut sh = Shared {
            bank,
            rows: LIMIT,
            ..Default::default()
        };
        // One nonzero component per key makes every expected score exact.
        let mut keys = vec![0.; LIMIT * 128];
        for (i, k) in keys.as_chunks_mut::<128>().0.iter_mut().enumerate() {
            k[0] = i as f32;
        }
        g.banks[bank].keys.put(&keys);
        g.banks[bank]
            .kv
            .put_at((RAW_ROWS + LIMIT - 1) * 512 * 4, &[1f32; 512]);
        let mut w = [0.; 32];
        w[0] = 1.;
        let q = [1.; 4096];
        g.rank(&q, &sh, &w, &[]);
        let full = g.y.get(LIMIT);
        assert_eq!(full.len(), LIMIT);
        assert!(full.iter().enumerate().all(|(i, v)| *v == i as f32));
        for visible in [
            CANDIDATE_KEYS - 1,
            CANDIDATE_KEYS + 1,
            131071,
            LIMIT - 1,
            LIMIT,
        ] {
            sh.candidates.clear();
            candidate_blocks(&full[..visible], &mut sh.candidates);
            let mask = g.rank(&q, &sh, &w, &sh.candidates);
            let sparse = g.y.get(CANDIDATE_KEYS);
            let picked = g.top_keys(1, CANDIDATE_KEYS, visible - 1, 1, mask);
            assert_eq!(
                picked,
                (visible as u32 - 512..visible as u32).collect::<Vec<_>>()
            );
            assert_eq!(
                select_keys(&sparse, visible, &sh.candidates),
                (visible - 512..visible).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn decoder_dependencies() {
        for pos in [0, 1, 513, 5120, 13 * CHUNK, LIMIT - FULL_TAIL - 1] {
            let floor = pos + FULL_TAIL;
            let mut first = pos;
            for layer in LAST_SOURCE..TARGET_LAYERS {
                let begin = decoder_start(layer, floor);
                if layer == LAST_SOURCE {
                    assert_eq!(begin, 0);
                }
                let cut = pos + begin.saturating_sub(pos) / CHUNK * CHUNK;
                first = first.max(cut);
                if layer >= 37 {
                    assert!(first + WINDOW <= floor);
                }
                first += WINDOW - 1;
            }
            assert!(first <= floor);
        }
        assert_eq!(decoder_start(39, 127), 0);
        assert_eq!(decoder_start(39, 128), 0);
        assert_eq!(decoder_start(39, 129), 1);
    }

    #[test]
    fn prefix_boundaries() {
        for start in [0, 1, 2, CHUNK - 1, 8193] {
            for remaining in [
                0,
                1,
                FULL_TAIL,
                FULL_TAIL + 1,
                2 * CHUNK + FULL_TAIL,
                2 * CHUNK + FULL_TAIL + 1,
                8192,
                16819,
                LIMIT - start,
            ] {
                let len = start + remaining;
                let stop = prefix_stop(start, len);
                let mut pos = start;
                loop {
                    let end = prefix_end(pos, len);
                    if end == pos {
                        assert_eq!(pos, stop);
                        assert!(prompt_pass((pos + CHUNK).min(len), len) == Pass::Full);
                        break;
                    }
                    assert!(end <= pos + PREFIX_TILES * CHUNK);
                    assert!((end - pos).is_multiple_of(CHUNK));
                    while pos < end {
                        pos += CHUNK;
                        assert!(prompt_pass(pos, len) == Pass::Compress);
                    }
                }
            }
        }
        assert_eq!(prefix_end(2, 16819), 6146);
        assert_eq!(prefix_end(12290, 16819), 13314);
        assert_eq!(prefix_end(13314, 16819), 13314);
        assert_eq!(prefix_stop(0, 8192), 5120);
        assert_eq!(prefix_end(0, 8192), 5120);
        assert_eq!(prefix_end(0, 9177), 6144);
    }

    #[test]
    fn prefix_no_orphan() {
        for tiles in 2..=3 * PREFIX_TILES {
            let mut pos = 13;
            let stop = pos + tiles * CHUNK;
            let len = stop + FULL_TAIL + 1;
            let mut groups = 0;
            while pos < stop {
                let end = prefix_end(pos, len);
                assert!((2..=PREFIX_TILES).contains(&((end - pos) / CHUNK)));
                pos = end;
                groups += 1;
            }
            assert_eq!(pos, stop);
            assert_eq!(groups, tiles.div_ceil(PREFIX_TILES));
        }
    }

    #[test]
    fn prefix_controls() {
        for (control, expected) in [
            (None, Prefix::Joined),
            (Some("0"), Prefix::Off),
            (Some("1"), Prefix::Separate),
            (Some("2"), Prefix::Joined),
            (Some("3"), Prefix::Wide),
        ] {
            assert_eq!(Prefix::configured(Quant::Fixed, control), expected);
            assert_eq!(Prefix::configured(Quant::Rans, control), Prefix::Off);
        }
    }

    #[test]
    fn engram_controls() {
        use EngramMode::*;
        for (ahead, pipeline, mode) in [
            (None, None, Pipeline),
            (None, Some("0"), Layer),
            (Some("0"), Some("1"), Inline),
            (Some("0"), None, Inline),
            (Some("1"), Some("0"), Layer),
            (Some("1"), Some("1"), Pipeline),
        ] {
            assert_eq!(EngramMode::configured(Quant::Fixed, ahead, pipeline), mode);
            assert_eq!(EngramMode::configured(Quant::Rans, ahead, pipeline), Inline);
        }
    }

    #[test]
    fn engram_window() {
        for prefix in [Prefix::Off, Prefix::Joined, Prefix::Separate, Prefix::Wide] {
            for tiles in [1, SWEEP_TILES] {
                for len in 1..=MAX_TILES * CHUNK + CHUNK {
                    let pos = 4097;
                    let end = prefix.engram_end(pos, pos + len, tiles);
                    assert!(end <= pos + len);
                    assert!((end - pos) / CHUNK * ENGRAM_LAYERS.len() <= ENGRAM_AHEAD);
                    for at in (pos..end).step_by(CHUNK) {
                        assert_eq!(
                            prefix.step(at, pos + len, tiles),
                            (at + CHUNK, Pass::Compress)
                        );
                    }
                }
            }
        }
        let prefix = Prefix::Joined;
        assert_eq!(prefix.engram_end(0, 18074, SWEEP_TILES), 2 * CHUNK);
        assert_eq!(prefix.engram_end(8192, 18074, SWEEP_TILES), 9216);
        assert_eq!(prefix.engram_end(9216, 18074, SWEEP_TILES), 9216);
    }

    #[test]
    fn wide_tail() {
        for start in [0, 1, CHUNK - 1, 8193] {
            for rows in 1..=MAX_TILES * CHUNK + CHUNK {
                let len = start + rows;
                let step = Prefix::Wide.step(start, len, SWEEP_TILES);
                let cut = prefix_stop(start, len);
                if cut - start >= MIN_JOIN_TILES * CHUNK && rows <= MAX_TILES * CHUNK {
                    assert_eq!(step, (len, Pass::Joined(cut)));
                    assert!((FULL_TAIL + 1..=FULL_TAIL + CHUNK).contains(&(len - cut)));
                    assert_eq!(prompt_pass(cut, len), Pass::Compress);
                    assert_eq!(prompt_pass(cut + CHUNK, len), Pass::Full);
                } else {
                    assert_eq!(step, Prefix::Off.step(start, len, SWEEP_TILES));
                }
                assert_eq!(
                    Prefix::Wide.step(start, len, 1),
                    Prefix::Off.step(start, len, 1)
                );
            }
        }
        assert_eq!(
            Prefix::Wide.step(0, 16819, SWEEP_TILES),
            (16819, Pass::Joined(13312))
        );
        assert_eq!(
            Prefix::Wide.step(0, 16384, SWEEP_TILES),
            (16384, Pass::Joined(13312))
        );
    }

    #[test]
    fn joined_tiles() {
        for pos in [0, 1, CHUNK - 1, 8193] {
            for len in pos + 1..=pos + (MAX_TILES + 1) * CHUNK {
                let (end, pass) = Prefix::Joined.step(pos, len, SWEEP_TILES);
                if let Pass::Joined(cut) = pass {
                    assert_eq!(
                        (cut, Pass::Compress),
                        Prefix::Separate.step(pos, len, SWEEP_TILES)
                    );
                    assert!((MIN_JOIN_TILES..=PREFIX_TILES).contains(&((cut - pos) / CHUNK)));
                    assert_eq!(cut, prefix_stop(pos, len));
                    assert_eq!(end, len);
                    assert_eq!(prefill_end(cut, len, SWEEP_TILES), len);
                    assert!(end - pos <= MAX_TILES * CHUNK);
                } else {
                    assert_eq!((end, pass), Prefix::Off.step(pos, len, SWEEP_TILES));
                }
                assert_eq!(
                    Prefix::Joined.step(pos, len, 1),
                    Prefix::Off.step(pos, len, 1)
                );
            }
        }
        assert_eq!(
            Prefix::Joined.step(0, 8192, SWEEP_TILES),
            (8192, Pass::Joined(5120))
        );
        assert_eq!(
            Prefix::Joined.step(0, 9177, SWEEP_TILES),
            (9177, Pass::Joined(6144))
        );
        assert_eq!(
            Prefix::Joined.step(0, 9217, SWEEP_TILES),
            (CHUNK, Pass::Compress)
        );
        assert_eq!(
            Prefix::Off.step(0, 9177, SWEEP_TILES),
            (CHUNK, Pass::Compress)
        );
    }

    #[test]
    fn sweep_tail() {
        for len in [1, 1023, 1024, 2049, 3072, 3073, 8192, LIMIT] {
            for mut pos in [0, len / 3] {
                while pos < len {
                    let end = prefill_end(pos, len, SWEEP_TILES);
                    assert!(end > pos && end <= len && end <= pos + SWEEP_TILES * CHUNK);
                    if end - pos > CHUNK {
                        assert_eq!(end, len);
                        assert!(prompt_pass(pos + CHUNK, len) == Pass::Full);
                    }
                    pos = end;
                }
            }
        }
    }

    #[test]
    fn prompt_frontier() {
        assert_eq!(FULL_TAIL, 2668);
        let end = CHUNK + 13;
        assert_eq!(prompt_pass(end, end + FULL_TAIL), Pass::Full);
        assert_eq!(prompt_pass(end, end + FULL_TAIL + 1), Pass::Compress);
        assert_eq!(prompt_pass(5120, 8192), Pass::Compress);
        assert_eq!(prompt_pass(6144, 8192), Pass::Full);
        assert_eq!(prompt_pass(8192, 8192), Pass::Full);
        let floor = 5120 + FULL_TAIL;
        let history = vec![1; 8194];
        assert_eq!(reusable(&history, &history[..8192], floor), 8191);
        assert_eq!(reusable(&history, &history[..floor], floor), 0);
        assert_eq!(reusable(&history, &history[..floor + 1], floor), floor);
        let mut edited = history.clone();
        edited[5121] = 2;
        assert_eq!(reusable(&history, &edited, floor), 0);
        assert_eq!(reusable(&history, &edited, 0), 5121);
    }
    #[test]
    fn late_raw_window() {
        let mut state = State::default();
        state.skip_to(5120);
        state.kv.resize(10 * 512, 0.);
        state.rewind(5127, 0);
        assert_eq!(state.kv.len(), 7 * 512);
        state.rewind(0, 0);
        assert_eq!(state.base, 0);
        assert!(state.kv.is_empty());
    }
    #[test]
    fn rejected_pair_boundaries() {
        for ratio in [0, 1, 2] {
            for pos in 4..=10 {
                let mut state = State {
                    kv: vec![0.; 12 * 512],
                    base: 0,
                    complete: 12usize.checked_div(ratio).unwrap_or(0),
                    pairs: vec![0.; 6 * 1024 * usize::from(ratio == 2)],
                };
                state.rewind(pos, ratio);
                assert_eq!(state.kv.len(), pos * 512);
                if let Some(complete) = pos.checked_div(ratio) {
                    assert_eq!(state.complete, complete);
                }
                if ratio == 2 {
                    assert_eq!(state.pairs.len(), pos.div_ceil(2) * 1024);
                }
            }
        }
    }
    #[test]
    fn rotary_chunk_positions() {
        for ratio in [1, 0] {
            let original: Row = (0..4096).map(|i| (i as f32).sin()).collect();
            let mut q = original.clone();
            rotate_rows(&mut q, 512, 2, 8191, 1, ratio, Rotation::Forward);
            let mut split = original.clone();
            for (j, row) in split.as_chunks_mut::<1024>().0.iter_mut().enumerate() {
                rotate_rows(row, 512, 2, 8191 + j, 1, ratio, Rotation::Forward)
            }
            assert_eq!(split, q);
            rotate_rows(&mut q, 512, 2, 8191, 1, ratio, Rotation::Inverse);
            assert!(q.iter().zip(original).all(|(a, b)| (a - b).abs() < 1e-6));
        }
    }
    #[test]
    fn sampler_modes() {
        let x = [-2., -1., 3., 2.9];
        assert_eq!(Sampler::greedy().sample(&x), 2);
        let config = json!({"temperature":1.0,"top_p":0.95,"seed":42});
        let mut a = Sampler::from_request(&config).unwrap();
        let mut b = Sampler::from_request(&config).unwrap();
        let seq: Vec<_> = (0..64).map(|_| a.sample(&x)).collect();
        assert!(seq.contains(&2) && seq.contains(&3));
        assert!(seq.iter().all(|&v| v == b.sample(&x) && v >= 2));
        assert!(Sampler::from_request(&json!({"temperature":-1})).is_err());
        assert!(Sampler::from_request(&json!({"top_p":0})).is_err());
    }
    #[test]
    fn identity_mix() {
        let h: Row = (0..HC * 2).map(|i| i as f32).collect();
        let y = Mix::split(&h, &identity(2));
        assert_eq!(&y[..H], &h[..H]);
        assert_eq!(&y[H..], &h[HC..HC + H]);
    }
    #[test]
    #[ignore = "requires STC_ROOT and exclusive N1X GPU"]
    fn unpack_parity() -> Result<()> {
        let root = std::env::var("STC_ROOT")?;
        let shard = Shard::open(Path::new(&root), 3, "layers.0.".into(), Quant::Rans);
        let gpu = Gpu::new(Quant::Rans);
        // Cross a 128-thread grid boundary and exercise both packing paths.
        const N: usize = 1025;
        for (name, width) in [("ffn.experts.0.w1", 57), ("attn.wq_a", 95)] {
            let bytes = &shard.data(&format!("{name}.rans_slots"))[..N * width];
            let scales = &shard.data(&format!("{name}.rans_scale"))[..N * 2];
            let fp32: Row = scales
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&pair| f16::from_le_bytes(pair).to_f32())
                .collect();
            let mut reference = vec![0.; N * 256];
            let (a, b, y) = (Dev::from(bytes), Dev::from(scales), Dev::new(N * 256 * 4));
            unsafe {
                ck(stc_rows(
                    N,
                    width,
                    bytes.as_ptr(),
                    fp32.as_ptr(),
                    std::ptr::null(),
                    reference.as_mut_ptr(),
                ));
                ck(unpack(a.0, b.0, width as i32, N as i32, y.0, gpu.bad.0));
            }
            gpu.check();
            for (actual, expected) in y.get(N * 256).into_iter().zip(reference) {
                assert!(
                    (actual - expected).abs() <= 1e-6 + 1e-5 * expected.abs(),
                    "{name}: {actual} vs {expected}"
                );
            }
        }
        Ok(())
    }
    #[test]
    fn last_selector_consumers() {
        let mut ratios = vec![0; 43];
        ratios[2..20].fill(2);
        ratios[20..40].fill(1);
        let mut cfg = json!({"compress_ratios":ratios,"num_hidden_layers":40,"num_nextn_predict_layers":3,"sliding_window":128,"kv_source_layer_ids":[2,8,14,20],"candidate_source_layer_id":20,"candidate_topk_blocks":2048,"candidate_block_size":8,"index_topk":512,"max_position_embeddings":1048576});
        check_attention(&cfg).unwrap();
        cfg["compress_ratios"][37] = json!(0);
        assert!(check_attention(&cfg).is_err());
    }
}
