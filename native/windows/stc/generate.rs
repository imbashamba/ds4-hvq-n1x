const EOS: u32 = 1;
const LIMIT: usize = 262_144;
fn reply_budget(ctx: usize, prompt: usize, requested: Option<usize>) -> Result<usize> {
    let available = ctx.saturating_sub(prompt);
    let max = requested.unwrap_or(available);
    ensure!(
        (1..=available).contains(&max),
        "prompt plus output exceeds context or invalid token limit"
    );
    Ok(max)
}
struct Answer {
    cached: usize,
    reasoning_tokens: usize,
    tokens: Vec<u32>,
    finished: bool,
    accepted: usize,
    proposed: usize,
}

enum Delta<'a> {
    Reasoning(&'a str),
    Content(&'a str),
}

// A DSpark block can straddle </think>. Split committed IDs before decoding
// and keep incomplete UTF-8 across blocks, including the last accepted draft.
struct TextOutput {
    thinking: bool,
    pending: Vec<u32>,
    reasoning_tokens: usize,
}

impl TextOutput {
    fn new(prompt: &[u32]) -> Self {
        Self {
            thinking: prompt.last() == Some(&THINK_OPEN),
            pending: Vec::new(),
            reasoning_tokens: 0,
        }
    }

    fn push(
        &mut self,
        tok: &Tokenizer,
        ids: &[u32],
        emit: &mut impl FnMut(Delta<'_>) -> bool,
    ) -> bool {
        let mut rest = ids;
        if self.thinking {
            let end = ids.iter().position(|&id| id == THINK_CLOSE);
            let n = end.unwrap_or(ids.len());
            self.reasoning_tokens += n;
            self.pending.extend_from_slice(&ids[..n]);
            if let Some(i) = end {
                if !self.flush(tok, emit) {
                    return false;
                }
                self.thinking = false;
                rest = &ids[i + 1..];
            } else {
                rest = &[];
            }
        }
        self.pending.extend_from_slice(rest);
        let text = tok.decode(&self.pending, true).unwrap();
        text.ends_with('\u{fffd}') || self.send(&text, emit)
    }

    fn flush(&mut self, tok: &Tokenizer, emit: &mut impl FnMut(Delta<'_>) -> bool) -> bool {
        let text = tok.decode(&self.pending, true).unwrap();
        self.send(&text, emit)
    }

    fn send(&mut self, text: &str, emit: &mut impl FnMut(Delta<'_>) -> bool) -> bool {
        self.pending.clear();
        text.is_empty()
            || emit(if self.thinking {
                Delta::Reasoning(text)
            } else {
                Delta::Content(text)
            })
    }
}

const DRAFT_BLOCK: usize = 5;
const MARKOV_RANK: usize = 256;

// N1X STC2 2.19 warm medians in ms, including the common drafter cost.
// Depth d verifies the pending token and d proposals in one target pass.
const TRIAL_MS: [f32; 3] = [272., 294., 340.];

#[derive(Default)]
struct DraftPolicy {
    read_ms: f32,
    predicted: f32,
    hits: f32,
}

impl DraftPolicy {
    fn pick(&self, confidence: &[f32]) -> usize {
        if confidence.len() < 2
            || confidence.len() > TRIAL_MS.len()
            || confidence.iter().any(|p| !(0.0..=1.0).contains(p))
        {
            return confidence.len();
        }
        // Only the first proposal is observed on every trial. Shrink its
        // measured/predicted ratio toward one on short requests.
        const PRIOR: f32 = 8.;
        let scale = (PRIOR + self.hits) / (PRIOR + self.predicted);
        let (mut survival, mut tokens) = (1., 1.);
        let (mut best, mut rate) = (1, 0.);
        for (i, &p) in confidence.iter().enumerate() {
            survival *= (p * scale).min(1.);
            tokens += survival;
            let cost = TRIAL_MS[i] + (i + 2) as f32 * self.read_ms;
            if tokens / cost > rate {
                best = i + 1;
                rate = tokens / cost;
            }
        }
        best
    }

    fn observe(&mut self, first: f32, keep: usize, rows: usize, read_s: f64) {
        if (0.0..=1.0).contains(&first) {
            self.predicted += first;
            self.hits += usize::from(keep > 0) as f32;
        }
        // Smooth direct SSD time per target row across bursts of misses.
        let sample = 1000. * read_s as f32 / rows as f32;
        self.read_ms += 0.25 * (sample - self.read_ms);
    }
}

fn draft_dot(x: &[f32], w: &[f32]) -> f32 {
    assert_eq!(x.len(), w.len());
    x.iter().zip(w).map(|(a, b)| a * b).sum()
}

// Match only committed context, including the pending target token.
// Search backwards in place so long requests need no auxiliary index.
fn copy_prefix(ids: &[u32], width: usize) -> Option<&[u32]> {
    const MATCH: usize = 8;
    if width == 0 || ids.len() < MATCH + width {
        return None;
    }
    let suffix = &ids[ids.len() - MATCH..];
    let start = ids[..ids.len() - width]
        .windows(MATCH)
        .rposition(|w| w == suffix)?
        + MATCH;
    let candidate = &ids[start..start + width];
    let n = candidate
        .iter()
        .position(|&v| v == EOS)
        .map_or(width, |j| j + 1);
    Some(&candidate[..n])
}

fn matches_prefix(proposal: &[u32], verified: &[u32]) -> usize {
    proposal
        .iter()
        .zip(verified)
        .take_while(|(a, b)| a == b && **a != EOS)
        .count()
}
impl Model {
    fn trim_history(&mut self, pos: usize) {
        const KEEP: usize = 4096;
        if pos < self.layers[0].state.base + 2 * KEEP {
            return;
        }
        let base = (pos - KEEP) & !1;
        for l in self.layers.iter_mut().chain(&mut self.draft) {
            l.state.trim(base);
        }
        #[cfg(test)]
        if let Some(replay) = &mut self.replay {
            for state in &mut replay.state {
                state.trim(base);
            }
        }
        self.reuse_floor = self.reuse_floor.max(base + WINDOW);
    }
    fn inject(&mut self, taps: &[f32], pos: usize) {
        if self.draft.is_empty() || taps.is_empty() {
            return;
        }
        let mut x = self.g.run(&self.draft[0].w["main_proj"], taps, 1);
        normalize(&mut x, &self.draft[0].v["main_norm.weight"]);
        for l in &mut self.draft {
            let kv = l.key(&self.g, &x, pos);
            l.state.rewind(pos, l.ratio);
            l.state.kv.extend(kv);
        }
    }
    // All five positions participate in bidirectional attention even at depth one.
    fn propose(
        &mut self,
        pos: usize,
        token: u32,
        depth: usize,
        confidence: &mut [f32],
    ) -> Vec<u32> {
        if depth == 0 {
            return vec![];
        }
        let mut h = self.embed(&[token, 128799, 128799, 128799, 128799]);
        let mut pre = identity(DRAFT_BLOCK);
        let mut sh = Shared::default();
        for l in &mut self.draft {
            l.step(&self.g, &mut self.pool, &mut h, &mut pre, &mut sh, pos);
        }
        let last = &self.draft[2];
        let mut x = Mix::split(&h, &pre);
        // Official 1214 inference/model.py:1092–1100,1144–1159. The
        // confidence head sees the hidden row *before* vocabulary RMSNorm
        // and the embedding of the preceding token. Keep both dots FP32.
        let head = (!confidence.is_empty())
            .then(|| last.v.get("confidence_head.proj.weight"))
            .flatten()
            .filter(|w| w.len() == H + MARKOV_RANK);
        if let Some(w) = head {
            for (score, row) in confidence.iter_mut().zip(x.chunks_exact(H)) {
                *score = draft_dot(row, &w[..H]);
            }
        }
        normalize(&mut x, &last.v["norm.weight"]);
        let input = &x[..depth * H];
        let logits = if self.g.paths.greedy {
            assert_eq!(self.g.project_rows(&self.head, input, 1), depth * VOCAB);
            None
        } else {
            Some(self.g.run(&self.head, input, 1))
        };
        let mut prev = token;
        let mut result = vec![];
        for i in 0..depth {
            let j = prev as usize * MARKOV_RANK;
            let embed = &last.v["markov_head.embed.weight"][j..j + MARKOV_RANK];
            if let (Some(w), Some(score)) = (head, confidence.get_mut(i)) {
                *score = sig(*score + draft_dot(embed, &w[H..]));
            }
            let w = &last.w["markov_head.head"];
            prev = if let Some(scores) = &logits {
                let mut b = self.g.run(w, embed, 1);
                for (v, a) in b.iter_mut().zip(&scores[i * VOCAB..]) {
                    *v += a;
                }
                let id = best(&b);
                #[cfg(test)]
                if let Some(forecast) = &mut self.pool.forecast {
                    forecast.record(&b, id);
                }
                id
            } else {
                self.g.greedy_ids(i..i + 1, Some((w, embed)))[0]
            };
            result.push(prev);
            if prev == EOS {
                break;
            }
        }
        result
    }
    fn generate(
        &mut self,
        prompt: &[u32],
        max: usize,
        depth: usize,
        sampler: &mut Sampler,
        mut emit: impl FnMut(Delta<'_>) -> bool,
    ) -> Answer {
        // Keep the last input pending so identical prompts get fresh logits.
        let cached = reusable(&self.history, prompt, self.reuse_floor);
        if cached == 0 {
            self.reuse_floor = 0;
        }
        let skip = std::env::var("DS4_STC_PROMPT_SKIP").as_deref() != Ok("0");
        self.history.clear();
        let mut a = Answer {
            cached,
            reasoning_tokens: 0,
            tokens: vec![],
            finished: false,
            accepted: 0,
            proposed: 0,
        };
        let started = Instant::now();
        let (miss, read, wait) = (self.pool.miss, self.pool.read, self.pool.wait);
        let mut pos = cached;
        let mut pending = 0;
        let sweep = self.g.paths.sweep;
        let prefix = self.g.paths.prefix_sweep;
        #[cfg(test)]
        let (sweep, prefix) = (
            sweep && self.replay.is_none(),
            if self.replay.is_none() {
                prefix
            } else {
                Prefix::Off
            },
        );
        let tail_tiles = if sweep { SWEEP_TILES } else { 1 };
        let mut queues = EngramQueues::default();
        let pipeline = skip && self.g.paths.engram_ahead && self.g.paths.engram_pipeline;
        while pos < prompt.len() {
            let (end, pass) = if skip {
                prefix.step(pos, prompt.len(), tail_tiles)
            } else {
                (prefill_end(pos, prompt.len(), tail_tiles), Pass::Full)
            };
            // Earlier passes can hide mapped reads for the next tile.
            // Keep queues request-local so an edit cannot consume stale jobs.
            let window = if pipeline && pass == Pass::Compress && end == pos + CHUNK {
                let stop = prefix.engram_end(pos, prompt.len(), tail_tiles);
                for (queue, index) in queues.iter_mut().zip(ENGRAM_LAYERS) {
                    let eg = self.layers[index].eg.as_ref().unwrap();
                    queue.fill(eg, &prompt[..stop], &self.inputs.lookup, pos);
                }
                Some(&mut queues)
            } else {
                debug_assert!(queues.iter().all(|queue| queue.jobs.is_empty()));
                None
            };
            let (tokens, taps) = self.target_pass(
                &prompt[..end],
                pos,
                usize::from(end == prompt.len()),
                pass,
                sampler,
                window,
            );
            // Joined prefill returns draft taps only for the full tail.
            let tap_start = end - taps.len() / (3 * H);
            for (tile, rows) in taps.chunks(CHUNK * 3 * H).enumerate() {
                let at = tap_start + tile * CHUNK;
                let until = at + rows.len() / (3 * H);
                if self.g.paths.prune && until <= self.reuse_floor.saturating_sub(WINDOW) {
                    for l in &mut self.draft {
                        l.state.skip_to(until);
                    }
                    continue;
                }
                self.inject(rows, at);
            }
            if let Some(&t) = tokens.first() {
                pending = t
            }
            pos = end;
            self.trim_history(pos);
            #[cfg(test)]
            if let Some(log) = &self.pool.audit {
                let path = std::env::var("DS4_STC_AUDIT").unwrap();
                std::fs::write(
                    path,
                    log.iter()
                        .flat_map(|id| id.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            }
            if let Some(w) = &mut self.pool.work {
                eprintln!("prefill {:?}", std::mem::take(w));
            }
            eprintln!(
                "prefill {pos}/{} {:.2}s, {} expert misses, {:.2}s read",
                prompt.len(),
                started.elapsed().as_secs_f64(),
                self.pool.miss - miss,
                self.pool.read - read
            );
        }
        #[cfg(test)]
        if let Some(log) = &mut self.pool.audit {
            log.push(u16::MAX);
        }
        let decode = Instant::now();
        let decode_miss = self.pool.miss;
        let decode_read = self.pool.read;
        let mut ids = prompt.to_vec();
        let mut output = TextOutput::new(prompt);
        let mut sent = 0;
        let adaptive = self.g.paths.adaptive && depth == TRIAL_MS.len();
        let mut policy = DraftPolicy::default();
        let trace_draft = cfg!(test) && std::env::var("DS4_STC_DRAFT_TRACE").as_deref() == Ok("1");
        loop {
            a.finished = pending == EOS;
            if !a.finished {
                a.tokens.push(pending);
            }
            if !output.push(&self.inputs.tok, &a.tokens[sent..], &mut emit) {
                break;
            }
            sent = a.tokens.len();
            if a.finished || a.tokens.len() >= max {
                break;
            }
            let width = depth.min(max - a.tokens.len() - 1);
            let mut confidence = [f32::NAN; DRAFT_BLOCK];
            let started = trace_draft.then(Instant::now);
            ids.push(pending);
            let copied = if self.g.paths.copy_draft {
                copy_prefix(&ids, width)
            } else {
                None
            };
            let mut guesses = if let Some(prefix) = copied {
                prefix.to_vec()
            } else {
                self.propose(
                    pos,
                    pending,
                    width,
                    if trace_draft || adaptive {
                        &mut confidence[..width]
                    } else {
                        &mut []
                    },
                )
            };
            let from_copy = copied.is_some();
            if adaptive && !from_copy {
                guesses.truncate(policy.pick(&confidence[..guesses.len()]));
            }
            let verify = started.map(|_| Instant::now());
            let before = (self.pool.miss, self.pool.read);
            ids.extend_from_slice(&guesses);
            // Sample every verification row with the request sampler. On a mismatch,
            // discard the remaining draws but never rewind the RNG.
            let (target, taps) = self.target(&ids, pos, 1 + guesses.len(), Pass::Full, sampler);
            let keep = matches_prefix(&guesses, &target);
            if from_copy {
                if let Some(work) = &mut self.pool.work {
                    work.copied += guesses.len();
                    work.copy_hits += keep;
                }
            }
            if adaptive && !from_copy && !guesses.is_empty() {
                policy.observe(
                    confidence[0],
                    keep,
                    1 + guesses.len(),
                    self.pool.read - before.1,
                );
            }
            if let (Some(start), Some(t)) = (started, verify) {
                eprintln!(
                    "trial {} {keep} {} {} {} {:.6} {:?}",
                    guesses.len(),
                    (t - start).as_micros(),
                    t.elapsed().as_micros(),
                    self.pool.miss - before.0,
                    self.pool.read - before.1,
                    &confidence[..guesses.len()]
                );
            }
            #[cfg(test)]
            if let Some(forecast) = &mut self.pool.forecast {
                forecast.tally(keep);
            }
            a.proposed += guesses.len();
            a.accepted += keep;
            a.tokens.extend_from_slice(&guesses[..keep]);
            if !taps.is_empty() {
                self.inject(&taps[..(1 + keep) * 3 * H], pos)
            }
            pos += 1 + keep;
            ids.truncate(pos);
            if keep < guesses.len() {
                #[cfg(test)]
                if let Some(replay) = &mut self.replay {
                    for state in &mut replay.state {
                        state.rewind(pos, 0);
                    }
                }
                for l in &mut self.layers {
                    l.state.rewind(pos, l.ratio);
                }
            }
            self.trim_history(pos);
            pending = target[keep];
        }
        output.flush(&self.inputs.tok, &mut emit);
        a.reasoning_tokens = output.reasoning_tokens;
        self.history = ids;
        if let Some(w) = &mut self.pool.work {
            eprintln!("decode {:?}", std::mem::take(w));
            let size = self.pool.quant.bytes() as f64 / GIB as f64;
            eprintln!(
                "expert payload prefill {:.3} GiB, decode {:.3} GiB ({} misses, {:.3}s read)",
                (decode_miss - miss) as f64 * size,
                (self.pool.miss - decode_miss) as f64 * size,
                self.pool.miss - decode_miss,
                self.pool.read - decode_read
            );
        }
        eprintln!(
            "cached {} prompt tokens, {:.3}s total staging",
            a.cached,
            self.pool.wait - wait
        );
        eprintln!("decode {:.3}s, {} tokens, DSpark {}/{} accepted, total misses {}, read {:.3}s, CUDA free {:.2} GiB",decode.elapsed().as_secs_f64(),a.tokens.len(),a.accepted,a.proposed,self.pool.miss-miss,self.pool.read-read,memory().0 as f64/GIB as f64);
        a
    }
}
#[cfg(test)]
mod gates {
    use super::*;
    #[test]
    fn adaptive_depth() {
        let mut policy = DraftPolicy::default();
        assert_eq!(policy.pick(&[]), 0);
        assert_eq!(policy.pick(&[0.]), 1);
        assert_eq!(policy.pick(&[0.1; 3]), 1);
        assert_eq!(policy.pick(&[0.9, 0.8, 0.01]), 2);
        assert_eq!(policy.pick(&[0.8; 3]), 3);
        assert_eq!(policy.pick(&[0.8; 2]), 2);
        assert_eq!(policy.pick(&[0., f32::NAN, 0.]), 3);
        assert_eq!(policy.pick(&[0.5; 3]), 2);
        policy.observe(0.5, 1, 2, 0.8);
        assert_eq!(policy.pick(&[0.5; 3]), 1);
        assert_eq!(policy.pick(&[0.9; 3]), 3);
        for _ in 0..24 {
            policy.observe(0.9, 0, 2, 0.);
        }
        assert_eq!(policy.pick(&[0.9; 3]), 1);
    }
    #[test]
    fn copied_prefix() {
        let prefix = [9, 8, 7, 6, 5, 4, 3, 2];
        let ids = [&prefix[..], &[42, 43, 44], &prefix].concat();
        assert_eq!(copy_prefix(&prefix, 3), None);
        assert_eq!(copy_prefix(&ids, 0), None);
        assert_eq!(copy_prefix(&ids, 1), Some(&[42][..]));
        let guesses = copy_prefix(&ids, 3).unwrap();
        assert_eq!(matches_prefix(guesses, &[42, 43, 4, 5]), 2);
        assert_eq!(matches_prefix(guesses, &[2, 3, 4, 5]), 0);
        let next = [&ids[..], &[45, EOS, 46], &prefix].concat();
        assert_eq!(copy_prefix(&next, 3), Some(&[45, EOS][..]));
    }
    #[test]
    fn accepted_frontier() {
        assert_eq!(matches_prefix(&[3, 4, 5], &[3, 9, 5, 6]), 1);
        assert_eq!(matches_prefix(&[3, 4, 5], &[3, 4, 5, 6]), 3);
        assert_eq!(matches_prefix(&[EOS], &[EOS, 4]), 0);
        assert_eq!(matches_prefix(&[], &[2]), 0);
    }
}
