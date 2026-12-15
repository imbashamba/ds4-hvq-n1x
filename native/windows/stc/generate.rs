const EOS: u32 = 1;
const LIMIT: usize = 16384;
struct Answer {
    cached: usize,
    tokens: Vec<u32>,
    finished: bool,
    accepted: usize,
    proposed: usize,
}

fn matches_prefix(proposal: &[u32], verified: &[u32]) -> usize {
    proposal
        .iter()
        .zip(verified)
        .take_while(|(a, b)| a == b && **a != EOS)
        .count()
}
impl Model {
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
    fn propose(&mut self, pos: usize, token: u32, depth: usize) -> Vec<u32> {
        if depth == 0 {
            return vec![];
        }
        let mut h = self.embed(&[token, 128799, 128799, 128799, 128799]);
        let mut pre = identity(5);
        let mut sh = Shared::default();
        for l in &mut self.draft {
            l.step(&self.g, &mut self.pool, &mut h, &mut pre, &mut sh, pos);
        }
        let last = &self.draft[2];
        let mut x = Mix::split(&h, &pre);
        normalize(&mut x, &last.v["norm.weight"]);
        let mut logits = self.g.run(&self.head, &x[..depth * H], 1);
        let mut prev = token;
        let mut result = vec![];
        for row in logits.chunks_exact_mut(VOCAB) {
            let j = prev as usize * 256;
            let embed = &last.v["markov_head.embed.weight"][j..j + 256];
            let b = self.g.run(&last.w["markov_head.head"], embed, 1);
            for (a, v) in row.iter_mut().zip(b) {
                *a += v
            }
            prev = best(row);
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
        mut emit: impl FnMut(&str) -> bool,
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
            tokens: vec![],
            finished: false,
            accepted: 0,
            proposed: 0,
        };
        let started = Instant::now();
        let (miss, read, wait) = (self.pool.miss, self.pool.read, self.pool.wait);
        let mut pos = cached;
        let mut pending = 0;
        for end in (cached + CHUNK..prompt.len())
            .step_by(CHUNK)
            .chain([prompt.len()])
        {
            let (tokens, taps) = self.target(
                &prompt[..end],
                pos,
                usize::from(end == prompt.len()),
                if skip {
                    prompt_pass(end, prompt.len())
                } else {
                    Pass::Full
                },
                sampler,
            );
            self.inject(&taps, pos);
            if let Some(&t) = tokens.first() {
                pending = t
            }
            pos = end;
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
        let decode = Instant::now();
        let mut ids = prompt.to_vec();
        let mut sent = String::new();
        loop {
            if pending == EOS {
                a.finished = true;
                break;
            }
            a.tokens.push(pending);
            let text = self.inputs.tok.decode(&a.tokens, true).unwrap();
            if !text.ends_with('�') && text.starts_with(&sent) && text.len() > sent.len() {
                if !emit(&text[sent.len()..]) {
                    break;
                }
                sent = text;
            }
            if a.tokens.len() >= max {
                break;
            }
            let width = depth.min(max - a.tokens.len() - 1);
            let guesses = self.propose(pos, pending, width);
            ids.push(pending);
            ids.extend_from_slice(&guesses);
            // Sample every verification row with the request sampler. On a mismatch,
            // discard the remaining draws but never rewind the RNG.
            let (target, taps) = self.target(&ids, pos, 1 + guesses.len(), Pass::Full, sampler);
            let keep = matches_prefix(&guesses, &target);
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
            pending = target[keep];
        }
        let text = self.inputs.tok.decode(&a.tokens, true).unwrap();
        if let Some(s) = text.strip_prefix(&sent) {
            if !s.is_empty() {
                emit(s);
            }
        }
        self.history = ids;
        if let Some(w) = &mut self.pool.work {
            eprintln!("decode {:?}", std::mem::take(w));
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
    fn accepted_frontier() {
        assert_eq!(matches_prefix(&[3, 4, 5], &[3, 9, 5, 6]), 1);
        assert_eq!(matches_prefix(&[3, 4, 5], &[3, 4, 5, 6]), 3);
        assert_eq!(matches_prefix(&[EOS], &[EOS, 4]), 0);
        assert_eq!(matches_prefix(&[], &[2]), 0);
    }
}
