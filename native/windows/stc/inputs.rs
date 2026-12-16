use anyhow::{ensure, Result};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use tokenizers::{
    normalizers::{StripAccents, NFD, NFKC},
    NormalizedString, Normalizer, Tokenizer,
};
// The 1214 template writes the requested effort into the system turn.
const THINK_OPEN: u32 = 128821;
const THINK_CLOSE: u32 = 128822;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Effort {
    Off,
    Budget(u8),
}
impl Effort {
    const HIGH: Self = Self::Budget(75);

    fn parse(value: &Value) -> Result<Self> {
        // Match the pinned 1214 chat_template.jinja, lines 26-33.
        match value.as_str() {
            Some("none") => Ok(Self::Off),
            Some("minimal" | "low") => Ok(Self::Budget(50)),
            Some("medium" | "high" | "xhigh") => Ok(Self::HIGH),
            Some("max") => Ok(Self::Budget(100)),
            _ => match value.as_u64() {
                Some(n @ 1..=100) => Ok(Self::Budget(n as u8)),
                _ => anyhow::bail!("reasoning_effort must be none, minimal, low, medium, high, xhigh, max or an integer from 1 to 100"),
            },
        }
    }

    fn value(self) -> Value {
        match self {
            Self::Off => json!("none"),
            Self::Budget(n) => json!(n),
        }
    }
}

struct Inputs {
    tok: Tokenizer,
    template: String,
    lookup: Arc<[u64]>,
}
impl Inputs {
    fn load(root: &Path) -> Result<Self> {
        let read = |k: &str, digest: &str| -> Result<Vec<u8>> {
            let b = std::fs::read(root.join("base").join(k))?;
            ensure!(
                format!("{:x}", Sha256::digest(&b)) == digest,
                "expected official 1214 {k}"
            );
            Ok(b)
        };
        let config = read(
            "config.json",
            "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
        )?;
        let config: Value = serde_json::from_slice(&config)?;
        check_attention(&config["text_config"])?;
        let template = String::from_utf8(read(
            "chat_template.jinja",
            "fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910",
        )?)?;
        let tok = Tokenizer::from_bytes(read(
            "tokenizer.json",
            "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
        )?)
        .map_err(anyhow::Error::from_boxed)?;
        let mut lookup = vec![];
        let mut dict = HashMap::new();
        let mut digest = Sha256::new();
        for i in 0..VOCAB as u32 {
            let text = tok.decode(&[i], false).map_err(anyhow::Error::from_boxed)?;
            let key = if text.contains('�') {
                tok.id_to_token(i).unwrap()
            } else {
                let mut s = NormalizedString::from(text.as_str());
                for f in [&NFKC as &dyn Normalizer, &NFD, &StripAccents] {
                    f.normalize(&mut s).map_err(anyhow::Error::from_boxed)?;
                }
                s.lowercase();
                let mut key = String::new();
                for c in s.get().chars() {
                    if matches!(c, ' ' | '\t' | '\r' | '\n') {
                        if !key.ends_with(' ') {
                            key.push(' ')
                        }
                    } else {
                        key.push(c)
                    }
                }
                if key == " " {
                    key
                } else if key.trim().is_empty() {
                    text
                } else {
                    key.trim().to_owned()
                }
            };
            let next = dict.len() as u32;
            let val = *dict.entry(key).or_insert(next);
            digest.update(val.to_le_bytes());
            lookup.push(val as u64);
        }
        ensure!(
            format!("{:x}", digest.finalize())
                == "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481",
            "unexpected Engram token map: {}",
            dict.len()
        );
        Ok(Self {
            tok,
            template,
            lookup: lookup.into(),
        })
    }
    fn render(&self, messages: &Value) -> Result<Vec<u32>> {
        // Keep benchmarks and parity fixtures on their original direct-answer prompts.
        self.render_chat(messages, Effort::Off)
    }
    fn render_chat(&self, messages: &Value, effort: Effort) -> Result<Vec<u32>> {
        self.render_turns(messages, effort, &[])
    }
    fn render_turns(&self, messages: &Value, effort: Effort, tools: &[Value]) -> Result<Vec<u32>> {
        let mut env = minijinja::Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        let text = env.render_str(
            &self.template,
            minijinja::context! {
                messages => messages,
                tools => tools,
                bos_token => self.tok.id_to_token(0),
                eos_token => self.tok.id_to_token(1),
                reasoning_effort => effort.value(),
                add_generation_prompt => true
            },
        )?;
        let turn = if effort == Effort::Off {
            THINK_CLOSE
        } else {
            THINK_OPEN
        };
        let result = self
            .tok
            .encode(text, false)
            .map_err(anyhow::Error::from_boxed)?;
        ensure!(
            result.get_ids().ends_with(&[128804, turn]),
            "unexpected assistant turn"
        );
        Ok(result.get_ids().to_vec())
    }
}
fn check_attention(cfg: &Value) -> Result<()> {
    let ratios = cfg["compress_ratios"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("missing compression ratios"))?;
    ensure!(
        cfg["num_hidden_layers"] == TARGET_LAYERS
            && cfg["num_nextn_predict_layers"] == 3
            && ratios.len() == TARGET_LAYERS + 3,
        "unexpected 1214 layer counts"
    );
    ensure!(
        cfg["kv_source_layer_ids"] == json!(SOURCES) && cfg["sliding_window"] == WINDOW,
        "unexpected 1214 KV layout"
    );
    ensure!(
        cfg["candidate_source_layer_id"] == LAST_SOURCE
            && cfg["candidate_topk_blocks"] == CANDIDATE_BLOCKS
            && cfg["candidate_block_size"] == KEYS_PER_BLOCK
            && cfg["index_topk"] == INDEX_TOP
            && cfg["max_position_embeddings"]
                .as_u64()
                .is_some_and(|n| n >= LIMIT as u64),
        "unexpected 1214 index layout"
    );
    for (id, value) in ratios.iter().enumerate() {
        ensure!(*value == ratio(id), "wrong compression ratio at layer {id}");
    }
    Ok(())
}
const ENGRAM_HISTORY: usize = 3;
const ENGRAM_LAYERS: [usize; 2] = [1, 14];
const ENGRAM_HEADS: usize = ENGRAM_HISTORY * 8;
const ENGRAM_WIDTH: usize = ENGRAM_HEADS * 256;

struct Engram {
    table: Arc<EngramTable>,
    proj: Matrix,
    qk: Row,
}
// Workers share immutable CPU data. The CUDA owner keeps the projection.
struct EngramTable {
    shard: Shard,
    primes: Vec<usize>,
    mult: [u64; ENGRAM_HISTORY + 1],
}
impl Engram {
    fn load(root: &Path, i: usize) -> Self {
        let which = ENGRAM_LAYERS.iter().position(|&l| l == i).unwrap();
        let shard = Shard::open(
            root,
            47 + which,
            format!("layers.{i}.engram."),
            Quant::Fixed,
        );
        let mut qk = shard.plain("q_weight");
        for (x, k) in qk.iter_mut().zip(shard.plain("k_weight")) {
            *x *= k;
        }
        let proj = shard.fp8("wkv", 25600, ENGRAM_WIDTH);
        let primes = (16000001usize..)
            .filter(|&n| (2..=n.isqrt()).all(|d| n % d != 0))
            .skip(which * ENGRAM_HEADS)
            .take(ENGRAM_HEADS)
            .collect();
        // Official Engram multipliers for these two layers, verified against inference/engram.py.
        let mult = [
            [
                76632096046245,
                4839876093313,
                35959672319349,
                73987337458391,
            ],
            [
                67716810739261,
                51510806800915,
                30921347202721,
                82619226485591,
            ],
        ][which];
        Self {
            table: Arc::new(EngramTable {
                shard,
                primes,
                mult,
            }),
            proj,
            qk,
        }
    }
}
impl EngramTable {
    fn gather(&self, ids: &[u32], lookup: &[u64], n: usize) -> Row {
        let mut values = vec![0.; ENGRAM_WIDTH * n];
        let data = self.shard.data("embed.stc2_m");
        let sc = self.shard.data("embed.stc2_scale");
        let state = self.shard.data("embed.stc2_s0");
        for (row, pos) in (ids.len() - n..ids.len()).enumerate() {
            let mut hash = 0u64;
            let mut offset = 0;
            for j in 0..=ENGRAM_HISTORY {
                let id = pos.checked_sub(j).map_or(2, |t| ids[t]);
                hash ^= lookup[id as usize] * self.mult[j];
                if j == 0 {
                    continue;
                }
                for a in 0..8 {
                    let head = (j - 1) * 8 + a;
                    let p = self.primes[head];
                    let k = offset + hash as usize % p;
                    offset += p;
                    let scale =
                        |i: usize| f16::from_le_bytes(sc[i..i + 2].try_into().unwrap()).to_f32();
                    let scales = [scale(k * 4), scale(k * 4 + 2)];
                    unsafe {
                        ck(stc_rows(
                            2,
                            32,
                            data[k * 64..k * 64 + 64].as_ptr(),
                            scales.as_ptr(),
                            state[k * 2..k * 2 + 2].as_ptr(),
                            values[row * ENGRAM_WIDTH + head * 256..].as_mut_ptr(),
                        ))
                    }
                }
            }
        }
        values
    }
}

// Each worker owns one tile, at most 24 MiB. Consume in token order
// even when the OS services mapped-page faults out of order.
const ENGRAM_AHEAD: usize = 4;
type EngramQueues = [EngramAhead; ENGRAM_LAYERS.len()];
#[derive(Default)]
struct EngramAhead {
    jobs: std::collections::VecDeque<std::thread::JoinHandle<(usize, Row, u64)>>,
}
impl EngramAhead {
    fn fill(&mut self, eg: &Engram, ids: &[u32], lookup: &Arc<[u64]>, start: usize) {
        for tile in self.jobs.len()..ENGRAM_AHEAD {
            let pos = start + tile * CHUNK;
            if pos >= ids.len() {
                break;
            }
            let end = (pos + CHUNK).min(ids.len());
            // The longest n-gram needs three prior IDs, including those
            // before a cached prefix. Never copy the entire conversation.
            let history = ids[pos.saturating_sub(ENGRAM_HISTORY)..end].to_vec();
            let lookup = Arc::clone(lookup);
            let table = Arc::clone(&eg.table);
            let task = std::thread::Builder::new().spawn(move || {
                let t = Instant::now();
                let values = table.gather(&history, &lookup, end - pos);
                (end, values, t.elapsed().as_micros() as u64)
            });
            // Fall back to synchronous lookup if workers are unavailable.
            let Ok(job) = task else { break };
            self.jobs.push_back(job);
        }
    }
}
impl Drop for EngramAhead {
    fn drop(&mut self) {
        // No mapped reads may outlive a failed or cancelled pass.
        for job in self.jobs.drain(..) {
            let _ = job.join();
        }
    }
}

impl Engram {
    fn apply(
        &self,
        gpu: &Gpu,
        ids: &[u32],
        lookup: &[u64],
        hidden: &mut [f32],
        mut work: Option<&mut Work>,
        pending: &mut EngramAhead,
    ) {
        let start = work.as_ref().map(|_| Instant::now());
        let n = hidden.len() / HC;
        let values = if let Some(job) = pending.jobs.pop_front() {
            let (end, values, elapsed) = job.join().unwrap();
            assert_eq!((end, values.len()), (ids.len(), ENGRAM_WIDTH * n));
            if let Some(w) = work.as_deref_mut() {
                w.engram_worker_us += elapsed;
            }
            values
        } else {
            self.table.gather(ids, lookup, n)
        };
        let mix = work.as_deref_mut().zip(start).map(|(w, t)| {
            let now = Instant::now();
            w.engram_lookup_us += (now - t).as_micros() as u64;
            now
        });
        let kv = gpu.run(&self.proj, &values, 1);
        for (x, v) in hidden.chunks_exact_mut(4 * H).zip(kv.chunks_exact(5 * H)) {
            for (i, h) in x.chunks_exact_mut(H).enumerate() {
                let k = &v[i * H..(i + 1) * H];
                let dot = h
                    .iter()
                    .zip(k)
                    .zip(&self.qk[i * H..])
                    .map(|((&x, &w), a)| x * w * a)
                    .sum::<f32>()
                    * rms(h)
                    * rms(k)
                    / (H as f32).sqrt();
                let gate = sig(dot.abs().max(1e-6).sqrt().copysign(dot));
                for (a, &b) in h.iter_mut().zip(&v[4 * H..]) {
                    *a += gate * b
                }
            }
        }
        if let (Some(w), Some(t)) = (work, mix) {
            w.engram_mix_us += t.elapsed().as_micros() as u64;
        }
    }
}
