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
