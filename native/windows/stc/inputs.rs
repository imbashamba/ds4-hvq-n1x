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

const SYSTEM_ROLE: u32 = 128799;
const USER_ROLE: u32 = 128803;
const ASSISTANT_ROLE: u32 = 128804;
// The template uses this token to reject image placeholders in text.
const IMAGE_TOKEN_ID: u32 = 129264;

// Only the pinned template and validated replay may introduce tags.
// Choose a different separator if the request already uses this one.
const TAG: char = '\u{e000}';
const DSML_TOKEN: &str = "｜DSML｜";
fn prompt_tag(messages: &Value, tools: &[Value]) -> Result<char> {
    let request = serde_json::to_string(&(messages, tools))?;
    if !request.contains(TAG) {
        return Ok(TAG);
    }
    let used: BTreeSet<_> = request.chars().filter(|&c| c >= TAG).collect();
    (TAG..=char::MAX)
        .find(|c| !used.contains(c))
        .ok_or_else(|| anyhow::anyhow!("no available prompt separator"))
}

// Match encoding.py to_json for object and array separators. The default
// Jinja filter produces compact JSON with HTML escapes even in plain text.
struct PromptJson;
impl serde_json::ser::Formatter for PromptJson {
    fn begin_array_value<W: std::io::Write + ?Sized>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            w.write_all(b", ")
        }
    }

    fn begin_object_key<W: std::io::Write + ?Sized>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        self.begin_array_value(w, first)
    }

    fn begin_object_value<W: std::io::Write + ?Sized>(&mut self, w: &mut W) -> std::io::Result<()> {
        w.write_all(b": ")
    }
}

fn prompt_json(value: minijinja::Value) -> Result<String, minijinja::Error> {
    let mut serializer = serde_json::Serializer::with_formatter(Vec::new(), PromptJson);
    serde::Serialize::serialize(&value, &mut serializer).map_err(|e| {
        minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
    })?;
    Ok(String::from_utf8(serializer.into_inner()).unwrap())
}

struct Inputs {
    tok: Tokenizer,
    literal: Tokenizer,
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
        let mut template = String::from_utf8(read(
            "chat_template.jinja",
            "fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910",
        )?)?;
        let bytes = read(
            "tokenizer.json",
            "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
        )?;
        let tok = Tokenizer::from_bytes(&bytes).map_err(anyhow::Error::from_boxed)?;
        // Official 1214 encoding.py:143-187. Literal spans have no added
        // tokens, including when someone pastes a transcript or tool output.
        let mut data: Value = serde_json::from_slice(&bytes)?;
        for added in data["added_tokens"].as_array().unwrap() {
            let token = added["content"].as_str().unwrap();
            if template.contains(token) && added["id"] != IMAGE_TOKEN_ID {
                template = template.replace(token, &format!("{TAG}{token}{TAG}"));
            }
        }
        data["added_tokens"] = json!([]);
        data["truncation"] = Value::Null;
        data["padding"] = Value::Null;
        let literal =
            Tokenizer::from_bytes(serde_json::to_vec(&data)?).map_err(anyhow::Error::from_boxed)?;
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
            literal,
            template,
            lookup: lookup.into(),
        })
    }
    fn literal_ids(&self, span: &str, ids: &mut Vec<u32>) -> Result<()> {
        if !span.is_empty() {
            let encoded = self
                .literal
                .encode(span, false)
                .map_err(anyhow::Error::from_boxed)?;
            ids.extend_from_slice(encoded.get_ids());
        }
        Ok(())
    }

    // encoding.py:110-127 permits these eight markers in assistant text.
    fn assistant_ids(&self, span: &str, ids: &mut Vec<u32>) -> Result<()> {
        const GROUNDING: [&str; 8] = [
            "<｜polygon｜>",
            "<｜/polygon｜>",
            "<｜point｜>",
            "<｜/point｜>",
            "<｜box｜>",
            "<｜/box｜>",
            "<｜ref｜>",
            "<｜/ref｜>",
        ];
        let mut start = 0;
        for (idx, _) in span.match_indices("<｜") {
            if let Some(token) = GROUNDING.iter().find(|&&t| span[idx..].starts_with(t)) {
                self.literal_ids(&span[start..idx], ids)?;
                ids.push(self.tok.token_to_id(token).unwrap());
                start = idx + token.len();
            }
        }
        self.literal_ids(&span[start..], ids)
    }
    fn render(&self, messages: &Value) -> Result<Vec<u32>> {
        // Keep benchmarks and parity fixtures on their original direct-answer prompts.
        self.render_chat(messages, Effort::Off)
    }
    fn render_chat(&self, messages: &Value, effort: Effort) -> Result<Vec<u32>> {
        self.render_turns(messages, effort, &[])
    }
    fn render_turns(&self, messages: &Value, effort: Effort, tools: &[Value]) -> Result<Vec<u32>> {
        self.render_tagged(messages, effort, tools, prompt_tag(messages, tools)?)
    }
    fn render_tagged(
        &self,
        messages: &Value,
        effort: Effort,
        tools: &[Value],
        tag: char,
    ) -> Result<Vec<u32>> {
        let mut env = minijinja::Environment::new();
        env.set_trim_blocks(true);
        env.add_filter("tojson", prompt_json);
        env.add_function(
            "raise_exception",
            |message: String| -> Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    message,
                ))
            },
        );
        env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        let template;
        let source = if tag == TAG {
            &self.template
        } else {
            template = self.template.replace(TAG, &tag.to_string());
            &template
        };
        let text = env.render_str(
            source,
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
        let mut ids = Vec::new();
        let mut assistant = false;
        for (i, span) in text.split(tag).enumerate() {
            if i % 2 == 1 {
                let id = self
                    .tok
                    .token_to_id(span)
                    .ok_or_else(|| anyhow::anyhow!("unknown template control"))?;
                match id {
                    ASSISTANT_ROLE => assistant = true,
                    EOS | SYSTEM_ROLE | USER_ROLE => assistant = false,
                    _ => {}
                }
                ids.push(id);
            } else if assistant {
                self.assistant_ids(span, &mut ids)?;
            } else {
                self.literal_ids(span, &mut ids)?;
            }
        }
        ensure!(
            ids.ends_with(&[ASSISTANT_ROLE, turn]),
            "unexpected assistant turn"
        );
        Ok(ids)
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
