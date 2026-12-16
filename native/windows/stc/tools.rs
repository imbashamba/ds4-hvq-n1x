// OpenAI function calls use JSON strings. The pinned 1214 template (lines
// 82-165 and 239-260) needs objects and matches tool replies by ID.
fn prepare_turns(messages: &mut Value) -> Result<()> {
    let turns = messages
        .as_array_mut()
        .ok_or_else(|| anyhow::anyhow!("expected messages"))?;
    ensure!((1..=512).contains(&turns.len()), "invalid message count");
    let mut pending = BTreeSet::new();
    for m in turns.iter_mut() {
        let role = m["role"].as_str().unwrap_or_default();
        ensure!(
            m.get("tools").is_none() && m.get("content_blocks").is_none(),
            "use top-level tools and text content"
        );
        if role == "tool" {
            let id = m["tool_call_id"].as_str().unwrap_or_default();
            ensure!(pending.remove(id), "unmatched tool_call_id");
        } else {
            ensure!(pending.is_empty(), "missing tool result");
            ensure!(
                matches!(role, "user" | "assistant" | "system"),
                "unsupported role"
            );
        }
        if m["tool_calls"].is_null() {
            ensure!(m["content"].is_string(), "expected text content");
            continue;
        }
        ensure!(
            role == "assistant" && (m["content"].is_null() || m["content"].is_string()),
            "tool calls must be assistant messages"
        );
        let calls = m["tool_calls"]
            .as_array_mut()
            .ok_or_else(|| anyhow::anyhow!("expected tool_calls array"))?;
        for call in calls {
            let id = call["id"].as_str().unwrap_or_default();
            ensure!(
                !id.is_empty() && pending.insert(id.to_owned()),
                "missing or duplicate tool call ID"
            );
            ensure!(
                call["type"] == "function" && call["function"]["name"].is_string(),
                "expected function call"
            );
            let args = &mut call["function"]["arguments"];
            if let Some(raw) = args.as_str() {
                *args = serde_json::from_str(raw)
                    .map_err(|_| anyhow::anyhow!("invalid tool arguments"))?;
            }
            ensure!(args.is_object(), "expected tool argument object");
        }
    }
    ensure!(pending.is_empty(), "missing tool result");
    ensure!(
        matches!(
            turns.last().unwrap()["role"].as_str(),
            Some("user" | "tool")
        ),
        "end with a user message or tool result"
    );
    Ok(())
}

// Match the spaced V4.1 grammar in chat_template.jinja:245-259. String
// values are raw text, including quotes, entities, newlines and spaces.
const CALLS_OPEN: &str = "<｜DSML｜ calls>";
const CALLS_CLOSE: &str = "</｜DSML｜ calls>";
const INVOKE_OPEN: &str = "<｜DSML｜ invoke name=\"";
const INVOKE_CLOSE: &str = "</｜DSML｜ invoke>";
const PARAM_OPEN: &str = "<｜DSML｜ parameter name=\"";
const PARAM_CLOSE: &str = "</｜DSML｜ parameter>";

fn parse_calls(raw: &str, tools: &[Value], id: &str) -> Result<Vec<Value>> {
    let invalid = || anyhow::anyhow!("malformed model tool call");
    let mut body = raw
        .trim()
        .strip_prefix(CALLS_OPEN)
        .and_then(|s| s.strip_suffix(CALLS_CLOSE))
        .ok_or_else(invalid)?
        .trim();
    let mut calls = Vec::new();
    while !body.is_empty() {
        let (name, rest) = body
            .strip_prefix(INVOKE_OPEN)
            .and_then(|s| s.split_once("\">"))
            .ok_or_else(invalid)?;
        let tool = tools
            .iter()
            .find(|t| t["function"]["name"] == name)
            .ok_or_else(|| anyhow::anyhow!("model requested an undeclared tool"))?;
        let schema = &tool["function"]["parameters"];
        body = rest.trim_start();
        let mut keys = BTreeSet::new();
        let mut args = Vec::new();
        while let Some(param) = body.strip_prefix(PARAM_OPEN) {
            let (key, param) = param.split_once("\" string=\"").ok_or_else(invalid)?;
            let (kind, param) = param.split_once("\">").ok_or_else(invalid)?;
            let (value, rest) = param.split_once(PARAM_CLOSE).ok_or_else(invalid)?;
            ensure!(
                !key.is_empty() && !key.contains('"') && keys.insert(key),
                "invalid or duplicate tool parameter"
            );
            ensure!(
                schema["additionalProperties"] != false || schema["properties"].get(key).is_some(),
                "undeclared tool parameter"
            );
            // encoding.py:156-176 preserves parameter order and nested JSON.
            let value = match kind {
                "true" => serde_json::to_string(value)?,
                "false" => {
                    serde_json::from_str::<Value>(value).map_err(|_| invalid())?;
                    value.to_owned()
                }
                _ => return Err(invalid()),
            };
            args.push(format!("{}: {value}", serde_json::to_string(key)?));
            body = rest.trim_start();
        }
        body = body
            .strip_prefix(INVOKE_CLOSE)
            .ok_or_else(invalid)?
            .trim_start();
        if let Some(required) = schema["required"].as_array() {
            ensure!(
                required
                    .iter()
                    .all(|k| k.as_str().is_some_and(|k| keys.contains(k))),
                "missing required tool parameter"
            );
        }
        calls.push(
            json!({"id":format!("call_{id}_{}", calls.len()),"type":"function",
            "function":{"name":name,"arguments":format!("{{{}}}", args.join(", "))}}),
        );
    }
    ensure!(!calls.is_empty(), "empty tool block");
    Ok(calls)
}

// The 1214 template (line 258) adds the separator back on replay.
// Match tests/ds41_ref/oracle/encoding.py:956–967 even across SSE chunks.
const CALL_SEPARATOR: &str = "\n\n";

// Keep the model's DSML spelling for unchanged calls. JSON object order,
// spaces and escaping can change when a client returns typed arguments.
#[derive(Default)]
struct CallHistory {
    entries: std::collections::VecDeque<([u8; 32], String)>,
    bytes: usize,
}
impl CallHistory {
    const MAX_BYTES: usize = 1024 * 1024;

    // Hash only the ordered identities and typed arguments. Ignore SSE indices.
    fn key(calls: &[Value]) -> Option<[u8; 32]> {
        let mut hash = Sha256::new();
        for call in calls {
            let f = &call["function"];
            if !call["namespace"].is_null() || !f["namespace"].is_null() {
                return None;
            }
            let mut args = &f["arguments"];
            let parsed;
            if let Some(raw) = args.as_str() {
                parsed = serde_json::from_str::<Value>(raw).ok()?;
                args = &parsed;
            }
            hash.update(serde_json::to_vec(&[&call["id"], &f["name"], args]).ok()?);
        }
        Some(hash.finalize().into())
    }

    fn remember(&mut self, calls: &[Value], raw: String) {
        if raw.len() > Self::MAX_BYTES {
            return;
        }
        let Some(key) = Self::key(calls) else { return };
        while self.bytes + raw.len() > Self::MAX_BYTES {
            self.bytes -= self.entries.pop_front().unwrap().1.len();
        }
        self.bytes += raw.len();
        self.entries.push_back((key, raw));
    }

    // prepare_turns already verified one adjacent result per call. Mirror
    // chat_template.jinja:130-164 before replacing just the call block.
    fn restore(&self, turns: &mut [Value], tag: char) {
        if self.entries.is_empty() {
            return;
        }
        let mut used = BTreeSet::new();
        for i in 0..turns.len() {
            let Some(calls) = turns[i]["tool_calls"].as_array() else {
                continue;
            };
            let Some(key) = Self::key(calls) else {
                continue;
            };
            let Some((_, raw)) = self.entries.iter().rev().find(|(k, _)| k == &key) else {
                continue;
            };
            // Reuse only structural DSML. If an argument or name quotes the
            // marker, let the template handle its literal boundaries.
            if raw.contains(tag)
                || calls
                    .iter()
                    .any(|c| c["function"].to_string().contains(DSML_TOKEN))
            {
                continue;
            }
            let raw = raw.replace(DSML_TOKEN, &format!("{tag}{DSML_TOKEN}{tag}"));
            // A repeated client ID must not multiply a saved block.
            if !used.insert(key) {
                continue;
            }
            let (left, right) = turns.split_at_mut(i + 1);
            let msg = &mut left[i];
            let calls = msg["tool_calls"].take();
            let order: HashMap<_, _> = calls
                .as_array()
                .unwrap()
                .iter()
                .enumerate()
                .map(|(n, c)| (c["id"].as_str().unwrap(), n))
                .collect();
            right[..order.len()].sort_by_key(|m| order[m["tool_call_id"].as_str().unwrap()]);
            let prose = msg["content"].as_str().unwrap_or_default();
            msg["content"] = Value::String(format!("{prose}{CALL_SEPARATOR}{raw}"));
        }
    }
}

#[derive(Default)]
struct CallBuffer {
    pending: String,
}

impl CallBuffer {
    fn push(&mut self, text: &str) -> String {
        self.pending.push_str(text);
        if self.pending.starts_with(CALLS_OPEN) {
            return String::new();
        }
        if let Some(i) = self.pending.find(CALLS_OPEN) {
            let mut prose: String = self.pending.drain(..i).collect();
            if prose.ends_with(CALL_SEPARATOR) {
                prose.truncate(prose.len() - CALL_SEPARATOR.len());
            }
            return prose;
        }
        // Retain at most two newlines before a possible partial opener.
        // If no call follows, release them with the next text or finish().
        let cut = self
            .pending
            .rfind('<')
            .filter(|&i| CALLS_OPEN.starts_with(&self.pending[i..]))
            .unwrap_or(self.pending.len());
        let held = self.pending[..cut]
            .bytes()
            .rev()
            .take(CALL_SEPARATOR.len())
            .take_while(|&c| c == b'\n')
            .count();
        self.pending.drain(..cut - held).collect()
    }

    fn finish(
        self,
        tools: &[Value],
        id: &str,
        out: &Answer,
        history: &mut CallHistory,
    ) -> Result<(String, Vec<Value>, &'static str)> {
        if !self.pending.starts_with(CALLS_OPEN) {
            return Ok((
                self.pending,
                vec![],
                if out.finished { "stop" } else { "length" },
            ));
        }
        if !out.finished {
            return Ok((String::new(), vec![], "length"));
        }
        let calls = parse_calls(&self.pending, tools, id)?;
        history.remember(&calls, self.pending);
        Ok((String::new(), calls, "tool_calls"))
    }
}

#[cfg(test)]
mod tool_checks {
    use super::*;

    fn search() -> Value {
        json!({"type":"function","function":{"name":"search","description":"Find tools",
            "parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}})
    }
    const EXAMPLE: &str = r#"<｜DSML｜ calls>
<｜DSML｜ invoke name="search">
<｜DSML｜ parameter name="query" string="true">shell command terminal</｜DSML｜ parameter>
</｜DSML｜ invoke>
</｜DSML｜ calls>"#;

    #[test]
    fn call_splits() -> Result<()> {
        let tools = [search()];
        let text = format!("Checking.\n\n{EXAMPLE}");
        for (i, _) in text.char_indices() {
            let mut buf = CallBuffer::default();
            let mut prose = buf.push(&text[..i]);
            prose.push_str(&buf.push(&text[i..]));
            assert_eq!(prose, "Checking.");
            let calls = parse_calls(&buf.pending, &tools, "abc")?;
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0]["function"]["name"], "search");
            assert_eq!(
                calls[0]["function"]["arguments"],
                r#"{"query": "shell command terminal"}"#
            );
        }
        let mut buf = CallBuffer::default();
        let plain = "6 < 7, even <｜DSML｜ demo>";
        let sent: String = plain.chars().map(|ch| buf.push(&ch.to_string())).collect();
        assert_eq!(sent, plain);
        assert!(parse_calls(EXAMPLE, &[], "abc").is_err());
        assert!(parse_calls(&EXAMPLE.replace("query", "other"), &tools, "abc").is_err());
        assert!(parse_calls(&EXAMPLE.replace("true", "false"), &tools, "abc").is_err());
        assert!(parse_calls(&EXAMPLE.replace(CALLS_CLOSE, ""), &tools, "abc").is_err());
        Ok(())
    }

    #[test]
    fn separator_splits() {
        for prose in ["", "Checking.", "行\n", "notes\n\n", "6 < 7\n\n<fake>"] {
            let raw = format!("{prose}{CALL_SEPARATOR}{EXAMPLE}");
            let mut buf = CallBuffer::default();
            let sent: String = raw.chars().map(|c| buf.push(&c.to_string())).collect();
            assert_eq!(sent, prose);
            assert_eq!(buf.pending, EXAMPLE);
        }
        for plain in [
            "text\n",
            "text\n\n",
            "a\n\n<",
            "a\n\n<｜DSML｜ demo>",
            "a\n\n\nb",
        ] {
            let mut buf = CallBuffer::default();
            let sent: String = plain.chars().map(|c| buf.push(&c.to_string())).collect();
            assert_eq!(sent + &buf.pending, plain);
        }
    }

    #[test]
    fn typed_calls() -> Result<()> {
        let raw = EXAMPLE.replace(
            CALLS_CLOSE,
            r#"<｜DSML｜ invoke name="search">
<｜DSML｜ parameter name="query" string="true"> &amp; "x" </｜DSML｜ parameter>
<｜DSML｜ parameter name="filters" string="false">[false,{"n":2}]</｜DSML｜ parameter>
</｜DSML｜ invoke>
</｜DSML｜ calls>"#,
        );
        let calls = parse_calls(&raw, &[search()], "abc")?;
        assert_eq!(calls.len(), 2);
        assert_ne!(calls[0]["id"], calls[1]["id"]);
        let args: Value =
            serde_json::from_str(calls[1]["function"]["arguments"].as_str().unwrap())?;
        assert_eq!(
            args,
            json!({"query":" &amp; \"x\" ","filters":[false,{"n":2}]})
        );
        let mut turns = json!([{"role":"user","content":"check"},
          {"role":"assistant","content":null,"tool_calls":calls},
          {"role":"tool","tool_call_id":calls[1]["id"],"content":"second"},
          {"role":"tool","tool_call_id":calls[0]["id"],"content":"first"}]);
        prepare_turns(&mut turns)?;
        assert_eq!(turns[1]["tool_calls"][1]["function"]["arguments"], args);
        turns[3]["tool_call_id"] = calls[1]["id"].clone();
        assert!(prepare_turns(&mut turns).is_err());
        Ok(())
    }

    // tests/ds41_ref/oracle/encoding.py:156-176 keeps this JSON spelling.
    const PARALLEL: &str = r#"<｜DSML｜ calls>
<｜DSML｜ invoke name="search">
<｜DSML｜ parameter name="query" string="true">first & "quoted"</｜DSML｜ parameter>
<｜DSML｜ parameter name="filters" string="false">[ false, {"z":2, "a":1} ]</｜DSML｜ parameter>
</｜DSML｜ invoke>
<｜DSML｜ invoke name="search">
<｜DSML｜ parameter name="query" string="true">second</｜DSML｜ parameter>
</｜DSML｜ invoke>
</｜DSML｜ calls>"#;

    #[test]
    fn ordered_arguments() -> Result<()> {
        let calls = parse_calls(PARALLEL, &[search()], "ab")?;
        assert_eq!(
            calls[0]["function"]["arguments"],
            r#"{"query": "first & \"quoted\"", "filters": [ false, {"z":2, "a":1} ]}"#
        );
        assert_eq!(calls[1]["function"]["arguments"], r#"{"query": "second"}"#);
        let mut history = CallHistory::default();
        history.remember(&calls, PARALLEL.to_owned());
        history.remember(&calls, "x".repeat(CallHistory::MAX_BYTES));
        assert_eq!(history.entries.len(), 1);
        assert_eq!(history.bytes, CallHistory::MAX_BYTES);
        Ok(())
    }

    #[test]
    #[ignore = "needs the 1214 tokenizer and template under STC_ROOT"]
    fn parallel_replay() -> Result<()> {
        let inputs = Inputs::load(Path::new(&std::env::var("STC_ROOT")?))?;
        let tools = [search()];
        let user = json!({"role":"user","content":"check"});
        let out = Answer {
            finished: true,
            tokens: vec![],
            accepted: 0,
            proposed: 0,
            cached: 0,
            reasoning_tokens: 0,
        };
        let raw = format!("Checking.\n\n{PARALLEL}");
        for chunk in [1, raw.chars().count()] {
            let mut history = CallHistory::default();
            let mut buffer = CallBuffer::default();
            let mut prose = String::new();
            for part in raw.chars().collect::<Vec<_>>().chunks(chunk) {
                prose.push_str(&buffer.push(&part.iter().collect::<String>()));
            }
            let (tail, calls, reason) = buffer.finish(&tools, "ab", &out, &mut history)?;
            assert_eq!(
                (tail.as_str(), prose.as_str(), reason),
                ("", "Checking.", "tool_calls")
            );
            let mut turns = json!([user,
                {"role":"assistant","content":prose,"reasoning_content":"note","tool_calls":calls},
                {"role":"tool","tool_call_id":calls[1]["id"],"content":"two"},
                {"role":"tool","tool_call_id":calls[0]["id"],"content":"one"}]);
            // A client may reserialize the JSON, reorder the keys and include SSE indices.
            turns[1]["tool_calls"][0]["function"]["arguments"] =
                json!(r#"{"filters":[false,{"a":1,"z":2}],"query":"first & \"quoted\""}"#);
            turns[1]["tool_calls"][0]["index"] = json!(0);
            prepare_turns(&mut turns)?;
            let mut restored = turns.clone();
            history.restore(restored.as_array_mut().unwrap(), TAG);
            for effort in [Effort::Off, Effort::Budget(90)] {
                let prompt = inputs.render_turns(&json!([user]), effort, &tools)?;
                let prefix = if effort == Effort::Off {
                    ""
                } else {
                    "note</think>"
                };
                let generated = inputs.tok.encode(format!("{prefix}{raw}"), false).unwrap();
                let ids = [prompt.as_slice(), generated.get_ids()].concat();
                let original = inputs.render_turns(&turns, effort, &tools)?;
                let first = ids.iter().zip(&original).position(|(x, y)| x != y).unwrap();
                eprintln!(
                    "template first mismatch {first}/{} at {effort:?}",
                    ids.len()
                );
                assert!(first > prompt.len());
                let replay = inputs.render_tagged(&restored, effort, &tools, TAG)?;
                assert!(replay.starts_with(&ids));
                let text = inputs.tok.decode(&replay, false).unwrap();
                assert!(text
                    .contains("<tool_result>one</tool_result>\n\n<tool_result>two</tool_result>"));
            }
            turns[1]["tool_calls"][0]["function"]["arguments"]["filters"][1]["a"] = json!(3);
            let edited = turns.clone();
            history.restore(turns.as_array_mut().unwrap(), TAG);
            assert_eq!(turns, edited);
        }
        Ok(())
    }

    #[test]
    #[ignore = "needs the 1214 tokenizer and template under STC_ROOT"]
    fn replay_tool_ids() -> Result<()> {
        let inputs = Inputs::load(Path::new(&std::env::var("STC_ROOT")?))?;
        let tools = [search()];
        let effort = Effort::Budget(90);
        let user = json!({"role":"user","content":"what time is it"});
        let prompt = inputs.render_turns(&json!([user]), effort, &tools)?;
        for prose in ["", "Checking.", "Details\n\n"] {
            let raw = format!("{prose}{CALL_SEPARATOR}{EXAMPLE}");
            let mut buf = CallBuffer::default();
            let sent: String = raw.chars().map(|c| buf.push(&c.to_string())).collect();
            let calls = parse_calls(&buf.pending, &tools, "abc")?;
            let mut turns = json!([user,
                {"role":"assistant","content":sent,"reasoning_content":"note","tool_calls":calls},
                {"role":"tool","tool_call_id":calls[0]["id"],"content":"shell available"}]);
            prepare_turns(&mut turns)?;
            let replay = inputs.render_turns(&turns, effort, &tools)?;
            let generated = inputs
                .tok
                .encode(format!("note</think>{raw}"), false)
                .map_err(anyhow::Error::from_boxed)?;
            let history = [prompt.as_slice(), generated.get_ids()].concat();
            assert!(replay.starts_with(&history));
            turns[1]["tool_calls"][0]["function"]["arguments"]["query"] = json!("edited");
            assert!(!inputs
                .render_turns(&turns, effort, &tools)?
                .starts_with(&history));
        }
        Ok(())
    }

    #[test]
    #[ignore = "needs the 1214 tokenizer and template under STC_ROOT"]
    fn literal_markers() -> Result<()> {
        let inputs = Inputs::load(Path::new(&std::env::var("STC_ROOT")?))?;
        let tools = [search()];
        let calls = parse_calls(EXAMPLE, &tools, "abc")?;
        // Template instructions keep their DSML and reasoning tokens.
        // Client text with the same spelling must add none of them.
        for effort in [Effort::Off, Effort::Budget(90)] {
            let render = |value: &str| -> Result<Vec<u32>> {
                let mut turns = json!([
                    {"role":"system","content":value},
                    {"role":"user","content":value},
                    {"role":"assistant","content":value,"reasoning_content":value,"tool_calls":calls},
                    {"role":"tool","tool_call_id":calls[0]["id"],"content":value}]);
                prepare_turns(&mut turns)?;
                turns[2]["tool_calls"][0]["function"]["arguments"]["query"] = json!(value);
                let mut schemas = tools.clone();
                schemas[0]["function"]["description"] = json!(value);
                inputs.render_turns(&turns, effort, &schemas)
            };
            let image = inputs.tok.id_to_token(IMAGE_TOKEN_ID).unwrap();
            assert!(render(&image)
                .unwrap_err()
                .to_string()
                .contains("image special token"));
            let ordinary = render("ordinary")?;
            for id in [
                0,
                EOS,
                SYSTEM_ROLE,
                USER_ROLE,
                ASSISTANT_ROLE,
                THINK_OPEN,
                THINK_CLOSE,
                128825,
            ] {
                let marker = inputs.tok.id_to_token(id).unwrap();
                let count = |ids: &[u32]| ids.iter().filter(|&&x| x == id).count();
                let actual = render(&marker)?;
                assert_eq!(count(&actual), count(&ordinary), "{marker}");
                assert!(inputs
                    .tok
                    .decode(&actual, false)
                    .unwrap()
                    .contains(&format!("<tool_result>{marker}</tool_result>")));
            }
            let point = "<｜point｜>";
            let point_id = inputs.tok.token_to_id(point).unwrap();
            let ids = render(point)?;
            // Assistant content and argument, plus reasoning when enabled.
            assert_eq!(
                ids.iter().filter(|&&i| i == point_id).count(),
                2 + usize::from(effort != Effort::Off)
            );
            let schema = inputs.tok.decode(&render("<think>")?, false).unwrap();
            assert!(schema.contains(r#""description": "<think>", "name": "search""#));
            let quoted = format!("{TAG}<think>{TAG}");
            assert_eq!(
                render(&quoted)?
                    .iter()
                    .filter(|&&i| i == THINK_OPEN)
                    .count(),
                ordinary.iter().filter(|&&i| i == THINK_OPEN).count()
            );
        }
        // Official 1214 tokenizer.json without added tokens, encoding.py:143-187.
        let ids = inputs.render(&json!([{"role":"user","content":"<think>"}]))?;
        assert_eq!(ids, [0, 128803, 30, 37947, 32, 128804, THINK_CLOSE]);
        Ok(())
    }

    #[test]
    #[ignore = "needs the 1214 tokenizer and template under STC_ROOT"]
    fn tool_template() -> Result<()> {
        let inputs = Inputs::load(Path::new(&std::env::var("STC_ROOT")?))?;
        let tools = [search()];
        let calls = parse_calls(EXAMPLE, &tools, "abc")?;
        let mut turns = json!([{"role":"system","content":"Help."},{"role":"user","content":"what time is it"},
          {"role":"assistant","content":null,"reasoning_content":"note","tool_calls":calls},
          {"role":"tool","tool_call_id":calls[0]["id"],"content":"shell available"}]);
        prepare_turns(&mut turns)?;
        for effort in [Effort::Off, Effort::HIGH] {
            let ids = inputs.render_turns(&turns, effort, &tools)?;
            let text = inputs.tok.decode(&ids, false).unwrap();
            assert!(text.contains("## Tools") && text.contains("Find tools"));
            assert!(text.contains(EXAMPLE));
            assert!(text.contains("<tool_result>shell available</tool_result>"));
            assert_eq!(text.contains("note</think>"), effort == Effort::HIGH);
        }
        Ok(())
    }
}
