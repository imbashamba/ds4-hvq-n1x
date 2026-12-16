use std::io::{Cursor, Read};
use std::sync::mpsc::{channel, Receiver};
use tiny_http::{Header, Method, Request, Response, Server};

struct Events {
    rx: Receiver<String>,
    buffer: Cursor<Vec<u8>>,
}
impl Read for Events {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if self.buffer.position() as usize == self.buffer.get_ref().len() {
            let Ok(s) = self.rx.recv() else { return Ok(0) };
            self.buffer = Cursor::new(s.into_bytes());
        }
        self.buffer.read(out)
    }
}
fn reply(req: Request, code: u16, v: Value) {
    let h = Header::from_bytes("Content-Type", "application/json").unwrap();
    let _ = req.respond(
        Response::from_string(v.to_string())
            .with_header(h)
            .with_status_code(code),
    );
}
#[derive(Debug, PartialEq)]
enum Delivery {
    Json,
    Stream,
    StreamUsage,
}

fn chat_options(v: &Value) -> Result<Delivery> {
    let choice = &v["tool_choice"];
    ensure!(
        choice.is_null() || matches!(choice.as_str(), Some("none" | "auto")),
        "required tool calls are unsupported"
    );
    ensure!(
        v["tools"].is_null()
            || v["tools"].as_array().is_some_and(|tools| tools
                .iter()
                .all(|t| t["type"] == "function" && t["function"]["name"].is_string())),
        "expected optional function definitions"
    );
    let stream = v
        .get("stream")
        .map_or(Some(false), Value::as_bool)
        .ok_or_else(|| anyhow::anyhow!("stream must be boolean"))?;
    let opts = &v["stream_options"];
    ensure!(
        opts.is_null()
            || (stream
                && opts.as_object().is_some_and(|obj| obj
                    .iter()
                    .all(|(k, val)| k == "include_usage" && val.is_boolean()))),
        "expected stream_options.include_usage with stream enabled"
    );
    Ok(if !stream {
        Delivery::Json
    } else if opts["include_usage"] == true {
        Delivery::StreamUsage
    } else {
        Delivery::Stream
    })
}

fn usage(prompt: usize, out: &Answer) -> Value {
    json!({"prompt_tokens":prompt,"prompt_tokens_details":{"cached_tokens":out.cached},
        "completion_tokens":out.tokens.len(),"completion_tokens_details":{"reasoning_tokens":out.reasoning_tokens},"total_tokens":prompt+out.tokens.len()})
}

struct Chat {
    ids: Vec<u32>,
    max: usize,
    sampler: Sampler,
    delivery: Delivery,
    tools: Vec<Value>,
}

fn parse_chat(
    req: &mut Request,
    tok: &Inputs,
    history: &CallHistory,
    ctx: usize,
    default_max: Option<usize>,
    quant: Quant,
    default_effort: Effort,
) -> Result<Chat> {
    let mut body = vec![];
    const BODY_LIMIT: usize = 16 * 1024 * 1024;
    req.as_reader()
        .take(BODY_LIMIT as u64 + 1)
        .read_to_end(&mut body)?;
    ensure!(body.len() <= BODY_LIMIT, "request too large");
    let mut v: Value = serde_json::from_slice(&body)?;
    ensure!(v.is_object(), "expected request object");
    prepare_turns(&mut v["messages"])?;
    history.restore(v["messages"].as_array_mut().unwrap());
    for key in v.as_object().unwrap().keys() {
        ensure!(
            matches!(
                key.as_str(),
                "messages"
                    | "model"
                    | "max_tokens"
                    | "max_completion_tokens"
                    | "temperature"
                    | "top_p"
                    | "stream"
                    | "stream_options"
                    | "reasoning_effort"
                    | "tools"
                    | "tool_choice"
                    | "seed"
                    | "n"
                    | "user"
            ),
            "unsupported parameter {key}"
        );
    }
    ensure!(v.get("n").is_none_or(|x| x == 1), "single sequence only");
    ensure!(
        v.get("model").is_none_or(|m| m == quant.model()
            || m == quant.profile()
            || (quant == Quant::Fixed && m == "ds41f")),
        "unknown model"
    );
    let delivery = chat_options(&v)?;
    let effort = v
        .get("reasoning_effort")
        .filter(|x| !x.is_null())
        .map(Effort::parse)
        .transpose()?
        .unwrap_or(default_effort);
    let tools = if v["tool_choice"] == "none" {
        Vec::new()
    } else {
        v["tools"]
            .as_array_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    };
    let ids = tok.render_turns(&v["messages"], effort, &tools)?;
    let max = v
        .get("max_completion_tokens")
        .or(v.get("max_tokens"))
        .filter(|v| !v.is_null())
        .map(|v| v.as_u64().unwrap_or(0) as usize)
        .or(default_max);
    let max = reply_budget(ctx, ids.len(), max)?;
    Ok(Chat {
        ids,
        max,
        sampler: Sampler::from_request(&v)?,
        delivery,
        tools,
    })
}
fn serve(
    m: &mut Model,
    ctx: usize,
    max: Option<usize>,
    depth: usize,
    default_effort: Effort,
) -> Result<()> {
    let server = Server::http("127.0.0.1:8081").map_err(anyhow::Error::from_boxed)?;
    let model = m.pool.quant.model();
    let mut seq = 0u64;
    let mut history = CallHistory::default();
    for mut req in server.incoming_requests() {
        match (req.method(), req.url()) {
            (&Method::Get, "/health") => {
                reply(req, 200, json!({"status":"ok"}));
                continue;
            }
            (&Method::Get, "/v1/models" | "/v1" | "/v1/") => {
                reply(
                    req,
                    200,
                    json!({"object":"list","data":[{"object":"model","id":model,"owned_by":"local","context_length":ctx,"draft_tokens":depth,"default_reasoning_effort":default_effort.value()}]}),
                );
                continue;
            }
            (&Method::Post, "/v1/chat/completions") => {}
            _ => {
                reply(
                    req,
                    404,
                    json!({"error":{"message":"Unknown endpoint","type":"not_found_error"}}),
                );
                continue;
            }
        }
        let Chat {
            ids,
            max,
            mut sampler,
            delivery,
            tools,
        } = match parse_chat(
            &mut req,
            &m.inputs,
            &history,
            ctx,
            max,
            m.pool.quant,
            default_effort,
        ) {
            Ok(x) => x,
            Err(e) => {
                reply(
                    req,
                    400,
                    json!({"error":{"message":e.to_string(),"type":"invalid_request_error"}}),
                );
                continue;
            }
        };
        seq += 1;
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs();
        let id = format!("chatcmpl-{now}-{seq}");
        let mut buffer = CallBuffer::default();
        if delivery != Delivery::Json {
            let (tx, rx) = channel();
            let h = Header::from_bytes("Content-Type", "text/event-stream").unwrap();
            let writer = std::thread::spawn(move || {
                let mut response = Response::new(
                    tiny_http::StatusCode(200),
                    vec![h],
                    Events {
                        rx,
                        buffer: Cursor::new(vec![]),
                    },
                    None,
                    None,
                );
                response = response.with_chunked_threshold(0);
                let _ = req.respond(response);
            });
            let chunk = |delta: Value, reason: Value| {
                format!(
                    "data: {}\n\n",
                    json!({"id":id,"created":now,"model":model,"object":"chat.completion.chunk","choices":[{"index":0,"delta":delta,"finish_reason":reason}]})
                )
            };
            let _ = tx.send(chunk(json!({"role":"assistant"}), Value::Null));
            let out = m.generate(&ids, max, depth, &mut sampler, |part| {
                let delta = match part {
                    Delta::Reasoning(text) => json!({"reasoning_content":text}),
                    Delta::Content(text) => {
                        let prose = buffer.push(text);
                        if prose.is_empty() {
                            return true;
                        }
                        json!({"content":prose})
                    }
                };
                tx.send(chunk(delta, Value::Null)).is_ok()
            });
            match buffer.finish(&tools, &id, &out, &mut history) {
                Ok((tail, mut calls, reason)) => {
                    if !tail.is_empty() {
                        let _ = tx.send(chunk(json!({"content":tail}), Value::Null));
                    }
                    if !calls.is_empty() {
                        for (index, call) in calls.iter_mut().enumerate() {
                            call["index"] = json!(index);
                        }
                        let _ = tx.send(chunk(json!({"tool_calls":calls}), Value::Null));
                    }
                    let _ = tx.send(chunk(json!({}), json!(reason)));
                }
                Err(e) => {
                    let error =
                        json!({"error":{"message":e.to_string(),"type":"invalid_tool_call"}});
                    let _ = tx.send(format!("data: {error}\n\n"));
                }
            }
            if delivery == Delivery::StreamUsage {
                let summary = json!({"id":id,"object":"chat.completion.chunk","created":now,
                    "model":model,"choices":[],"usage":usage(ids.len(), &out)});
                let _ = tx.send(format!("data: {summary}\n\n"));
            }
            let _ = tx.send("data: [DONE]\n\n".into());
            drop(tx);
            let _ = writer.join();
        } else {
            let mut reasoning = String::new();
            let mut text = String::new();
            let out = m.generate(&ids, max, depth, &mut sampler, |part| {
                match part {
                    Delta::Reasoning(s) => reasoning.push_str(s),
                    Delta::Content(s) => text.push_str(&buffer.push(s)),
                }
                true
            });
            let (tail, calls, reason) = match buffer.finish(&tools, &id, &out, &mut history) {
                Ok(parts) => parts,
                Err(e) => {
                    reply(
                        req,
                        502,
                        json!({"error":{"message":e.to_string(),"type":"invalid_tool_call"}}),
                    );
                    continue;
                }
            };
            text.push_str(&tail);
            let mut message = json!({"role":"assistant","content":text});
            if !calls.is_empty() {
                if text.is_empty() {
                    message["content"] = Value::Null;
                }
                message["tool_calls"] = Value::Array(calls);
            }
            if ids.last() == Some(&THINK_OPEN) {
                message["reasoning_content"] = Value::String(reasoning);
            }
            reply(
                req,
                200,
                json!({"id":id,"object":"chat.completion","model":model,"created":now,"choices":[{"index":0,"message":message,"finish_reason":reason}],"usage":usage(ids.len(), &out)}),
            );
        }
    }
    Ok(())
}
