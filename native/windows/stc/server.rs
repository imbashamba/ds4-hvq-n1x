use std::io::{Read, Write};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::time::Duration;
use tiny_http::{Header, Method, Request, Response, Server};

const SSE_IDLE: Duration = Duration::from_secs(15);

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
    let tag = prompt_tag(&v["messages"], &tools)?;
    history.restore(v["messages"].as_array_mut().unwrap(), tag);
    let ids = tok.render_tagged(&v["messages"], effort, &tools, tag)?;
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
fn stream_events(req: Request, rx: Receiver<String>, idle: Duration) -> std::io::Result<()> {
    if req.http_version() < &tiny_http::HTTPVersion(1, 1) {
        // HTTP/1.0 needs a content length on persistent connections.
        let h = Header::from_bytes("Content-Type", "text/event-stream").unwrap();
        let body: String = rx.into_iter().collect();
        return req.respond(Response::from_string(body).with_header(h));
    }

    // tiny_http's default chunk buffer can hold the role event for all of prefill.
    const HEAD: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
        Cache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n";
    let mut socket = req.into_writer();
    socket.write_all(HEAD)?;
    socket.flush()?;
    {
        let mut chunks = chunked_transfer::Encoder::with_flush_after_write(&mut socket);
        loop {
            match rx.recv_timeout(idle) {
                Ok(event) => chunks.write_all(event.as_bytes())?,
                // SSE comments carry no model output and consume no tokens.
                Err(RecvTimeoutError::Timeout) => chunks.write_all(b": keep-alive\n\n")?,
                Err(RecvTimeoutError::Disconnected) => break,
            }
            chunks.get_mut().flush()?;
        }
    }
    // Dropping the encoder writes the terminating zero-length chunk.
    socket.flush()
}

struct Completion {
    answer: Answer,
    finish: Result<(Vec<Value>, &'static str)>,
}

impl Chat {
    // Both transports withhold DSML until the complete call validates.
    fn complete(
        &mut self,
        model: &mut Model,
        depth: usize,
        id: &str,
        history: &mut CallHistory,
        mut emit: impl FnMut(Delta<'_>) -> bool,
    ) -> Completion {
        let mut buffer = CallBuffer::default();
        let answer = model.generate(
            &self.ids,
            self.max,
            depth,
            &mut self.sampler,
            |part| match part {
                Delta::Reasoning(_) => emit(part),
                Delta::Content(text) => {
                    let prose = buffer.push(text);
                    prose.is_empty() || emit(Delta::Content(&prose))
                }
            },
        );
        let finish =
            buffer
                .finish(&self.tools, id, &answer, history)
                .map(|(tail, calls, reason)| {
                    if !tail.is_empty() {
                        emit(Delta::Content(&tail));
                    }
                    (calls, reason)
                });
        Completion { answer, finish }
    }

    fn respond(
        mut self,
        req: Request,
        m: &mut Model,
        depth: usize,
        history: &mut CallHistory,
        now: u64,
        seq: u64,
    ) {
        let model = m.pool.quant.model();
        let id = format!("chatcmpl-{now}-{seq}");
        let invalid_call = |e: anyhow::Error| json!({"error":{"message":e.to_string(),"type":"invalid_tool_call"}});
        if self.delivery == Delivery::Json {
            let mut reasoning = String::new();
            let mut text = String::new();
            let out = self.complete(m, depth, &id, history, |part| {
                match part {
                    Delta::Reasoning(s) => reasoning.push_str(s),
                    Delta::Content(s) => text.push_str(s),
                }
                true
            });
            let (calls, reason) = match out.finish {
                Ok(parts) => parts,
                Err(e) => return reply(req, 502, invalid_call(e)),
            };
            let mut message = json!({"role":"assistant","content":text});
            if !calls.is_empty() {
                if text.is_empty() {
                    message["content"] = Value::Null;
                }
                message["tool_calls"] = Value::Array(calls);
            }
            if self.ids.last() == Some(&THINK_OPEN) {
                message["reasoning_content"] = Value::String(reasoning);
            }
            return reply(
                req,
                200,
                json!({
                    "id":id,"object":"chat.completion","model":model,"created":now,
                    "choices":[{"index":0,"message":message,"finish_reason":reason}],
                    "usage":usage(self.ids.len(), &out.answer)
                }),
            );
        }

        let (tx, rx) = channel();
        let writer = std::thread::spawn(move || stream_events(req, rx, SSE_IDLE));
        let send = |event: Value| tx.send(format!("data: {event}\n\n")).is_ok();
        let chunk = |delta: Value, reason: Value| {
            send(json!({
                "id":id,"created":now,"model":model,"object":"chat.completion.chunk",
                "choices":[{"index":0,"delta":delta,"finish_reason":reason}]
            }))
        };
        chunk(json!({"role":"assistant"}), Value::Null);
        let out = self.complete(m, depth, &id, history, |part| {
            let delta = match part {
                Delta::Reasoning(text) => json!({"reasoning_content":text}),
                Delta::Content(text) => json!({"content":text}),
            };
            chunk(delta, Value::Null)
        });
        match out.finish {
            Ok((mut calls, reason)) => {
                if !calls.is_empty() {
                    for (index, call) in calls.iter_mut().enumerate() {
                        call["index"] = json!(index);
                    }
                    chunk(json!({"tool_calls":calls}), Value::Null);
                }
                chunk(json!({}), json!(reason));
            }
            Err(e) => {
                send(invalid_call(e));
            }
        }
        if self.delivery == Delivery::StreamUsage {
            send(
                json!({"id":id,"object":"chat.completion.chunk","created":now,
                "model":model,"choices":[],"usage":usage(self.ids.len(), &out.answer)}),
            );
        }
        let _ = tx.send("data: [DONE]\n\n".into());
        drop(tx);
        let _ = writer.join();
    }
}

fn dispatch_http(server: &Server, models: Value, chats: Sender<Request>) {
    for req in server.incoming_requests() {
        match (req.method(), req.url()) {
            (&Method::Get, "/health") => reply(req, 200, json!({"status":"ok"})),
            (&Method::Get, "/v1/models" | "/v1" | "/v1/") => {
                reply(req, 200, models.clone());
            }
            (&Method::Post, "/v1/chat/completions") => {
                if chats.send(req).is_err() {
                    break;
                }
            }
            _ => reply(
                req,
                404,
                json!({"error":{"message":"Unknown endpoint","type":"not_found_error"}}),
            ),
        }
    }
}

fn serve(
    m: &mut Model,
    ctx: usize,
    max: Option<usize>,
    depth: usize,
    default_effort: Effort,
) -> Result<()> {
    let server = Server::http("127.0.0.1:8081").map_err(anyhow::Error::from_boxed)?;
    let models = json!({"object":"list","data":[{
        "object":"model","id":m.pool.quant.model(),"owned_by":"local","context_length":ctx,
        "draft_tokens":depth,"default_reasoning_effort":default_effort.value()
    }]});
    // Answer probes while the single CUDA owner handles chats in arrival order.
    let (tx, chats) = channel();
    std::thread::spawn(move || dispatch_http(&server, models, tx));
    let mut seq = 0u64;
    let mut history = CallHistory::default();
    for mut req in chats {
        let chat = match parse_chat(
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
        chat.respond(req, m, depth, &mut history, now, seq);
    }
    Ok(())
}
