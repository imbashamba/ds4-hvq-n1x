use std::io::{Cursor, Read};
use std::sync::mpsc::{channel, Receiver};
use tiny_http::{Header, Method, Request, Response, Server};
const MODEL: &str = "DeepSeek-V4.1-Flash-1214-STC-1.5";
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
fn parse_chat(
    req: &mut Request,
    tok: &Inputs,
    ctx: usize,
    default_max: usize,
) -> Result<(Vec<u32>, usize, Sampler, bool)> {
    let mut body = vec![];
    req.as_reader().take(1_048_577).read_to_end(&mut body)?;
    ensure!(body.len() <= 1_048_576, "request too large");
    let v: Value = serde_json::from_slice(&body)?;
    let messages = v["messages"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("expected messages"))?;
    ensure!(
        !messages.is_empty() && messages.len() <= 512,
        "invalid message count"
    );
    for m in messages {
        ensure!(
            matches!(m["role"].as_str(), Some("user" | "system" | "assistant"))
                && m["content"].is_string()
                && m.get("tool_calls").is_none(),
            "only text messages are supported"
        );
    }
    ensure!(
        messages.last().unwrap()["role"] == "user",
        "end with a user message"
    );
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
                    | "seed"
                    | "n"
                    | "user"
            ),
            "unsupported parameter {key}"
        );
    }
    ensure!(v.get("n").is_none_or(|x| x == 1), "single sequence only");
    ensure!(
        v.get("model")
            .is_none_or(|m| m == MODEL || m == "ds41f-1214"),
        "unknown model"
    );
    let stream = v
        .get("stream")
        .map_or(Some(false), Value::as_bool)
        .ok_or_else(|| anyhow::anyhow!("stream must be boolean"))?;
    let ids = tok.render(&v["messages"])?;
    let max = v
        .get("max_completion_tokens")
        .or(v.get("max_tokens"))
        .map_or(Some(default_max as u64), Value::as_u64)
        .unwrap_or(0) as usize;
    ensure!(
        max > 0 && max <= ctx && ids.len() <= ctx - max,
        "prompt plus output exceeds context or invalid token limit"
    );
    Ok((ids, max, Sampler::from_request(&v)?, stream))
}
fn serve(m: &mut Model, ctx: usize, max: usize, depth: usize) -> Result<()> {
    let server = Server::http("127.0.0.1:8081").map_err(anyhow::Error::from_boxed)?;
    let mut seq = 0u64;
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
                    json!({"object":"list","data":[{"object":"model","id":MODEL,"owned_by":"local","context_length":ctx,"draft_tokens":depth}]}),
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
        let (ids, max, mut sampler, stream) = match parse_chat(&mut req, &m.inputs, ctx, max) {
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
        if stream {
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
                    json!({"id":id,"created":now,"model":MODEL,"object":"chat.completion.chunk","choices":[{"index":0,"delta":delta,"finish_reason":reason}]})
                )
            };
            let _ = tx.send(chunk(json!({"role":"assistant"}), Value::Null));
            let out = m.generate(&ids, max, depth, &mut sampler, |s| {
                tx.send(chunk(json!({"content":s}), Value::Null)).is_ok()
            });
            let _ = tx.send(chunk(
                json!({}),
                json!(if out.finished { "stop" } else { "length" }),
            ));
            let _ = tx.send("data: [DONE]\n\n".into());
            drop(tx);
            let _ = writer.join();
        } else {
            let out = m.generate(&ids, max, depth, &mut sampler, |_| true);
            let text = m.inputs.tok.decode(&out.tokens, true).unwrap();
            reply(
                req,
                200,
                json!({"id":id,"object":"chat.completion","model":MODEL,"created":now,"choices":[{"index":0,"message":{"role":"assistant","content":text},"finish_reason":if out.finished{"stop"}else{"length"}}],"usage":{"prompt_tokens":ids.len(),"prompt_tokens_details":{"cached_tokens":out.cached},"completion_tokens":out.tokens.len(),"total_tokens":ids.len()+out.tokens.len()}}),
            );
        }
    }
    Ok(())
}
