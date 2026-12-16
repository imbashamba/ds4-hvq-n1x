"""Check the 1214 tool loop over localhost with a fixed, client-supplied time."""
import json
from urllib.request import Request, urlopen

URL = "http://127.0.0.1:8081/v1/chat/completions"
TOOL = {
    "type": "function",
    "function": {
        "name": "get_local_time",
        "description": "Return the current local time on the user's computer.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}


def chat(messages, stream):
    body = dict(messages=messages, tools=[TOOL], stream=stream, temperature=0, max_tokens=256)
    if stream:
        body["stream_options"] = {"include_usage": True}
    return send(body)


def send(body):
    request = Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=600) as response:
        if not body.get("stream"):
            data = json.load(response)
            choice = data["choices"][0]
            return choice["message"], choice["finish_reason"], data["usage"]
        message = {"role": "assistant", "content": ""}
        reason = None
        usage = None
        for line in response:
            if line.strip() == b"data: [DONE]":
                assert usage is not None
                return message, reason, usage
            if not line.startswith(b"data: "):
                continue
            chunk = json.loads(line[6:])
            assert "error" not in chunk, chunk.get("error")
            if not chunk["choices"]:
                usage = chunk["usage"]
                continue
            choice = chunk["choices"][0]
            delta = choice["delta"]
            for key in ("content", "reasoning_content"):
                if key in delta:
                    message[key] = message.get(key, "") + delta[key]
            for call in delta.get("tool_calls", []):
                calls = message.setdefault("tool_calls", [])
                assert call.pop("index") == len(calls)
                calls.append(call)
            if choice["finish_reason"]:
                reason = choice["finish_reason"]
    raise AssertionError("Incomplete stream")


def main():
    messages = [{"role": "user", "content": "what time is it"}]
    for stream in (False, True):
        reply, reason, usage = chat(messages, stream)
        assert reason == "tool_calls", reason
        assert "DSML" not in (reply["content"] or "")
        assert reply["content"] != "\n\n"
        call, = reply["tool_calls"]
        assert call["type"] == "function" and call["id"]
        assert call["function"]["name"] == "get_local_time"
        assert json.loads(call["function"]["arguments"]) == {}
        print("SSE" if stream else "JSON", "get_local_time call passed", flush=True)

    result = {"role": "tool", "tool_call_id": call["id"], "content": "3:47 PM"}
    answer, reason, follow = chat([*messages, reply, result], True)
    cached = follow["prompt_tokens_details"]["cached_tokens"]
    print(f"Reused {cached}/{usage['total_tokens']} prior tokens.")
    assert cached == usage["total_tokens"], (usage, follow)
    assert reason == "stop" and "3:47" in answer["content"]
    assert "DSML" not in answer["content"]
    print("Tool result accepted and used in the answer.")


if __name__ == "__main__":
    main()
