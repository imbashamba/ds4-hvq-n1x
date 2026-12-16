"""Check a running local ds41f-1017 server against the pinned V4.1 text encoder."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import types
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "ds41_ref"))
import ref_drive


def encoder():
    # Git for Windows can check out the vendored encoder with CRLF.
    source = ref_drive.REF.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != ref_drive.ORACLE_SHA256:
        raise ValueError("Unexpected V4.1 reference encoder revision")
    ref = types.ModuleType("encoding_dsv41_ref")
    exec(compile(source, str(ref_drive.REF), "exec"), ref.__dict__)
    return ref


def cases():
    system = dict(role="system", content="Answer in English.")
    ask = dict(role="user", content="Look up the key plum.")
    reply = dict(role="assistant", content="Hello.")
    tool = dict(type="function", function=dict(
        name="lookup", description="Look up a value by key.",
        parameters=dict(type="object", properties=dict(key=dict(type="string")), required=["key"])))
    call = dict(role="assistant", content="", tool_calls=[dict(
        id="call_1", type="function", function=dict(name="lookup", arguments='{"key":"plum"}'))])
    result = dict(role="tool", tool_call_id="call_1", content="72519")
    yield "user", dict(messages=[ask])
    yield "system", dict(messages=[system, ask])
    yield "late system", dict(messages=[ask, reply, system, ask])
    yield "history", dict(messages=[ask, reply, ask])
    yield "tools", dict(messages=[system, ask], tools=[tool])
    yield "result", dict(messages=[system, ask, call, result], tools=[tool])
    yield "effort", dict(messages=[system, ask], chat_template_kwargs=dict(enable_thinking=True),
                         reasoning_effort="high")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--enabled", action="store_true")
    args = parser.parse_args()
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(path, data=None, status=200):
        body = json.dumps(data).encode() if data is not None else None
        req = urllib.request.Request(f"http://127.0.0.1:{args.port}{path}", body,
                                     {"Content-Type": "application/json"})
        try:
            response = http.open(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            if response.status != status:
                raise AssertionError(f"{req.get_method()} {path} returned {response.status}, expected {status}")
            if status == 200 and path == "/apply-template":
                if "no-store" not in response.headers.get("Cache-Control", ""):
                    raise AssertionError("Prompt response missing no-store")
                return json.load(response)["prompt"]

    request("/health")
    request("/apply-template", status=404)
    request("/tokenize", {"content": "test"}, 404)
    if not args.enabled:
        request("/apply-template", next(cases())[1], 404)
        print("Prompt inspection disabled")
        return

    request("/apply-template", {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]}, 400)
    ref = encoder()
    for name, payload in cases():
        actual = request("/apply-template", payload)
        messages = copy.deepcopy(payload["messages"])
        # Match the reference load_cases placement of top-level tools.
        if "tools" in payload:
            messages[0]["tools"] = payload["tools"]
        effort = payload.get("reasoning_effort")
        expected, _ = ref.encode_case(dict(messages=messages, reasoning_effort=effort),
                                      "thinking" if effort else "chat")
        if actual != expected:
            raise AssertionError(f"Prompt mismatch for {name}")
        print(f"{name} matched")


if __name__ == "__main__":
    main()
