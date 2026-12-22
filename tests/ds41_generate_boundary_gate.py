#!/usr/bin/env python3
"""Run the actual V4.1 generation driver against bounded host tensors."""

import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile


def function(source: str, name: str) -> tuple[str, int]:
    tokens = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)
    masked = tokens.sub(lambda match: " " * len(match.group()), source)
    start = re.search(rf"^[^\n;{{}}]*\b{re.escape(name)}\s*\([^;{{}}]*\)\s*{{", masked, re.M)
    if start is None:
        raise RuntimeError(f"missing native function: {name}")
    opening = masked.index("{", start.start())
    depth = 0
    for pos in range(opening, len(masked)):
        if masked[pos] == "{":
            depth += 1
        elif masked[pos] == "}":
            depth -= 1
            if depth == 0:
                return source[start.start() : pos + 1], source[: start.start()].count("\n") + 1
    raise RuntimeError(f"unterminated native function: {name}")


def structure(source: str, name: str) -> str:
    end = source.index(f"}} {name};") + len(f"}} {name};")
    start = source.rfind("typedef struct {", 0, end)
    return source[start:end]


def named_struct(source: str, name: str) -> str:
    """A plain `struct NAME { ... };` (no typedef), e.g. ds4_v41_images."""
    start = source.index(f"struct {name} {{")
    end = source.index("};", start) + 2
    return source[start:end]


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    forward_path = root / "ds4_ds41_forward.inc"
    draft_path = root / "ds4_ds41_draft.inc"
    kvreuse_path = root / "ds4_ds41_kvreuse.inc"
    forward = forward_path.read_text()
    draft = draft_path.read_text()
    kvreuse = kvreuse_path.read_text()
    with tempfile.TemporaryDirectory(prefix="ds41-generate-boundary-") as directory:
        temp = Path(directory)
        (temp / "ds41_boundary_types.inc").write_text(
            "typedef ds41_engram_feed v41_engram_feed;\n"
            + structure(forward, "v41_image") + "\n"
            + named_struct(forward, "ds4_v41_images") + "\n"
            + structure(forward, "ds4_v41_state") + "\n"
            + structure(draft, "ds4_v41_draft") + "\n"
            + structure(draft, "v41_sched") + "\n"
            + structure(kvreuse, "v41_turn_ids") + "\n"
            + function(kvreuse, "v41_message_cut")[0] + "\n"
            + forward[forward.index("struct ds4_v41_feed {") : forward.index("static int v41_feed_tramp")]
        )
        groups = {
            "ds41_boundary_sched.inc": (draft_path, draft, ["v41_sched_sigmoid", "v41_sched_observe",
                                                           "v41_sched_cost", "v41_sched_draft_cost",
                                                           "v41_sched_recover", "v41_sched_fit", "v41_draft_pick_k",
                                                           "v41_retry_source", "v41_retry_next"]),
            "ds41_boundary_alloc.inc": (forward_path, forward, ["v41_cost_start", "v41_scratch_bytes",
                                                               "v41_alloc_scratch", "v41_clear_window", "v41_state_alloc"]),
            "ds41_boundary_feed.inc": (forward_path, forward, ["v41_gen_cap", "v41_feed_cap", "v41_request_ctx", "v41_feed_tramp", "v41_feed_wait_tramp", "v41_feed_next_tramp", "ds4_v41_feed_close", "ds4_v41_feed_open"]),
            "ds41_boundary_forward.inc": (forward_path, forward, ["v41_forward", "v41_chunk_nc", "v41_prefill_chunk"]),
            "ds41_boundary_generate.inc": (draft_path, draft, ["ds4_engine_v41_last_decode_steps",
                                                              "ds4_v41_generate_argmax"]),
        }
        for filename, (path, source, names) in groups.items():
            pieces = []
            for name in names:
                body, line = function(source, name)
                pieces.append(f'#line {line} "{path}"\n{body}\n')
            (temp / filename).write_text("\n".join(pieces))
        # Compile the Windows-specific feed path separately with fake
        # available memory and host pins. Keep the normal driver unchanged.
        slot = forward[forward.index("#define V41_SLOT_ROWS"):forward.index("static bool v41_slot_enabled")]
        slot += named_struct(forward, "ds4_v41_feed") + "\n"
        for name in ("v41_slot_enabled", "v41_gen_cap", "v41_feed_cap", "v41_request_ctx",
                     "v41_window_count", "v41_scratch_bytes", "v41_bytes_rows", "v41_bytes_kv", "v41_prefill_peak",
                     "ds4_v41_prefill_bytes", "ds4_v41_text_prefill_bytes", "v41_feed_tramp", "v41_feed_wait_tramp",
                     "v41_feed_next_tramp", "v41_workspace_room", "ds4_v41_trim_attention", "ds4_v41_idle_wait_ms",
                     "v41_attn_take", "v41_attn_park", "v41_cost_start", "ds4_v41_feed_finish",
                     "ds4_v41_feed_close", "ds4_v41_feed_open"):
            slot += function(forward, name)[0] + "\n"
        for name in ("v41_pressure_cap", "v41_suffix_cap", "v41_suffix_fit"):
            slot += function(kvreuse, name)[0] + "\n"
        (temp / "ds41_workspace.inc").write_text(slot)
        workspace = temp / "test_ds41_graph_feed"
        subprocess.run(shlex.split(os.environ.get("CC", "cc")) + [
            "-std=c99", "-O0", "-Wall", "-Wextra", "-Wno-unused-parameter", "-I", str(temp),
            str(root / "tests/test_ds41_graph_feed.c"), "-o", str(workspace)], check=True)
        subprocess.run([str(workspace)], check=True)
        binary = temp / "test_ds41_generate_boundary"
        subprocess.run(
            shlex.split(os.environ.get("CC", "cc"))
            + ["-std=c99", "-O0", "-Wall", "-Wextra", "-Wno-unused-parameter", "-I", str(temp),
               str(root / "tests/test_ds41_generate_boundary.c"), "-lm", "-o", str(binary)],
            check=True,
        )
        return subprocess.run([str(binary)], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
