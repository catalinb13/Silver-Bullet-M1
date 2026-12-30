#!/usr/bin/env python3
"""Run the local Q3 launcher profile in isolation and exercise RAM + disk reuse."""
import http.client
import json
import os
from pathlib import Path
import runpy
import socket
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def exercise(port, state):
    def ask(text, limit=1, stream=False, *, messages=None, expect_drafts=False, **options):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
        payload = dict(model="nemochonk-q3", messages=messages or [dict(role="user", content=text)],
                       temperature=0, reasoning_effort="low", max_tokens=limit, stream=stream, **options)
        start = time.monotonic()
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
            response = conn.getresponse()
            assert response.status == 200, (response.status, response.read()[:512])
            if stream:
                # Close while tokens remain, then verify the next request.
                for line in response:
                    if line.startswith(b"data: ") and b"delta" in line:
                        return
                raise AssertionError("stream ended without a token")
            result = json.load(response)
            if expect_drafts:
                assert result["timings"].get("draft_n", 0) > 0, result["timings"]
            usage = result["usage"]
            hit = usage["prompt_tokens_details"]["cached_tokens"]
            count = usage["prompt_tokens"]
            print(text[:8], f"{hit}/{count} cached, {usage['completion_tokens']} generated, "
                  f"{time.monotonic() - start:.3f}s", flush=True)
            return result["choices"][0]["message"], hit, count
        finally:
            conn.close()

    # Single-token steps must advance the draft as well. A seeded assistant
    # continuation keeps the template identical on both sides of the append.
    prefix = [dict(role="user", content="List the first 100 positive integers, separated by commas."),
              dict(role="assistant", content="1, 2, 3, 4,")]
    result, _, initial = ask("plain", 40, messages=prefix, frequency_penalty=.01)
    prefix[-1]["content"] += result["content"]
    _, cached, _ = ask("resume", 32, messages=prefix, expect_drafts=True)
    assert cached > initial, (initial, cached)

    a, b, c = [digit + " 1" * 1050 + " Repeat the first number." for digit in "234"]
    first, _, size = ask(a)
    assert size >= 1024
    ask(b)
    ask(c)
    for prompt in (b, a):
        msg, hit, count = ask(prompt)
        assert hit == count == size, (hit, count, size)
        if prompt == a:
            assert first == msg
    # Exact live hits can finish while the spill is still writing. Wait for
    # the atomic rename before corrupting our own snapshot.
    _, hit, _ = ask(a)
    assert hit == size
    for _ in range(500):
        snapshots = list(state.rglob("*.park"))
        if snapshots:
            break
        time.sleep(.01)
    assert snapshots, "expected a real spill"
    # This isolated pool contains C on disk and B in RAM. Flip a payload
    # byte to exercise checksum failure after partial device staging.
    assert len(snapshots) == 1
    with snapshots[0].open("r+b") as f:
        f.seek(1 << 20)
        byte = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([byte[0] ^ 1]))
    _, hit, _ = ask(c)
    assert hit == 0
    restored, hit, _ = ask(a)
    assert hit == size and restored == first
    ask("Suggest a title.", 12)
    repeat, hit, _ = ask(a, 32)
    assert hit == size
    ask("Write a long story about a boat.", 512, True)
    ask("Reply with OK.", 8)
    tool = dict(type="function", function=dict(name="check", description="Check an item",
                parameters=dict(type="object", required=["item"], properties={"item": {"type": "string"}})))
    answer, _, _ = ask("Call check for the item boat.", 96, tools=[tool],
                       tool_choice=dict(type="function", function=dict(name="check")))
    call = answer["tool_calls"][0]["function"]
    assert call["name"] == "check" and isinstance(json.loads(call["arguments"])["item"], str)
    reader = dict(type="function", function=dict(name="read_file", description="Read lines from a file.",
                  parameters=dict(type="object", required=["file_path"], properties={
                      "file_path": {"type": "string"}, "offset": {"type": "integer"},
                      "limit": {"type": "integer", "exclusiveMinimum": 0, "default": 2000}})))
    choice = dict(type="function", function=dict(name="read_file"))
    for instruction, expected_limit in [
            ("Read demo.txt using just file_path. Omit optional arguments.", 256),
            ("Read exactly 17 lines from demo.txt using limit 17.", 17)]:
        answer, _, _ = ask(instruction, 128, tools=[reader], tool_choice=choice)
        call = answer["tool_calls"][0]["function"]
        args = json.loads(call["arguments"])
        assert call["name"] == "read_file" and args["limit"] == expected_limit, args
        print("read_file limit", args["limit"])
    # Exercise generation beyond the saved prompt logits.
    again, hit, _ = ask(a, 32)
    assert hit == size and again == repeat and repeat["role"] == "assistant"

    # Cross the long-session threshold and five 2,048-token prefill chunks.
    long_prompt = "5" + " 1" * 5200 + " Repeat the first number."
    expected, cold, length = ask(long_prompt)
    assert cold == 0 and length > 10240
    ask("Suggest a title for a fishing story.", 24)
    actual, hit, _ = ask(long_prompt)
    assert hit == length and actual == expected


def main():
    if not __debug__:
        raise SystemExit("Run without -O so validation is enabled.")
    if subprocess.run(["pgrep", "-x", "rustingstrata"], stdout=subprocess.DEVNULL).returncode == 0:
        raise SystemExit("Stop the existing engine before the isolated run.")
    with tempfile.TemporaryDirectory(prefix="nemo-sessions-", dir=ROOT / "target") as tmp:
        state = Path(tmp)
        os.environ.update(XDG_STATE_HOME=tmp, STRATA_NO_UPDATE_CHECK="1", STRATA_NEMO_READ_LINES="256",
                          STRATA_NEMO_PARK_DIR=str(state / "park"))
        launcher = runpy.run_path(str(ROOT / "nemo-launcher"))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        cfg = dict(launcher["DEFAULT_CFG"], addr=f"127.0.0.1:{port}", park_slots=1,
                   park_disk_gb=2, verbose=True)
        started, message = launcher["start_server"](cfg)
        if not started:
            raise RuntimeError(message)
        proc = launcher["start_server"].__globals__["_child"]
        try:
            for _ in range(360):
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited {proc.returncode}")
                if launcher["http_get_json"](launcher["base_url"](cfg) + "/health", timeout=1)[0] == 200:
                    break
                time.sleep(.5)
            else:
                raise RuntimeError("startup timeout")
            # A separate CLI invocation must recognize the detached engine.
            assert runpy.run_path(str(ROOT / "nemo-launcher"))["read_pid"]() == proc.pid
            exercise(port, state)
        finally:
            try:
                stopped, message = launcher["stop_server"](timeout=20, addr=cfg["addr"])
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                lines = launcher["LOG_FILE"].read_text(errors="replace").splitlines()
                print("\n".join([s for s in lines if "nemochonk cache:" in s][-20:] + lines[-4:]))
        assert stopped and proc.returncode == 0, (message, proc.returncode)
        for label in ("from RAM", "from NVMe", "checksum mismatch", "backing up"):
            assert any(label in line for line in lines), f"missing coverage: {label}"
        assert not list(state.rglob("*.park")), "unclean server shutdown"


if __name__ == "__main__":
    main()
