#!/usr/bin/env python3
"""Serial Q3 server benchmark. Set NEMO_BIN to compare a retained release."""
import argparse
import hashlib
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
CODE = "Implement a Python LRU cache with a doubly linked list. Include tests and type annotations."
PROSE = "Write a detailed essay about the history of ocean navigation, from early sailors to modern satellites."


def exercise(port, probe, retries, extended=False):
    def ask(tag, prompt, limit=128, temp=0, **options):
        request = dict(model="nemochonk-q3", messages=[dict(role="user", content=prompt)],
                       seed=713, max_tokens=limit, temperature=temp, reasoning_effort="low", **options)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
        start = time.perf_counter()
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(request), {"Content-Type": "application/json"})
            response = conn.getresponse()
            result = json.load(response)
            if response.status != 200:
                raise RuntimeError(result)
        finally:
            conn.close()
        ms = 1000 * (time.perf_counter() - start)
        msg = json.dumps(result["choices"][0]["message"], sort_keys=True).encode()
        print(json.dumps(dict(tag=tag, wall_ms=round(ms, 2), digest=hashlib.sha256(msg).hexdigest()[:16],
                              **result["timings"])), flush=True)

        return result["timings"]

    ask("warmup", "Explain the water cycle.", 48)

    def retry_sweep():
        # Bracket the 128-token checkpoint threshold in the same process.
        for n in (53, 54, 55, 56, 57):
            # Match the replay prefix to avoid short side-request isolation.
            text = ("4" if extended else "2") + " 1" * n + " Repeat the first number."
            prime = ask("prime", text, 1)
            for _ in range(10):
                retry = ask("retry", text, 1)
                if retry["prompt_n"] or retry["cache_n"] != prime["prompt_n"] + prime["cache_n"]:
                    raise RuntimeError(f"unconfirmed exact hit: {retry}")

    if retries:
        retry_sweep()
        return
    if probe:
        ask("code", CODE)
        ask("prose", PROSE)
        ask("sample", CODE, temp=1, top_p=1, min_p=.005)
        ask("repeat", "Generate 100 Python assignment statements like row_1 = table.get(1), row_2 = table.get(2). One per line.", 256)
        ask("sample_prose", PROSE, temp=1, top_p=1, min_p=.005)
        tool = dict(type="function", function=dict(name="weather", description="Look up weather",
                    parameters=dict(type="object", properties={"city": {"type": "string"}})))
        for policy in ("auto", "none"):
            ask("tool_" + policy, CODE, tools=[tool], tool_choice=policy)
        return
    for _ in range(3):
        ask("code", CODE)
        ask("prose", PROSE)
        ask("sample", CODE, temp=1, top_p=1, min_p=.005)
    ask("json", "Write 50 different city names in a JSON object under the key cities.", 128,
        response_format={"type": "json_object"})
    prompts = [digit + " 1" * 1050 + " Repeat the first number." for digit in "234"]
    for p in prompts:
        ask("cold", p, 1)
    for _ in range(3):
        ask("ram", prompts[1], 1)
        ask("disk", prompts[0], 1)
        ask("exact", prompts[0], 1)
        ask("rotate", prompts[2], 1)
        prompts[0], prompts[1] = prompts[1], prompts[0]
    ask("long", prompts[2], 128)
    ask("side", "Suggest a title.", 12)
    ask("replay", prompts[2], 128)
    if extended:
        retry_sweep()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--retries", action="store_true", help="time repeated exact hits without a pending spill")
    modes.add_argument("--probe", action="store_true", help="short decode sweep including repetitive code")
    modes.add_argument("--extended", action="store_true", help="run comparison then retry sweep on the same engine")
    parser.add_argument("--plain", action="store_true", help="disable DFlash2")
    parser.add_argument("--head", type=int, default=131072, choices=(65536, 131072))
    args = parser.parse_args()
    if subprocess.run(["pgrep", "-x", "rustingstrata"], stdout=subprocess.DEVNULL).returncode != 1:
        raise SystemExit("Stop the existing engine before benchmarking.")
    with tempfile.TemporaryDirectory(prefix="nemo-speed-", dir=ROOT / "target") as tmp:
        os.environ.update(XDG_STATE_HOME=tmp, STRATA_NEMO_PARK_DIR=str(Path(tmp) / "park"),
                          STRATA_DFLASH_PROF="1", STRATA_DFLASH_VERIFY_PROF="1", STRATA_NO_UPDATE_CHECK="1")
        ns = runpy.run_path(str(ROOT / "nemo-launcher"))["start_server"].__globals__
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        cfg = dict(ns["DEFAULT_CFG"], addr=f"127.0.0.1:{port}", park_slots=1, verbose=True,
                   dflash=not args.plain, suffix=not args.plain, dflash_head_rows=args.head)
        print(ns["BIN_PATH"], cfg, flush=True)
        ok, msg = ns["start_server"](cfg)
        if not ok:
            raise RuntimeError(msg)
        proc = ns["_child"]
        try:
            for _ in range(360):
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited {proc.returncode}")
                if ns["http_get_json"](ns["base_url"](cfg) + "/health", timeout=1)[0] == 200:
                    break
                time.sleep(.5)
            else:
                raise RuntimeError("startup timeout")
            print(Path(f"/proc/{proc.pid}/cmdline").read_bytes().rstrip(b"\0").split(b"\0"), os.sched_getaffinity(proc.pid), flush=True)
            exercise(port, args.probe, args.retries, args.extended)
        finally:
            try:
                stopped, msg = ns["stop_server"](timeout=20, addr=cfg["addr"])
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                for line in ns["LOG_FILE"].read_text(errors="replace").splitlines():
                    if any(s in line for s in ("resident on GPU", "expert coverage", "zero-copy mapped", "lack mapped", "PRIORITY",
                                               "dflash2:", "host prof", "nemochonk cache:", "stopped")):
                        print(line)
        if not stopped or proc.returncode != 0:
            raise RuntimeError(msg)


if __name__ == "__main__":
    main()
