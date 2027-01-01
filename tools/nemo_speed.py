#!/usr/bin/env python3
"""Serial Q3 server benchmark. Set NEMO_BIN to compare a retained release."""
import argparse
import hashlib
import http.client
import json
import os
import platform
from pathlib import Path
import runpy
import socket
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
CODE = "Implement a Python LRU cache with a doubly linked list. Include tests and type annotations."
PROSE = "Write a detailed essay about the history of ocean navigation, from early sailors to modern satellites."


def staging_summary(lines):
    """Aggregate rounded engine counters by batch length, excluding resident layers."""
    groups = {}
    for line in lines:
        _, marker, data = line.partition("STAGE_PROF nt=")
        if not marker:
            continue
        fields = dict(word.split("=", 1) for word in ("nt=" + data).split() if "=" in word)
        mats = int(fields["staged_mats"])
        if not mats:
            continue
        group = groups.setdefault(fields["nt"], dict(calls=0, matrices=0, hits=0, copied_mib=0, upload_ms=0))
        group["calls"] += 1
        group["matrices"] += mats
        group["hits"] += int(fields["hits"])
        group["copied_mib"] = round(group["copied_mib"] + float(fields["staged_MiB"]), 1)
        group["upload_ms"] = round(group["upload_ms"] + float(fields["upload"]), 2)
    return groups


def first_token(port):
    """Time the first nonempty generated delta, excluding role and progress events."""
    payload = dict(model="nemochonk-q3", messages=[dict(role="user", content="Describe an alpine lake.")],
                   temperature=0, max_tokens=32, reasoning_effort="low", stream=True)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    start = time.perf_counter()
    first = timings = None
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(response.read()[:512])
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                if first is None and (delta.get("content") or delta.get("reasoning_content")):
                    first = 1000 * (time.perf_counter() - start)
            if "timings" in event:
                timings = event["timings"]
                request_id = event["id"]
    finally:
        conn.close()
    if first is None or timings is None:
        raise RuntimeError("stream missing generated text or final timings")
    print(json.dumps(dict(tag="stream", request_id=request_id, first_token_ms=round(first, 2),
                          wall_ms=round(1000 * (time.perf_counter() - start), 2), **timings)), flush=True)


def exercise(port, probe, retries, extended=False, prose=False):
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
        choice = result["choices"][0]
        message = choice["message"]
        if options.get("tool_choice") == "none" and message.get("tool_calls"):
            raise RuntimeError("tool_choice=none returned tool calls")
        if tag == "json" and choice["finish_reason"] == "stop":
            if not isinstance(json.loads(message["content"]), dict):
                raise RuntimeError("expected a JSON object")
        timing = result["timings"]
        expected = {"ram": "RAM", "disk": "NVMe", "cold": "cold"}.get(tag)
        eligible = expected is None or timing.get("cache_source") == expected
        if tag in ("exact", "retry"):
            eligible = timing["prompt_n"] == 0 and timing["cache_n"] > 0
        if tag == "json" and choice["finish_reason"] != "stop":
            eligible = False
        msg = json.dumps(message, sort_keys=True).encode()
        print(json.dumps(dict(tag=tag, request_id=result["id"], eligible=eligible, wall_ms=round(ms, 2), digest=hashlib.sha256(msg).hexdigest()[:16],
                              **result["timings"])), flush=True)

        return result["timings"]

    ask("warmup", "Explain the water cycle.", 48)

    if prose:
        essays = [
            ask("prose", PROSE),
            ask("prose_climate", "Explain how mountains shape climate and rainfall in a detailed essay."),
            ask("prose_libraries", "Write a detailed essay about the origins of libraries and their role in society."),
        ]
        seconds = sum(t["predicted_ms"] for t in essays) / 1000
        print(json.dumps(dict(greedy_prose_tps=sum(t["predicted_n"] for t in essays) / seconds,
                              min_prose_tps=min(t["predicted_per_second"] for t in essays))), flush=True)
        ask("sample_prose", PROSE, temp=1, top_p=1, min_p=.005)
        return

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
        first_token(port)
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
    ask("json", "Write five different city names in a JSON object under the key cities.", 256,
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
    modes.add_argument("--prose", action="store_true", help="three greedy essays and one sampled essay")
    parser.add_argument("--preload-layers", type=int)
    parser.add_argument("--stage-mb", type=int, help="cap each of two staging slots in MiB for this run")
    parser.add_argument("--stage-prof", action="store_true", help="report staged copies and upload time by batch length")
    parser.add_argument("--hot-mb", type=int, help="cap the staged expert cache in MiB for this run")
    parser.add_argument("--block", dest="dflash_block", type=int)
    modes.add_argument("--probe", action="store_true", help="short decode sweep including repetitive code")
    modes.add_argument("--extended", action="store_true", help="run comparison then retry sweep on the same engine")
    parser.add_argument("--plain", action="store_true", help="disable DFlash2")
    parser.add_argument("--head", type=int, default=131072, choices=(65536, 131072))
    parser.add_argument("--zero-copy-mb", type=int, help="override the expert mapping cap in MiB for this run")
    parser.add_argument("--profile", help="use a named nemo-launcher profile before explicit overrides")
    parser.add_argument("--ctx", type=int)
    parser.add_argument("--chunk", type=int)
    parser.add_argument("--gpu-fraction")
    parser.add_argument("--icd", type=Path, help="Vulkan ICD manifest for this process only")
    args = parser.parse_args()
    if args.stage_prof:
        os.environ["STRATA_NEMO_STAGE_PROF"] = "1"
    if args.stage_mb is not None:
        if not 1 <= args.stage_mb <= 4096:
            parser.error("--stage-mb must be between 1 and 4096")
        os.environ["STRATA_NEMO_STAGE_MB"] = str(args.stage_mb)
    if args.icd:
        if not args.icd.is_file():
            parser.error("ICD manifest does not exist")
        os.environ["VK_DRIVER_FILES"] = str(args.icd.resolve())
    if args.zero_copy_mb is not None and not 0 <= args.zero_copy_mb <= 10_000_000:
        parser.error("--zero-copy-mb must be between 0 and 10000000")
    if subprocess.run(["pgrep", "-x", "rustingstrata"], stdout=subprocess.DEVNULL).returncode != 1:
        raise SystemExit("Stop the existing engine before benchmarking.")
    with tempfile.TemporaryDirectory(prefix="nemo-speed-", dir=ROOT / "target") as tmp:
        os.environ.update(XDG_STATE_HOME=tmp, STRATA_NEMO_PARK_DIR=str(Path(tmp) / "park"),
                          STRATA_NO_UPDATE_CHECK="1")
        if not args.prose:
            os.environ.update(STRATA_DFLASH_PROF="1", STRATA_DFLASH_VERIFY_PROF="1")
        ns = runpy.run_path(str(ROOT / "nemo-launcher"))["start_server"].__globals__
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        cfg = dict(ns["DEFAULT_CFG"], addr=f"127.0.0.1:{port}", park_slots=1, verbose=not args.prose)
        if args.profile:
            if args.profile not in ns["PROFILES"]:
                parser.error(f"unknown launcher profile: {args.profile}")
            cfg.update(ns["PROFILES"][args.profile])
        cfg["dflash_head_rows"] = args.head
        if args.plain:
            cfg.update(dflash=False, suffix=False)
        for key in ("zero_copy_mb", "hot_mb", "ctx", "chunk", "gpu_fraction", "preload_layers", "dflash_block"):
            if getattr(args, key) is not None:
                cfg[key] = getattr(args, key)
        if err := ns["validate_cfg"](cfg):
            parser.error(err)
        env = ns["build_env"](cfg)
        memory_env = {k: env.get(k) for k in ("STRATA_NEMO_STAGE_MB", "STRATA_NEMO_RUNTIME_CACHE",
                                             "STRATA_NEMO_STAGE_CACHE", "NEMO_SWAP_POLICY")}
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        print(json.dumps(dict(revision=revision.stdout.strip(), platform=platform.platform(),
                              binary=str(ns["BIN_PATH"]), settings=cfg, memory_env=memory_env,
                              icd=os.getenv("VK_DRIVER_FILES"), aurora_before=ns["aurora_memory"](),
                              model=os.getenv("NEMO_MODEL", "NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"),
                              draft=env.get("NEMO_DRAFT_MODEL", "dflash2-nemochonk") if cfg["dflash"] else None)), flush=True)
        ok, msg = ns["start_server"](cfg)
        if not ok:
            raise RuntimeError(msg)
        proc = ns["_child"]
        try:
            for _ in range(360):
                if proc.poll() is not None:
                    print("\n".join(ns["LOG_FILE"].read_text(errors="replace").splitlines()[-12:]), flush=True)
                    raise RuntimeError(f"server exited {proc.returncode}")
                if ns["http_get_json"](ns["base_url"](cfg) + "/health", timeout=1)[0] == 200:
                    break
                time.sleep(.5)
            else:
                raise RuntimeError("startup timeout")
            print(Path(f"/proc/{proc.pid}/cmdline").read_bytes().rstrip(b"\0").split(b"\0"), os.sched_getaffinity(proc.pid), flush=True)
            print(json.dumps({"memory_ready": ns["read_mem_psi"](), "aurora_ready": ns["aurora_memory"]()}), flush=True)
            exercise(port, args.probe, args.retries, args.extended, args.prose)
        finally:
            try:
                stopped, msg = ns["stop_server"](timeout=20, addr=cfg["addr"])
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                lines = ns["LOG_FILE"].read_text(errors="replace").splitlines()
                if args.stage_prof:
                    print(json.dumps({"staging_by_nt": staging_summary(lines)}))
                for line in lines:
                    if any(s in line for s in ("Borealis Mesa", "GPU 0:", "zero-copy admission reserve",
                                               "effective context", "resident on GPU", "expert coverage", "zero-copy mapped", "lack mapped", "PRIORITY",
                                               "dflash2:", "host prof", "nemochonk cache:", "stopped")):
                        print(line)
        if not stopped or proc.returncode != 0:
            raise RuntimeError(msg)


if __name__ == "__main__":
    main()
