"""Single-GPU, closed-loop streaming benchmark for Qwen2.5."""

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import random
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import aiohttp

from report import report

MODEL = "Qwen/Qwen2.5-7B-Instruct"
REV = "a09a35458c702b33eeacc393d103063234e8bc28"
CLOCK = time.perf_counter
PROFILES = {
    "smoke": ([1, 4], 4, 1),
    "quick": ([1, 4, 16, 32, 64], 64, 1),
    "full": ([1, 2, 4, 8, 16, 32, 64, 128], 256, 3),
}


def cases(profile, repeats):
    levels, count, _ = PROFILES[profile]
    for r in range(1, repeats + 1):
        for c in levels:
            n = {"smoke": 4, "quick": max(16, 3 * c), "full": max(64, 8 * c)}[profile]
            yield {
                "kind": "sweep",
                "rep": r,
                "concurrency": c,
                "n": n,
                "shared": 0,
                "inputs": 1024,
                "outputs": 16 if profile == "smoke" else 256,
                "apc": True,
            }
        for shared in [0, 2048] if profile == "smoke" else [0, 1024, 2048]:
            for apc in (False, True):
                yield {
                    "kind": "prefix",
                    "rep": r,
                    "concurrency": min(16, count),
                    "n": count,
                    "shared": shared,
                    "inputs": 2176,
                    "outputs": 16 if profile == "smoke" else 128,
                    "apc": apc,
                }


def prompts(case, seed):
    # Same IDs across paired arms. Separate seeds avoid reuse across test cells.
    rng = random.Random(
        f"{seed}-{case['kind']}-{case['rep']}-{case['concurrency']}-{case['shared']}"
    )

    def tokens(n):
        return rng.choices(range(1000, 30000), k=n)

    prefix = tokens(case["shared"])
    return [prefix + tokens(case["inputs"] - len(prefix)) for _ in range(case["n"] + 1)]


async def request(session, url, body):
    start = CLOCK()
    first = last = usage = None
    seen = 0
    done = False
    async with session.post(
        url + "/v1/completions", data=body, headers={"Content-Type": "application/json"}
    ) as response:
        if response.status != 200:
            raise RuntimeError((await response.text())[:1000])
        async for line in response.content:
            now = CLOCK()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            obj = json.loads(data)
            if "error" in obj:
                raise RuntimeError(obj["error"])
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj["choices"]:
                ids = choice.get("token_ids") or []
                if ids:
                    first = first or now
                    last = now
                    seen += len(ids)
    if not done or not usage or seen < 2 or usage["completion_tokens"] != seen:
        raise RuntimeError(f"Incomplete stream: {seen} tokens, usage={usage}")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return {
        "ttft_ms": (first - start) * 1000,
        "tpot_ms": (last - first) * 1000 / (seen - 1),
        "e2e_ms": (last - start) * 1000,
        "cached": cached,
        "inputs": usage["prompt_tokens"],
        "outputs": seen,
    }


async def measure(url, case, seed):
    bodies = [
        json.dumps(
            {
                "model": MODEL,
                "prompt": p,
                "temperature": 0,
                "ignore_eos": True,
                "max_tokens": case["outputs"],
                "stream": True,
                "return_token_ids": True,
                "stream_options": {"include_usage": True},
            },
            separators=(",", ":"),
        ).encode()
        for p in prompts(case, seed)
    ]
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0),
        timeout=aiohttp.ClientTimeout(total=600),
    ) as session:

        async def one(i):
            row = await request(session, url, bodies[i])
            if (row["inputs"], row["outputs"]) != (case["inputs"], case["outputs"]):
                raise ValueError(f"Token count mismatch: {row}")
            return dict(index=i, **row)

        await one(0)  # Prime the shared prefix with a distinct suffix outside timing.
        queue = iter(range(1, len(bodies)))
        rows = []

        async def worker():
            for i in queue:
                rows.append(await one(i))

        start = CLOCK()
        async with asyncio.TaskGroup() as group:
            for _ in range(case["concurrency"]):
                group.create_task(worker())
        elapsed = CLOCK() - start
    if len(rows) != case["n"]:
        raise RuntimeError("Missing requests")
    return {"case": case, "seconds": elapsed, "requests": rows}


def select_port(requested):
    # Ask the kernel for a free port on each launch, including APC transitions.
    with socket.socket() as s:
        if requested:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", requested))
        s.listen()
        return s.getsockname()[1]


@contextlib.contextmanager
def server(root, apc, args):
    port = select_port(args.port)
    url = f"http://127.0.0.1:{port}"
    cmd = [
        "vllm",
        "serve",
        MODEL,
        "--revision",
        REV,
        "--tokenizer-revision",
        REV,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        str(args.memory),
        "--enable-prompt-tokens-details",
        "--enable-prefix-caching" if apc else "--no-enable-prefix-caching",
    ]
    log = root / ("server-on.log" if apc else "server-off.log")
    print("Starting", " ".join(cmd), "log:", log)
    with log.open("a") as f:
        print(" ".join(cmd), file=f, flush=True)
        proc = subprocess.Popen(
            cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            deadline = CLOCK() + args.timeout
            while CLOCK() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited. Check {log}")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=3) as res:
                        if res.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(3)
            else:
                raise TimeoutError(f"Server startup timeout. Check {log}")
            yield url
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                pass
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            time.sleep(4)


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2))
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=[*PROFILES, "report"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--memory", type=float, default=0.90)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Local port (0 selects a free port per launch)",
    )
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--off-first", action="store_true")
    parser.add_argument("--ttft", type=float, default=1000, help="p99 TTFT budget, ms")
    parser.add_argument("--tpot", type=float, default=50, help="p99 TPOT budget, ms")
    args = parser.parse_args()
    if args.profile == "report":
        if not args.out:
            parser.error("report needs --out results/NAME")
        return report(args.out, args.ttft, args.tpot)
    if not 0 < args.memory < 1 or (args.repeats is not None and args.repeats < 1):
        parser.error("Invalid memory fraction or repeats")
    # Release the probe's CUDA context before vLLM reserves memory.
    probe = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-c",
                """
import torch, json, sys
if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability()[0] < 8:
    sys.exit("Expose one Ampere or newer NVIDIA GPU")
print(json.dumps([torch.cuda.get_device_name(),torch.version.cuda]))
""",
            ],
            text=True,
        )
    )
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,uuid,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    )
    root = args.out or Path("results") / args.profile
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    repeats = args.repeats or PROFILES[args.profile][2]
    plan = list(cases(args.profile, repeats))
    config = {
        "model": MODEL,
        "revision": REV,
        "seed": args.seed,
        "profile": args.profile,
        "gpu": gpu,
        "device": probe[0],
        "cuda": probe[1],
        "off_first": args.off_first,
        "python": sys.version,
        "memory": args.memory,
        "plan": plan,
        "packages": subprocess.check_output(
            ["uv", "pip", "freeze", "--python", sys.executable], text=True
        ),
        "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    meta = root / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != config:
        sys.exit("Configuration changed. Use a new --out results/NAME")
    save(meta, config)
    print(gpu, "Results:", root)
    for apc in (False, True) if args.off_first else (True, False):
        pending = [
            (i, c)
            for i, c in enumerate(plan)
            if c["apc"] == apc and not (raw / f"{i:03}.json").exists()
        ]
        if not pending:
            continue
        with server(root, apc, args) as url:
            warm = dict(
                pending[0][1], kind="warm", n=4, concurrency=4, outputs=16, shared=0
            )
            asyncio.run(measure(url, warm, args.seed))
            for i, c in pending:
                print(f"{i:03}", c)
                result = asyncio.run(measure(url, c, args.seed))
                save(raw / f"{i:03}.json", result)
                print(
                    round(c["n"] * c["outputs"] / result["seconds"], 1), "output tok/s"
                )
                report(root, args.ttft, args.tpot, plot=False)
    report(root, args.ttft, args.tpot)


if __name__ == "__main__":

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    main()
