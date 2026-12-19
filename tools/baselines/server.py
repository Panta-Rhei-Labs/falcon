"""Collect one server block of GSM8K answers or fixed-length timings."""

import json
import os
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pynvml


def command(engine: str, port: int, extra: list[str]) -> list[str]:
    bind = ["--host", "127.0.0.1", "--port", str(port)]
    if engine == "rust":
        return ["data/venv/bin/python", "tools/baselines/adapter.py", str(port), *extra]
    if engine == "vllm":
        return [
            "data/venv/bin/vllm",
            "serve",
            "data/gemma",
            *bind,
            "--served-model-name",
            "gemma",
            "--language-model-only",
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "2048",
            "--max-num-seqs",
            "1",
            "--max-num-batched-tokens",
            "256",
            "--enforce-eager",
            "--no-enable-prefix-caching",
            "--kv-cache-memory-bytes",
            "268435456",
            "--generation-config",
            "vllm",
            *extra,
        ]
    return [
        "data/llama-bin/llama-server",
        "-m",
        "data/gemma-bf16.gguf",
        *bind,
        "-ngl",
        "all",
        "-c",
        "2048",
        "-np",
        "1",
        *([] if "-b" in extra else ["-b", "256"]),
        *([] if "-ub" in extra else ["-ub", "256"]),
        "--fit",
        "off",
        "--no-webui",
        *extra,
    ]


def generate(
    url: str,
    engine: str,
    out: Path,
    phases: dict[str, float],
    fixed: dict | None = None,
    question: dict | None = None,
    limit: int = 128,
) -> dict:
    prompt = fixed or question
    if prompt is None:
        raise ValueError("missing prompt")
    ids = prompt["ids"]
    max_tokens = prompt.get("max_tokens", 1024)
    is_vllm = engine == "vllm"
    route = "/v1/completions" if is_vllm else "/completion"
    params = {"prompt": ids, "temperature": 0, "stream": True, "seed": 0}
    if is_vllm:
        params.update(
            model="gemma",
            max_tokens=limit if fixed else max_tokens,
            ignore_eos=bool(fixed),
            return_token_ids=True,
            stop_token_ids=[] if fixed else prompt["stop"],
            add_special_tokens=False,
        )
    else:
        params.update(
            n_predict=limit if fixed else max_tokens,
            ignore_eos=bool(fixed),
            cache_prompt=False,
            return_tokens=True,
            stop=[] if fixed else ["<turn|>", "<eos>", "<|tool_response>"],
        )
    (out / "request.json").write_text(json.dumps(params))
    req = urllib.request.Request(
        url + route, json.dumps(params).encode(), {"Content-Type": "application/json"}
    )
    tokens, chunks = [], []
    reason = None
    count = None
    phases["prefill"] = time.monotonic()
    with (
        (out / "stream.jsonl").open("w") as stream,
        urllib.request.urlopen(req, timeout=180) as resp,
    ):
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            now = time.monotonic()
            event = json.loads(raw)
            print(json.dumps({"t": now, "event": event}), file=stream)
            if "error" in event:
                raise RuntimeError(event["error"])
            if is_vllm:
                if not event["choices"]:
                    continue
                choice = event["choices"][0]
                actual = event.get("prompt_token_ids", choice.get("prompt_token_ids"))
                if actual is not None:
                    if actual != ids:
                        raise ValueError("Prompt ID mismatch")
                    count = len(actual)
                frag = choice["text"]
                batch = choice.get("token_ids") or []
                reason = choice.get("finish_reason") or reason
            else:
                frag = event["content"]
                batch = event.get("tokens", [])
                if event.get("stop"):
                    if event["prompt"] != prompt["text"] or event["truncated"]:
                        raise ValueError(
                            "llama.cpp rendered a different or truncated prompt"
                        )
                    count = event["tokens_evaluated"]
                    reason = event["stop_type"]
            if batch:
                phases.setdefault("decode", now)
                phases["last_token"] = now
            tokens.extend(batch)
            chunks.append(frag)
    text = "".join(chunks)
    record = {
        "engine": engine,
        "input_sha256": prompt["sha256"],
        "input_count": count,
        "tokens": tokens,
        "text": text,
        "finish": reason,
    }
    (out / "clock.json").write_text(json.dumps(phases))
    (out / "answer.json").write_text(json.dumps(record, indent=2) + "\n")
    if fixed:
        if (
            count != len(ids)
            or len(tokens) != limit
            or reason not in ("length", "limit")
            or not text.strip()
        ):
            raise ValueError(
                f"Expected {len(ids)} + {limit}, got {count} + {len(tokens)}, {reason}"
            )
        return {
            "id": prompt["sha256"],
            "input_tokens": count,
            "output_tokens": len(tokens),
            "ok": True,
            "ttft_ms": (phases["decode"] - phases["prefill"]) * 1000,
            "elapsed_ms": (phases["last_token"] - phases["prefill"]) * 1000,
        }
    if question:
        if count != len(ids) or not tokens or len(tokens) > max_tokens:
            raise ValueError("Wrong input or output length")
        if reason in ("length", "limit") and len(tokens) == max_tokens:
            finish = "length"
        elif reason in ("stop", "word", "eos") and tokens[-1] in prompt["stop"]:
            finish = "stop"
        else:
            raise ValueError(f"Unexpected termination {reason} at token {tokens[-1]}")
        return {
            "id": prompt["id"],
            "text": text,
            "finish": finish,
            "input_sha256": prompt["sha256"],
            "output_tokens": len(tokens),
            "elapsed_ms": (phases["last_token"] - phases["prefill"]) * 1000,
        }


FLAGS = {
    "rust": ["--mtp", "data/assistant/model.safetensors", "10"],
    "llama": [
        "-b",
        "512",
        "-ub",
        "512",
        "--spec-type",
        "draft-mtp",
        "--spec-draft-model",
        "data/assistant-bf16.gguf",
        "--spec-draft-n-max",
        "6",
    ],
    "vllm": [
        "--cpu-offload-gb",
        "0.25",
        "--speculative-config",
        json.dumps(
            {"method": "mtp", "model": "data/assistant", "num_speculative_tokens": 10},
            separators=(",", ":"),
        ),
    ],
}


@contextmanager
def server(engine: str, out: Path):
    import fcntl

    with open("/tmp/local-inference-ultrafast-gpu0.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with launch(engine, out) as url:
            yield url


@contextmanager
def launch(engine: str, out: Path):
    out.mkdir(exist_ok=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    argv = command(engine, port, FLAGS[engine])
    (out / "command.json").write_text(json.dumps(argv, indent=2))
    env = dict(
        os.environ,
        VLLM_NO_USAGE_STATS="1",
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="4",
        VLLM_HOST_IP="127.0.0.1",
        CUDA_VISIBLE_DEVICES="0",
    )
    if engine == "llama":
        env["LD_LIBRARY_PATH"] = str(Path("data/llama-bin").resolve())
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    # A just-stopped server's GPU context can outlive its parent briefly.
    for _ in range(50):
        if not pynvml.nvmlDeviceGetComputeRunningProcesses(gpu):
            break
        time.sleep(0.1)
    else:
        raise RuntimeError("Another compute process owns the GPU")
    stop = threading.Event()
    samples = []
    phases = {"start": time.monotonic()}

    def sample() -> None:
        while not stop.is_set():
            info = pynvml.nvmlDeviceGetMemoryInfo(gpu)
            samples.append((time.monotonic(), info.used, info.free))
            stop.wait(0.01)

    monitor = threading.Thread(target=sample)
    with (out / "server.log").open("w") as log:
        proc = subprocess.Popen(
            argv, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        monitor.start()
        try:
            while time.monotonic() - phases["start"] < 360:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"Server exited with {proc.returncode}, see {out}/server.log"
                    )
                try:
                    with urllib.request.urlopen(url + "/health", timeout=1) as r:
                        if r.status == 200:
                            break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(0.2)
            else:
                raise TimeoutError("Server did not become ready")
            phases["ready"] = time.monotonic()
            yield url
        finally:
            stop.set()
            monitor.join()
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            (out / "memory.json").write_text(
                json.dumps({"phases": phases, "samples": samples})
            )
            pynvml.nvmlShutdown()
