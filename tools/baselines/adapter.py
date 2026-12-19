"""Loopback-only streaming adapter for the single-sequence Rust worker."""

import json
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream


class LocalHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/health" or worker.poll() is not None:
            self.send_error(503)
            return
        self.send_response(200)
        self.end_headers()

    def do_POST(self) -> None:
        if (
            self.path != "/completion"
            or self.headers.get("Content-Type") != "application/json"
            or self.headers.get("Origin")
        ):
            self.send_error(403)
            return
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size < 65536:
                raise ValueError("bad length")
            payload = json.loads(self.rfile.read(size))
            ids = payload["prompt"]
            limit = payload["n_predict"]
            if not (
                isinstance(ids, list)
                and ids
                and all(type(i) is int and 0 <= i < 262144 for i in ids)
                and type(limit) is int
                and 1 <= limit <= 2048 - len(ids)
            ):
                raise ValueError("bad token request")
        except (KeyError, ValueError, TypeError):
            self.send_error(400)
            return
        stop = [] if payload.get("ignore_eos") else [1, 106, 50]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        decoder = DecodeStream(skip_special_tokens=True)
        print(
            json.dumps(
                {
                    "ids": ids,
                    "stop": stop,
                    "limit": limit,
                    "serial": payload.get("serial") is True,
                }
            ),
            file=worker.stdin,
            flush=True,
        )
        for _ in range(limit + 1):
            line = worker.stdout.readline()
            if not line:
                raise RuntimeError("Rust worker exited")
            event = json.loads(line)
            if "finish" in event:
                self.emit(
                    {
                        "stop": True,
                        "lookup": event.get("lookup"),
                        "tokens": [],
                        "content": "",
                        "tokens_evaluated": event["input_count"],
                        "prompt": tok.decode(ids, skip_special_tokens=False),
                        "truncated": False,
                        "stop_type": "eos" if event["finish"] == "stop" else "limit",
                    }
                )
                return
            token = event["token"]
            self.emit(
                {
                    "tokens": [token],
                    "content": decoder.step(tok, token) or "",
                    "stop": False,
                }
            )
        raise RuntimeError("Missing termination event")

    def emit(self, event: dict) -> None:
        self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())


if __name__ == "__main__":
    tok = Tokenizer.from_file("data/gemma/tokenizer.json")
    with subprocess.Popen(
        [
            "target/release/worker",
            "data/gemma/model.safetensors",
            *sys.argv[2:],
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as worker:
        if worker.stdout.readline().strip() != "ready":
            raise RuntimeError("Model initialization failed")
        with HTTPServer(("127.0.0.1", int(sys.argv[1])), LocalHandler) as server:
            server.serve_forever()
