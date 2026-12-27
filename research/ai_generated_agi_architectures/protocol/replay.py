"""Optional inference rerun with a local llama-server and one verified GGUF."""

import argparse
import hashlib
import json
import socket
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from inputs import read, turns

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ask(host, name, instruction, pattern, limit):
    def post(path, data):
        req = urllib.request.Request(
            host + path, json.dumps(data).encode(), {"Content-Type": "application/json"}
        )
        with opener.open(req, timeout=160) as response:
            return json.load(response)

    started = datetime.now(timezone.utc)
    messages = [{"role": "user", "content": instruction}]
    if pattern is None:
        r = post(
            "/v1/chat/completions",
            {
                "model": name,
                "messages": messages,
                "temperature": 0,
                "seed": 17,
                "max_tokens": limit,
                "stream": False,
            },
        )
        text = r["choices"][0]["message"]["content"]
        reason = r["choices"][0]["finish_reason"]
        usage = {k: r["usage"][k] for k in ["prompt_tokens", "completion_tokens"]}
    else:
        rendered = post("/apply-template", {"messages": messages})["prompt"]
        r = post(
            "/completion",
            {
                "prompt": rendered,
                "temperature": 0,
                "seed": 17,
                "n_predict": limit,
                "stream": False,
                "json_schema": pattern,
                "cache_prompt": False,
            },
        )
        text = r["content"]
        reason = r["stop_type"]
        usage = {
            "prompt_tokens": r["tokens_evaluated"],
            "completion_tokens": r["tokens_predicted"],
        }
        if set(json.loads(text)) != set(pattern["properties"]):
            raise ValueError("Unexpected keys in completion")
    if not text or "<think>" in text or "</think>" in text:
        raise ValueError("Expected a final answer")
    return {
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "prompt_sha256": digest(instruction),
        "stop": reason,
        "usage": usage,
        "output_sha256": digest(text),
        "answer": text,
    }


def run(args, group):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    host = f"http://127.0.0.1:{port}"
    command = [
        str(args.server.resolve()),
        "-m",
        str(args.gguf.resolve()),
        "--alias",
        args.name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "99",
        "-c",
        "4096",
        "-np",
        "1",
        "--jinja",
        "--reasoning",
        "off",
        "--no-webui",
    ]
    p = subprocess.Popen(command, stdin=subprocess.DEVNULL)
    try:
        for _ in range(180):
            if p.poll() is not None:
                raise RuntimeError("llama-server exited")
            try:
                with opener.open(host + "/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError("Model startup")
        return {key: ask(host, args.name, *params) for key, *params in group}
    finally:
        if p.poll() is None:
            p.terminate()
        p.wait(timeout=15)


def main():
    models = json.loads(read("models.json"))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", choices=models)
    ap.add_argument("server", type=Path)
    ap.add_argument("gguf", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    if args.output.exists():
        ap.error("Choose an unused output file")
    h = hashlib.sha256()
    with args.gguf.open("rb") as f:
        for chunk in iter(lambda: f.read(8388608), b""):
            h.update(chunk)
    if h.hexdigest() != models[args.name]["sha256"]:
        ap.error("Model checksum mismatch")
    data = {"name": args.name, "model_sha256": h.hexdigest(), "turns": {}}
    requests = list(turns())
    for group in (requests[:1], requests[1:26], requests[26:]):
        data["turns"].update(run(args, group))
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(data, out, ensure_ascii=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
