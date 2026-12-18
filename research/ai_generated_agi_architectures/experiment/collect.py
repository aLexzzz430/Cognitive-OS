"""One model, 13 independent user messages. Local llama-server, no remote endpoint."""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import secrets
import socket
import subprocess
import time
import urllib.request
import urllib.error

from protocol import questions

SETTINGS = {"temperature": 0, "seed": 73019, "stream": False, "cache_prompt": False}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def collect(binary: Path, model: Path, slug: str, out: Path):
    if not slug.isalnum():
        raise ValueError("invalid model id")
    out.mkdir(parents=True, exist_ok=False)
    key = secrets.token_urlsafe()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    args = [str(binary.resolve()), "-m", str(model.resolve()), "-a", slug,
            "--host", "127.0.0.1", "--port", str(port), "--api-key", key,
            "--offline", "--no-webui", "--parallel", "1", "--ctx-size", "4096",
            "--threads", "4", "--jinja", "--reasoning", "off"]
    process = subprocess.Popen(args, stdout=subprocess.DEVNULL)
    try:
        for _ in range(360):
            if process.poll() is not None:
                raise RuntimeError("server launch failed")
            try:
                with opener.open(base + "/health", timeout=2) as r:
                    if json.load(r).get("status") == "ok":
                        break
            except OSError:
                time.sleep(0.25)
        else:
            raise TimeoutError("local server did not become ready")
        records = []
        for case, prompt, limit in questions():
            payload = {**SETTINGS, "max_tokens": limit, "model": slug,
                       "messages": [{"role": "user", "content": prompt}]}
            req = urllib.request.Request(base + "/v1/chat/completions",
                json.dumps(payload).encode(), {"Authorization": "Bearer " + key,
                                                "Content-Type": "application/json"})
            started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
            try:
                with opener.open(req, timeout=480) as response:
                    data = json.load(response)
            except urllib.error.HTTPError as e:
                raise RuntimeError(e.read(300).decode(errors="replace")) from e
            choice = data["choices"][0]
            content = choice["message"]["content"]
            if not isinstance(content, str):
                raise TypeError("non-text completion")
            raw = content.encode("utf-8")
            (out / (case + ".txt")).write_bytes(raw)
            records.append({"id": case, "utc": started, "input_sha256": sha(prompt.encode()),
                "output_sha256": sha(raw), "finish": choice["finish_reason"],
                "input_tokens": data["usage"]["prompt_tokens"],
                "output_tokens": data["usage"]["completion_tokens"]})
            print(slug, case, choice["finish_reason"], len(raw), flush=True)
        (out / "record.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("slug")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    collect(args.server, args.model, args.slug, args.out)
