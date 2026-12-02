"""Capture one independent local generation per model and preserve its text verbatim."""

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

HERE = Path(__file__).resolve().parent
HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
MODELS = (
    "smollm2:1.7b", "granite3.3:2b", "llama3.2:3b", "qwen2.5:3b",
    "phi3.5:3.8b", "gemma3:4b", "mistral:7b", "olmo2:7b",
)
OPTIONS = {"seed": 20261202, "temperature": 0.2, "num_ctx": 4096, "num_predict": 1600}


def api(route: str, payload: dict[str, Any]) -> dict[str, Any]:
    base = HOST if "://" in HOST else "http://" + HOST
    response = requests.post(f"{base}/api/{route}", json=payload, timeout=(15, 3600))
    response.raise_for_status()
    body = response.json()
    if "error" in body:
        raise RuntimeError(str(body["error"]))
    return body


def capture(tag: str, prompt: str) -> None:
    name = tag.replace(":", "-")
    answer = HERE / "raw_outputs" / f"{name}.txt"
    record = HERE / "provenance" / f"{name}.json"
    if answer.is_file() and record.is_file():
        previous = json.loads(record.read_text(encoding="utf-8"))
        if hashlib.sha256(answer.read_bytes()).hexdigest() != previous["answer_sha256"]:
            raise ValueError(f"Saved answer does not match its collection record: {tag}")
        return
    print(f"Pulling {tag}", flush=True)
    api("pull", {"model": tag, "stream": False})
    base = HOST if "://" in HOST else "http://" + HOST
    listing = requests.get(f"{base}/api/tags", timeout=15)
    listing.raise_for_status()
    model = next(m for m in listing.json()["models"] if m["name"] == tag)
    print(f"Generating {tag}", flush=True)
    result = api("generate", {"model": tag, "prompt": prompt, "options": OPTIONS,
                              "stream": False, "keep_alive": 0})
    if not result.get("done") or not result.get("response", "").strip():
        raise RuntimeError(f"Model returned no complete response: {tag}")
    raw = result["response"].encode("utf-8")
    meta = {key: result.get(key) for key in ("created_at", "done_reason", "eval_count",
                                              "prompt_eval_count", "eval_duration")}
    meta.update(model=tag, manifest_digest=model["digest"], details=model["details"],
                answer_sha256=hashlib.sha256(raw).hexdigest(),
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                collected_at=datetime.now(timezone.utc).isoformat(), options=OPTIONS)
    answer.write_bytes(raw)
    record.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Stored {tag}: {len(raw)} bytes; stop={meta['done_reason']}", flush=True)


def main() -> None:
    (HERE / "raw_outputs").mkdir(exist_ok=True)
    (HERE / "provenance").mkdir(exist_ok=True)
    prompt = (HERE / "prompts.md").read_text(encoding="utf-8").strip()
    for tag in MODELS:
        capture(tag, prompt)


if __name__ == "__main__":
    main()
