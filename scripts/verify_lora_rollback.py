"""Verify a behavioral LoRA rollback against a real local HTTP service and cold restart."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import httpx
import yaml

from scripts.test_local_model import serving
from src.registry import AdapterRecord, AdapterRegistry


def observe(client, questions, version):
    observations = []
    for question in questions:
        response = client.post("/v1/wake/query", json={"question": question})
        response.raise_for_status()
        result = response.json()
        ready = client.get("/readyz")
        ready.raise_for_status()
        loaded = ready.json()["checks"]["backend"]["loaded_adapter"]
        if (loaded["peft_active_adapter"] != version or result["active_lora_version"] != version
                or result["retrieved_count"] != 0):
            raise RuntimeError(f"Unexpected routing or retrieval for {question!r}")
        observations.append(result["answer"].strip())
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--adapter-a", required=True, type=Path)
    parser.add_argument("--adapter-b", required=True, type=Path)
    parser.add_argument("--question", action="append", required=True)
    parser.add_argument("--port", type=int, default=18765)
    args = parser.parse_args()
    adapters = {"A": args.adapter_a.resolve(), "B": args.adapter_b.resolve()}
    hashes = {v: hashlib.sha256((p / "adapter_model.safetensors").read_bytes()).hexdigest()
              for v, p in adapters.items()}
    if hashes["A"] == hashes["B"]:
        raise ValueError("The two adapters have identical weights")
    model = args.model.resolve().as_posix()
    headers = {"Authorization": "Bearer " + os.environ.get("WS_API_KEY", "")}
    with tempfile.TemporaryDirectory() as tmp, httpx.Client(
        base_url=f"http://127.0.0.1:{args.port}", headers=headers if os.getenv("WS_API_KEY") else {},
        trust_env=False, timeout=180,
    ) as client:
        work = Path(tmp)
        cfg = work / "service.yaml"
        db = work / "memory.db"
        cfg.write_text(yaml.safe_dump({
            "model": {"backend": "hf", "base_model_name_or_path": model, "load_in_4bit": False,
                      "temperature": 0, "max_new_tokens": 32},
            "memory_store": {"sqlite_path": str(db), "qdrant_mode": "memory"},
        }), encoding="utf-8")
        answers = []
        with serving(cfg, args.port, work / "first.log", client):
            registry = AdapterRegistry(db)
            try:
                for version, path in adapters.items():
                    registry.register(AdapterRecord(version=version, base_model=model, adapter_path=str(path)))
            finally:
                registry.close()
            for version, action in [("A", "promote"), ("B", "promote"), ("A", "rollback")]:
                client.post(f"/v1/adapters/{version}/{action}").raise_for_status()
                answers.append(observe(client, args.question, version))
        with serving(cfg, args.port, work / "restart.log", client):
            answers.append(observe(client, args.question, "A"))
        print(json.dumps({"adapter_sha256": hashes, "questions": args.question,
                          "phases": ["A", "B", "rollback_A", "restart_A"], "answers": answers},
                         ensure_ascii=True, indent=2))
        if answers[0] != answers[2] or answers[0] != answers[3]:
            raise RuntimeError("Rollback or restart changed adapter A's answers")
        if not any(a and b and a.casefold() != b.casefold() for a, b in zip(answers[0], answers[1])):
            raise RuntimeError("The questions did not distinguish the two adapters")


if __name__ == "__main__":
    main()
