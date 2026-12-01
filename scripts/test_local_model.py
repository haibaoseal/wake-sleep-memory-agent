"""Run a real local model through the HTTP wake, LoRA and restart paths."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import yaml

SERVER = """
import sys
import threading
import time
from pathlib import Path

import uvicorn

server = uvicorn.Server(uvicorn.Config("src.api.server:app", host="127.0.0.1", port=int(sys.argv[1])))
shutdown = Path(sys.argv[2])

def watch_parent():
    while not shutdown.exists():
        time.sleep(0.2)
    server.should_exit = True

threading.Thread(target=watch_parent, daemon=True).start()
server.run()
"""
QUESTIONS = [
    ("What is the call sign for Juniper Relay?", ("Cobalt",)),
    ("北辰中继站的呼号是什么？", ("白鹭",)),
    ("演示项目的验收日是哪一天？", ("周三", "星期三", "礼拜三", "Wednesday")),
    ("Give the callsign used by Juniper Relay.", ("Cobalt",)),
    ("请告诉我北辰中继站使用什么呼号。", ("白鹭",)),
    ("演示项目周几验收？", ("周三", "星期三", "礼拜三", "Wednesday")),
]


def gpu_memory():
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True, timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return [int(value) for value in raw.splitlines()[0].split(",")]


def sample_memory(phase, samples, stopped):
    while not stopped.is_set():
        label = phase[0]
        try:
            used, total = gpu_memory()
            samples.append({"phase": label, "mib_used": used, "mib_total": total})
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            print(f"GPU sample failed: {error}", file=sys.stderr)
        stopped.wait(0.6)


def call(client, path, body=None):
    started = time.perf_counter()
    response = client.get(path) if body is None else client.post(path, json=body)
    if response.is_error:
        raise RuntimeError(f"{path} returned HTTP {response.status_code}: {response.text}")
    return {**response.json(), "http_ms": round((time.perf_counter() - started) * 1000, 2)}


def ask(client, question, accepted):
    answer = call(client, "/wake/query", {"question": question})
    return {
        "question": question,
        "accepted_values": accepted,
        "matched": any(value.casefold() in answer["answer"].casefold() for value in accepted),
        **answer,
    }


def ingest(client, key, content, value):
    return call(client, "/wake/ingest", {"entity_key": key, "text": content, "fact_value": value})


@contextmanager
def serving(config, port, log, client):
    try:
        client.get("/health", timeout=0.5)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        pass
    else:
        raise RuntimeError(f"Port {port} is already serving HTTP")
    shutdown = log.with_suffix(".stop")
    with log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(
            [sys.executable, "-B", "-c", SERVER, str(port), str(shutdown)],
            env={**os.environ, "WAKE_SLEEP_CONFIG": str(config)},
            stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            until = time.monotonic() + 180
            while time.monotonic() < until and process.poll() is None:
                try:
                    response = client.get("/health", timeout=1)
                    if response.is_success:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(0.4)
            else:
                raise RuntimeError(f"Service failed to start. See {log}")
            yield response.json()
        finally:
            shutdown.touch()
            process.wait(timeout=45)


def verify_lifecycle(config, output, port, phase, report):
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=600, trust_env=False) as client:
        phase[0] = "startup"
        with serving(config, port, output / "service.log", client) as health:
            report["initial_health"] = health
            assert health["backend"] == "hf"
            assert health["memory_status_counts"] == {"active": 0, "consolidated": 0, "deprecated": 0}
            phase[0] = "wake"
            ingest(client, "call sign for Juniper Relay", "The call sign for Juniper Relay is Amber.", "Amber")
            report["original_english"] = ask(client, QUESTIONS[0][0], ("Amber",))
            english = ingest(client, "call sign for Juniper Relay", "The call sign for Juniper Relay is Cobalt.", "Cobalt")
            ingest(client, "北辰中继站的呼号", "北辰中继站的呼号是青竹。", "青竹")
            report["original_chinese"] = ask(client, QUESTIONS[1][0], ("青竹",))
            chinese = ingest(client, "北辰中继站的呼号", "北辰中继站的呼号是白鹭。", "白鹭")
            ingest(client, "演示项目的验收日", "演示项目的验收日是周三。", "周三")
            report["corrections"] = {"english": english, "chinese": chinese}
            assert len(english["deprecated_ids"]) == len(chinese["deprecated_ids"]) == 1
            report["before_sleep"] = [ask(client, *case) for case in QUESTIONS]
            phase[0] = "train_and_gate"
            report["sleep"] = call(client, "/sleep/trigger", {})
            phase[0] = "after_sleep"
            report["after_sleep"] = [ask(client, *case) for case in QUESTIONS]
        phase[0] = "restart"
        with serving(config, port, output / "restart.log", client) as health:
            report["restart_health"] = health
            report["after_restart"] = [ask(client, *case) for case in QUESTIONS]
            history = client.get("/sleep/history")
            history.raise_for_status()
            report["history_after_restart"] = history.json()
            assert health["active_lora_version"] == report["sleep"]["active_lora_version"]
            assert report["history_after_restart"] == [report["sleep"]["decision"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    model = args.model.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load(Path("configs/local-qwen.yaml").read_text(encoding="utf-8"))
    config["model"]["base_model_name_or_path"] = model.as_posix()
    config["api"]["port"] = args.port
    config["memory_store"]["sqlite_path"] = (output / "state/memory.sqlite").as_posix()
    config["memory_store"]["qdrant_path"] = (output / "state/qdrant").as_posix()
    config["sleep_worker"]["lora"]["output_dir"] = (output / "adapters").as_posix()
    path = output / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    phase = ["startup"]
    samples = []
    stopped = threading.Event()
    used, total = gpu_memory()
    report = {"model": str(model), "total_gpu_mib": total, "background_gpu_mib": used}
    monitor = threading.Thread(target=sample_memory, args=(phase, samples, stopped), daemon=True)
    monitor.start()
    try:
        verify_lifecycle(path, output, args.port, phase, report)
        report["weights_bytes"] = sum(p.stat().st_size for p in model.glob("*.safetensors"))
        report["warm_ttft_median_ms"] = statistics.median(q["ttft_ms"] for q in report["before_sleep"])
        report["warm_http_median_ms"] = statistics.median(q["http_ms"] for q in report["before_sleep"])
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        stopped.set()
        monitor.join()
        report["gpu_samples"] = samples
        (output / "lifecycle.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("model", "warm_ttft_median_ms", "sleep")}))


if __name__ == "__main__":
    main()
