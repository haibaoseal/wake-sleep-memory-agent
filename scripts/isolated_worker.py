"""Isolated, local Qwen2.5 generation comparison. No user traffic or prompt cache."""

import argparse
import os
from pathlib import Path

import uvicorn

from scripts.open_loop_worker import Vllm, service

REFS = {"base": 0, "v1": 1, "v2": 2, "v3": 3}
WAKE = (
    "direct",
    "staged",
    "fixed2",
    "device",
    "steady",
    "precise",
    "predict",
    "profile",
    "pinned",
    "guarded",
    "compact",
    "order",
    "risk",
    "both",
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--draft", type=Path, required=True)
    ap.add_argument("--engine", choices=(*REFS, *WAKE), required=True)
    ap.add_argument("--port", type=int, default=19085)
    ap.add_argument("--natural", action="store_true")
    args = ap.parse_args()
    if (
        args.engine
        in (
            "staged",
            "precise",
            "predict",
            "profile",
            "pinned",
            "guarded",
            "compact",
            "order",
            "risk",
            "both",
        )
        and not args.natural
    ):
        ap.error("Use --natural for staged generation")
    for path in (args.model, args.draft):
        if not (path / "model.safetensors").is_file():
            ap.error("Use two local Qwen2.5 checkpoints")
    if (args.draft / "tokenizer.json").read_bytes() != (args.model / "tokenizer.json").read_bytes():
        ap.error("Different tokenizers")
    os.environ.update(
        HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_HOST_IP="127.0.0.1",
    )
    model, draft = str(args.model.resolve()), str(args.draft.resolve())
    arm = args.engine

    def create():
        if arm in REFS:
            return Vllm(model, isolated=True, assistant=draft, depth=REFS[arm], natural=args.natural)
        return isolated_wake(model, draft, arm, natural=args.natural)

    uvicorn.run(
        service(model, arm, factory=create, reference=arm in REFS, natural=args.natural),
        host="127.0.0.1",
        port=args.port,
        access_log=False,
        loop="asyncio",
        http="h11",
        timeout_keep_alive=180,
        ws="none",
    )


def isolated_wake(model, draft, arm, *, natural=False):
    from scripts.isolated_wake import IsolatedWake

    return IsolatedWake(model, draft, arm, natural=natural)


if __name__ == "__main__":
    main()
