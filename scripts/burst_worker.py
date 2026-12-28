"""Held-window experiment. Other arms use scripts.isolated_worker --natural."""

import argparse
from pathlib import Path

import uvicorn

from scripts.isolated_wake import IsolatedWake
from scripts.open_loop_worker import service
from src.api.bounded_refill import BoundedRefill


class RefillWake(IsolatedWake):
    def __init__(self, model, draft):
        super().__init__(model, draft, "staged", natural=True)
        # No thread starts until submit, and both arms use identical settings.
        self.queue = BoundedRefill(self.backend, self.queue.config, assistant=self.assistant)

    def stats(self):
        values = super().stats()
        for k in ("moves", "crossings", "protected"):
            values[k] = self.queue.counts[k]
        return values


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--draft", type=Path, required=True)
    ap.add_argument("--port", type=int, default=19085)
    ap.add_argument("--engine", choices=["early"], default="early")
    ap.add_argument("--natural", action="store_true", required=True)
    args = ap.parse_args()
    if (args.draft / "tokenizer.json").read_bytes() != (args.model / "tokenizer.json").read_bytes():
        ap.error("Different tokenizers")
    model = str(args.model.resolve())
    draft = str(args.draft.resolve())
    uvicorn.run(
        service(model, "early", natural=True, factory=lambda: RefillWake(model, draft)),
        host="127.0.0.1",
        port=args.port,
        access_log=False,
        loop="asyncio",
        http="h11",
        timeout_keep_alive=180,
        ws="none",
    )


if __name__ == "__main__":
    main()
