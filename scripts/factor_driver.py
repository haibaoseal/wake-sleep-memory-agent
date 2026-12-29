"""Run the same queued verification for every arm, before releasing the answer."""

import argparse
import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.audit_natural import batches, chunks
from scripts.contract_references import REFERENCES
from scripts.factor_quality import DEFAULT, PAIRS, legacy, prediction, validate
from scripts.open_loop import digest, run
from scripts.report_open_loop import require
from scripts.stable_driver import META, LiveJudge, repeat


class FactorJudge(LiveJudge):
    def __init__(self, a, pool):
        self.cutoff = a.cutoff if hasattr(a, "cutoff") else 0
        super().__init__(a, pool)
        self.meta = dict(**META, cutoff=self.cutoff, hypotheses=digest(PAIRS))

    def entail(self, text, topic):
        jobs = []
        raw = self.n.encode(text, add_special_tokens=False, verbose=False)
        for i, h in enumerate(REFERENCES[topic][1:] + PAIRS[topic]):
            hyp = self.n.encode(h, add_special_tokens=False)
            for part in chunks(raw, 448, 64):
                pair = self.n.build_inputs_with_special_tokens(part, hyp)
                require(len(pair) == 3 + len(part) + len(hyp), "NLI pair")
                jobs.append((i, pair))
        result = [0.0] * 4
        for group, ids, mask in batches(self.n, jobs, "cuda", 8):
            p = self.nli(input_ids=ids, attention_mask=mask).logits.float().softmax(1)[:, self.col].tolist()
            for (i, _), value in zip(group, p, strict=True):
                result[i] = max(result[i], value)
        return result

    def score(self, queued, topic, ids):
        r = super().score(queued, topic, ids)
        before = time.monotonic()
        valid = r["nonempty"] and not r["repetition"] and 32 <= len(ids) < 512
        r["qualified"] = valid and prediction(r["scores"], self.cutoff)
        r["old"] = valid and legacy(r["scores"])
        r["work_ms"] = round(r["work_ms"] + (time.monotonic() - before) * 1000, 3)
        return r


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("trace", "output", "model", "e5", "nli"):
        ap.add_argument("--" + key, required=True, type=Path)
    ap.add_argument("--port", required=True, type=int)
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--repeat", action="store_true")
    ap.add_argument("--fit", type=Path, default=DEFAULT)
    a = ap.parse_args()
    a.cutoff = validate(json.loads(a.fit.read_bytes()))["cutoff"]
    if a.repeat:
        asyncio.run(repeat(a))
        return
    a.cases = ["factor"]
    a.no_warm = False
    with ThreadPoolExecutor(max_workers=1) as pool:
        a.verifier = pool.submit(FactorJudge, a, pool).result()
        asyncio.run(run(a))


if __name__ == "__main__":
    main()
