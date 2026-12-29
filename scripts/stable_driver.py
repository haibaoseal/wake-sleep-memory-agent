"""Timed release with a resident GPU judge. The model worker never sees references."""

import argparse
import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.audit_natural import E5, NLI, batches, chunks, normalize, weights
from scripts.contract_references import REFERENCES
from scripts.natural_traces import EOS
from scripts.open_loop import digest, encode, run
from scripts.report_open_loop import require
from scripts.stable_traces import probes
from src.wake_engine.reliable import repeated

META = {
    "e5": E5,
    "nli": NLI,
    "references": digest(REFERENCES),
    "precision": "bf16",
    "device": "cuda:0",
    "threads": 1,
}


class LiveJudge:
    """One FIFO job per response, no pooling between requests or answer cache."""

    meta = META

    def __init__(self, a, pool):
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        self.pool = pool
        weights(a.e5, E5)
        weights(a.nli, NLI)
        self.decode, self.e, self.n = [
            AutoTokenizer.from_pretrained(path, local_files_only=True) for path in (a.model, a.e5, a.nli)
        ]
        opts = dict(local_files_only=True, use_safetensors=True, torch_dtype=torch.bfloat16)
        self.emb = AutoModel.from_pretrained(a.e5, **opts).eval().cuda()
        self.nli = AutoModelForSequenceClassification.from_pretrained(a.nli, **opts).eval().cuda()
        self.col = self.nli.config.label2id["entailment"]
        self.prefix = self.e.encode("query: ", add_special_tokens=False)
        with torch.inference_mode():
            self.anchors = self.vectors([r[0] for r in REFERENCES])
        self.score(time.monotonic(), 0, self.decode.encode(REFERENCES[0][0]))

    def vectors(self, texts):
        import torch
        import torch.nn.functional as F

        jobs = []
        for i, text in enumerate(texts):
            raw = self.e.encode(text, add_special_tokens=False, verbose=False)
            for part in chunks(raw, 510 - len(self.prefix)):
                jobs.append(
                    (i, max(1, len(part)), self.e.build_inputs_with_special_tokens(self.prefix + part))
                )
        pooled = torch.zeros((len(texts), self.emb.config.hidden_size))
        for group, ids, mask in batches(self.e, jobs, "cuda"):
            z = self.emb(input_ids=ids, attention_mask=mask).last_hidden_state.float()
            z = (z * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
            for (i, w, _), vec in zip(group, F.normalize(z, dim=1).cpu(), strict=True):
                pooled[i] += w * vec
        return F.normalize(pooled, dim=1)

    def entail(self, text, topic):
        jobs = []
        raw = self.n.encode(text, add_special_tokens=False, verbose=False)
        for i, h in enumerate(REFERENCES[topic][1:]):
            hyp = self.n.encode(h, add_special_tokens=False)
            for part in chunks(raw, 448, 64):
                pair = self.n.build_inputs_with_special_tokens(part, hyp)
                require(len(pair) == 3 + len(part) + len(hyp), "NLI pair")
                jobs.append((i, pair))
        result = [0.0, 0.0]
        for group, ids, mask in batches(self.n, jobs, "cuda", 8):
            p = self.nli(input_ids=ids, attention_mask=mask).logits.float().softmax(1)[:, self.col].tolist()
            for (i, _), value in zip(group, p, strict=True):
                result[i] = max(result[i], value)
        return result

    def score(self, queued, topic, ids):
        import torch

        start = time.monotonic()
        with torch.inference_mode():
            text = normalize(self.decode.decode(ids, skip_special_tokens=True))
            sims = (self.vectors([text]) @ self.anchors.T)[0].tolist()
            other = max(v for j, v in enumerate(sims) if j != topic and topic // 12 == j // 12)
            measures = [sims[topic], other, *self.entail(text, topic)]
            result = dict(
                scores=[round(v, 6) for v in measures], repetition=repeated(ids), nonempty=bool(text)
            )
        return dict(
            **result,
            wait_ms=round((start - queued) * 1000, 3),
            work_ms=round((time.monotonic() - start) * 1000, 3),
        )

    async def check(self, topic, ids):
        return await asyncio.get_running_loop().run_in_executor(
            self.pool, self.score, time.monotonic(), topic, ids
        )


async def repeat(a):
    import aiohttp

    data = json.loads(a.trace.read_bytes())
    chosen = probes(data["traces"])
    table = {t["seed"]: t["prompts"] for t in data["traces"]}
    rows = [table[s][i] for s, i in chosen]
    order = list(range(len(rows)))
    runs = {}
    async with aiohttp.ClientSession(base_url=f"http://127.0.0.1:{a.port}", trust_env=False) as client:

        async def one(i):
            row = rows[i]
            async with client.post(
                "/generate", json={k: row[k] for k in ("ids", "rid", "limit")}
            ) as response:
                response.raise_for_status()
                item = await response.json()
            out = item["ids"]
            require(len(out) <= row["limit"] and not EOS.intersection(out), "token IDs")
            require(item["finish"] == ("stop" if len(out) < row["limit"] else "length"), "termination")
            return i, out

        for width, indices in ((1, order), (8, order[::-1]), (5, order[::2] + order[1::2])):
            async with client.post("/reset") as response:
                response.raise_for_status()
                arm = (await response.json())["variant"]
            collected = {}
            for pos in range(0, len(indices), width):
                collected.update(await asyncio.gather(*(one(i) for i in indices[pos : pos + width])))
            runs[str(width)] = [collected[i] for i in order]
            print(arm, width, len(collected), flush=True)
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / (arm + ".json")).open("xb") as f:
        f.write(encode(dict(engine=arm, trace_hash=digest(data), chosen=chosen, runs=runs)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("trace", "output", "model", "e5", "nli"):
        ap.add_argument("--" + key, required=True, type=Path)
    ap.add_argument("--port", required=True, type=int)
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--repeat", action="store_true")
    a = ap.parse_args()
    if a.repeat:
        asyncio.run(repeat(a))
        return
    a.cases = ["stable"]
    a.no_warm = False
    with ThreadPoolExecutor(max_workers=1) as pool:
        a.verifier = pool.submit(LiveJudge, a, pool).result()
        asyncio.run(run(a))


if __name__ == "__main__":
    main()
