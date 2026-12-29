"""Score anonymized, deduplicated responses offline, isolated from generation."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from scripts.natural_claims import CLAIMS
from scripts.natural_tasks import ESSAYS, TICKETS
from scripts.natural_traces import EOS, N, quantity
from scripts.open_loop import digest
from scripts.report_open_loop import require

E5 = "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477"
NLI = "65af59b1ff4450b09ecbf13ca35c840dbf038b26ff8e10e5ea89ca724828ed1e"


def exact_number(text, expected):
    lines = text.strip().splitlines()
    return int(bool(lines) and lines[0].strip() == str(expected))


def chunks(ids, width, overlap=0):
    if not 0 <= overlap < width:
        raise ValueError("chunk overlap")
    i = 0
    while True:
        yield ids[i : i + width]
        if i + width >= len(ids):
            break
        i += width - overlap


def weights(folder, expected):
    h = hashlib.sha256()
    with (folder / "model.safetensors").open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    require(h.hexdigest() == expected, "incorrect evaluator weights")


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


def batches(tok, jobs, device, size=12):
    import torch

    jobs.sort(key=lambda x: len(x[-1]))
    for pos in range(0, len(jobs), size):
        block = jobs[pos : pos + size]
        length = max(len(j[-1]) for j in block)
        require(length <= 512, "encoder context")
        ids = [j[-1] + [tok.pad_token_id] * (length - len(j[-1])) for j in block]
        lens = torch.tensor([len(j[-1]) for j in block], device=device)
        mask = torch.arange(length, device=device)[None, :] < lens[:, None]
        yield block, torch.tensor(ids, device=device), mask.long()


def embed(texts, folder, device):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    weights(folder, E5)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True).eval().to(device)
    prefix = tok.encode("query: ", add_special_tokens=False)
    jobs = []
    for i, text in enumerate(texts):
        ids = tok.encode(text, add_special_tokens=False, verbose=False)
        for segment in chunks(ids, 510 - len(prefix)):
            tokens = tok.build_inputs_with_special_tokens(prefix + segment)
            jobs.append((i, max(1, len(segment)), tokens))
    pooled = torch.zeros((len(texts), model.config.hidden_size), dtype=torch.float32)
    for group, ids, mask in batches(tok, jobs, device, 24):
        z = model(input_ids=ids, attention_mask=mask).last_hidden_state
        z = (z * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
        for (i, w, _), vec in zip(group, F.normalize(z, dim=1).cpu(), strict=True):
            pooled[i] += w * vec
    return F.normalize(pooled, dim=1)


def entail(examples, folder, device, *, claims=CLAIMS):
    """Test a specific claim and its foil. Cover long premises with overlapping windows."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    weights(folder, NLI)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            folder, local_files_only=True, use_safetensors=True
        )
        .eval()
        .to(device)
    )
    col = model.config.label2id["entailment"]
    result = [[0.0, 0.0] for _ in examples]
    jobs = []
    for idx, (response, topic) in enumerate(examples):
        ids = tok.encode(response, add_special_tokens=False, verbose=False)
        for j, claim in enumerate(claims[topic]):
            hypothesis = tok.encode(claim, add_special_tokens=False)
            for part in chunks(ids, 448, 64):
                tokens = tok.build_inputs_with_special_tokens(part, hypothesis)
                require(len(tokens) == len(part) + len(hypothesis) + 3, "NLI pair formatting")
                jobs.append((idx, j, tokens))
    for group, ids, mask in batches(tok, jobs, device, 8):
        probs = model(input_ids=ids, attention_mask=mask).logits.float().softmax(1)[:, col].tolist()
        for (idx, j, _), score in zip(group, probs, strict=True):
            result[idx][j] = max(score, result[idx][j])
    return [[round(p, 6) for p in row] for row in result]


def assess(keys, args, *, descriptions=None, claims=CLAIMS):
    # Tuple fields: same-language topic, stock round (-1 for essay), decoded output.
    # No model labels, launch times or reference completions enter either encoder.
    anchors = [x[1] for x in ESSAYS + TICKETS] if descriptions is None else descriptions
    texts = [normalize(v[2]) for v in keys]
    vectors = embed(anchors + texts, args.e5, args.device)
    scores = vectors[len(anchors) :] @ vectors[: len(anchors)].T
    del vectors
    print("Encoded", len(texts), "responses", flush=True)
    essays = [(texts[j], i) for j, (i, r, _) in enumerate(keys) if r == -1]
    controls = [(statement, i) for i, pair in enumerate(claims) for statement in pair]
    nli = entail(controls + essays, args.nli, args.device, claims=claims)
    pos = len(controls)
    result = {}
    for j, key in enumerate(keys):
        topic, r, text = key
        expected = topic + (0 if r == -1 else N)
        start = expected // 12 * 12
        sims = [round(v, 6) for v in scores[j, start : start + 12].tolist()]
        require(texts[j] != "", "empty visible response")
        report = dict(sim=sims)
        if r == -1:
            report["nli"] = nli[pos]
            pos += 1
        else:
            a, b = quantity(r, topic)
            report["number"] = exact_number(text, a - b)
            # Secondary diagnostics only. A number appearing in prose may be coincidental.
            numbers = re.findall("[0-9]+", text)
            report["first_integer"] = int(numbers[:1] == [str(a - b)])
            report["contains"] = int(str(a - b) in numbers)
        result[key] = report
    require(pos == len(nli), "NLI coverage")
    return result, nli[: len(controls)]


def main():
    import torch
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "trace", "raw", "scores", "e5", "nli"):
        ap.add_argument("--" + flag, type=Path, required=True)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    traces = {t["seed"]: t for t in json.loads(args.trace.read_bytes())["traces"]}
    linkage = {}
    unique = set()
    for path in sorted(args.raw.glob("*.json")):
        d = json.loads(path.read_bytes())
        t = traces[d["seed"]]
        require(d["trace_hash"] == digest(t), "trace mismatch")
        r = -1 if t["case"] == "essay" else (t["seed"] - 11001) // 100
        keys = []
        for p, row in zip(t["prompts"], d["rows"], strict=True):
            ids = row["out"]
            require(
                p["rid"] == row["rid"] and 0 < len(ids) <= p["limit"] and EOS.isdisjoint(ids),
                "mismatched response",
            )
            text = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            key = (p["topic"], r, text)
            keys.append(key)
            unique.add(key)
        linkage[path.name] = (d["trace_hash"], digest([x["out"] for x in d["rows"]]), keys)
    args.scores.mkdir(exist_ok=False, parents=True)
    require(len(linkage) > 0, "no data")
    with torch.inference_mode():
        results, control = assess(sorted(unique, key=digest), args)
    for name, (trace_hash, output_hash, keys) in linkage.items():
        row = dict(trace_hash=trace_hash, output_hash=output_hash, values=[results[k] for k in keys])
        with (args.scores / name).open("x") as f:
            json.dump(row, f, allow_nan=False)
    with (args.scores / "calibration.json").open("x") as f:
        json.dump(dict(control=control, e5=E5, nli=NLI), f, allow_nan=False)
    print("Scored", len(linkage), "trials", len(unique), "distinct task and answer combinations", flush=True)


if __name__ == "__main__":
    main()
