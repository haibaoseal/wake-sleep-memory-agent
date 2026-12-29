# Batch consistency checks for local prompts

A release check for an operator with two **local** Qwen2.5 checkpoints. Run it after an upgrade, a driver change, a different graph configuration or an edit to the scheduler. It compares completed outputs on the current machine. It cannot prove that two models have the same weights, certify every possible batch or tell whether an answer is true.

## Quick start

Use the [tested CUDA environment](NATURAL.md#reproduction). Target Qwen2.5-1.5B-Instruct and assistant Qwen2.5-0.5B-Instruct must be compatible BF16 checkpoints with identical token IDs. Use a dedicated process and one visible GPU. The pinned reduction settings apply to the entire process. The worker uses private KV, greedy decoding, eight slots and no persistent prompt reuse. Paths below point to pre-existing local directories. Use a new private report filename for each run.

```bash
export HF_HUB_OFFLINE=1
"$W" -m scripts.batch_canary --model "$MODEL" --draft "$DRAFT" \
  --arm compact --self-test --report "$RUN/canary.json"
```

To check your own workload, create a UTF-8 JSONL file outside version control. Use 2–128 lines, at most 4 MiB in total. Each line must have exactly these two keys. Use 1–512 generated tokens and keep the total including the chat template within 2,048 tokens. The built-in test also includes a forced one-token cap.

```json
{"prompt":"Give one example of load shedding and explain its cost.","max_tokens":96}
{"prompt":"用两句话解释为什么要同时观察排队耗时和端到端耗时。","max_tokens":100}
```

```bash
"$W" -m scripts.batch_canary --model "$MODEL" --draft "$DRAFT" \
  --arm compact --prompts "$RUN/requests.jsonl" --report "$RUN/local-check.json"
```

Choose `pinned` for the preceding FIFO worker, `compact` for the new FIFO implementation, `order` for conditional admission reordering, `risk` for guarded decoding, or `both` for the combined experiment. Supply diverse prompts and caps. With two inputs, even the eight-request wave has at most two live requests. Exact scheduling still depends on completion order.

## Reading a report

The script first runs inputs one by one. It resets state and submits the same inputs in reverse waves of up to eight. It resets once more, submits even then odd indices in waves of up to five and compares each answer with its serial counterpart in the original line order. It uses the actual scheduler, without HTTP and without a quality judge. These are diagnostic runs. Never use their wall time to quote server throughput.

- `exact_all` counts input lines that matched across all three executions. `exact_by_layout` reports each comparison independently.
- `differences` gives a **one-based** input line, a **zero-based** first divergent token offset and the two inferred stop flags. A different length alone counts as a mismatch. The worker strips EOS, so distinct EOS token IDs with the same returned tokens and stop status are indistinguishable.
- `serial_stops` counts outputs shorter than their requested cap. `empty_lines` flags empty serial generations. A matching empty result still fails.
- A completed check returns zero only if all outputs match and no serial answer is empty. Drift or an empty result returns one. Treat a missing report or an exception as an infrastructure failure. Files are created exclusively. Input validation happens before model loading.
- Reports include no prompts, generated text, token IDs, per-prompt digests, file paths or credentials. Treat line numbers and operational logs as private. Only use trusted local model directories.

If a check fails, keep the input and environment fixed, locate the first differing line, and repeat with `--arm pinned`. Compare directly forced logits separately using [the numerical study](FACTOR.md) when investigating reduction changes. A token match can hide a logit difference. Conversely, a policy can intentionally change a completion while using the same target logits. A failed check does not justify replacing a published measurement.
