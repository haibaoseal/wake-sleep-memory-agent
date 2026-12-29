#!/usr/bin/env bash
# Run from the project root in WSL/Linux. No downloads, root privileges or external API.
set -euo pipefail
study=stable
base_seed=41000
arms=(base guarded pinned v1)
plan=(docs/STABLE_PLAN.txt)
if [[ ${1:-} == --factor ]]; then
  shift
  study=factor
  base_seed=51000
  arms=(base both order pinned risk compact v1)
  plan=(docs/FACTOR_PLAN.txt reports/perf/{factor_fit,stable,stable_labels}.json)
fi
case "${1:---check}" in
  --check|--pilot|--run) mode=${1:---check} ;;
  *) echo 'Usage: bash scripts/run_stable.sh [--factor] [--check|--pilot|--run]' >&2; exit 2 ;;
esac
test -f scripts/stable_traces.py || { echo "Run from the project root" >&2; exit 2; }
: "${W:?Wake Python}" "${V:?vLLM Python}" "${MODEL:?target checkpoint}" "${DRAFT:?assistant checkpoint}"
: "${SOURCE:?path to AzureLLMInferenceTrace_conv.csv}"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_USE_FLASHINFER_SAMPLER=0 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
port="${PORT:-19196}"
[[ $port =~ ^[1-9][0-9]{3,4}$ ]] && (( port >= 1024 && port <= 65535 )) || { echo "Invalid port" >&2; exit 2; }
command -v curl >/dev/null
for py in "$W" "$V"; do
  "$py" - "$V" "$py" <<'PY'
import importlib.metadata as m
import sys
expected = {"torch":"2.11.0", "triton":"3.6.0", "fastapi":"0.136.3", "uvicorn":"0.49.0"}
if sys.argv[1]==sys.argv[2]:
    expected.update(vllm="0.23.0", transformers="4.57.6")
else:
    expected.update(transformers="4.49.0")
for dep,v in expected.items():
    if m.version(dep).split("+")[0] != v:
        raise SystemExit(f"{dep} {m.version(dep)} does not match {v}")
PY
done
"$W" -B - "$SOURCE" "$MODEL" "$DRAFT" "$study" <<'PY'
from pathlib import Path
import sys
from scripts.minute_traces import select
if sys.argv[4]=="factor":
    from scripts.report_factor import COUNTS,MINUTES,check_fit
    check_fit()
    rank=3
else:
    from scripts.report_stable import COUNTS,MINUTES
    rank=2
from scripts.report_open_loop import require
source,model,draft=map(Path,sys.argv[1:4])
require([(k,len(b)) for k,b in select(source,rank=rank)]==list(zip(MINUTES,COUNTS)), "wrong input")
for root in (model,draft):
    require((root/"model.safetensors").is_file(), "local checkpoints required")
require((model/"tokenizer.json").read_bytes()==(draft/"tokenizer.json").read_bytes(), "tokenizer mismatch")
PY
echo "Matched runtimes, tokenizer and Azure clocks verified."
  : "${E5:?local topic encoder}" "${NLI:?local entailment model}"
  "$W" -B - "$E5" "$NLI" <<'PY'
import aiohttp
from scripts.audit_natural import E5,NLI,weights
from pathlib import Path
import sys
weights(Path(sys.argv[1]),E5)
weights(Path(sys.argv[2]),NLI)
PY
if [[ $mode == --check ]]; then exit 0; fi
: "${RUN:?new private output directory, outside this checkout}"
umask 077
"$W" -B - "$RUN" <<'PY'
import sys
from pathlib import Path
out=Path(sys.argv[1]).resolve()
if out==Path.cwd() or Path.cwd() in out.parents:
    raise SystemExit("Choose an unused directory outside this checkout")
out.mkdir(parents=True,exist_ok=False)
PY
mkdir "$RUN/raw" "$RUN/logs"
trace="$RUN/$study.json"
extra=()
if [[ $mode == --pilot ]]; then extra=(--pilot); fi
"$W" -m "scripts.${study}_traces" --source "$SOURCE" --model "$MODEL" --trace "$trace" "${extra[@]}"
if [[ $mode == --run ]]; then
  "$W" -B - "$trace" "$study" <<'PY'
import hashlib,sys
from pathlib import Path
if sys.argv[2]=="factor":
    from scripts.factor_logits import TRACE as BUNDLE
else:
    from scripts.report_stable import BUNDLE
if hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()!=BUNDLE:
    raise SystemExit("Input mismatch before replay")
PY
fi
sha256sum "${plan[@]}" scripts/*.py src/api/*.py src/wake_engine/*.py src/evidence.py "$trace" > "$RUN/frozen.sha256"
pid=""
stop_worker() {
  if [[ -n "$pid" ]]; then
    kill -TERM "$pid" 2>/dev/null || true
    wait "$pid" || true
    pid=""
  fi
}
trap stop_worker EXIT
trap 'exit 130' INT TERM
run_block() {
  local arm="$1" group="$2" py="$W" tag="$1-$2" ready=0
  local -a selection=()
  case "$arm" in base|v1) py="$V" ;; esac
  case "$group" in
    A) selection=(--seeds $base_seed $((base_seed+2)) $((base_seed+4))) ;;
    B) selection=(--seeds $((base_seed+1)) $((base_seed+3)) $((base_seed+5)) --reverse) ;;
    pilot) ;;
    *) exit 2 ;;
  esac
  sha256sum --quiet -c "$RUN/frozen.sha256"
  "$W" -S -c 'import socket,sys;s=socket.socket();s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);s.bind(("127.0.0.1",int(sys.argv[1])));s.close()' "$port"
  echo "$(date -Is) Starting $tag" | tee -a "$RUN/cycle.log"
  "$py" -m scripts.isolated_worker --engine "$arm" --model "$MODEL" --draft "$DRAFT" --natural --port "$port" >"$RUN/logs/$tag.log" 2>&1 &
  pid=$!
  for _ in {1..240}; do
    if ! kill -0 "$pid" 2>/dev/null; then break; fi
    if curl --noproxy '*' --max-time 2 -sf "http://127.0.0.1:$port/stats" >"$RUN/logs/$tag-ready.json"; then ready=1; break; fi
    sleep 1
  done
  if (( !ready )); then tail -n 24 "$RUN/logs/$tag.log"; exit 1; fi
  "$W" -S -c 'import sys,json;sys.exit(json.load(open(sys.argv[1]))["variant"]!=sys.argv[2])' "$RUN/logs/$tag-ready.json" "$arm"
  local args=(--model "$MODEL" --e5 "$E5" --nli "$NLI" --trace "$trace" --port "$port")
  "$W" -m "scripts.${study}_driver" "${args[@]}" --output "$RUN/raw" "${selection[@]}" | tee "$RUN/logs/$tag-client.log"
  if [[ $group == B ]]; then
    "$W" -m "scripts.${study}_driver" "${args[@]}" --repeat --output "$RUN/probes" | tee "$RUN/logs/$tag-repeat.log"
  fi
  stop_worker
}
if [[ $mode == --pilot ]]; then run_block "${arms[1]}" pilot; run_block v1 pilot; exit 0; fi
for arm in "${arms[@]}"; do run_block "$arm" A; done
for ((i=${#arms[@]}-1;i>=0;i--)); do run_block "${arms[i]}" B; done
sha256sum --quiet -c "$RUN/frozen.sha256"
if [[ $study == factor ]]; then
  "$W" -m scripts.report_factor --export "$RUN" --source "$SOURCE" --folder "$RUN/evidence" --summary "$RUN/interim.json"
  "$W" -m scripts.factor_logits --model "$MODEL" --folder "$RUN" --out "$RUN/evidence/numbers.json"
  "$W" -m scripts.factor_sample --model "$MODEL" --folder "$RUN" --sheet "$RUN/review.json"
  sha256sum --quiet -c "$RUN/frozen.sha256"
  echo "Review sheet created. Complete the blind labels before running the release audit."
  exit 0
fi
"$W" -m scripts.report_stable --export "$RUN" --source "$SOURCE" --report "$RUN/results.json" --summary "$RUN/summary.json"
for mode in ordinary pinned; do
  "$W" -m scripts.stable_logits --measure "$mode" --model "$MODEL" --folder "$RUN"
done
"$W" -m scripts.stable_logits --combine --folder "$RUN" --report "$RUN/results.json" --numbers "$RUN/numbers.json"
sha256sum --quiet -c "$RUN/frozen.sha256"
