#!/usr/bin/env bash

set -Eeuo pipefail

readonly REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
readonly MAIN_VENV="/home/ec2-user/.venvs/deadlineai-main"
readonly ET_VENV="/home/ec2-user/.venvs/deadlineai-executorch"
readonly OUTPUT_ROOT="$REPO_ROOT/results/aws/graviton"
readonly CHECKPOINT="$REPO_ROOT/results/crossing/training-final/best.pt"
readonly PTE="$REPO_ROOT/results/crossing/artifacts/executorch-fp32/model.pte"
readonly RECEIPT="$REPO_ROOT/splits/.deadlineai-evaluation-receipts/525ae7f6d2a1cee017b2b028f55e0c7c07fe076a177c056a945bfca09c77f4e0.json"

cd "$REPO_ROOT"
if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "ERROR: Graviton validation requires aarch64." >&2
  exit 2
fi
if [[ -n "$(git status --porcelain)" ]]; then
  echo "ERROR: repository changed after setup; refusing to benchmark." >&2
  exit 2
fi
for path in "$MAIN_VENV/bin/deadlineai" "$ET_VENV/bin/deadlineai" "$CHECKPOINT" "$PTE" "$RECEIPT"; do
  if [[ ! -e "$path" ]]; then
    echo "ERROR: required frozen input is missing: $path" >&2
    exit 2
  fi
done
for output in \
  "$OUTPUT_ROOT/test/executorch_xnnpack_fp32_t1" \
  "$OUTPUT_ROOT/test/executorch_xnnpack_fp32_t2" \
  "$OUTPUT_ROOT/test/executorch_xnnpack_fp32_t4"; do
  if [[ -e "$output" ]]; then
    echo "ERROR: refusing to overwrite existing evidence: $output" >&2
    exit 2
  fi
done

actual_digest="$($MAIN_VENV/bin/deadlineai crossing fingerprint \
  --manifest data/crossing-v1/manifest.json \
  --split splits/crossing-v1.json \
  --json | "$MAIN_VENV/bin/python" -c 'import json,sys; print(json.load(sys.stdin)["digest"])')"
expected_digest="$($MAIN_VENV/bin/python -c \
  'import json; print(json.load(open("data/crossing-v1/fingerprint.json"))["digest"])')"
if [[ "$actual_digest" != "$expected_digest" ]]; then
  echo "ERROR: dataset digest changed after setup; refusing to benchmark." >&2
  exit 2
fi

mkdir -p "$OUTPUT_ROOT/test" "$OUTPUT_ROOT/profile" "$OUTPUT_ROOT/run"
lscpu --json >"$OUTPUT_ROOT/run/lscpu.json"
uname -a >"$OUTPUT_ROOT/run/uname.txt"
cp /etc/os-release "$OUTPUT_ROOT/run/os-release.txt"
git rev-parse HEAD >"$OUTPUT_ROOT/run/git_commit.txt"
date -u +%Y-%m-%dT%H:%M:%SZ >"$OUTPUT_ROOT/run/started_at_utc.txt"

common_args=(
  --manifest data/crossing-v1/manifest.json
  --split splits/crossing-v1.json
  --checkpoint "$CHECKPOINT"
  --evaluation-split test
  --frozen-test-receipt "$RECEIPT"
  --device cpu
  --warmup 50
  --runs 3
  --deadline-ms 20
  --report-deadlines-ms 5 10 20 30 50 100
  --seed 0
)

if [[ ! -d "$OUTPUT_ROOT/test/eager_fp32_t1" ]]; then
  "$MAIN_VENV/bin/deadlineai" crossing benchmark \
    "${common_args[@]}" \
    --output "$OUTPUT_ROOT/test/eager_fp32_t1" \
    --backend torch-cpu \
    --execution-mode eager \
    --cpu-threads 1 \
    --interop-threads 1 \
    --experiment graviton_eager_fp32_t1 \
    --optimization-stage 0
else
  "$MAIN_VENV/bin/python" - <<'PY'
import json
from pathlib import Path

root = Path("results/aws/graviton/test/eager_fp32_t1")
required = {
    "config.json", "environment.json", "events.jsonl", "raw_frames.jsonl",
    "summary.csv", "summary.json",
}
if {path.name for path in root.iterdir() if path.is_file()} != required:
    raise SystemExit("ERROR: existing eager evidence is incomplete; refusing resume")
summary = json.loads((root / "summary.json").read_text())
run = summary.get("run", {})
if (
    run.get("experiment") != "graviton_eager_fp32_t1"
    or run.get("evaluation_split") != "test"
    or run.get("evaluated_frames_total") != 74277
    or summary.get("runtime", {}).get("backend") != "torch-cpu"
    or summary.get("runtime", {}).get("cpu_threads") != 1
):
    raise SystemExit("ERROR: existing eager evidence does not match the frozen resume identity")
if sum(1 for _ in (root / "raw_frames.jsonl").open()) != 74277:
    raise SystemExit("ERROR: existing eager raw evidence row count differs")
print("REUSING_VERIFIED_GRAVITON_EAGER_EVIDENCE")
PY
fi

for threads in 1 2 4; do
  stage=3
  if [[ "$threads" == "1" ]]; then
    stage=2
  fi
  PATH="$ET_VENV/bin:$PATH" "$ET_VENV/bin/deadlineai" crossing benchmark \
    "${common_args[@]}" \
    --output "$OUTPUT_ROOT/test/executorch_xnnpack_fp32_t$threads" \
    --backend executorch-xnnpack \
    --artifact "$PTE" \
    --cpu-threads "$threads" \
    --experiment "graviton_executorch_xnnpack_fp32_t$threads" \
    --optimization-stage "$stage"
done

profile_image="$($MAIN_VENV/bin/python - <<'PY'
from pathlib import Path
root = Path("data/source/dvs-pedx/full-extracted/DVS_PedX_CARLA_FULL")
print(next(path for path in sorted(root.rglob("*.jpg")) if path.is_file()))
PY
)"
profile_events="task-clock,cycles,instructions,branches,branch-misses,cache-references,cache-misses,context-switches"
set +e
perf stat -x, -e "$profile_events" -o "$OUTPUT_ROOT/profile/eager_t1_perf_stat.csv" -- \
  "$MAIN_VENV/bin/python" scripts/aws/remote/profile_runtime.py \
    --backend torch-cpu \
    --checkpoint "$CHECKPOINT" \
    --image "$profile_image" \
    --cpu-threads 1 \
    --warmup 50 \
    --iterations 1000 \
    >"$OUTPUT_ROOT/profile/eager_t1_workload.json" \
    2>"$OUTPUT_ROOT/profile/eager_t1_perf_stderr.txt"
echo "$?" >"$OUTPUT_ROOT/profile/eager_t1_perf_exit_code.txt"
for threads in 1 2 4; do
  PATH="$ET_VENV/bin:$PATH" perf stat -x, -e "$profile_events" \
    -o "$OUTPUT_ROOT/profile/executorch_t${threads}_perf_stat.csv" -- \
    "$ET_VENV/bin/python" scripts/aws/remote/profile_runtime.py \
      --backend executorch-xnnpack \
      --checkpoint "$CHECKPOINT" \
      --artifact "$PTE" \
      --image "$profile_image" \
      --cpu-threads "$threads" \
      --warmup 50 \
      --iterations 1000 \
      >"$OUTPUT_ROOT/profile/executorch_t${threads}_workload.json" \
      2>"$OUTPUT_ROOT/profile/executorch_t${threads}_perf_stderr.txt"
  echo "$?" >"$OUTPUT_ROOT/profile/executorch_t${threads}_perf_exit_code.txt"
done
set -e

date -u +%Y-%m-%dT%H:%M:%SZ >"$OUTPUT_ROOT/run/completed_at_utc.txt"
"$MAIN_VENV/bin/python" - <<'PY'
import hashlib
import json
from pathlib import Path

root = Path("results/aws/graviton")
files = []
combined = hashlib.sha256()
for path in sorted(item for item in root.rglob("*") if item.is_file()):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    relative = path.relative_to(root).as_posix()
    files.append({"path": relative, "sha256": digest, "size_bytes": path.stat().st_size})
    combined.update(relative.encode())
    combined.update(b"\0")
    combined.update(digest.encode())
    combined.update(b"\0")
(root / "evidence_manifest.json").write_text(json.dumps({
    "schema_version": 1,
    "algorithm": "sha256",
    "file_count": len(files),
    "combined_sha256": combined.hexdigest(),
    "files": files,
}, indent=2, sort_keys=True) + "\n")
PY
echo "GRAVITON_VALIDATION_COMPLETE"
