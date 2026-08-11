#!/usr/bin/env bash

set -Eeuo pipefail

readonly REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
readonly ARCHIVE_URL="https://zenodo.org/api/records/18226882/files/DVS_PedX_CARLA_FULL.tar.xz/content"
readonly ARCHIVE_PATH="$REPO_ROOT/data/source/dvs-pedx/downloads/DVS_PedX_CARLA_FULL.tar.xz"
readonly ARCHIVE_SIZE_BYTES=9024759492
readonly MAIN_VENV="/home/ec2-user/.venvs/deadlineai-main"
readonly ET_VENV="/home/ec2-user/.venvs/deadlineai-executorch"
readonly SETUP_EVIDENCE="$REPO_ROOT/results/aws/graviton/setup"

cd "$REPO_ROOT"
if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "ERROR: Graviton setup requires aarch64." >&2
  exit 2
fi
if [[ -n "$(git status --porcelain)" ]]; then
  echo "ERROR: transferred repository is not clean." >&2
  exit 2
fi

python_bin=""
for candidate in python3.13 python3.12 python3.11; do
  if command -v "$candidate" >/dev/null 2>&1; then
    python_bin="$candidate"
    break
  fi
done
if [[ -z "$python_bin" ]]; then
  echo "ERROR: no supported Python 3.11-3.13 interpreter is installed." >&2
  exit 2
fi

mkdir -p /home/ec2-user/.venvs
rm -rf "$MAIN_VENV" "$ET_VENV"
"$python_bin" -m venv "$MAIN_VENV"
"$MAIN_VENV/bin/python" -m pip install --upgrade pip
"$MAIN_VENV/bin/python" -m pip install \
  --index-url https://download.pytorch.org/whl/cpu \
  --only-binary=:all: \
  torch==2.13.0+cpu \
  torchvision==0.28.0+cpu
"$MAIN_VENV/bin/python" -m pip install --only-binary=:all: \
  numpy==2.5.1 \
  opencv-python-headless==4.14.0.94 \
  psutil==7.2.2
"$MAIN_VENV/bin/python" -m pip install --no-deps -e .

"$python_bin" -m venv "$ET_VENV"
"$ET_VENV/bin/python" -m pip install --upgrade pip
"$ET_VENV/bin/python" -m pip install \
  --index-url https://download.pytorch.org/whl/cpu \
  --only-binary=:all: \
  torch==2.12.0+cpu \
  torchvision==0.27.0+cpu
"$ET_VENV/bin/python" -m pip install --only-binary=:all: \
  numpy==2.5.2 \
  opencv-python-headless==4.14.0.94 \
  psutil==7.2.2 \
  flatbuffers==25.12.19 \
  packaging \
  pyyaml \
  ruamel.yaml==0.19.1 \
  tabulate==0.10.0
"$ET_VENV/bin/python" -m pip install --no-deps --only-binary=:all: executorch==1.3.1
"$ET_VENV/bin/python" -m pip install --no-deps -e .
if [[ ! -x "$ET_VENV/bin/flatc" ]]; then
  echo "ERROR: the ExecuTorch wheel did not provide the required flatc executable." >&2
  exit 2
fi
"$MAIN_VENV/bin/python" - <<'PY'
import torch

if torch.version.cuda is not None or torch.cuda.is_available():
    raise SystemExit("ERROR: main environment is not a CPU-only PyTorch build")
PY
"$ET_VENV/bin/python" - <<'PY'
import torch
from executorch.runtime import Runtime

if torch.version.cuda is not None or torch.cuda.is_available():
    raise SystemExit("ERROR: ExecuTorch environment is not a CPU-only PyTorch build")
if not Runtime.get().backend_registry.is_available("XnnpackBackend"):
    raise SystemExit("ERROR: ExecuTorch XnnpackBackend is unavailable")
PY

mkdir -p "$(dirname "$ARCHIVE_PATH")" "$SETUP_EVIDENCE"
if [[ ! -f "$ARCHIVE_PATH" ]] || [[ "$(stat -c %s "$ARCHIVE_PATH")" -ne "$ARCHIVE_SIZE_BYTES" ]]; then
  curl --fail --location --retry 5 --retry-all-errors --continue-at - \
    --output "$ARCHIVE_PATH" "$ARCHIVE_URL"
fi

"$MAIN_VENV/bin/deadlineai" crossing prepare \
  --archive "$ARCHIVE_PATH" \
  --extraction-root data/source/dvs-pedx/full-extracted \
  --output data/crossing-v1 \
  --overwrite-extracted \
  --json >"$SETUP_EVIDENCE/prepare.json"
"$MAIN_VENV/bin/deadlineai" crossing validate \
  --manifest data/crossing-v1/manifest.json \
  --split splits/crossing-v1.json \
  --decode-images \
  --json >"$SETUP_EVIDENCE/validate.json"
"$MAIN_VENV/bin/deadlineai" crossing fingerprint \
  --manifest data/crossing-v1/manifest.json \
  --split splits/crossing-v1.json \
  --json >"$SETUP_EVIDENCE/fingerprint.json"

"$MAIN_VENV/bin/python" - <<'PY'
import json
from pathlib import Path

expected = json.loads(Path("data/crossing-v1/fingerprint.json").read_text())
actual = json.loads(Path("results/aws/graviton/setup/fingerprint.json").read_text())
for key in (
    "algorithm", "dataset_identifier", "digest", "frame_bytes", "frame_count",
    "frames_sha256", "manifest_sha256", "sequence_count", "split_sha256",
):
    if actual.get(key) != expected.get(key):
        raise SystemExit(
            f"ERROR: frozen dataset identity mismatch for {key}: "
            f"expected {expected.get(key)!r}, got {actual.get(key)!r}"
        )
PY

sha256sum \
  results/crossing/training-final/best.pt \
  results/crossing/artifacts/executorch-fp32/model.pte \
  results/crossing/artifacts/executorch-fp32/model.pte.binding.json \
  results/crossing/artifacts/executorch-fp32/model.pte.delegation.json \
  >"$SETUP_EVIDENCE/artifact_sha256.txt"
lscpu --json >"$SETUP_EVIDENCE/lscpu.json"
uname -a >"$SETUP_EVIDENCE/uname.txt"
cp /etc/os-release "$SETUP_EVIDENCE/os-release.txt"
git rev-parse HEAD >"$SETUP_EVIDENCE/git_commit.txt"
git status --porcelain >"$SETUP_EVIDENCE/git_status.txt"
"$MAIN_VENV/bin/python" - <<'PY' >"$SETUP_EVIDENCE/main_environment.json"
import json
import platform
from importlib.metadata import version

print(json.dumps({
    "architecture": platform.machine(),
    "python": platform.python_version(),
    "torch": version("torch"),
    "torchvision": version("torchvision"),
    "numpy": version("numpy"),
    "opencv_python_headless": version("opencv-python-headless"),
    "psutil": version("psutil"),
}, indent=2, sort_keys=True))
PY
"$ET_VENV/bin/python" - <<'PY' >"$SETUP_EVIDENCE/executorch_environment.json"
import json
import platform
from importlib.metadata import version

print(json.dumps({
    "architecture": platform.machine(),
    "python": platform.python_version(),
    "torch": version("torch"),
    "torchvision": version("torchvision"),
    "executorch": version("executorch"),
    "numpy": version("numpy"),
    "opencv_python_headless": version("opencv-python-headless"),
    "psutil": version("psutil"),
}, indent=2, sort_keys=True))
PY
df -h >"$SETUP_EVIDENCE/disk.txt"
echo "GRAVITON_SETUP_VALID"
