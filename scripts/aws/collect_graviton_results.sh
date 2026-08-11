#!/usr/bin/env bash

set -Eeuo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
require_command aws python3 tar shasum
load_state

if [[ -z "${VALIDATION_COMMAND_ID:-}" ]]; then
  echo "ERROR: no validation command was recorded." >&2
  exit 2
fi
validation_status="$(aws ssm get-command-invocation \
  --region "$AWS_REGION" \
  --command-id "$VALIDATION_COMMAND_ID" \
  --instance-id "$INSTANCE_ID" \
  --query Status \
  --output text)"
if [[ "$validation_status" != "Success" ]]; then
  echo "ERROR: validation status is $validation_status; refusing to collect incomplete evidence." >&2
  exit 2
fi

collect_command="$(aws ssm send-command \
  --region "$AWS_REGION" \
  --instance-ids "$INSTANCE_ID" \
  --document-name AWS-RunShellScript \
  --comment 'Package and upload complete DeadlineAI Graviton evidence' \
  --timeout-seconds 3600 \
  --parameters commands='["set -Eeuo pipefail; cd /home/ec2-user/deadlineai; tar -czf /tmp/deadlineai-graviton-results.tar.gz results/aws/graviton; sha256sum /tmp/deadlineai-graviton-results.tar.gz > /tmp/deadlineai-graviton-results.tar.gz.sha256; aws s3 cp /tmp/deadlineai-graviton-results.tar.gz s3://'$BUCKET_NAME'/results/deadlineai-graviton-results.tar.gz --region '$AWS_REGION' --only-show-errors; aws s3 cp /tmp/deadlineai-graviton-results.tar.gz.sha256 s3://'$BUCKET_NAME'/results/deadlineai-graviton-results.tar.gz.sha256 --region '$AWS_REGION' --only-show-errors"]' \
  --query 'Command.CommandId' \
  --output text)"
aws ssm wait command-executed \
  --region "$AWS_REGION" \
  --command-id "$collect_command" \
  --instance-id "$INSTANCE_ID"
collect_status="$(aws ssm get-command-invocation \
  --region "$AWS_REGION" \
  --command-id "$collect_command" \
  --instance-id "$INSTANCE_ID" \
  --query Status \
  --output text)"
if [[ "$collect_status" != "Success" ]]; then
  aws ssm get-command-invocation \
    --region "$AWS_REGION" \
    --command-id "$collect_command" \
    --instance-id "$INSTANCE_ID" \
    --query StandardErrorContent \
    --output text >&2
  exit 2
fi

archive="$STATE_DIR/deadlineai-graviton-results.tar.gz"
checksum="$archive.sha256"
aws s3 cp "s3://$BUCKET_NAME/results/deadlineai-graviton-results.tar.gz" "$archive" \
  --region "$AWS_REGION" --only-show-errors
aws s3 cp "s3://$BUCKET_NAME/results/deadlineai-graviton-results.tar.gz.sha256" "$checksum" \
  --region "$AWS_REGION" --only-show-errors
expected_sha="$(awk '{print $1}' "$checksum")"
actual_sha="$(shasum -a 256 "$archive" | awk '{print $1}')"
if [[ "$actual_sha" != "$expected_sha" ]]; then
  echo "ERROR: collected evidence archive SHA-256 mismatch." >&2
  exit 2
fi

if [[ -e "$REPO_ROOT/results/aws/graviton" ]]; then
  echo "ERROR: local Graviton evidence destination already exists; refusing overwrite." >&2
  exit 2
fi
tar -C "$REPO_ROOT" -xzf "$archive"
"$REPO_ROOT/.venv/bin/python" - <<'PY'
import hashlib
import json
from pathlib import Path

root = Path("results/aws/graviton")
manifest = json.loads((root / "evidence_manifest.json").read_text())
for item in manifest["files"]:
    path = root / item["path"]
    if not path.is_file() or path.stat().st_size != item["size_bytes"]:
        raise SystemExit(f"collected evidence file missing/size mismatch: {path}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise SystemExit(f"collected evidence file hash mismatch: {path}")
print(f"VERIFIED {manifest['file_count']} remote evidence files")
PY
state_set COLLECT_COMMAND_ID "$collect_command"
state_set COLLECTED_ARCHIVE_SHA256 "$actual_sha"
state_set COLLECT_VERIFIED "true"
state_set COLLECTED_AT_UTC "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Collected and independently verified Graviton evidence: $actual_sha"

