#!/usr/bin/env bash

set -Eeuo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
require_command aws python3
load_state

mode="${1:-start}"
if [[ "$mode" == "status" ]]; then
  if [[ -z "${SETUP_COMMAND_ID:-}" ]]; then
    echo "ERROR: no setup command has been started." >&2
    exit 2
  fi
  aws ssm get-command-invocation \
    --region "$AWS_REGION" \
    --command-id "$SETUP_COMMAND_ID" \
    --instance-id "$INSTANCE_ID" \
    --query '{Status:Status,StatusDetails:StatusDetails,ResponseCode:ResponseCode,StandardOutput:StandardOutputContent,StandardError:StandardErrorContent}' \
    --output json
  exit 0
fi
if [[ "$mode" != "start" ]]; then
  echo "Usage: $0 [start|status]" >&2
  exit 2
fi
if [[ -n "${SETUP_COMMAND_ID:-}" ]]; then
  previous_status="$(aws ssm get-command-invocation \
    --region "$AWS_REGION" \
    --command-id "$SETUP_COMMAND_ID" \
    --instance-id "$INSTANCE_ID" \
    --query Status \
    --output text)"
  if [[ "$previous_status" != "Failed" && "$previous_status" != "Cancelled" && \
    "$previous_status" != "TimedOut" ]]; then
    echo "ERROR: setup has already been submitted: $SETUP_COMMAND_ID ($previous_status)" >&2
    exit 2
  fi
  state_set SETUP_COMMAND_ID ""
fi

ssm_online="false"
for _ in 1 2 3 4 5 6 7 8 9 10 11 12; do
  ping_status="$(aws ssm describe-instance-information \
    --region "$AWS_REGION" \
    --filters Key=InstanceIds,Values="$INSTANCE_ID" \
    --query 'InstanceInformationList[0].PingStatus' \
    --output text)"
  if [[ "$ping_status" == "Online" ]]; then
    ssm_online="true"
    break
  fi
  sleep 5
done
if [[ "$ssm_online" != "true" ]]; then
  echo "ERROR: the benchmark instance did not become Online in SSM within 60 seconds." >&2
  exit 2
fi
bootstrap="$(cat <<EOF
set -Eeuo pipefail
dnf install -y awscli-2 git tar gzip xz
dnf install -y perf || true
if command -v python3.13 >/dev/null 2>&1; then
  :
elif dnf list --available python3.13 >/dev/null 2>&1; then
  dnf install -y python3.13
elif command -v python3.12 >/dev/null 2>&1; then
  :
elif dnf list --available python3.12 >/dev/null 2>&1; then
  dnf install -y python3.12
elif command -v python3.11 >/dev/null 2>&1; then
  :
elif dnf list --available python3.11 >/dev/null 2>&1; then
  dnf install -y python3.11
else
  echo 'ERROR: Amazon Linux repositories do not offer Python 3.11-3.13.' >&2
  exit 2
fi
mkdir -p /opt/deadlineai-transfer
aws s3 cp s3://$BUCKET_NAME/$OBJECT_PREFIX/deadlineai-transfer.tar.gz /opt/deadlineai-transfer/payload.tar.gz --region $AWS_REGION --only-show-errors
tar -C /opt/deadlineai-transfer -xzf /opt/deadlineai-transfer/payload.tar.gz
if [[ -d /home/ec2-user/deadlineai/.git ]]; then
  if [[ -n "\$(sudo -iu ec2-user git -C /home/ec2-user/deadlineai status --porcelain --untracked-files=no)" ]]; then
    echo 'ERROR: existing remote checkout has tracked modifications.' >&2
    exit 2
  fi
  sudo -iu ec2-user git -C /home/ec2-user/deadlineai \
    fetch /opt/deadlineai-transfer/deadlineai.bundle HEAD
  sudo -iu ec2-user git -C /home/ec2-user/deadlineai checkout --detach $COMMIT_SHA
else
  sudo -iu ec2-user git clone \
    /opt/deadlineai-transfer/deadlineai.bundle /home/ec2-user/deadlineai
  sudo -iu ec2-user git -C /home/ec2-user/deadlineai checkout $COMMIT_SHA
fi
cp -a /opt/deadlineai-transfer/results /home/ec2-user/deadlineai/
mkdir -p /home/ec2-user/deadlineai/splits/.deadlineai-evaluation-receipts
cp -a /opt/deadlineai-transfer/splits/.deadlineai-evaluation-receipts/. /home/ec2-user/deadlineai/splits/.deadlineai-evaluation-receipts/
chown -R ec2-user:ec2-user /home/ec2-user/deadlineai
sudo -iu ec2-user bash /home/ec2-user/deadlineai/scripts/aws/remote/setup.sh
EOF
)"
python3 - "$bootstrap" "$STATE_DIR/setup-parameters.json" <<'PY'
import json
import sys
from pathlib import Path
Path(sys.argv[2]).write_text(json.dumps({"commands": [sys.argv[1]]}))
PY
command_id="$(aws ssm send-command \
  --region "$AWS_REGION" \
  --instance-ids "$INSTANCE_ID" \
  --document-name AWS-RunShellScript \
  --comment 'DeadlineAI verified Graviton setup and dataset reconstruction' \
  --timeout-seconds 43200 \
  --parameters "file://$STATE_DIR/setup-parameters.json" \
  --query 'Command.CommandId' \
  --output text)"
state_set SETUP_COMMAND_ID "$command_id"
state_set SETUP_STARTED_AT_UTC "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Submitted setup command: $command_id"
echo "Poll with: scripts/aws/setup_graviton.sh status"
