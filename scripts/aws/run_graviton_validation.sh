#!/usr/bin/env bash

set -Eeuo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
require_command aws python3
load_state

mode="${1:-start}"
if [[ "$mode" == "status" ]]; then
  if [[ -z "${VALIDATION_COMMAND_ID:-}" ]]; then
    echo "ERROR: no validation command has been started." >&2
    exit 2
  fi
  aws ssm get-command-invocation \
    --region "$AWS_REGION" \
    --command-id "$VALIDATION_COMMAND_ID" \
    --instance-id "$INSTANCE_ID" \
    --query '{Status:Status,StatusDetails:StatusDetails,ResponseCode:ResponseCode,StandardOutput:StandardOutputContent,StandardError:StandardErrorContent}' \
    --output json
  exit 0
fi
if [[ "$mode" != "start" ]]; then
  echo "Usage: $0 [start|status]" >&2
  exit 2
fi
if [[ -n "${VALIDATION_COMMAND_ID:-}" ]]; then
  previous_status="$(aws ssm get-command-invocation \
    --region "$AWS_REGION" \
    --command-id "$VALIDATION_COMMAND_ID" \
    --instance-id "$INSTANCE_ID" \
    --query Status \
    --output text)"
  if [[ "$previous_status" != "Failed" && "$previous_status" != "Cancelled" && \
    "$previous_status" != "TimedOut" ]]; then
    echo "ERROR: validation has already been submitted: $VALIDATION_COMMAND_ID ($previous_status)" >&2
    exit 2
  fi
  state_set VALIDATION_COMMAND_ID ""
fi

command_id="$(aws ssm send-command \
  --region "$AWS_REGION" \
  --instance-ids "$INSTANCE_ID" \
  --document-name AWS-RunShellScript \
  --comment 'DeadlineAI frozen Graviton TEST benchmarks and perf-stat attempt' \
  --timeout-seconds 43200 \
  --parameters commands='["sudo -iu ec2-user bash /home/ec2-user/deadlineai/scripts/aws/remote/run_validation.sh"]' \
  --query 'Command.CommandId' \
  --output text)"
state_set VALIDATION_COMMAND_ID "$command_id"
state_set VALIDATION_STARTED_AT_UTC "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Submitted validation command: $command_id"
echo "Poll with: scripts/aws/run_graviton_validation.sh status"
