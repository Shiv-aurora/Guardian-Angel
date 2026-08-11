#!/usr/bin/env bash

set -Eeuo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
require_command aws
load_state

if [[ "${COLLECT_VERIFIED:-false}" != "true" && "${1:-}" != "--force-after-verified-manual-copy" ]]; then
  echo "ERROR: local evidence collection is not verified; refusing teardown." >&2
  echo "Use --force-after-verified-manual-copy only after independently verifying a manual copy." >&2
  exit 2
fi
if [[ "$BUCKET_NAME" != "$RUN_ID-$AWS_ACCOUNT_ID" ]]; then
  echo "ERROR: recorded temporary bucket is inconsistent with this run." >&2
  exit 2
fi
if [[ "$INSTANCE_ROLE" != "$RUN_ID-instance" || "$SCHEDULER_ROLE" != "$RUN_ID-scheduler" ]]; then
  echo "ERROR: recorded IAM resource names are inconsistent with this run." >&2
  exit 2
fi

set +e
if [[ "${BUDGET_ACTION_STATUS:-}" == "created" && -n "${BUDGET_ACTION_ID:-}" ]]; then
  aws budgets delete-budget-action \
    --account-id "$AWS_ACCOUNT_ID" \
    --budget-name "$BUDGET_NAME" \
    --action-id "$BUDGET_ACTION_ID" >/dev/null
fi

instance_state="$(aws ec2 describe-instances \
  --region "$AWS_REGION" \
  --instance-ids "$INSTANCE_ID" \
  --query 'Reservations[0].Instances[0].State.Name' \
  --output text 2>/dev/null)"
if [[ "$instance_state" != "terminated" && -n "$instance_state" && "$instance_state" != "None" ]]; then
  aws ec2 terminate-instances \
    --region "$AWS_REGION" \
    --instance-ids "$INSTANCE_ID" >/dev/null
  aws ec2 wait instance-terminated \
    --region "$AWS_REGION" \
    --instance-ids "$INSTANCE_ID"
fi

aws scheduler delete-schedule \
  --region "$AWS_REGION" \
  --group-name "${SCHEDULE_GROUP:-default}" \
  --name "$SCHEDULE_NAME" >/dev/null 2>&1
if [[ -n "${SCHEDULE_GROUP:-}" ]]; then
  aws scheduler delete-schedule-group \
    --region "$AWS_REGION" \
    --name "$SCHEDULE_GROUP" >/dev/null 2>&1
fi
aws iam delete-role-policy \
  --role-name "$SCHEDULER_ROLE" \
  --policy-name TerminateExactDeadlineAIInstance >/dev/null 2>&1
aws iam delete-role --role-name "$SCHEDULER_ROLE" >/dev/null 2>&1

aws s3 rm "s3://$BUCKET_NAME" --recursive --region "$AWS_REGION" --only-show-errors
aws s3api delete-bucket --region "$AWS_REGION" --bucket "$BUCKET_NAME" >/dev/null

aws iam remove-role-from-instance-profile \
  --instance-profile-name "$INSTANCE_PROFILE" \
  --role-name "$INSTANCE_ROLE" >/dev/null 2>&1
aws iam delete-instance-profile \
  --instance-profile-name "$INSTANCE_PROFILE" >/dev/null 2>&1
aws iam delete-role-policy \
  --role-name "$INSTANCE_ROLE" \
  --policy-name ExactDeadlineAIPayloadRead >/dev/null 2>&1
aws iam detach-role-policy \
  --role-name "$INSTANCE_ROLE" \
  --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore >/dev/null 2>&1
aws iam delete-role --role-name "$INSTANCE_ROLE" >/dev/null 2>&1

if [[ -n "${BUDGET_TOPIC_ARN:-}" ]]; then
  aws sns delete-topic \
    --region "$AWS_REGION" \
    --topic-arn "$BUDGET_TOPIC_ARN" >/dev/null 2>&1
fi
if [[ -n "${BUDGET_ROLE:-}" ]]; then
  aws iam delete-role-policy \
    --role-name "$BUDGET_ROLE" \
    --policy-name StopExactDeadlineAIInstance >/dev/null 2>&1
  aws iam delete-role --role-name "$BUDGET_ROLE" >/dev/null 2>&1
fi

for _ in 1 2 3 4 5 6; do
  if ! aws ec2 describe-security-groups \
    --region "$AWS_REGION" \
    --group-ids "$SECURITY_GROUP_ID" >/dev/null 2>&1; then
    break
  fi
  aws ec2 delete-security-group \
    --region "$AWS_REGION" \
    --group-id "$SECURITY_GROUP_ID" >/dev/null 2>&1
  sleep 5
done
set -e

state_set TERMINATED_AT_UTC "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
state_set TEARDOWN_COMPLETE "true"
echo "Normal teardown completed for exact run $RUN_ID."
echo "The existing budget $BUDGET_NAME was preserved."
