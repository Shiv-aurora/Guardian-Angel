#!/usr/bin/env bash

set -Eeuo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
require_command aws python3
load_state

active_instances="$(deadlineai_active_ec2_count)"
active_volumes="$(aws ec2 describe-volumes \
  --region "$AWS_REGION" \
  --filters Name=tag:Project,Values="$PROJECT_TAG" \
  --query 'length(Volumes[?State!=`deleted`])' \
  --output text)"
schedule_count="$(aws scheduler list-schedules \
  --region "$AWS_REGION" \
  --name-prefix "$RUN_ID" \
  --query 'length(Schedules)' \
  --output text)"
schedule_group_count="$(aws scheduler list-schedule-groups \
  --region "$AWS_REGION" \
  --name-prefix "$RUN_ID" \
  --query 'length(ScheduleGroups)' \
  --output text)"
security_group_count="$(aws ec2 describe-security-groups \
  --region "$AWS_REGION" \
  --filters Name=group-id,Values="$SECURITY_GROUP_ID" \
  --query 'length(SecurityGroups)' \
  --output text)"
bucket_count="$(aws s3api list-buckets \
  --query "length(Buckets[?Name=='$BUCKET_NAME'])" \
  --output text)"
role_count="$(aws iam list-roles \
  --query "length(Roles[?RoleName=='$INSTANCE_ROLE' || RoleName=='$SCHEDULER_ROLE' || RoleName=='${BUDGET_ROLE:-__none__}'])" \
  --output text)"
profile_count="$(aws iam list-instance-profiles \
  --query "length(InstanceProfiles[?InstanceProfileName=='$INSTANCE_PROFILE'])" \
  --output text)"
topic_count=0
if [[ -n "${BUDGET_TOPIC_ARN:-}" ]]; then
  topic_count="$(aws sns list-topics \
    --region "$AWS_REGION" \
    --query "length(Topics[?TopicArn=='$BUDGET_TOPIC_ARN'])" \
    --output text)"
fi
budget_action_count=0
if [[ -n "${BUDGET_ACTION_ID:-}" ]]; then
  budget_action_count="$(aws budgets describe-budget-actions-for-budget \
    --account-id "$AWS_ACCOUNT_ID" \
    --budget-name "$BUDGET_NAME" \
    --query "length(Actions[?ActionId=='$BUDGET_ACTION_ID'])" \
    --output text)"
fi
budget_limit="$(aws budgets describe-budget \
  --account-id "$AWS_ACCOUNT_ID" \
  --budget-name "$BUDGET_NAME" \
  --query 'Budget.BudgetLimit.Amount' \
  --output text)"

python3 - \
  "$active_instances" "$active_volumes" "$schedule_count" "$security_group_count" \
  "$bucket_count" "$role_count" "$profile_count" "$topic_count" "$budget_action_count" \
  "$schedule_group_count" "$BUDGET_NAME" "$budget_limit" <<'PY'
import json
import sys

names = (
    "active_instances", "active_volumes", "schedules", "security_groups", "buckets",
    "iam_roles", "instance_profiles", "sns_topics", "temporary_budget_actions", "schedule_groups",
)
counts = {name: int(value) for name, value in zip(names, sys.argv[1:11], strict=True)}
if any(counts.values()):
    raise SystemExit("INVALID teardown: " + json.dumps(counts, sort_keys=True))
print(json.dumps({
    "status": "VALID",
    "region": "us-east-1",
    "remaining_temporary_resources": counts,
    "existing_manual_budget": {"name": sys.argv[11], "limit_usd": sys.argv[12], "preserved": True},
    "benchmark_compute_running": False,
}, indent=2, sort_keys=True))
PY
