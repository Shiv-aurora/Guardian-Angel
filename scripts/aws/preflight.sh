#!/usr/bin/env bash

set -Eeuo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
require_command aws git python3

readonly BUDGET_NAME="${DEADLINEAI_BUDGET_NAME:-Armhackathon}"
readonly INSTANCE_TYPE="${DEADLINEAI_INSTANCE_TYPE:-c8g.xlarge}"
readonly AMI_PARAMETER="/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-arm64"

if [[ "$(active_ec2_count)" != "0" ]]; then
  echo "ERROR: at least one non-terminated EC2 instance already exists; refusing to provision." >&2
  exit 2
fi

if [[ "$(deadlineai_active_ec2_count)" != "0" ]]; then
  echo "ERROR: an active DeadlineAI EC2 instance already exists; refusing to provision." >&2
  exit 2
fi

volume_count="$(aws ec2 describe-volumes \
  --region "$AWS_REGION" \
  --filters Name=tag:Project,Values="$PROJECT_TAG" \
  --query 'length(Volumes)' \
  --output text)"
security_group_count="$(aws ec2 describe-security-groups \
  --region "$AWS_REGION" \
  --filters Name=tag:Project,Values="$PROJECT_TAG" \
  --query 'length(SecurityGroups)' \
  --output text)"
schedule_count="$(aws scheduler list-schedules \
  --region "$AWS_REGION" \
  --name-prefix deadlineai-graviton- \
  --query 'length(Schedules)' \
  --output text)"
schedule_group_count="$(aws scheduler list-schedule-groups \
  --region "$AWS_REGION" \
  --name-prefix deadlineai-graviton- \
  --query 'length(ScheduleGroups)' \
  --output text)"
role_count="$(aws iam list-roles \
  --query 'length(Roles[?starts_with(RoleName, `deadlineai-graviton-`)])' \
  --output text)"
profile_count="$(aws iam list-instance-profiles \
  --query 'length(InstanceProfiles[?starts_with(InstanceProfileName, `deadlineai-graviton-`)])' \
  --output text)"
bucket_count="$(aws s3api list-buckets \
  --query 'length(Buckets[?starts_with(Name, `deadlineai-graviton-`)])' \
  --output text)"
managed_resource_count=$((
  volume_count + security_group_count + schedule_count + schedule_group_count +
    role_count + profile_count + bucket_count
))
if [[ "$managed_resource_count" != "0" ]]; then
  echo "ERROR: existing DeadlineAI managed resources require manual inspection; refusing launch." >&2
  exit 2
fi

account_id="$(aws sts get-caller-identity --query Account --output text)"
budget="$(aws budgets describe-budget \
  --account-id "$account_id" \
  --budget-name "$BUDGET_NAME" \
  --output json)"
ami_id="$(aws ssm get-parameter \
  --region "$AWS_REGION" \
  --name "$AMI_PARAMETER" \
  --query Parameter.Value \
  --output text)"
image_arch="$(aws ec2 describe-images \
  --region "$AWS_REGION" \
  --image-ids "$ami_id" \
  --query 'Images[0].Architecture' \
  --output text)"
instance_arch="$(aws ec2 describe-instance-types \
  --region "$AWS_REGION" \
  --instance-types "$INSTANCE_TYPE" \
  --query 'InstanceTypes[0].ProcessorInfo.SupportedArchitectures[0]' \
  --output text)"

if [[ "$image_arch" != "arm64" || "$instance_arch" != "arm64" ]]; then
  echo "ERROR: selected AMI and instance type must both report arm64." >&2
  exit 2
fi

offering_count="$(aws ec2 describe-instance-type-offerings \
  --region "$AWS_REGION" \
  --location-type region \
  --filters Name=instance-type,Values="$INSTANCE_TYPE" \
  --query 'length(InstanceTypeOfferings)' \
  --output text)"
if [[ "$offering_count" == "0" ]]; then
  echo "ERROR: $INSTANCE_TYPE is not offered in $AWS_REGION." >&2
  exit 2
fi

mkdir -p "$STATE_DIR"
chmod 700 "$STATE_DIR"
state_set AWS_ACCOUNT_ID "$account_id"
state_set BUDGET_NAME "$BUDGET_NAME"
state_set INSTANCE_TYPE "$INSTANCE_TYPE"
state_set AMI_ID "$ami_id"
state_set PREFLIGHT_AT_UTC "$(date -u +%Y-%m-%dT%H:%M:%SZ)"

python3 - "$budget" "$INSTANCE_TYPE" "$ami_id" <<'PY'
import json
import sys

budget = json.loads(sys.argv[1])["Budget"]
print(json.dumps({
    "status": "VALID",
    "region": "us-east-1",
    "active_ec2_instances": 0,
    "deadlineai_managed_resources": 0,
    "budget": {
        "name": budget["BudgetName"],
        "limit": budget["BudgetLimit"],
        "time_unit": budget["TimeUnit"],
        "time_period": budget["TimePeriod"],
        "calculated_spend": budget.get("CalculatedSpend"),
    },
    "instance_type": sys.argv[2],
    "architecture": "arm64",
    "ami_id": sys.argv[3],
}, indent=2, sort_keys=True))
PY
