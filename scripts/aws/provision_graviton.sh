#!/usr/bin/env bash

set -Eeuo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
require_command aws git python3 tar
load_state
require_clean_git

if [[ "$(active_ec2_count)" != "0" ]]; then
  echo "ERROR: an EC2 instance is already active; the one-instance cap forbids launch." >&2
  exit 2
fi

readonly RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ | tr '[:upper:]' '[:lower:]')"
readonly RUN_ID="deadlineai-graviton-$RUN_STAMP"
readonly BUCKET_NAME="${RUN_ID}-${AWS_ACCOUNT_ID}"
readonly OBJECT_PREFIX="payload"
readonly INSTANCE_ROLE="${RUN_ID}-instance"
readonly INSTANCE_PROFILE="${RUN_ID}-profile"
readonly SCHEDULER_ROLE="${RUN_ID}-scheduler"
readonly SCHEDULE_NAME="${RUN_ID}-ttl"
readonly SCHEDULE_GROUP="${RUN_ID}-group"
readonly SECURITY_GROUP_NAME="${RUN_ID}-ssm"
readonly PAYLOAD_DIR="$STATE_DIR/payload"
readonly PAYLOAD_ARCHIVE="$STATE_DIR/deadlineai-transfer.tar.gz"
readonly COMMIT_SHA="$(git -C "$REPO_ROOT" rev-parse HEAD)"

instance_id=""
security_group_id=""

cleanup_failed_provision() {
  local exit_code="$1"
  trap - ERR
  set +e
  echo "Provisioning failed; removing only resources named for $RUN_ID." >&2
  if [[ -n "$instance_id" ]]; then
    for _ in 1 2 3 4 5 6; do
      if aws ec2 terminate-instances \
        --region "$AWS_REGION" --instance-ids "$instance_id" >/dev/null 2>&1; then
        break
      fi
      sleep 2
    done
    aws ec2 wait instance-terminated \
      --region "$AWS_REGION" --instance-ids "$instance_id" >/dev/null 2>&1
  fi
  aws scheduler delete-schedule \
    --region "$AWS_REGION" --group-name "$SCHEDULE_GROUP" \
    --name "$SCHEDULE_NAME" >/dev/null 2>&1
  aws scheduler delete-schedule-group \
    --region "$AWS_REGION" --name "$SCHEDULE_GROUP" >/dev/null 2>&1
  aws iam delete-role-policy \
    --role-name "$SCHEDULER_ROLE" \
    --policy-name TerminateExactDeadlineAIInstance >/dev/null 2>&1
  aws iam delete-role --role-name "$SCHEDULER_ROLE" >/dev/null 2>&1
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
  if [[ -n "$security_group_id" ]]; then
    aws ec2 delete-security-group \
      --region "$AWS_REGION" --group-id "$security_group_id" >/dev/null 2>&1
  fi
  aws s3 rm "s3://$BUCKET_NAME" \
    --recursive --region "$AWS_REGION" --only-show-errors >/dev/null 2>&1
  aws s3api delete-bucket \
    --region "$AWS_REGION" --bucket "$BUCKET_NAME" >/dev/null 2>&1
  exit "$exit_code"
}
trap 'cleanup_failed_provision $?' ERR

rm -rf "$PAYLOAD_DIR"
mkdir -p \
  "$PAYLOAD_DIR/results/crossing/training-final" \
  "$PAYLOAD_DIR/results/crossing/artifacts/executorch-fp32" \
  "$PAYLOAD_DIR/results/crossing/frozen-test" \
  "$PAYLOAD_DIR/splits/.deadlineai-evaluation-receipts"

git -C "$REPO_ROOT" bundle create "$PAYLOAD_DIR/deadlineai.bundle" HEAD
cp "$REPO_ROOT/results/crossing/training-final/best.pt" \
  "$PAYLOAD_DIR/results/crossing/training-final/"
cp "$REPO_ROOT/results/crossing/artifacts/executorch-fp32/model.pte"* \
  "$PAYLOAD_DIR/results/crossing/artifacts/executorch-fp32/"
cp "$REPO_ROOT/results/crossing/frozen-test/"* \
  "$PAYLOAD_DIR/results/crossing/frozen-test/"
cp "$REPO_ROOT/splits/.deadlineai-evaluation-receipts/"*.json \
  "$PAYLOAD_DIR/splits/.deadlineai-evaluation-receipts/"
tar -C "$PAYLOAD_DIR" -czf "$PAYLOAD_ARCHIVE" .

aws s3api create-bucket --region "$AWS_REGION" --bucket "$BUCKET_NAME" >/dev/null
aws s3api put-public-access-block \
  --region "$AWS_REGION" \
  --bucket "$BUCKET_NAME" \
  --public-access-block-configuration \
    BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
aws s3api put-bucket-encryption \
  --region "$AWS_REGION" \
  --bucket "$BUCKET_NAME" \
  --server-side-encryption-configuration \
    '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"},"BucketKeyEnabled":true}]}'
aws s3api put-bucket-tagging \
  --region "$AWS_REGION" \
  --bucket "$BUCKET_NAME" \
  --tagging "{\"TagSet\":$(tag_json)}"
aws s3api put-bucket-lifecycle-configuration \
  --region "$AWS_REGION" \
  --bucket "$BUCKET_NAME" \
  --lifecycle-configuration \
    '{"Rules":[{"ID":"expire-temporary-payload","Status":"Enabled","Filter":{"Prefix":"payload/"},"Expiration":{"Days":1},"AbortIncompleteMultipartUpload":{"DaysAfterInitiation":1}}]}'
aws s3 cp "$PAYLOAD_ARCHIVE" "s3://$BUCKET_NAME/$OBJECT_PREFIX/deadlineai-transfer.tar.gz" \
  --region "$AWS_REGION" \
  --only-show-errors

cat >"$STATE_DIR/ec2-trust.json" <<'JSON'
{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}
JSON
aws iam create-role \
  --role-name "$INSTANCE_ROLE" \
  --assume-role-policy-document "file://$STATE_DIR/ec2-trust.json" \
  --tags "$(tag_json)" >/dev/null
aws iam attach-role-policy \
  --role-name "$INSTANCE_ROLE" \
  --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
cat >"$STATE_DIR/s3-read-policy.json" <<JSON
{"Version":"2012-10-17","Statement":[{"Sid":"ReadExactPayload","Effect":"Allow","Action":"s3:GetObject","Resource":"arn:aws:s3:::$BUCKET_NAME/$OBJECT_PREFIX/*"},{"Sid":"WriteExactEvidencePrefix","Effect":"Allow","Action":"s3:PutObject","Resource":"arn:aws:s3:::$BUCKET_NAME/results/*"}]}
JSON
aws iam put-role-policy \
  --role-name "$INSTANCE_ROLE" \
  --policy-name ExactDeadlineAIPayloadRead \
  --policy-document "file://$STATE_DIR/s3-read-policy.json"
aws iam create-instance-profile \
  --instance-profile-name "$INSTANCE_PROFILE" \
  --tags "$(tag_json)" >/dev/null
aws iam add-role-to-instance-profile \
  --instance-profile-name "$INSTANCE_PROFILE" \
  --role-name "$INSTANCE_ROLE"

vpc_id="$(aws ec2 describe-vpcs \
  --region "$AWS_REGION" \
  --filters Name=is-default,Values=true \
  --query 'Vpcs[0].VpcId' \
  --output text)"
subnet_id="$(aws ec2 describe-subnets \
  --region "$AWS_REGION" \
  --filters Name=vpc-id,Values="$vpc_id" Name=availability-zone,Values="${AWS_REGION}a" \
  --query 'Subnets[?MapPublicIpOnLaunch].SubnetId | [0]' \
  --output text)"
if [[ -z "$subnet_id" || "$subnet_id" == "None" ]]; then
  echo "ERROR: no public default subnet is available in ${AWS_REGION}a." >&2
  cleanup_failed_provision 2
fi

security_group_id="$(aws ec2 create-security-group \
  --region "$AWS_REGION" \
  --group-name "$SECURITY_GROUP_NAME" \
  --description 'DeadlineAI SSM-only Graviton benchmark; no ingress' \
  --vpc-id "$vpc_id" \
  --tag-specifications "[{\"ResourceType\":\"security-group\",\"Tags\":$(tag_json)}]" \
  --query GroupId \
  --output text)"

# IAM instance-profile propagation is eventually consistent.
sleep 10
instance_id="$(aws ec2 run-instances \
  --region "$AWS_REGION" \
  --image-id "$AMI_ID" \
  --instance-type "$INSTANCE_TYPE" \
  --count 1 \
  --subnet-id "$subnet_id" \
  --security-group-ids "$security_group_id" \
  --associate-public-ip-address \
  --iam-instance-profile Name="$INSTANCE_PROFILE" \
  --metadata-options HttpTokens=required,HttpEndpoint=enabled,InstanceMetadataTags=enabled \
  --instance-initiated-shutdown-behavior terminate \
  --block-device-mappings 'DeviceName=/dev/xvda,Ebs={DeleteOnTermination=true,Encrypted=true,VolumeSize=40,VolumeType=gp3}' \
  --tag-specifications \
    "[{\"ResourceType\":\"instance\",\"Tags\":$(tag_json)},{\"ResourceType\":\"volume\",\"Tags\":$(tag_json)}]" \
  --query 'Instances[0].InstanceId' \
  --output text)"

# Persist the exact instance immediately, before constructing the independent kill switch.
state_set RUN_ID "$RUN_ID"
state_set COMMIT_SHA "$COMMIT_SHA"
state_set BUCKET_NAME "$BUCKET_NAME"
state_set OBJECT_PREFIX "$OBJECT_PREFIX"
state_set INSTANCE_ROLE "$INSTANCE_ROLE"
state_set INSTANCE_PROFILE "$INSTANCE_PROFILE"
state_set SCHEDULER_ROLE "$SCHEDULER_ROLE"
state_set SCHEDULE_NAME "$SCHEDULE_NAME"
state_set SCHEDULE_GROUP "$SCHEDULE_GROUP"
state_set SECURITY_GROUP_ID "$security_group_id"
state_set VPC_ID "$vpc_id"
state_set SUBNET_ID "$subnet_id"
state_set INSTANCE_ID "$instance_id"
state_set LAUNCHED_AT_UTC "$(date -u +%Y-%m-%dT%H:%M:%SZ)"

cat >"$STATE_DIR/scheduler-trust.json" <<'JSON'
{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"scheduler.amazonaws.com"},"Action":"sts:AssumeRole"}]}
JSON
aws iam create-role \
  --role-name "$SCHEDULER_ROLE" \
  --assume-role-policy-document "file://$STATE_DIR/scheduler-trust.json" \
  --tags "$(tag_json)" >/dev/null
cat >"$STATE_DIR/terminate-policy.json" <<JSON
{"Version":"2012-10-17","Statement":[{"Sid":"TerminateExactDeadlineAIInstance","Effect":"Allow","Action":"ec2:TerminateInstances","Resource":"arn:aws:ec2:$AWS_REGION:$AWS_ACCOUNT_ID:instance/$instance_id"}]}
JSON
aws iam put-role-policy \
  --role-name "$SCHEDULER_ROLE" \
  --policy-name TerminateExactDeadlineAIInstance \
  --policy-document "file://$STATE_DIR/terminate-policy.json"
scheduler_role_arn="$(aws iam get-role \
  --role-name "$SCHEDULER_ROLE" \
  --query Role.Arn \
  --output text)"
terminate_at="$(python3 - <<'PY'
from datetime import UTC, datetime, timedelta
print((datetime.now(UTC) + timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M:%S"))
PY
)"
target_json="$(python3 - "$scheduler_role_arn" "$instance_id" <<'PY'
import json
import sys
print(json.dumps({
    "Arn": "arn:aws:scheduler:::aws-sdk:ec2:terminateInstances",
    "RoleArn": sys.argv[1],
    "Input": json.dumps({"InstanceIds": [sys.argv[2]]}, separators=(",", ":")),
}))
PY
)"
schedule_group_arn="$(aws scheduler create-schedule-group \
  --region "$AWS_REGION" \
  --name "$SCHEDULE_GROUP" \
  --tags "$(tag_json)" \
  --query ScheduleGroupArn \
  --output text)"
state_set SCHEDULE_GROUP_ARN "$schedule_group_arn"
schedule_created="false"
for _ in 1 2 3 4 5 6; do
  if aws scheduler create-schedule \
    --region "$AWS_REGION" \
    --group-name "$SCHEDULE_GROUP" \
    --name "$SCHEDULE_NAME" \
    --description "Terminate exact DeadlineAI instance $instance_id after 12 hours" \
    --schedule-expression "at($terminate_at)" \
    --schedule-expression-timezone UTC \
    --flexible-time-window '{"Mode":"OFF"}' \
    --action-after-completion DELETE \
    --target "$target_json" >/dev/null 2>&1; then
    schedule_created="true"
    break
  fi
  sleep 5
done
if [[ "$schedule_created" != "true" ]]; then
  echo "ERROR: Scheduler could not assume its exact-instance role after bounded retries." >&2
  cleanup_failed_provision 2
fi
schedule_arn="$(aws scheduler get-schedule \
  --region "$AWS_REGION" \
  --group-name "$SCHEDULE_GROUP" \
  --name "$SCHEDULE_NAME" \
  --query Arn \
  --output text)"
schedule_json="$(aws scheduler get-schedule \
  --region "$AWS_REGION" \
  --group-name "$SCHEDULE_GROUP" \
  --name "$SCHEDULE_NAME" \
  --output json)"
python3 - "$schedule_json" "$instance_id" "$terminate_at" <<'PY'
import json
import sys

schedule = json.loads(sys.argv[1])
target = json.loads(schedule["Target"]["Input"])
expected_expression = f"at({sys.argv[3]})"
if target != {"InstanceIds": [sys.argv[2]]}:
    raise SystemExit("ERROR: termination schedule targets the wrong instance")
if schedule["ScheduleExpression"] != expected_expression or schedule["State"] != "ENABLED":
    raise SystemExit("ERROR: termination schedule is not enabled at the expected time")
PY

state_set SCHEDULE_ARN "$schedule_arn"
state_set TERMINATE_AT_UTC "${terminate_at}Z"

schedule_group_tags="$(aws scheduler list-tags-for-resource \
  --region "$AWS_REGION" \
  --resource-arn "$schedule_group_arn" \
  --output json)"
python3 - "$schedule_group_tags" <<'PY'
import json
import sys

actual = {item["Key"]: item["Value"] for item in json.loads(sys.argv[1])["Tags"]}
expected = {
    "Project": "DeadlineAI",
    "Purpose": "ArmAIChallenge",
    "ManagedBy": "Codex",
}
if actual != expected:
    raise SystemExit(f"ERROR: schedule-group tags differ: expected {expected!r}, got {actual!r}")
PY

state_set BUDGET_ACTION_STATUS "not_attempted"

aws ec2 wait instance-running --region "$AWS_REGION" --instance-ids "$instance_id"
volume_id="$(aws ec2 describe-instances \
  --region "$AWS_REGION" \
  --instance-ids "$instance_id" \
  --query 'Reservations[0].Instances[0].BlockDeviceMappings[0].Ebs.VolumeId' \
  --output text)"
state_set VOLUME_ID "$volume_id"
aws ec2 create-tags \
  --region "$AWS_REGION" \
  --resources "$instance_id" \
  --tags Key=Name,Value="$RUN_ID" Key=Project,Value="$PROJECT_TAG" \
    Key=Purpose,Value="$PURPOSE_TAG" Key=ManagedBy,Value="$MANAGED_BY_TAG"

printf 'Provisioned %s (%s) in %s.\n' "$instance_id" "$INSTANCE_TYPE" "$AWS_REGION"
printf 'Verified independent termination schedule: %s at %sZ.\n' "$SCHEDULE_NAME" "$terminate_at"
printf 'No inbound security-group rules were created.\n'
trap - ERR
