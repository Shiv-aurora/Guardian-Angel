#!/usr/bin/env bash

set -Eeuo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
require_command aws python3
load_state

if [[ "$BUDGET_ACTION_STATUS" == "created" ]]; then
  echo "Budget action already exists: $BUDGET_ACTION_ID"
  exit 0
fi

readonly BUDGET_ROLE="${RUN_ID}-budget"
readonly BUDGET_TOPIC="${RUN_ID}-budget"

cleanup_partial() {
  set +e
  if [[ -n "${topic_arn:-}" ]]; then
    aws sns delete-topic --region "$AWS_REGION" --topic-arn "$topic_arn" >/dev/null 2>&1
  fi
  aws iam delete-role-policy \
    --role-name "$BUDGET_ROLE" \
    --policy-name StopExactDeadlineAIInstance >/dev/null 2>&1
  aws iam delete-role --role-name "$BUDGET_ROLE" >/dev/null 2>&1
}

cat >"$STATE_DIR/budgets-trust.json" <<'JSON'
{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"budgets.amazonaws.com"},"Action":"sts:AssumeRole"}]}
JSON

if ! aws iam create-role \
  --role-name "$BUDGET_ROLE" \
  --assume-role-policy-document "file://$STATE_DIR/budgets-trust.json" \
  --tags "$(tag_json)" >/dev/null; then
  state_set BUDGET_ACTION_STATUS "not_created_role_error"
  echo "Budget backstop was not created: the narrow execution role could not be created." >&2
  exit 0
fi

cat >"$STATE_DIR/budget-stop-policy.json" <<JSON
{"Version":"2012-10-17","Statement":[{"Sid":"DescribeForBudgetAutomation","Effect":"Allow","Action":"ec2:DescribeInstanceStatus","Resource":"*"},{"Sid":"StopExactInstanceViaSSM","Effect":"Allow","Action":"ec2:StopInstances","Resource":"arn:aws:ec2:$AWS_REGION:$AWS_ACCOUNT_ID:instance/$INSTANCE_ID","Condition":{"ForAnyValue:StringEquals":{"aws:CalledVia":["ssm.amazonaws.com"]}}},{"Sid":"RunAWSStopDocument","Effect":"Allow","Action":"ssm:StartAutomationExecution","Resource":["arn:aws:ssm:$AWS_REGION::document/AWS-StopEC2Instance","arn:aws:ssm:$AWS_REGION:$AWS_ACCOUNT_ID:automation-execution/*","arn:aws:ssm:$AWS_REGION::automation-definition/AWS-StopEC2Instance:*"]}]}
JSON
aws iam put-role-policy \
  --role-name "$BUDGET_ROLE" \
  --policy-name StopExactDeadlineAIInstance \
  --policy-document "file://$STATE_DIR/budget-stop-policy.json"
budget_role_arn="$(aws iam get-role --role-name "$BUDGET_ROLE" --query Role.Arn --output text)"

topic_arn="$(aws sns create-topic \
  --region "$AWS_REGION" \
  --name "$BUDGET_TOPIC" \
  --tags "$(tag_json)" \
  --query TopicArn \
  --output text)"
cat >"$STATE_DIR/budget-topic-policy.json" <<JSON
{"Version":"2012-10-17","Statement":[{"Sid":"AllowBudgetNotifications","Effect":"Allow","Principal":{"Service":"budgets.amazonaws.com"},"Action":"sns:Publish","Resource":"$topic_arn","Condition":{"StringEquals":{"AWS:SourceAccount":"$AWS_ACCOUNT_ID"}}}]}
JSON
aws sns set-topic-attributes \
  --region "$AWS_REGION" \
  --topic-arn "$topic_arn" \
  --attribute-name Policy \
  --attribute-value "$(cat "$STATE_DIR/budget-topic-policy.json")"

action_id=""
action_created="false"
for _ in 1 2 3 4 5 6; do
  if action_id="$(aws budgets create-budget-action \
    --account-id "$AWS_ACCOUNT_ID" \
    --budget-name "$BUDGET_NAME" \
    --notification-type ACTUAL \
    --action-type RUN_SSM_DOCUMENTS \
    --action-threshold ActionThresholdValue=100,ActionThresholdType=PERCENTAGE \
    --definition "SsmActionDefinition={ActionSubType=STOP_EC2_INSTANCES,Region=$AWS_REGION,InstanceIds=[$INSTANCE_ID]}" \
    --execution-role-arn "$budget_role_arn" \
    --approval-model AUTOMATIC \
    --subscribers "SubscriptionType=SNS,Address=$topic_arn" \
    --resource-tags "$(tag_json)" \
    --query ActionId \
    --output text 2>/dev/null)"; then
    action_created="true"
    break
  fi
  sleep 5
done
if [[ "$action_created" == "true" ]]; then
  action="$(aws budgets describe-budget-action \
    --account-id "$AWS_ACCOUNT_ID" \
    --budget-name "$BUDGET_NAME" \
    --action-id "$action_id" \
    --output json)"
  python3 - "$action" "$INSTANCE_ID" <<'PY'
import json
import sys

action = json.loads(sys.argv[1])["Action"]
definition = action["Definition"]["SsmActionDefinition"]
if action["ApprovalModel"] != "AUTOMATIC":
    raise SystemExit("budget action is not automatic")
if action["ActionThreshold"] != {
    "ActionThresholdValue": 100.0,
    "ActionThresholdType": "PERCENTAGE",
}:
    raise SystemExit("budget action threshold is not 100 percent")
if definition["ActionSubType"] != "STOP_EC2_INSTANCES":
    raise SystemExit("budget action is not a stop action")
if definition["InstanceIds"] != [sys.argv[2]]:
    raise SystemExit("budget action does not target the exact benchmark instance")
PY
  state_set BUDGET_ACTION_STATUS "created"
  state_set BUDGET_ACTION_ID "$action_id"
  state_set BUDGET_ROLE "$BUDGET_ROLE"
  state_set BUDGET_TOPIC_ARN "$topic_arn"
  echo "Created automatic 100% ACTUAL budget stop action for exact instance $INSTANCE_ID."
else
  cleanup_partial
  state_set BUDGET_ACTION_STATUS "not_created_api_error"
  echo "Budget backstop was not created; mandatory TTL schedule remains verified." >&2
fi
