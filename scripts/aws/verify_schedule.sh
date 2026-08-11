#!/usr/bin/env bash

set -Eeuo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
require_command aws python3
load_state

schedule="$(aws scheduler get-schedule \
  --region "$AWS_REGION" \
  --group-name "$SCHEDULE_GROUP" \
  --name "$SCHEDULE_NAME" \
  --output json)"
python3 - "$schedule" "$INSTANCE_ID" "$TERMINATE_AT_UTC" <<'PY'
import json
import sys

schedule = json.loads(sys.argv[1])
target = json.loads(schedule["Target"]["Input"])
if schedule["State"] != "ENABLED":
    raise SystemExit("INVALID: schedule is not enabled")
if target != {"InstanceIds": [sys.argv[2]]}:
    raise SystemExit("INVALID: schedule does not target the exact instance")
expected = f"at({sys.argv[3].removesuffix('Z')})"
if schedule["ScheduleExpression"] != expected:
    raise SystemExit("INVALID: schedule time differs from the locally recorded kill time")
print(json.dumps({
    "status": "VALID",
    "instance_id": sys.argv[2],
    "schedule_name": schedule["Name"],
    "schedule_expression": schedule["ScheduleExpression"],
    "state": schedule["State"],
    "action_after_completion": schedule.get("ActionAfterCompletion"),
}, indent=2, sort_keys=True))
PY
