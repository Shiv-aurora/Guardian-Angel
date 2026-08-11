#!/usr/bin/env bash

set -Eeuo pipefail

readonly AWS_REGION="${AWS_REGION:-us-east-1}"
readonly AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-$AWS_REGION}"
readonly PROJECT_TAG="DeadlineAI"
readonly PURPOSE_TAG="ArmAIChallenge"
readonly MANAGED_BY_TAG="Codex"
readonly AWS_TOOLS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly REPO_ROOT="$(cd "$AWS_TOOLS_DIR/../.." && pwd)"
readonly STATE_DIR="${DEADLINEAI_AWS_STATE_DIR:-$AWS_TOOLS_DIR/.state}"
readonly STATE_FILE="$STATE_DIR/run.env"

export AWS_REGION AWS_DEFAULT_REGION

if [[ "$AWS_REGION" != "us-east-1" ]]; then
  echo "ERROR: DeadlineAI AWS validation is restricted to us-east-1 (got $AWS_REGION)." >&2
  exit 2
fi

require_command() {
  local command_name
  for command_name in "$@"; do
    if ! command -v "$command_name" >/dev/null 2>&1; then
      echo "ERROR: required command not found: $command_name" >&2
      exit 2
    fi
  done
}

load_state() {
  if [[ ! -f "$STATE_FILE" ]]; then
    echo "ERROR: AWS run state does not exist: $STATE_FILE" >&2
    exit 2
  fi
  # The state file is created exclusively by these scripts and contains no credentials.
  # shellcheck disable=SC1090
  source "$STATE_FILE"
}

state_set() {
  local key="$1"
  local value="$2"
  local temporary
  mkdir -p "$STATE_DIR"
  chmod 700 "$STATE_DIR"
  temporary="$(mktemp "$STATE_DIR/run.env.XXXXXX")"
  if [[ -f "$STATE_FILE" ]]; then
    awk -v key="$key" -F= '$1 != key { print }' "$STATE_FILE" >"$temporary"
  fi
  printf '%s=%q\n' "$key" "$value" >>"$temporary"
  chmod 600 "$temporary"
  mv "$temporary" "$STATE_FILE"
}

aws_json() {
  aws --region "$AWS_REGION" "$@" --output json
}

tag_json() {
  printf '[{"Key":"Project","Value":"%s"},{"Key":"Purpose","Value":"%s"},{"Key":"ManagedBy","Value":"%s"}]' \
    "$PROJECT_TAG" "$PURPOSE_TAG" "$MANAGED_BY_TAG"
}

require_clean_git() {
  local dirty
  dirty="$(git -C "$REPO_ROOT" status --porcelain)"
  if [[ -n "$dirty" ]]; then
    echo "ERROR: the repository must be clean before an AWS evidence run:" >&2
    printf '%s\n' "$dirty" >&2
    exit 2
  fi
}

active_ec2_count() {
  aws ec2 describe-instances \
    --region "$AWS_REGION" \
    --filters Name=instance-state-name,Values=pending,running,stopping,stopped \
    --query 'length(Reservations[].Instances[])' \
    --output text
}

deadlineai_active_ec2_count() {
  aws ec2 describe-instances \
    --region "$AWS_REGION" \
    --filters \
      Name=instance-state-name,Values=pending,running,stopping,stopped \
      Name=tag:Project,Values="$PROJECT_TAG" \
    --query 'length(Reservations[].Instances[])' \
    --output text
}

