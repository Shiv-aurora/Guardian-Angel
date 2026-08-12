#!/usr/bin/env python3
"""Collect supplemental AWS management-event provenance without changing AWS state.

The unmodified AWS CLI response is written below the Git-ignored results tree.  A
separate public record retains only fields needed to substantiate the DeadlineAI
instance lifecycle and hashes the omitted resource identity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
from pathlib import Path
from typing import Any


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _read_run_state(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw = line.split("=", 1)
        parsed = shlex.split(raw, comments=False, posix=True)
        values[key] = parsed[0] if parsed else ""
    return values


def _lookup(region: str, resource_name: str, start: str, end: str) -> dict[str, Any]:
    command = [
        "aws",
        "cloudtrail",
        "lookup-events",
        "--region",
        region,
        "--lookup-attributes",
        f"AttributeKey=ResourceName,AttributeValue={resource_name}",
        "--start-time",
        start,
        "--end-time",
        end,
        "--max-results",
        "50",
        "--output",
        "json",
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    value = json.loads(completed.stdout)
    if not isinstance(value, dict):
        raise ValueError("CloudTrail response must be a JSON object")
    return value


def _find_instance_item(value: Any, instance_id: str) -> dict[str, Any] | None:
    if isinstance(value, dict):
        if value.get("instanceId") == instance_id:
            return value
        for item in value.values():
            found = _find_instance_item(item, instance_id)
            if found is not None:
                return found
    elif isinstance(value, list):
        for item in value:
            found = _find_instance_item(item, instance_id)
            if found is not None:
                return found
    return None


def _safe_tags(event: dict[str, Any]) -> dict[str, str]:
    allowed = {"Project", "Purpose", "ManagedBy"}
    result: dict[str, str] = {}
    request = event.get("requestParameters", {})
    for container in request.get("tagSpecificationSet", {}).get("items", []):
        for item in container.get("tags", []):
            key = item.get("key")
            value = item.get("value")
            if key in allowed and isinstance(value, str):
                result[key] = value
    return dict(sorted(result.items()))


def _sanitize_event(wrapper: dict[str, Any], instance_id: str) -> dict[str, Any]:
    embedded = json.loads(wrapper.get("CloudTrailEvent", "{}"))
    name = embedded.get("eventName") or wrapper.get("EventName")
    request = embedded.get("requestParameters") or {}
    response = embedded.get("responseElements") or {}
    item = _find_instance_item(response, instance_id) or {}
    public: dict[str, Any] = {
        "event_name": name,
        "event_source": embedded.get("eventSource") or wrapper.get("EventSource"),
        "event_time": embedded.get("eventTime"),
        "aws_region": embedded.get("awsRegion"),
        "instance_identity_sha256": _sha256_bytes(instance_id.encode()),
    }
    if name == "RunInstances":
        placement = request.get("placement") or item.get("placement") or {}
        public["launch"] = {
            "instance_type": request.get("instanceType") or item.get("instanceType"),
            "image_id": request.get("imageId") or item.get("imageId"),
            "availability_zone": placement.get("availabilityZone"),
            "tags": _safe_tags(embedded),
        }
    elif name == "TerminateInstances":
        state = item.get("currentState") or {}
        public["termination"] = {
            "current_state_code": state.get("code"),
            "current_state_name": state.get("name"),
        }
    else:
        public["resource_kind"] = "supplemental_lifecycle_control"
    return public


def _canonical_json(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=Path("scripts/aws/.state/run.env"))
    parser.add_argument(
        "--raw-output",
        type=Path,
        default=Path("results/aws/graviton/provenance/raw-local/cloudtrail.json"),
    )
    parser.add_argument(
        "--public-output",
        type=Path,
        default=Path("results/aws/graviton/provenance/public-sanitized/cloudtrail.json"),
    )
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--start-time", default="2026-08-11T22:30:00Z")
    parser.add_argument("--end-time", default="2026-08-12T02:00:00Z")
    args = parser.parse_args()

    state = _read_run_state(args.state)
    instance_id = state.get("INSTANCE_ID")
    if not instance_id:
        raise SystemExit("state file does not contain INSTANCE_ID")
    resources = [("ec2_instance", instance_id)]
    if state.get("SCHEDULE_NAME"):
        resources.append(("eventbridge_schedule", state["SCHEDULE_NAME"]))

    lookups = []
    for kind, name in resources:
        lookups.append(
            {
                "resource_kind": kind,
                "resource_identity": name,
                "response": _lookup(args.region, name, args.start_time, args.end_time),
            }
        )
    raw = {
        "schema_version": 1,
        "collection_method": "aws cloudtrail lookup-events (read-only)",
        "region": args.region,
        "start_time": args.start_time,
        "end_time": args.end_time,
        "lookups": lookups,
    }
    raw_bytes = _canonical_json(raw)
    args.raw_output.parent.mkdir(parents=True, exist_ok=True)
    args.raw_output.write_bytes(raw_bytes)

    events: list[dict[str, Any]] = []
    for lookup in lookups:
        for wrapper in lookup["response"].get("Events", []):
            if lookup["resource_kind"] == "ec2_instance":
                events.append(_sanitize_event(wrapper, instance_id))
            else:
                embedded = json.loads(wrapper.get("CloudTrailEvent", "{}"))
                events.append(
                    {
                        "event_name": embedded.get("eventName") or wrapper.get("EventName"),
                        "event_source": embedded.get("eventSource") or wrapper.get("EventSource"),
                        "event_time": embedded.get("eventTime"),
                        "aws_region": embedded.get("awsRegion"),
                        "resource_identity_sha256": _sha256_bytes(
                            lookup["resource_identity"].encode()
                        ),
                        "resource_kind": lookup["resource_kind"],
                    }
                )
    events.sort(key=lambda row: (str(row.get("event_time")), str(row.get("event_name"))))
    public = {
        "schema_version": 1,
        "scope": "public_sanitized_cloudtrail_management_event_history",
        "source_raw_local_sha256": _sha256_bytes(raw_bytes),
        "source_raw_local_size_bytes": len(raw_bytes),
        "raw_local_path": str(args.raw_output),
        "transformation": {
            "script": "scripts/collect_cloudtrail_evidence.py",
            "preserved": [
                "event name/source/time/region",
                "instance type, AMI, availability zone, and DeadlineAI tags",
                "termination state",
            ],
            "redacted_or_hashed": [
                "AWS account and user identity",
                "resource IDs and ARNs",
                "request IDs, IP addresses, security groups, and network identifiers",
            ],
            "byte_identical_to_raw": False,
        },
        "query": {
            "region": args.region,
            "start_time": args.start_time,
            "end_time": args.end_time,
            "resource_identity_sha256": _sha256_bytes(instance_id.encode()),
        },
        "events": events,
    }
    args.public_output.parent.mkdir(parents=True, exist_ok=True)
    args.public_output.write_bytes(_canonical_json(public))
    names = sorted({str(event.get("event_name")) for event in events})
    print(json.dumps({"events": len(events), "event_names": names}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
