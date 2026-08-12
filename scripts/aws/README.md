# Guardian Angel Graviton validation tooling

These scripts reproduce the benchmark frozen under Guardian Angel's historical DeadlineAI name on
one temporary AWS Graviton instance in
`us-east-1`. They never contain credentials. AWS CLI authentication comes from the caller's normal
credential chain.

The fixed safety envelope is one On-Demand `c8g.xlarge`, one encrypted 40 GiB gp3 root volume,
SSM-only administration, no inbound security-group rules, and a verified one-time EventBridge
Scheduler termination action in a dedicated tagged group 12 hours after launch. Every supported
resource receives
`Project=DeadlineAI`, `Purpose=ArmAIChallenge`, and `ManagedBy=Codex` tags. A temporary encrypted,
public-blocked S3 bucket transfers only the clean repository bundle and frozen model artifacts; it
is deleted during normal teardown.

`Project=DeadlineAI` is intentionally preserved above because it is the actual frozen AWS resource
tag recorded in CloudTrail evidence; no resources are renamed or recreated for public branding.

Run from a clean, committed repository:

```bash
scripts/aws/preflight.sh
scripts/aws/provision_graviton.sh
scripts/aws/verify_schedule.sh
scripts/aws/configure_budget_backstop.sh
scripts/aws/setup_graviton.sh
scripts/aws/run_graviton_validation.sh
scripts/aws/collect_graviton_results.sh
scripts/aws/teardown_graviton.sh
scripts/aws/verify_teardown.sh
```

Runtime state is stored in ignored `scripts/aws/.state/run.env`. It contains resource identifiers,
not credentials. `teardown_graviton.sh` terminates rather than stops the instance and deletes only
resources whose exact identifiers were recorded by this run. `verify_teardown.sh` is a read-only
postcondition check. The existing manual AWS budget is intentionally never deleted or weakened.

## Recorded competition run

The frozen competition run used an official Amazon Linux 2023 arm64 AMI on one On-Demand
`c8g.xlarge` (Graviton4, four vCPUs, 8 GiB) with an encrypted 40 GiB gp3 root volume. It ran for
1.6375 hours. The recorded On-Demand compute rate plus prorated gp3 yielded an estimated $0.27
subtotal before tax, credits, or free tier; billing data was still lagged at teardown.

The collected evidence archive contained 58 files and verified at SHA-256
`31b14156f2815a430b57960e5f6261ac40ec2c5f50ec0575101abf0cc9fc75c1`. Normal teardown
terminated the instance and deleted every run-scoped resource. The final read-only verification
reported zero active instances, volumes, buckets, IAM roles/profiles, schedules/groups, security
groups, SNS topics, or temporary budget actions. The user's manual `Armhackathon` $25 budget was
preserved. Public, identifier-free details are in
[`reports/AWS_GRAVITON_RUN.md`](../../reports/AWS_GRAVITON_RUN.md).
