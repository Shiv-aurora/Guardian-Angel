# DeadlineAI Graviton validation tooling

These scripts reproduce the frozen DeadlineAI test on one temporary AWS Graviton instance in
`us-east-1`. They never contain credentials. AWS CLI authentication comes from the caller's normal
credential chain.

The fixed safety envelope is one On-Demand `c8g.xlarge`, one encrypted 40 GiB gp3 root volume,
SSM-only administration, no inbound security-group rules, and a verified one-time EventBridge
Scheduler termination action in a dedicated tagged group 12 hours after launch. Every supported
resource receives
`Project=DeadlineAI`, `Purpose=ArmAIChallenge`, and `ManagedBy=Codex` tags. A temporary encrypted,
public-blocked S3 bucket transfers only the clean repository bundle and frozen model artifacts; it
is deleted during normal teardown.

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
