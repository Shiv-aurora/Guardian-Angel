# Guardian Angel — AWS Graviton Run and Teardown

Guardian Angel reproduced its frozen Arm CPU workload on one On-Demand `c8g.xlarge` in `us-east-1a`:
AWS Graviton4, four arm64 vCPUs, 8 GiB RAM, Amazon Linux 2023, and one encrypted 40 GiB gp3 root
volume. The instance used SSM with a dedicated zero-ingress security group; no SSH key or public
management port was created.

The instance ran from 2026-08-11 23:09:17 UTC to 2026-08-12 00:47:32 UTC (1.6375 hours). At the
recorded On-Demand rate of $0.15952/hour, compute is estimated at $0.2612. Prorated gp3 is estimated
at $0.0072, for a compute-plus-EBS subtotal of about **$0.27** before tax, credits, or free tier.
AWS billing data was still lagged at teardown and is not presented as a final invoice.

Safety controls were active before lengthy setup or benchmarking:

- the existing `Armhackathon` $25 manual budget was inspected and preserved;
- an automatic 100%-actual Budget Action could stop only the exact benchmark instance;
- a one-time EventBridge Scheduler action could terminate only that instance after 12 hours;
- the schedule was enabled, used no flexible window, and was verified again before benchmarking;
- scripts enforced one project instance, Graviton-only, at most xlarge, and at most 50 GiB gp3.

The evidence archive SHA-256 is
`31b14156f2815a430b57960e5f6261ac40ec2c5f50ec0575101abf0cc9fc75c1`. All 58 remote evidence
files were checked against the remote manifest after local collection. Normal teardown terminated
the instance rather than stopping it and removed the root volume, temporary bucket, security group,
instance profile, IAM roles/policies, Scheduler schedule/group, SNS topic, and automatic Budget
Action. The final independent query reported zero remaining temporary resources and no benchmark
compute running. The manual $25 budget remains.

Machine-readable safety, cost-estimate, evidence, and zero-resource details are in
[`aws_graviton_run.json`](aws_graviton_run.json). AWS account and resource identifiers are omitted;
no credential is recorded.
