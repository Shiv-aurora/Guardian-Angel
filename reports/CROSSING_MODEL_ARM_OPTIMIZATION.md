# Guardian Angel — Crossing Model Arm Optimization

> Generated only from recorded evidence. Runtime candidates were selected on VALIDATION; the predeclared frozen candidate was then confirmed on held-out TEST without reranking. Arm relevance is supplied metadata, never inferred from `arm64`.

## Frozen evidence identity

- Dataset: `crossing-v1@1.0.0`
- Dataset SHA-256: `e06bb17fa809c102e1719d8102984d585fc83c8cf9e74285fe853e8790d63359`
- Split SHA-256: `9f33c362d529862da260eeb7b5a6606d71e0c4d1d24397b9d2fc29e1c247fc26`
- Checkpoint SHA-256: `72d498eabb89781f08f967027cc0b385926bb23669dff4d3d2bb0c610e0b847f`
- Model-state SHA-256: `e04efb02dbd8271342b997447414319d833e6a09fea9577fa1038778003dffb2`
- Preprocessing SHA-256: `e65a3113cb6a393530e286f93f28ce34d6fd2116298a1cbe78469eb0ea03e00d`
- Pre-TEST model-freeze SHA-256: `5ada4fb64483aa04975c7eaf98ccb461e413605733642cb317d5062518733ced`
- Frozen TEST receipt identity: `525ae7f6d2a1cee017b2b028f55e0c7c07fe076a177c056a945bfca09c77f4e0`
- Frozen threshold: `0.842224`
- Canonical timing scope: `decoded_rgb_to_decision`
- Pipeline FPS is evaluated frames divided by summed decoded-RGB-to-decision time; it is not the separately recorded observed wall rate.

## Dataset

Verified source: 198 sequences, 163614 frames, 130 contiguous crossing events, stored at 400x150. Splits are sequence-level and TEST was not used for selection.

| Split | Sequences | Frames | Positive frames | Negative frames | Events |
|---|---:|---:|---:|---:|---:|
| train | 139 | 114879 | 22125 | 92754 | 91 |
| validation | 29 | 23976 | 4292 | 19684 | 19 |
| test | 30 | 24759 | 5248 | 19511 | 20 |

| Source category | Sequences | Frames | Positive frames | Events |
|---|---:|---:|---:|---:|
| standard | 117 | 105300 | 21730 | 89 |
| adverse_weather | 81 | 58314 | 9935 | 41 |

## Model and training

- Architecture: `mobilenet_v3_small` with `MobileNet_V3_Small_Weights.IMAGENET1K_V1` and 1518881 parameters
- Input: 320x128, one binary logit, checkpoint size 6200347 bytes
- Training: `mps` only, 5/8 epochs; selected epoch 2 in 535.429 seconds
- Frozen threshold: 0.842224, selected on VALIDATION by `maximize_validation_crossing_recall_subject_to_specificity_at_least_0.95`
- Every reported inference measurement is CPU-only; MPS training time is not an inference result.

## Frozen held-out TEST quality

| Accuracy | Balanced accuracy | AUROC | AUPRC | Precision | Recall | Specificity | F1 | Positive predictions | Negative predictions |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.922372 | 0.84697 | 0.931538 | 0.877269 | 0.896897 | 0.716082 | 0.977859 | 0.796355 | 4190 | 20569 |

Events: 19/20 detected (recall 0.95), 65 false-alert segments; nominal 30 Hz delay values are descriptive dataset timing, not measured source timestamps.
Always-CLEAR majority baseline: accuracy 0.788037, balanced accuracy 0.5, crossing recall 0, F1 0.

| TEST category | Frames | Precision | Recall | F1 | Events detected/total |
|---|---:|---:|---:|---:|---:|
| standard | 16200 | 0.889605 | 0.920824 | 0.904945 | 14/14 |
| adverse_weather | 8559 | 0.938808 | 0.323889 | 0.481619 | 5/6 |

**Material limitation:** adverse-weather crossing recall is 0.323889 (583/1800 positive frames), with 5/6 events detected. Passing the frozen guardrails is not a production-safety claim.

## Benchmark evidence integrity

Every accepted benchmark evidence directory is content-bound by SHA-256. The report JSON contains each required file's digest and byte size; the digest below combines that canonical per-file inventory.

| Split | Candidate | Directory | Evidence-set SHA-256 |
|---|---|---|---|
| VALIDATION | `eager_fp32` | `eager_fp32` | `68ca123afd6876644aead78d2e97165f4e28cc9039bbd6d38fefff5d066216fc` |
| VALIDATION | `executorch_xnnpack_fp32_t1` | `executorch_xnnpack_fp32_t1` | `d62ed9d8018cee6b98c4ae07b6344b37b30e2526ad9c95a5b5373065d02ad21c` |
| VALIDATION | `executorch_xnnpack_fp32_t2` | `executorch_xnnpack_fp32_t2` | `53aeb106944e8788c82038928b4ef0285ec6196fadab39c08b80dd02ab84daea` |
| VALIDATION | `executorch_xnnpack_int8_t2` | `executorch_xnnpack_int8_t2` | `6401b826c24a296e13cf7f5d79964080ed8083ee19db2182092127fce5183bb0` |
| VALIDATION | `onnxruntime_fp32` | `onnxruntime_fp32` | `5b8432e6afd9760548d8d7f51fefa0fc932dbf64d45a8cf4c7308c161ea83ae8` |
| VALIDATION | `onnxruntime_int8` | `onnxruntime_int8` | `96287438e92a38bfb88b7627409cacff4cd2346b242549cf37a5370ccee079a8` |
| VALIDATION | `torchscript_fp32` | `torchscript_fp32` | `26e3bc2d24ded26f301495477e851ecc75d8741ea487148c8eb29350e284cc8d` |
| TEST | `eager_fp32` | `eager_fp32` | `5f8dd4c04aa50b145fc0c9f2ed9a94b627e0fe79791eb9638fc87c27b3e7d18b` |
| TEST | `executorch_xnnpack_fp32_t2` | `executorch_xnnpack_fp32_t2` | `c10f3ec3940f4f2c62ff4238eecc2b024f9fa59476941678a3b5534d0266475c` |
| VALIDATION screen | `screen-eager-t2` | `eager-t2` | `ed47b15f1ea7f1a153e8653d7aa14a0cf7f608cd04ebe1a3c8b964f20d9d757a` |
| VALIDATION screen | `screen-eager-t4` | `eager-t4` | `9bba2f90cca4d0c735e5344a312919ab922b8f993ac51f77c229ca9eab8369e2` |
| VALIDATION screen | `screen-executorch-fp32-t1-controlled` | `executorch-fp32-t1-controlled` | `d0ebadbb5a2709da2cb383759522bfa32f6b8e2710221ed56bf377e3d632ca8a` |
| VALIDATION screen | `screen-executorch-fp32-t2-controlled` | `executorch-fp32-t2-controlled` | `fb0179b43b06c8613162fd5c36c36200e1fd2078726ac10c0bcb0c6f0fa8ef56` |
| VALIDATION screen | `screen-executorch-fp32-t4-controlled` | `executorch-fp32-t4-controlled` | `bbeadc1ba28ad59b097bbeb915e16e3f9decc2a0e7167be27690cd223c1363d9` |
| VALIDATION screen | `screen-executorch-fp32-t6-controlled` | `executorch-fp32-t6-controlled` | `7bad46a7fab2148eb6bf52cc36ab70094ea44f2d4399d5a43fff6c304a965391` |

## VALIDATION-only runtime selection

Guardrails allow at most one percentage point of crossing-recall loss, no event-recall decrease, at most 1% relative AUPRC loss, and at most one percentage point of F1 loss. Valid candidates rank by decoded-RGB-to-decision p95, p99, then explicit portability.

Frozen candidate: **ExecuTorch/XNNPACK FP32 (2 verified threads)** (`executorch_xnnpack_fp32_t2`). This key was fixed before TEST evidence was accepted.

| Rank | Candidate | Status | Class | Portability | Threads | p50 ms | p95 ms | p99 ms | Pipeline FPS | Peak RSS bytes | Size bytes | Recall | F1 | Event recall | p95 gain vs eager |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | ExecuTorch/XNNPACK FP32 (2 verified threads) (`executorch_xnnpack_fp32_t2`) | PASS | arm-relevant | portable | 2/1 | 2.26698 | 2.44705 | 2.57397 | 442.227 | 587579392 | 6108036 | 0.725769 | 0.742462 | 1 | 78.8697% |
| 2 | ExecuTorch/XNNPACK FP32 (1 verified thread) (`executorch_xnnpack_fp32_t1`) | PASS | arm-relevant | portable | 1/1 | 2.72025 | 2.90425 | 3.03965 | 366.072 | 586809344 | 6108036 | 0.725769 | 0.742462 | 1 | 74.9218% |
| 3 | ONNX Runtime FP32 (1 thread) (`onnxruntime_fp32`) | PASS | generic | portable | 1/1 | 4.86683 | 5.12717 | 5.24464 | 204.031 | 547307520 | 6085133 | 0.725536 | 0.742312 | 1 | 55.7269% |
| 4 | TorchScript FP32 (1 thread) (`torchscript_fp32`) | PASS | generic | portable | 1/1 | 9.7609 | 10.3772 | 10.6618 | 101.448 | 536363008 | 6185577 | 0.725769 | 0.742462 | 1 | 10.3925% |
| 5 | PyTorch eager FP32 (1 thread) (`eager_fp32`) | PASS | generic | portable | 1/1 | 10.4331 | 11.5808 | 12.2341 | 94.4091 | 523501568 | 6200347 | 0.725769 | 0.742462 | 1 | 0% |
| — | ExecuTorch/XNNPACK PT2E INT8 (2 verified threads) (`executorch_xnnpack_int8_t2`) | REJECT: crossing_recall, event_recall, auprc, f1 | arm-relevant | portable | 2/1 | 1.68408 | 1.79858 | 1.90827 | 594.251 | 585760768 | 1721732 | 0.42055 | 0.538244 | 0.947368 | 84.4692% |
| — | ONNX Runtime static INT8 (1 thread) (`onnxruntime_int8`) | REJECT: crossing_recall, event_recall, auprc, f1 | generic | portable | 1/1 | 2.48354 | 2.60842 | 2.67359 | 400.902 | 558825472 | 1844576 | 0.000232992 | 0.000465875 | 0.0526316 | 77.4763% |

## Exploratory VALIDATION screens — not used for final claims

These completed one-run screens are descriptive triage evidence only. They are excluded from quality guardrails, candidate ranking, plots, and final claims.

| Key | Backend | Mode | Precision | Threads | Runs | Warmup | p50 ms | p95 ms | p99 ms | Pipeline FPS | Size bytes | Recall | Event recall | Status | Reason |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `screen-eager-t2` | torch-cpu | eager | fp32 | 2/1 | 1 | 20 | 34.1439 | 42.4015 | 99.7431 | 27.7387 | 6200347 | 0.725769 | 1 | completed_rejected_screen | Two PyTorch intra-op threads regressed p95 and p99 versus the one-thread eager screen. |
| `screen-eager-t4` | torch-cpu | eager | fp32 | 4/1 | 1 | 20 | 56.9805 | 90.6983 | 137.18 | 15.8523 | 6200347 | 0.725769 | 1 | completed_rejected_screen | Four PyTorch intra-op threads severely regressed latency and deadline compliance. |
| `screen-executorch-fp32-t1-controlled` | executorch-xnnpack-cpu | executorch-xnnpack | fp32 | 1/1 | 1 | 20 | 2.75525 | 3.06287 | 3.17345 | 358.581 | 6108036 | 0.725769 | 1 | completed_promoted_runtime_isolation | One verified XNNPACK worker isolates the runtime change from thread tuning; it was promoted to a canonical three-run validation measurement. |
| `screen-executorch-fp32-t2-controlled` | executorch-xnnpack-cpu | executorch-xnnpack | fp32 | 2/1 | 1 | 20 | 2.23777 | 2.51022 | 2.66895 | 441.286 | 6108036 | 0.725769 | 1 | completed_promoted_final_candidate | Two verified XNNPACK workers had the lowest screen p95 and p99 and were promoted to the canonical Stage 3 validation candidate. |
| `screen-executorch-fp32-t4-controlled` | executorch-xnnpack-cpu | executorch-xnnpack | fp32 | 4/1 | 1 | 20 | 2.32006 | 2.65415 | 2.81564 | 425.706 | 6108036 | 0.725769 | 1 | completed_rejected_screen | Four verified XNNPACK workers regressed p50, p95, p99, and throughput versus two workers. |
| `screen-executorch-fp32-t6-controlled` | executorch-xnnpack-cpu | executorch-xnnpack | fp32 | 6/1 | 1 | 20 | 2.56629 | 2.83689 | 2.98265 | 386.434 | 6108036 | 0.725769 | 1 | completed_rejected_screen | Six verified XNNPACK workers regressed p50, p95, p99, and throughput versus two workers. |

## Held-out TEST confirmation — no reranking

These implementations were predeclared in candidate metadata. TEST values confirm or reject the already-frozen choice; they never select a replacement.

Quality uses 24759 unique TEST frames from run 0. Latency and deadline statistics use 74277 measurements across complete repeated runs. Canonical timing starts with decoded RGB and includes preprocessing, synchronous inference, and the decision; JPEG I/O/decode, runtime startup/conversion, and warmup are excluded.

The eager benchmark's confusion and event counts match the earlier frozen TEST evaluation exactly. Its AUPRC differs by `1.37685e-06` (accepted absolute tolerance `1e-05`). The frozen evaluator scores batches of 64 while the latency benchmark scores one frame at a time; tiny FP32 logit differences can perturb rank-based AUPRC while discrete decisions remain fixed.

| Candidate | Role | Confirmation | Threads | p50 ms | p95 ms | p99 ms | Pipeline FPS | Peak RSS bytes | Size bytes | Recall | Event recall | AUPRC | F1 | p95 gain |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 (1 thread) (`eager_fp32`) | predeclared reference/finalist | PASS | 1/1 | 10.9325 | 11.6504 | 11.9696 | 90.8696 | 524419072 | 6200347 | 0.716082 | 0.95 | 0.87727 | 0.796355 | 0% |
| ExecuTorch/XNNPACK FP32 (2 verified threads) (`executorch_xnnpack_fp32_t2`) | frozen candidate | PASS | 2/1 | 2.07825 | 2.23988 | 2.35459 | 481.071 | 587415552 | 6108036 | 0.716082 | 0.95 | 0.877271 | 0.796355 | 80.7743% |

Frozen-candidate held-out confirmation: **PASSED**. No TEST-driven reranking was performed.

Held-out decoded-RGB-to-decision gain: **5.20137x p95 speedup / 80.7743% lower p95** and 5.29409x pipeline throughput.

Sampled peak process RSS was increased by 12.0126% for the winner versus eager; this report does not claim a memory reduction or an exact allocator high-water mark.

TEST deadline violations (eager -> winner): 5 ms 74277 -> 5, 10 ms 74277 -> 2, 20 ms 1 -> 0, 30 ms 0 -> 0, 50 ms 0 -> 0, 100 ms 0 -> 0.

## Frozen candidate TEST confusion counts

`executorch_xnnpack_fp32_t2` records TP=3758, FP=432, TN=19079, and FN=1490 on TEST.

## Evidence plots

![validation latency p95 p99](crossing_model_arm_optimization_plots/validation_latency_p95_p99.svg)

![heldout test latency p95 p99](crossing_model_arm_optimization_plots/heldout_test_latency_p95_p99.svg)

![validation throughput](crossing_model_arm_optimization_plots/validation_throughput.svg)

![validation model size](crossing_model_arm_optimization_plots/validation_model_size.svg)

![validation quality latency](crossing_model_arm_optimization_plots/validation_quality_latency.svg)

![validation weather recall](crossing_model_arm_optimization_plots/validation_weather_recall.svg)

![validation deadline violations](crossing_model_arm_optimization_plots/validation_deadline_violations.svg)

![final confusion matrix](crossing_model_arm_optimization_plots/final_confusion_matrix.svg)


## Recorded attempts

```json
[
  {
    "key": "eager_t2_screen",
    "ranking_eligible": false,
    "reason": "Two PyTorch intra-op threads regressed p95 and p99 versus the one-thread eager screen.",
    "screen_evidence_directory": "eager-t2",
    "status": "completed_rejected_screen"
  },
  {
    "key": "eager_t4_screen",
    "ranking_eligible": false,
    "reason": "Four PyTorch intra-op threads severely regressed latency and deadline compliance.",
    "screen_evidence_directory": "eager-t4",
    "status": "completed_rejected_screen"
  },
  {
    "key": "executorch_t1_controlled_screen",
    "ranking_eligible": false,
    "reason": "One verified XNNPACK worker isolates the runtime change from thread tuning; it was promoted to a canonical three-run validation measurement.",
    "screen_evidence_directory": "executorch-fp32-t1-controlled",
    "status": "completed_promoted_runtime_isolation"
  },
  {
    "key": "executorch_t2_controlled_screen",
    "ranking_eligible": false,
    "reason": "Two verified XNNPACK workers had the lowest screen p95 and p99 and were promoted to the canonical Stage 3 validation candidate.",
    "screen_evidence_directory": "executorch-fp32-t2-controlled",
    "status": "completed_promoted_final_candidate"
  },
  {
    "key": "executorch_t4_controlled_screen",
    "ranking_eligible": false,
    "reason": "Four verified XNNPACK workers regressed p50, p95, p99, and throughput versus two workers.",
    "screen_evidence_directory": "executorch-fp32-t4-controlled",
    "status": "completed_rejected_screen"
  },
  {
    "key": "executorch_t6_controlled_screen",
    "ranking_eligible": false,
    "reason": "Six verified XNNPACK workers regressed p50, p95, p99, and throughput versus two workers.",
    "screen_evidence_directory": "executorch-fp32-t6-controlled",
    "status": "completed_rejected_screen"
  },
  {
    "key": "executorch_default_thread_metadata",
    "ranking_eligible": false,
    "reason": "The first ExecuTorch evidence recorded os.cpu_count()=10 without querying the runtime pool. It remains preserved for audit but is excluded from all final comparisons and was replaced by explicit reset/getter-verified runs.",
    "status": "invalidated_and_superseded"
  },
  {
    "key": "executorch_main_environment",
    "ranking_eligible": false,
    "reason": "ExecuTorch 1.3.1 was ABI-incompatible with the main PyTorch 2.13 environment; the measured path uses an isolated PyTorch 2.12/torchvision 0.27/ExecuTorch 1.3.1 environment with the bundled flatc tool.",
    "status": "blocked_then_resolved_in_isolated_environment"
  },
  {
    "key": "onnx_dynamo_exporter",
    "ranking_eligible": false,
    "reason": "The modern exporter requires onnxscript, which is absent; the measured FP32 artifact uses the explicitly requested legacy exporter with numerical and identity verification rather than a silent fallback.",
    "status": "blocked_explicit_alternative_used"
  },
  {
    "key": "preprocessing_memory_flow",
    "ranking_eligible": false,
    "reason": "All candidates share the frozen direct contiguous NumPy FP32 CHW preprocessing path and CPU tensor wrapping. No separate preprocessing speedup is claimed because changing this shared semantic control after model freeze would confound runtime comparison.",
    "status": "shared_control_no_isolated_speed_claim"
  }
]
```
