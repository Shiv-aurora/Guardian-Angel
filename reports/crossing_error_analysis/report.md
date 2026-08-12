# Guardian Angel — Frozen TEST Error and Confidence Audit

> Post-freeze descriptive evidence only. This report performed no inference, threshold tuning, relabeling, model selection, or runtime selection.

## Scope and identity

- Dataset: `crossing-v1@1.0.0`
- Dataset fingerprint: `e06bb17fa809c102e1719d8102984d585fc83c8cf9e74285fe853e8790d63359`
- Evaluation receipt: `525ae7f6d2a1cee017b2b028f55e0c7c07fe076a177c056a945bfca09c77f4e0`
- Evaluated TEST frames: 24759
- Frozen alert threshold: 0.8422244787216187

## Counts

| TP | FP | TN | FN |
|---:|---:|---:|---:|
| 3758 | 432 | 19079 | 1490 |

| Category | False positives | False negatives |
|---|---:|---:|
| standard | 394 | 273 |
| adverse_weather | 38 | 1217 |

## Frozen crossing-score distributions

Scores are model outputs interpreted as P(CROSSING_ALERT); calibration is not claimed.

| Group / true label | Frames | p05 | p25 | p50 | p75 | p95 | p99 | Predicted alerts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all / CLEAR | 19511 | 2.90245e-05 | 0.000455521 | 0.00661924 | 0.0591022 | 0.548209 | 0.965844 | 432 |
| all / CROSSING_ALERT | 5248 | 0.0102548 | 0.715966 | 0.995795 | 0.99975 | 0.999979 | 0.999998 | 3758 |
| standard / CLEAR | 12752 | 5.08761e-05 | 0.000687142 | 0.0040195 | 0.0694442 | 0.547598 | 0.983503 | 394 |
| standard / CROSSING_ALERT | 3448 | 0.598866 | 0.992609 | 0.999407 | 0.999891 | 0.999988 | 0.999999 | 3175 |
| adverse_weather / CLEAR | 6759 | 1.58413e-05 | 0.000153333 | 0.0196279 | 0.0543874 | 0.548532 | 0.800274 | 38 |
| adverse_weather / CROSSING_ALERT | 1800 | 0.00025352 | 0.0698395 | 0.497143 | 0.943197 | 0.998873 | 0.99989 | 583 |

## Error concentration

Total errors: 1922. Sequence shares for the top 1/3/5/10 sequences are 0.169095/0.402706/0.609261/0.887097. Frames are correlated within sequences; these are descriptive counts, not independent trials.

| Sequence | Category | FP | FN | Total | Share |
|---|---|---:|---:|---:|---:|
| `37f67660-8611-446d-9829-4b19065a81b1-0` | adverse_weather | 38 | 287 | 325 | 0.169095 |
| `e6a298e0-e86e-4032-9c83-60ee3668385d-0` | adverse_weather | 0 | 226 | 226 | 0.117586 |
| `00f30804-1a8f-4733-aab8-d59d584352e9-0` | adverse_weather | 0 | 223 | 223 | 0.116025 |
| `4fff93c6-5259-4685-b367-2b2c1a024fe8-0` | standard | 216 | 3 | 219 | 0.113944 |
| `94957f03-b0d4-44f5-aceb-24568b4ab234-0` | adverse_weather | 0 | 178 | 178 | 0.0926119 |
| `7cd702c3-4d6a-4585-8789-48b801730a2e-0` | adverse_weather | 0 | 159 | 159 | 0.0827263 |
| `2f75d6be-3061-417b-9127-0de049ae9d4e-0` | adverse_weather | 0 | 144 | 144 | 0.074922 |
| `7c8ed427-0dc5-4545-b93d-7fe41cc6cede-0` | standard | 0 | 92 | 92 | 0.0478668 |
| `1e085753-80f0-4043-89c5-71a12b6239d5-0` | standard | 88 | 0 | 88 | 0.0457856 |
| `70f5662f-8ff4-4b9f-adbb-0a75a08cf590-0` | standard | 31 | 20 | 51 | 0.0265349 |

## Shortcut and boundary diagnostics

CLEAR-frame false-positive rate in mixed sequences is 0.0363652, versus 0.00138644 in all-CLEAR sequences (ratio 26.2292x). Mixed sequences contain 0.974537 of all false positives.

A difference is a descriptive shortcut warning, not causal proof; sequence context, scene composition, and true boundary ambiguity are confounded.

Of 421 false positives in sequences with a crossing event, 141 are within 30 frames and 317 are within 120 frames of a true-event boundary. 11 false positives occur in sequences without a positive event.

Frame distance to the nearest inclusive true-event boundary in the same sequence; no temporal causality or future-aware decision rule is implied.

## Hardest distinct-sequence examples

| Error | Sequence | Frame | Category | P(CROSSING_ALERT) | Threshold margin |
|---|---|---:|---|---:|---:|
| FP | `4fff93c6-5259-4685-b367-2b2c1a024fe8-0` | 228 | standard | 0.999951 | 0.157727 |
| FP | `70f5662f-8ff4-4b9f-adbb-0a75a08cf590-0` | 168 | standard | 0.999575 | 0.15735 |
| FP | `1e085753-80f0-4043-89c5-71a12b6239d5-0` | 46 | standard | 0.999047 | 0.156823 |
| FP | `c786957e-525a-4300-a18a-13efaf3a04bd-0` | 102 | standard | 0.998122 | 0.155898 |
| FP | `55a28951-19dd-49a7-9983-633fd5a226c9-0` | 113 | standard | 0.990832 | 0.148607 |
| FN | `7cd702c3-4d6a-4585-8789-48b801730a2e-0` | 187 | adverse_weather | 7.05458e-05 | 0.842154 |
| FN | `0b66f7fe-f0b6-4fa6-b168-9f2beab86346-0` | 268 | standard | 0.00117792 | 0.841047 |
| FN | `06680cc2-c1d8-4932-bbce-1188f6126e0c-0` | 531 | standard | 0.00177052 | 0.840454 |
| FN | `e7fbea07-82af-4fa2-a83f-38022c68ce65-0` | 334 | standard | 0.00189933 | 0.840325 |
| FN | `00f30804-1a8f-4733-aab8-d59d584352e9-0` | 133 | adverse_weather | 0.00222472 | 0.84 |

## Coverage-only replay candidate

- Sequence: `e6a298e0-e86e-4032-9c83-60ee3668385d-0`
- Category / frames: `adverse_weather` / 900
- Truth: CLEAR=459, CROSSING_ALERT=441
- Confusion: {'true_positive': 215, 'false_positive': 0, 'true_negative': 459, 'false_negative': 226}
- Rule: Prefer sequences containing both true and predicted classes, then both true classes; maximize true-label balance and length, then use lexical sequence ID. Error rate, latency, backend, and runtime are not selection inputs.

## Caveats

- This is a post-freeze descriptive TEST audit; it must not select or tune a model, threshold, preprocessing recipe, backend, thread setting, or runtime.
- The emitted scores are model probabilities, not demonstrated calibrated confidence or physical-world risk estimates.
- Filename labels describe the present frame only; no future crossing intent, distance, trajectory, or braking action is inferred.
- Sequence concentration and boundary proximity are correlational diagnostics and do not establish causal shortcuts or annotation error.
- The coverage replay candidate is presentation-only and uses coverage and stable identity, never error rate or runtime evidence.
- This audit contains no latency measurements and supports no performance or safety-certification claim.

The machine-readable JSON contains quantiles, fixed probability bins, error concentration, boundary counts, distinct-sequence examples, and source hashes.
