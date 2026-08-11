# Local model artifacts

`crossing-v1-baseline.json` is the tracked identity and validation-selection record for the
frozen crossing classifier. The binary checkpoint remains in the Git-ignored evidence tree at
`results/crossing/training-final/best.pt`; it is not redistributed by the repository's MIT
license. Reproduce it with the exact command in the project README and verify its SHA-256 against
the tracked identity before evaluation or export.

The `crossing-model-baseline` Git tag freezes the code, dataset/split identity, model metadata,
preprocessing, validation-selected threshold, and checkpoint digest before held-out TEST model
scoring. The tracked JSON intentionally contains no TEST result.
