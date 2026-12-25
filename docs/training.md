# V4J training

## Historical training inputs

Use the original Molmo2-4B snapshot and the original V4B run at epoch 3. The V4B
run directory contains `identity.json`, `training.json`, and
`checkpoints/best.pt`. Provide the audited V4B cache directory containing
`audit.json`, `features.pt`, and `manifest.csv`. Its feature index points at
existing per-QA Teacher caches. Keep those files at the indexed paths. Also
provide the byte-identical `dev_200.jsonl` and its original image bytes.
`--image-root` can relocate the Dev images while preserving their filenames.

The reference environment uses Torch 2.9.1+cu128 with Transformers 4.57.6.
Ensure sufficient host storage for the original cached features and for the
new checkpoints. The model, datasets, source cache and warm-start weight are
supplied separately.

## Frozen Teacher

For a question and its original target answer, the frozen decoder computes the
sum of teacher-forced log probabilities for answer tokens. A detached projector
output is reintroduced as a differentiable input before the decoder. The score of
each visual token is the channel sum of the absolute elementwise
gradient–activation product, in FP32. The placeholder token embedding is
added back before the differentiable forward. The answer starts at the
prompt's final logit row. Teacher generation verifies projector order, question
alignment and deterministic gradient settings.

```text
python -m molmo2_efficiency.training teacher --manifest TRAIN_5000_JSONL --model-dir MODEL_DIR --out TEACHER_OUTPUT --limit 4 --compare-cache ORIGINAL_TEACHER_CACHE
```

The manifest must contain training rows with `question_id`, `image_id`,
`question`, `image_path`, `split` and a `target_answer` or its `answers`.
Use the original audited target when present. With `--compare-cache`, the
original per-row files must be indexed as `00000.pt`, `00001.pt`, etc. and
match the manifest order. `--image-root` relocates image files. Increase or
omit `--limit` to extend a Teacher run using the same arguments and output.
Each regenerated file records the source identity and tensor digests. This
audit output uses a new schema. Historical training replay reads the original
audited V4B bundle and its original caches.

## Fine-tuning and model selection

Train_6731 contains 2,000 image pairs and 2,731 single-question images. Each
epoch uses the original deterministic batch plan with 421 steps. The V4J
loss samples cross-boundary visual-token pairs at 11% and 22% retention.
Sampling targets a 40/20/20/20 mix of hard errors, boundary pairs, random pairs
and same-image question reversals, with the original shortfall rules.
The loss averages the softplus of the negative-minus-positive score gap.
The vision projection, question projection and main head use AdamW with
learning rate 3e-5 and weight decay 0.01. The auxiliary head is frozen.

```text
python -m molmo2_efficiency.training smoke --cache V4B_CACHE --dev-manifest DEV_JSONL --v4b-run V4B_RUN --model-dir MODEL_DIR --out RUN_DIR
python -m molmo2_efficiency.training train --cache V4B_CACHE --dev-manifest DEV_JSONL --v4b-run V4B_RUN --model-dir MODEL_DIR --out RUN_DIR
```

Smoke mode tests 64 real cached QAs and discards the smoke updates. Train mode
evaluates the original weights at epoch 0 and trains for up to five epochs
with patience two. Dev_200 uses actual BF16 generation at 43%, 22% and 11%.
Selection averages accuracy at 11% and 22%, with the historical tie rules.
The run has no Holdout evaluation. Repeating the same train command resumes
evaluation from finished QAs and training from saved epoch checkpoints.
Use a new output directory for an independent run.

The selected weight is `RUN_DIR/checkpoints/best.pt`. The evaluation files
include `epochs.csv`, per-epoch `physical.csv`, `training.json`, and a
sibling metrics ZIP. To test generation with a reproduced weight, run

```text
python -m molmo2_efficiency.training infer --run RUN_DIR --model-dir MODEL_DIR --image IMAGE --question "What does the sign say?" --rates 100 40 30 20 10
```

The regular inference command uses the original pinned V4J checkpoint.
A reproduced training run has its own run identity. The refactored code
passed a 64-QA GPU training smoke test using the archived inputs.
See [validation scope](validation.md) and [checkpoint setup](../weights/README.md).
