# Validation

| Check | Scope | Environment |
| --- | --- | --- |
| BF16 parity against archived output | 4 QA across native BF16 and four pruning rates. All 20 comparisons passed. | Windows, RTX 5080 |
| Teacher output | 2 QA with exact historical tensor comparison. | Windows, RTX 5080 |
| V4J training smoke | 64 cached QA. Forward, ranking loss, backward, and parameter updates passed. Smoke updates were discarded. | Windows, RTX 5080 |
| Optimized benchmark smoke | 4 Dev QA across 9 configurations. FP8 setup and CUDA Graph capture/replay completed on all four optimized configurations. | Windows, RTX 5080 |
| Historical aggregate audit | All 4,500 records checked for case identity, per-configuration mean score and prefill, TTFT and E2E medians. | Offline |
| Release unit tests | Includes a regression test for the deterministic training probe sampler. | CPU |

The Windows rows refer to the tested refactor. The release carries its
`import random` fix for the training probe sampler. The 4,500-QA performance
table refers to the historical implementation. The release has not been
subjected to a fresh full 4,500-QA timing run or a full V4J retraining run.

The BF16 parity comparator validates retained tokens and compact prompts via
their fingerprints alongside generated IDs, answer text and KV sizes. The
optimized smoke exercises optimized GPU execution and output validation. It is
separate from a historical per-QA comparison of optimized outputs.

## Dataset reconstruction

The dataset preparation patch adds CPU tests for exact JSONL round-trip,
legacy ID mapping, answer order, modified annotations or images, overwrite
protection, and Windows-path relocation. These tests use synthetic inputs
with independently pinned hashes. Historical corpus parity is confirmed
only by a successful maintainer export and preparation using the real files.
The original benchmark manifest and image hash checks remain unchanged.
No new GPU timing claims are made.
