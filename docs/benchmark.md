# Accuracy and latency benchmark

The benchmark evaluates the fixed second Holdout_500 cohort. The nine
configurations are native BF16 at 100%, V4J BF16 at 40%, 30%, 20% and 10%, and
V4J MLP FP8 + CUDA Graph at the same four retention rates. All V4J
configurations load the original pinned epoch-one checkpoint.

## Local inputs and commands

First follow [dataset preparation](dataset.md) to reconstruct the exact
original manifests from official TextVQA annotations and original images.
Alternatively, supply the original manifests directly.

Supply the original Molmo2-4B model snapshot, V4J `best.pt`,
`dev_200.jsonl`, and `holdout_1000.jsonl`. Both manifests must be
byte-identical to the source. The runner validates the ordered QA identities
and the image bytes. Always use `--image-root` for reconstructed manifests or relocated images. The target
hardware is an RTX 5080. The historical environment used Python 3.11.15,
Torch 2.9.1+cu128, CUDA 12.8 and Transformers 4.57.6. Use the same versions
for comparisons with the archive. Install matplotlib for the reporting step.

```powershell
$Model = 'D:\models\Molmo2-4B'
$Images = 'D:\datasets\textvqa\train_images'
$BenchArgs = @('--name', 'holdout500_replay', '--model-dir', $Model,
    '--weight', './weights/v4j-epoch1-best.pt',
    '--dev-manifest', './data/textvqa/dev_200.jsonl',
    '--holdout-manifest', './data/textvqa/holdout_1000.jsonl',
    '--image-root', $Images)
python -m molmo2_efficiency.benchmark smoke @BenchArgs
if ($LASTEXITCODE -ne 0) { throw 'Smoke test failed' }
python -m molmo2_efficiency.benchmark run @BenchArgs
if ($LASTEXITCODE -ne 0) { throw 'Benchmark failed' }
python -m molmo2_efficiency.benchmark report --name holdout500_replay
```

Use actual local paths. Use a **new run name** after applying the dataset
patch: the runner fingerprints source files, and an old smoke/partial run
cannot be resumed under a changed source hash. Prior results remain valid
as historical records.

The smoke measurement uses Dev cases and the formal run uses the pinned
second 500 QA. The runner audits Holdout assets before launching workers.
Use the same name, paths, environment and output root to resume. `report`
rebuilds the analysis for a complete formal run on CPU.

## FP8 and Graph execution

FP8 uses per-tensor E4M3FN scaling and `torch._scaled_mm` for the two MLP
projections in each of the 36 decoder blocks. GEMM alignment pads the matrix M
dimension and crops it back to the original size. The original BF16 parameters
stay resident. Decode always uses BF16 with the request's actual KV.

Each configuration runs in its own process. Graph selection uses only the
pinned Dev cohort. Shared-pool Graphs match the exact compacted prompt length.
Replay updates static inputs and clones all KV layers and logits for each
request before decoding. Dev verification compares replay against FP8 eager
and checks clone persistence across shapes when at least two shapes are
available. A request with an uncaptured length uses MLP FP8 eager.

The backend checks free GPU memory before packing the FP8 weights and before
each Graph capture, using the historical headroom policy. An initialization OOM
gets one fresh-process retry at the same cap. A Graph memory failure during
pre-evaluation setup can reduce the cap in a new process. The cap and shapes
are locked before the first evaluated case. A failed configuration is
recorded while other configurations continue. Incomplete runs produce a
partial analysis ZIP with attempt diagnostics.

## Metrics and outputs

Prefill wall time includes the first-token argmax and any Graph copies and KV
clones. TTFT starts with image-path/question input and ends with the first
token ID. E2E ends after decoding the generated IDs into text. TPOT divides
first-to-last token time by the number of subsequent generated tokens.
Scoring and output writing occur outside the measured window. Model loading,
quantization setup, Graph capture and warmup have separate records. GPU memory
peaks refer to PyTorch allocator values.

The analysis ZIP includes per-QA results, mean/P50/P95 latency, VRAM,
retained-token counts, paired score changes and image-clustered bootstrap
intervals. It includes Graph hit rates, fallback counts, attempt/session
receipts, configuration and environment fingerprints. The charts cover
accuracy versus retention, speedup and the accuracy–latency trade-off.


## Historical results

These are the archived full-run measurements from the original implementation
on one RTX 5080. Each row reports 500 requests. The aggregate CSV preserves all
nine rows and their original precision, paired bootstrap intervals, timing
percentiles, token counts, allocator peaks, and Graph hit rates.

| Method | Visual retention | TextVQA accuracy | Prefill P50 | TTFT P50 | E2E P50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native BF16 | 100% | 74.84% | 92.94 ms | 180.80 ms | 246.08 ms |
| V4J BF16 | 40% | 75.52% | 52.11 ms | 144.34 ms | 212.59 ms |
| V4J BF16 | 30% | 74.08% | 51.31 ms | 142.62 ms | 210.31 ms |
| V4J BF16 | 20% | 72.60% | 37.45 ms | 128.98 ms | 198.38 ms |
| V4J BF16 | 10% | 70.84% | 35.99 ms | 127.17 ms | 196.59 ms |
| V4J + FP8 + CUDA Graph | 40% | 74.80% | 33.01 ms | 125.55 ms | 198.69 ms |
| V4J + FP8 + CUDA Graph | 30% | 74.08% | 31.09 ms | 122.41 ms | 197.27 ms |
| V4J + FP8 + CUDA Graph | 20% | 73.00% | 22.76 ms | 114.00 ms | 184.98 ms |
| V4J + FP8 + CUDA Graph | 10% | 70.64% | 17.15 ms | 109.46 ms | 186.21 ms |

Median speedups are ratios of configuration medians against native BF16,
as defined by the benchmark. Lower retention changes accuracy and can change
decoded length. The 40% optimized accuracy point estimate is close to native.
Its paired 95% interval spans both gains and losses on this cohort.

![Decoder prefill, TTFT, and end-to-end median speedup](../assets/median-speedup.png)

![Accuracy versus end-to-end median latency](../assets/accuracy-e2e.png)

The [aggregate CSV](../results/holdout500-performance.csv), [provenance
record](../results/provenance.json), and [cohort identifiers](../manifests/holdout_500_qids.json)
are included. The original Dev_200 and Holdout_1000 JSONL files and original
image bytes are additional requirements for strict replay. The cohort files
contain identifiers and fingerprints. The dataset preparation recipe can
reconstruct the exact original JSONL from the official annotations. The
benchmark still checks the pinned manifest bytes before use.
The selected cohort was previously used during project analysis.

To regenerate figures from the released CSV:

```powershell
python -m pip install -e ".[benchmark]"
python ./scripts/plot_results.py
```
