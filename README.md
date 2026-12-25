# Molmo2-Efficient-Inference

Question-aware visual token pruning and accelerated decoder prefill for Ai2's
Molmo2-4B. A learned predictor scores projected visual tokens using the question
and spatial coordinates. The decoder receives a physically shorter prompt, with
the original rotary positions preserved. The optimized benchmark combines this
path with FP8 MLP projections and CUDA Graph replay during prefill.

## Results on TextVQA

On an RTX 5080, the historical implementation at **40% visual token retention**
reduced median decoder prefill from **92.94 to 33.01 ms (2.82×)**, time to first
token from **180.80 to 125.55 ms (1.44×)**, and end-to-end latency from **246.08
to 198.69 ms (1.24×)**. TextVQA accuracy was **74.80%** versus **74.84%** at
100% retention. The paired accuracy difference was −0.04 percentage points
(95% image-clustered bootstrap CI [−1.69, +1.59] pp). Graph replay covered
84.2% of the optimized requests at 40% retention.

![Historical TextVQA accuracy and median latency by visual token retention](assets/retention-tradeoff.png)

The results come from 500 fixed TextVQA questions across nine configurations
(4,500 evaluations, batch size 1). The published refactor passed targeted
Windows/RTX 5080 smoke tests and BF16 regression checks. The table and
figures describe the historical full run. See the
[protocol and all nine rows](docs/benchmark.md#historical-results),
[aggregate CSV](results/holdout500-performance.csv), and
[validation scope](docs/validation.md).

## Run inference

Install Python 3.11 and a CUDA-compatible PyTorch build for your GPU. The
reference Windows environment used PyTorch 2.9.1+cu128 and Transformers 4.57.6.
Then install the local package in that environment.

```powershell
python -m pip install -e .
```

1. Set `$Model` to a trusted local [Ai2 Molmo2-4B snapshot](https://huggingface.co/allenai/Molmo2-4B). The loader uses the snapshot's custom modeling and processor code. Strict historical replay checks the exact model files.
2. Place the original V4J checkpoint at `weights/v4j-epoch1-best.pt`. See [checkpoint identity and setup](weights/README.md). Native BF16 at 100% retention can run with just the model.
3. Set `$Image` to a local image and run:

```powershell
molmo2-infer --model-dir $Model --weight ./weights/v4j-epoch1-best.pt --image $Image --question "What does the sign say?" --rates 100 40
```

Use `--rates 100` and omit `--weight` for the native BF16 baseline. Use
`python -m molmo2_efficiency` if the console entry point is unavailable.
This entry point runs BF16. The [benchmark](docs/benchmark.md) exposes the
FP8 + CUDA Graph path and collects decoder prefill, TTFT, end-to-end latency,
TPOT, allocator peak VRAM, and request-level execution paths.

## Method and reproduction

- [Architecture](docs/architecture.md) traces projector features through visual selection, prompt compaction, prefill, and decode.
- [Training](docs/training.md) covers the frozen gradient-times-activation teacher, ranking loss, warm start, and Dev-only checkpoint selection.
- [Dataset preparation](docs/dataset.md) reconstructs and verifies the exact historical TextVQA manifests from the official validation annotations and original images.
- [Benchmark](docs/benchmark.md) gives the fixed cohort contract, smoke and formal commands, and reporting protocol.
- [Validation](docs/validation.md) records the historical results and test coverage.
- [References](docs/references.md) credits Molmo2, Ansight, TextVQA, and the answer normalization lineage.

Run the CPU tests with `python -m pip install -e ".[benchmark]"` followed by
`python -m unittest discover -s tests -v`. The archived cohort and the original
training cache are specifically pinned for historical comparison.

## License

Project code is distributed under [Apache-2.0](LICENSE) with the
[MMF BSD-3-Clause notice](licenses/MMF-BSD-3-Clause.txt) covering the adapted
TextVQA answer normalizer. [NOTICE](NOTICE) records upstream attribution.
