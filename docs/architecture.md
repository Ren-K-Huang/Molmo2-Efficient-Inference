# Model and execution flow

The base model stays frozen. The pruning path ranks candidate visual positions
before decoder prefill. Batch size is one in the released runner.

```mermaid
flowchart TD
    Input["Image and question"] --> Processor["Molmo2 processor and vision projector"]
    Processor --> Prompt["Full prompt embeddings and visual-token map"]
    Processor --> Features["Visual features, question embeddings and token coordinates"]
    Features --> Rank["V4J predictor: one score per visual token"]
    Rank --> Select["Stable Top-k at the requested retention"]
    Prompt --> Compact["Compact the decoder prompt"]
    Select --> Compact
    Prompt --> Native["100% native BF16 prefill"]
    Compact --> BF["Pruned BF16 prefill"]
    Compact --> Opt["Pruned FP8 MLP prefill: CUDA Graph on shape hit"]
    Opt --> KV["First token and request-owned KV"]
    BF --> KV
    Native --> KV
    KV --> Decode["Greedy BF16 decode"]
```

| Component | Input | Output / invariant |
| --- | --- | --- |
| Model adapter | Local Ai2 model, one image, one question | Decoder prompt, projector features, question embeddings |
| Geometry | Visual pooling layout | Aligned coordinates in `[0, 1]` and 64-D Fourier features |
| Predictor | Visual features, question features, geometry | One FP32 ranking score per candidate visual position |
| Selection and compaction | Scores, retention, full prompt | Exact visual budget, stable ties, original ordering and RoPE positions, contiguous KV slots |
| Decoder prefill | Native or compact prompt | First-token logits and KV cache matching the actual input length |
| FP8 + CUDA Graph | Compacted prompt and exact-length plan | Prefill MLP projections run in FP8. On a shape miss, the request uses FP8 eager. Replay isolates KV and logits for the request. |
| Decode | First token and request KV | BF16 greedy tokens and text |

```mermaid
flowchart LR
    Pair["Image, question and reference answer"] --> Teacher["Frozen Molmo2 teacher forcing"]
    Teacher --> Signal["Per-token |gradient × activation|"]
    Signal --> Pairs["Sample ranking pairs at 11% and 22%"]
    Start["V4B epoch-3 checkpoint"] --> Train["V4J pairwise ranking update"]
    Pairs --> Train
    Train --> Dev["Select checkpoint on Dev_200"]
    Dev --> Score["Frozen V4J scorer at inference"]
```

The training loss uses the mean softplus of the negative-minus-positive score
gap. The trainable projections and main head update while the auxiliary head
stays frozen. See [training details](training.md) and
[benchmark execution](benchmark.md).
