# Predictor checkpoints

| Artifact | Purpose | SHA-256 |
| --- | --- | --- |
| `v4j-epoch1-best.pt` | Required for pruned inference and the nine-way benchmark | `e40e83b08a29d8fce7e100cb9ffe47b2fec6f6ca5c2b407dbf51e5c8617109e6` |
| `v4b-epoch3-best.pt` | Optional archival training warm-start asset | `7e51cbf598f6ba30e1d13c5efaf73248176c1cb65b5adda675566e995f920ec2` |

Visit the repository's **Releases** tab for any checkpoints published by the
maintainer. Place the exact V4J file in this directory. The inference loader
checks the hash before loading it. If you already have the original file,
this command makes a verified local copy under the release filename:

```powershell
python ./scripts/prepare_weights.py --v4j $OriginalV4J
```

Pass `--v4b $OriginalV4B` to stage the optional second artifact. The historical
`training smoke` and `training train` entry points consume an original V4B
**run directory** containing `identity.json`, `training.json`, and
`checkpoints/best.pt`, plus the audited training cache. See
[training](../docs/training.md). A standalone V4B checkpoint is useful as a
reference asset. Full training replay still requires the full run and cache.

The PyTorch checkpoint binaries are hosted separately from Git history.
The base model comes from the upstream
[Molmo2-4B snapshot](https://huggingface.co/allenai/Molmo2-4B).
