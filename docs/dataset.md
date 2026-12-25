# TextVQA dataset preparation

The released benchmark uses the TextVQA **0.5.1 validation split**,
with the original Dev_200 and the second 500 questions of the fixed
Holdout_1000. Dev is used for graph planning and smoke checks; only the
second Holdout_500 is used for the formal evaluation. The full pool is
retained to reproduce the historical deterministic split. These cohorts
were used in project analysis and are not claimed to be untouched test data.

## Obtain the source data

Download the TextVQA 0.5.1 validation annotation file
`TextVQA_0.5.1_val.json` and the corresponding original TextVQA images
from the [official dataset page](https://textvqa.org/dataset/).
Extract the images into a directory containing the individual image files
named by image ID. Use the original bytes, not resized or re-encoded images.
Obtain and use the data in accordance with its provider's terms.
The repository does not redistribute the dataset image files.

## Reconstruct the frozen manifests

The maintainer-generated `manifests/textvqa_recipe.json` is required.
It records the original row order, IDs, field layout, historical path
spelling and the mapping to the official annotations. Legacy Dev IDs
such as `None::2403` are internal identifiers, not official question
IDs. The recipe preserves the original answer order and, if necessary,
legacy case/whitespace edits. It is not a random sampling plan.

Run from the repository root (Python 3.11+, standard library only):

```powershell
$Annotations = 'D:\datasets\textvqa\TextVQA_0.5.1_val.json'
$Images = 'D:\datasets\textvqa\train_images'
python ./scripts/prepare_textvqa.py prepare --annotations $Annotations --image-root $Images --output-dir ./data/textvqa
```

Use your own actual local paths. Bash users can supply the same arguments with
their local file paths. The command verifies the exact two original manifest
SHA-256 values, Dev and Holdout order, image disjointness and historical image
hashes for Dev_200 and the second Holdout_500. It checks that the remaining
pool images exist but does not claim historical byte parity for those unused
images. The produced files are:

- `data/textvqa/dev_200.jsonl` (200 QA)
- `data/textvqa/holdout_1000.jsonl` (1,000 QA; the runner selects the same 500)
- `data/textvqa/dataset_audit.json` (hashes and verified counts)

The generated manifests deliberately retain the historical path strings to
preserve their exact file hashes. These are serialization data, not required
directories on your computer. Always pass **`--image-root`** to the benchmark
with the actual image directory. Do not edit the generated JSONL.
The script refuses to overwrite different existing files. Use a new output
directory if necessary.

See [benchmark execution](benchmark.md) for the official smoke and run commands.
No GPU or model is needed for preparation.

## Maintainer: export the recipe once

Before publishing this dataset preparation workflow, generate the recipe using
the original byte-identical manifests, the official validation annotations,
and the original images:

```powershell
python ./scripts/prepare_textvqa.py export --annotations $Annotations --image-root $Images --dev-manifest $OriginalDev --holdout-manifest $OriginalHoldout
```

The exporter checks the historical hashes before building a recipe and
reconstructs both manifests byte for byte before saving it. It refuses to
guess official IDs or modify arbitrary question/answer content. The default
historical image root is the original project's D-drive image directory;
if the JSONL contains a different literal root, supply the exact string with
`--historical-image-root`. Review the recipe's historical path and any
case/whitespace edits before publishing. The source dataset itself is not
bundled; the recipe contains selection and reconstruction metadata.

Commit `manifests/textvqa_recipe.json` after export and a successful
`prepare` run. If that file is absent, the recipe has not been published;
the strict original-manifest workflow remains available to users who have
the originals. A generated recipe or passing synthetic tests alone is not
a new GPU benchmark or retraining result.
