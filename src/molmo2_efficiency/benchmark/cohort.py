"""Load immutable Dev and Holdout manifests by content hash and exact QA order."""

from pathlib import Path
import ntpath
import random

from .._integrity import check, digest, hashfile
from ..model_adapter import build_prompt
from ..pruning import k_for
from ..training.dataset import fixed_reference, jsonl
from .report import read_json

LOCK = read_json(Path(__file__).with_name("protocol.json"))
HIST = LOCK["historical_settings"]
SEED = 20261224


def lookup(rows):
    mapping = {row["question_id"]: row for row in rows}
    check(len(mapping) == len(rows), "Duplicate QA IDs")
    return mapping


def image_paths(rows, root: Path | None):
    for row in rows:
        path = Path(row["image_path"])
        if root is not None:
            path = root / ntpath.basename(row["image_path"])
        check(path.is_file() and path.stem.casefold() == row["image_id"].casefold(),
              f"Missing or wrong image file: {path}")
        yield {**row, "image_path": str(path)}


def verify_rows(rows, count):
    check(len(rows) == count and all(r["split"] == "val"
          and len(r["answers"]) == 10 and all(isinstance(a, str) for a in r["answers"])
          for r in rows), "Unexpected TextVQA cohort contents")
    return lookup(rows)


def cohorts(dev_manifest: Path, holdout_manifest: Path, image_root: Path | None):
    check(hashfile(dev_manifest) == HIST["manifest"], "Frozen Dev_200 manifest differs")
    check(hashfile(holdout_manifest) == LOCK["cohort"]["manifest_sha"],
          "Frozen Holdout_1000 manifest differs")
    old_dev = fixed_reference()["dev_rows"]
    dev_map = verify_rows(jsonl(dev_manifest), 200)
    dev = [dev_map[h["qid"]] for h in old_dev]
    check(all(r["image_id"] == h["image"] for r, h in zip(dev, old_dev, strict=True)),
          "Dev image identity differs")
    holdout = jsonl(holdout_manifest)
    verify_rows(holdout, 1000)
    check(not ({r["image_id"].casefold() for r in holdout}
               & {r["image_id"].casefold() for r in dev}), "Dev/Holdout image overlap")
    random.Random(SEED + 600).shuffle(holdout)
    check(digest([r["question_id"] for r in holdout[:500]]) == LOCK["first500_order_sha"],
          "First Holdout_500 order differs")
    rows = holdout[500:]
    check([r["question_id"] for r in rows] == LOCK["cohort"]["qaids"],
          "Second Holdout_500 order differs")
    return list(image_paths(dev, image_root)), list(image_paths(rows, image_root))


def image_hashes(rows):
    hashes = {}
    seen = {}
    for row in rows:
        path = Path(row["image_path"])
        if path not in seen:
            seen[path] = hashfile(path)
        old = hashes.setdefault(row["image_id"], seen[path])
        check(old == seen[path], "Image ID refers to different file contents")
    return hashes


def smoke_rows(dev):
    by_id = lookup(dev)
    ids = list(dict.fromkeys([r["qid"] for r in LOCK["graph_specs_40"]][:3]
                             + [dev[0]["question_id"]]))
    return [by_id[qid] for qid in ids]


def shape_specs(pipe, rows, pct):
    """Use only Dev prompt lengths, matching the historical policy."""
    if pct == 40:
        return LOCK["graph_specs_40"]
    by_length = {}
    for row in rows:
        cpu = build_prompt(pipe.processor, row["image_path"], row["question"])
        ids = cpu["input_ids"][0]
        n = int((ids == pipe.model.config.image_patch_id).sum())
        length = int(ids.numel()) - n + k_for(n, pct)
        by_length.setdefault(length, []).append(row["question_id"])
    cap = len(LOCK["graph_specs_40"])
    return [
        dict(length=n, count=len(ids), qid=ids[0], alternate_qid=ids[min(1, len(ids) - 1)])
        for n, ids in sorted(by_length.items(), key=lambda p: (-len(p[1]), p[0]))[:cap]
    ]
