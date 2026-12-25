"""Generate Teacher labels, smoke-test, or reproduce the pinned V4J training run."""

import argparse
import json
from pathlib import Path

import torch

from .._integrity import check
from ..model_adapter import load_model
from ..pipeline import Pipeline
from ..predictor import Predictor4B
from ._io import atomic_json, digest, load, output_lock, read, save_pt, sha, tensor_hash
from .dataset import fixed_reference, jsonl, verify_model_assets
from .teacher import label_one
from .train import archive, claim_output, environment, execute, source_hash


def teacher_command(args) -> None:
    """Write a fresh, resumable Teacher cache for a supplied training manifest."""
    ref = fixed_reference()
    rows = jsonl(args.manifest)
    check(bool(rows) and all(row["split"] == "train" for row in rows),
          "Teacher input must be a nonempty training manifest with split=train")
    check(len({row["question_id"] for row in rows}) == len(rows), "Duplicate QA IDs")
    limit = len(rows) if args.limit is None else args.limit
    check(1 <= limit <= len(rows), "Task limit must be within the training manifest size")
    out = args.out.resolve()
    check(not out.is_relative_to(args.model_dir.resolve())
          and (args.compare_cache is None or not out.is_relative_to(args.compare_cache.resolve())),
          "Choose a fresh Teacher output directory")
    environment(args.device, ref)
    verify_model_assets(args.model_dir, ref)
    model, processor = load_model(args.model_dir, args.device)
    out.mkdir(parents=True, exist_ok=True)
    comparison = args.compare_cache.resolve() if args.compare_cache else None
    identity = dict(schema="molmo2-stage3-gxa-1", code=source_hash(), manifest=sha(args.manifest),
                    model=digest(ref["model_files"]), gradient=ref["gradient_settings"],
                    comparison=str(comparison) if comparison else None)
    run_id = digest(identity)
    with output_lock(out):
        ip = out / "identity.json"
        if ip.exists():
            check(read(ip) == identity, "Teacher output identity changed. Choose another directory.")
        else:
            check(not any(out.glob("*.pt")), "Existing Teacher tensors lack run identity")
            atomic_json(ip, identity)
        for i, original in enumerate(rows[:limit]):
            row = dict(original)
            image = Path(row["image_path"])
            if args.image_root is not None:
                image = args.image_root / image.name
            check(image.stem.casefold() == row["image_id"].casefold(), "Image path and ID differ")
            row["image_path"] = str(image)
            image_sha = sha(image)
            tag = f"{i:05d}"
            prior = load(comparison / f"{tag}.pt") if comparison else None
            if prior is not None:
                ident = prior["identity"]
                check(ident["question_id"] == row["question_id"] and ident["image_id"] == row["image_id"]
                      and ident["image_sha256"] == image_sha and ident["row_sha256"] == digest(original)
                      and ident["model_fingerprint"] == ref["pins"]["model"],
                      f"Historical Teacher identity differs: {i}")
                check(digest({k: v for k, v in ident.items() if k != "metadata_sha256"})
                      == ident["metadata_sha256"], f"Historical Teacher metadata hash differs: {i}")
            proof = dict(run=run_id, question_id=row["question_id"], image_id=row["image_id"],
                         index=i, row_sha256=digest(original), image_sha256=image_sha)
            path = out / f"{tag}.pt"
            if path.exists():
                payload = load(path)
                check(payload["proof"] == proof and
                      {k: tensor_hash(v) for k, v in payload["tensors"].items()} == payload["hashes"],
                      f"Invalid existing Teacher payload: {path}")
                data = payload["tensors"]
            else:
                data, stats = label_one(model, processor, row, ref["gradient_settings"])
                payload = dict(proof=proof, stats=stats, tensors=data,
                               hashes={k: tensor_hash(v) for k, v in data.items()})
            if prior is not None:
                for name, value in data.items():
                    check(tensor_hash(prior[name]) == prior["identity"]["tensor_sha256"][name]
                          and torch.equal(value, prior[name]), f"Historical Teacher tensor differs: {i}/{name}")
            if not path.exists():
                save_pt(path, payload)
            if i == 0 or (i + 1) % 50 == 0 or i + 1 == limit:
                print(f"Teacher {i + 1}/{limit}", flush=True)
        atomic_json(out / "teacher_summary.json", dict(status="PASS", qas=limit, run=run_id,
                                                       compared_with_history=bool(comparison)))


def infer_reproduced(args) -> None:
    """Use a completed Stage 3 checkpoint while keeping Stage 2's original pin separate."""
    run = args.run.resolve()
    identity = read(run / "identity.json")
    training = read(run / "training.json")
    weight = run / "checkpoints" / "best.pt"
    check(identity["schema"] == "molmo2-stage3-v4j-1"
          and identity["run"] == digest({k: v for k, v in identity.items() if k != "run"})
          and training["status"] == "COMPLETE" and training["run"] == identity["run"]
          and training["best_sha"] == sha(weight), "Expected a completed, matching Stage 3 run")
    state = load(weight)
    check(state["run"] == training["run"] and state["epoch"] == training["best_epoch"],
          "Stage 3 checkpoint provenance differs")
    predictor = Predictor4B().float()
    predictor.load_state_dict(state["model"], strict=True)
    model, processor = load_model(args.model_dir, args.device)
    predictor = predictor.eval().requires_grad_(False).to(model.device)
    pipe = Pipeline(model, processor, predictor)
    for prompt, info in pipe.prepare(args.image, args.question, args.rates).values():
        print(json.dumps(pipe.generate_prepared(prompt, info), ensure_ascii=True))



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    for mode, help_text in (("train", "Evaluate Epoch 0 and train or resume V4J"),
                            ("smoke", "Check 64 original training QAs and discard their updates")):
        cmd = subs.add_parser(mode, help=help_text)
        for key in ("cache", "dev-manifest", "v4b-run", "model-dir", "out"):
            cmd.add_argument("--" + key, type=Path, required=True)
        cmd.add_argument("--image-root", type=Path)
        cmd.add_argument("--device", type=int, default=0)
    teacher = subs.add_parser("teacher", help="Generate a separate frozen Molmo2 Teacher cache")
    for key in ("manifest", "model-dir", "out"):
        teacher.add_argument("--" + key, type=Path, required=True)
    teacher.add_argument("--compare-cache", type=Path)
    teacher.add_argument("--limit", type=int)
    teacher.add_argument("--image-root", type=Path)
    teacher.add_argument("--device", type=int, default=0)
    infer = subs.add_parser("infer", help="Run BF16 inference with a completed Stage 3 checkpoint")
    for key in ("model-dir", "run", "image"):
        infer.add_argument("--" + key, type=Path, required=True)
    infer.add_argument("--question", required=True)
    infer.add_argument("--rates", type=int, nargs="+", default=[40])
    infer.add_argument("--device", type=int, default=0)
    pack = subs.add_parser("pack", help="Rebuild a training run's metrics-only analysis ZIP")
    pack.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "teacher":
        teacher_command(args)
    elif args.mode == "infer":
        infer_reproduced(args)
    elif args.mode == "pack":
        check((args.out / "identity.json").is_file(), "Training run identity missing")
        with output_lock(args.out):
            claim_output(args.out)
            archive(args.out)
    else:
        execute(args, smoke_only=args.mode == "smoke")


if __name__ == "__main__":
    main()
