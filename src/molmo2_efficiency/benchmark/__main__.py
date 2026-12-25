"""Run or report the pinned Molmo2 RTX 5080 BF16 and FP8+Graph benchmark."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import platform
from pathlib import Path
import re
import subprocess
import traceback

from .._integrity import check, digest, hashfile
from ..generation import MAX_NEW_TOKENS
from ..predictor import CHECKPOINT_SHA256
from ..training._io import output_lock
from ..training.dataset import fixed_reference, verify_model_assets
from ._controller import completed_count, run_config, same_run_environment, smoke_config_ready
from .cohort import HIST, LOCK, SEED, cohorts, image_hashes, smoke_rows
from .policy import MAX_GRAPHS
from .report import CONFIGS, check_pair, export, json_out, load_config_records, read_json, zip_run
from .worker import WARMUP_N, worker

FORMAT = "molmo2_stage4_benchmark_v1"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "run", "report"))
    parser.add_argument("--name", default="stage4_holdout500")
    parser.add_argument("--output-root", type=Path, default=Path("runs"))
    for key in ("model-dir", "image-root", "dev-manifest", "holdout-manifest", "weight"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--worker", choices=tuple(CONFIGS), help=argparse.SUPPRESS)
    parser.add_argument("--cap", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--attempt", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", args.name) or args.device < 0:
        parser.error("Use an alphanumeric run name and a nonnegative device index")
    if args.worker:
        if (args.mode == "report" or not args.attempt or not re.fullmatch(r"[0-9a-f]{32}", args.attempt)
                or not 0 <= args.cap <= MAX_GRAPHS
                or (args.worker.startswith("combo") != (args.cap > 0))):
            parser.error("Invalid internal worker arguments")
    elif args.attempt or args.cap:
        parser.error("Worker arguments are internal")
    if args.mode != "report":
        for key in ("model_dir", "dev_manifest", "holdout_manifest", "weight"):
            value = getattr(args, key)
            if value is None:
                parser.error("--" + key.replace("_", "-") + " is required")
            setattr(args, key, value.resolve())
        if args.image_root:
            args.image_root = args.image_root.resolve()
    return args


def driver_version():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL, timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def source_hashes():
    pkg = Path(__file__).resolve().parent.parent
    return {p.relative_to(pkg).as_posix(): hashfile(p) for p in sorted(pkg.rglob("*"))
            if p.is_file() and p.suffix in (".py", ".json")}


def fingerprint(args, dev, holdout, rows):
    import torch

    check(torch.cuda.is_available(), "CUDA GPU is required for benchmark execution")
    torch.cuda.set_device(args.device)
    props = torch.cuda.get_device_properties(args.device)
    capability = list(torch.cuda.get_device_capability(args.device))
    check(HIST["gpu"] in props.name and capability == HIST["capability"],
          "The pinned benchmark requires an RTX 5080 (SM 120)")
    check(torch.cuda.is_bf16_supported(), "CUDA BF16 is required")
    reference = fixed_reference()
    check(digest(reference["model_files"]) == HIST["model"], "Model reference differs")
    verify_model_assets(args.model_dir, reference)
    check(hashfile(args.weight) == CHECKPOINT_SHA256 == HIST["weight"],
          "Use the original V4J epoch-one best.pt")
    check(digest(image_hashes(dev)) == HIST["images"], "Frozen Dev image bytes differ")
    checksums = image_hashes(holdout)
    check(digest(checksums) == LOCK["cohort"]["images"], "Frozen Holdout image bytes differ")
    return dict(
        benchmark_format=FORMAT, history=LOCK["cohort"], historical_config=HIST,
        graph_policy=dict(max_graphs=MAX_GRAPHS, min_graphs=1,
                          initial_free_guard_gib=HIST["free_gib"], adaptive_on_dev_only=True,
                          requires_graph_capture=True, lock_before_first_evaluated_qa=True),
        source_sha256=source_hashes(), model_files=reference["model_files"],
        image_sha256=checksums, weight_sha256=CHECKPOINT_SHA256, weight_path=str(args.weight),
        model_dir=str(args.model_dir), dev_manifest=str(args.dev_manifest),
        manifest_path=str(args.holdout_manifest),
        image_root=str(args.image_root) if args.image_root else None,
        device=args.device, gpu=props.name, capability=capability, vram_bytes=props.total_memory,
        driver=driver_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(), python=platform.python_version(),
        transformers=version("transformers"), numpy=version("numpy"),
        matplotlib=version("matplotlib"), os=platform.platform(),
        mode=args.mode, configs=CONFIGS, warmup_requests=WARMUP_N, max_new_tokens=MAX_NEW_TOKENS,
        seed=SEED, batch_size=1, repetitions_per_qa=1,
        evaluated_qids=[r["question_id"] for r in rows],
    )


def claim_output(out):
    marker = out / "stage4_run.json"
    if marker.is_file():
        check(read_json(marker) == {"benchmark_format": FORMAT}, "Unexpected output marker")
    else:
        check(not any(p.name != "stage4.lock" for p in out.iterdir())
              and not any(out.with_name(out.name + suffix).exists()
                          for suffix in ("_analysis.zip", "_partial_analysis.zip")), "Use a new Stage 4 run name")
        json_out(marker, {"benchmark_format": FORMAT})


def read_settings(out):
    settings = read_json(out / "settings.json")
    check(settings.get("benchmark_format") == FORMAT, "Expected an existing Stage 4 run")
    return settings


def orchestrate(args, out, settings):
    smoke = out.with_name(out.name + "_smoke")
    smoke_settings = None
    if args.mode == "run":
        smoke_settings = read_settings(smoke)
        check(same_run_environment(smoke_settings, settings), "Run the matching Stage 4 smoke first")
    states = {}
    json_out(out / "progress.json", {"status": "RUNNING", "configs": states})
    for cfg in CONFIGS:
        try:
            smoke_plan = smoke_config_ready(smoke, smoke_settings, cfg) if smoke_settings else None
            failure = run_config(args, out, cfg, smoke_plan)
            if failure is None:
                records, _ = load_config_records(out, settings, cfg)
                if cfg.startswith("combo"):
                    bf16, _ = load_config_records(out, settings, f"bf16_{CONFIGS[cfg]}")
                    check_pair(bf16, records, CONFIGS[cfg])
            states[cfg] = dict(status="COMPLETE" if failure is None else "FAILED",
                               cases=completed_count(out, cfg), failure=failure)
        except Exception as exc:
            states[cfg] = dict(status="FAILED_OR_BLOCKED", cases=completed_count(out, cfg),
                               error=type(exc).__name__ + ": " + str(exc))
            print(f"{cfg}: {states[cfg]['error']}", flush=True)
        json_out(out / "progress.json", {"status": "RUNNING", "configs": states})
    failures = {key: value for key, value in states.items() if value["status"] != "COMPLETE"}
    if failures:
        json_out(out / "error.json", {"status": "INCOMPLETE", "configs": failures})
        json_out(out / "progress.json", {"status": "INCOMPLETE", "configs": states})
        print(zip_run(out, partial=True), flush=True)
        print("INCOMPLETE. See attempt diagnostics. Resume with the same command.", flush=True)
        return 2
    (out / "error.json").unlink(missing_ok=True)
    export(out)
    print(zip_run(out), flush=True)
    return 0


def main():
    args = arguments()
    root = args.output_root.resolve()
    out = root / (args.name + "_smoke" if args.mode == "smoke" else args.name)
    check(not out.is_symlink() and out.resolve().parent == root, "Unsafe benchmark output")
    if args.mode == "report":
        read_settings(out)
        with output_lock(out, "stage4.lock"):
            export(out)
            print(zip_run(out))
        return 0
    if args.worker:
        settings = read_settings(out)
        check(args.mode == settings["mode"] and str(args.weight) == settings["weight_path"]
              and str(args.model_dir) == settings["model_dir"] and args.device == settings["device"],
              "Worker settings mismatch")
        dev, holdout = cohorts(args.dev_manifest, args.holdout_manifest, args.image_root)
        rows = smoke_rows(dev) if args.mode == "smoke" else holdout
        check([r["question_id"] for r in rows] == settings["evaluated_qids"], "Worker cohort mismatch")
        worker(args, out, dev, rows, settings)
        return 0
    try:
        version("matplotlib")
    except PackageNotFoundError as exc:
        raise RuntimeError("Install the benchmark extra or run python -m pip install matplotlib") from exc
    out.mkdir(parents=True, exist_ok=True)
    with output_lock(out, "stage4.lock"):
        claim_output(out)
        try:
            dev, holdout = cohorts(args.dev_manifest, args.holdout_manifest, args.image_root)
            rows = smoke_rows(dev) if args.mode == "smoke" else holdout
            settings = fingerprint(args, dev, holdout, rows)
            path = out / "settings.json"
            if path.is_file():
                check(read_settings(out) == settings, "Run identity changed. Use a new name.")
            else:
                json_out(path, settings)
            return orchestrate(args, out, settings)
        except (Exception, KeyboardInterrupt):
            json_out(out / "error.json", {"status": "INCOMPLETE", "trace": traceback.format_exc()})
            json_out(out / "progress.json", {"status": "INCOMPLETE"})
            raise


if __name__ == "__main__":
    raise SystemExit(main())
