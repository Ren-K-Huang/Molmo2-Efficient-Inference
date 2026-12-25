"""Orchestrate per-configuration subprocesses and immutable resume plans."""

import subprocess
import sys
import time
import uuid

from .policy import MAX_GRAPHS, retry_decision
from .report import CONFIGS, check_pair, load_config_records, read_json


def run_config(args, out, cfg, smoke_plan=None):
    """Fresh child per attempt. Preserve locked plans across resume, never mix caps."""
    target = out / cfg
    plan_path = target / "graph_plan.json"
    opt = cfg.startswith("combo")
    cap = 0
    if opt:
        cap = (read_json(plan_path)["effective_cap"] if plan_path.exists()
               else smoke_plan["effective_cap"] if smoke_plan is not None else MAX_GRAPHS)
    init_retries = 0
    while True:
        attempt = uuid.uuid4().hex
        print(f"Running {cfg} (graph cap={cap})", flush=True)
        child = subprocess.run([sys.executable, "-B", "-m", "molmo2_efficiency.benchmark",
                                *sys.argv[1:], "--worker", cfg, "--cap", str(cap),
                                "--attempt", attempt], check=False)
        path = target / "attempts" / (attempt + ".json")
        status = read_json(path) if path.exists() else None
        if child.returncode == 0 and status and status["status"] == "COMPLETE":
            return None
        action, new_cap = retry_decision(status, cap, plan_path.exists(),
                                          any((target / "cases").glob("*.json")), init_retries)
        if action == "retry_init":
            init_retries += 1
            print(f"{cfg}: FP8 initialization memory failure; retrying once in a fresh process "
                  "(reducing Graph count cannot fix FP8 weights).", flush=True)
        elif action == "shrink":
            print(f"{cfg}: Dev-only memory failure; retrying {cap} -> {new_cap} Graph shapes "
                  "in a fresh process.", flush=True)
        else:
            return dict(returncode=child.returncode, attempt=attempt, detail=status)
        cap = new_cap
        time.sleep(3)


def same_run_environment(smoke_settings, settings):
    ignore = {"mode", "evaluated_qids"}
    return ({k: v for k, v in smoke_settings.items() if k not in ignore}
            == {k: v for k, v in settings.items() if k not in ignore})


def smoke_config_ready(smoke, settings, cfg):
    """Full record audit for the individual configuration, even if others failed."""
    rr, _ = load_config_records(smoke, settings, cfg)
    if cfg.startswith("combo"):
        bf, _ = load_config_records(smoke, settings, f"bf16_{CONFIGS[cfg]}")
        check_pair(bf, rr, CONFIGS[cfg])
        return read_json(smoke / cfg / "graph_plan.json")
    return None


def completed_count(out, cfg):
    return len(list((out / cfg / "cases").glob("*.json")))
