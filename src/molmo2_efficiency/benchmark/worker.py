"""Measure one benchmark configuration in an isolated GPU process."""

import math
import time
import traceback
import uuid

import torch

from .._integrity import check, digest
from ..cuda_graph import GraphBackend
from ..fp8 import memory, release_cache, is_memory_error
from ..generation import generate_after, prefill, MAX_NEW_TOKENS as MAX_NEW
from ..pipeline import Pipeline
from ..textvqa import textvqa_score
from .cohort import HIST, lookup, shape_specs
from .policy import MAX_GRAPHS
from .report import CONFIGS, read_json, json_out

WARMUP_N = 8


class RequestBuilder:
    def __init__(self, pipe):
        self.pipe = pipe

    def prepare(self, row, rates):
        prepared = self.pipe.prepare(row["image_path"], row["question"], rates, timed=True)
        for prompt, info in prepared.values():
            info.pop("keep_ordinals")
            info.update(qid=row["question_id"], iid=row["image_id"])
        return prepared


@torch.inference_mode()
def measure(pipe, builder, row, pct, backend):
    m, dev = pipe.model, pipe.model.device
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    tick = time.perf_counter()
    c, info = builder.prepare(row, [pct])[pct]
    prefill_start = time.perf_counter()
    start_event.record()
    if backend is None:
        out, path = prefill(m, c), "bf16_eager"
    else:
        out, path = backend.run(c)
    token = out.logits[:, -1].argmax(-1)
    end_event.record()
    first = int(token.item())
    first_at = time.perf_counter()
    prefill_kv = int(out.past_key_values.get_seq_length())
    ids, final_kv = generate_after(m, c, out, token, first, max_new=MAX_NEW)
    last_at = time.perf_counter()
    pred = pipe.processor.tokenizer.decode(ids, skip_special_tokens=True)
    torch.cuda.synchronize(dev)
    done_at = time.perf_counter()
    peak_a = torch.cuda.max_memory_allocated(dev)
    peak_r = torch.cuda.max_memory_reserved(dev)
    check(prefill_kv == info["compact_P"], "physical prefill KV mismatch")
    check(torch.isfinite(out.logits).all().item(), "nonfinite prefill logits")
    check(final_kv == info["compact_P"] + len(ids) - 1, "final KV mismatch")
    if backend is not None:
        expected = backend.mode if info["compact_P"] in backend.graphs else "mlp_fp8:uncaptured"
        check(path == expected, "Graph dispatch mismatch")
    score = float(textvqa_score(pred, row["answers"]))
    check(math.isfinite(score) and 0 <= score <= 1, "invalid TextVQA score")
    return dict(**info, prediction=pred, ids=ids, score=score, actual_path=path,
        prefill_ms=(first_at - prefill_start) * 1000,
        prefill_event_ms=start_event.elapsed_time(end_event),
        ttft_ms=(first_at - tick) * 1000, e2e_ms=(done_at - tick) * 1000,
        tpot_ms=(last_at - first_at) * 1000 / (len(ids) - 1) if len(ids) > 1 else None,
        generated_tokens=len(ids), prefill_kv=prefill_kv, final_kv=final_kv,
        peak_allocated_mib=peak_a / 2**20, peak_reserved_mib=peak_r / 2**20,
        compact_prompt_sha=digest([c[k].tolist() for k in ("ids", "pos", "types", "mask")]),
    )


def worker(args, out, dev, rows, settings):
    cfg = args.worker
    pct = CONFIGS[cfg]
    target = out / cfg
    cases = target / "cases"
    sessions = target / "sessions"
    attempts = target / "attempts"
    for directory in (cases, sessions, attempts):
        directory.mkdir(parents=True, exist_ok=True)
    attempt_path = attempts / (args.attempt + ".json")
    plan_path = target / "graph_plan.json"
    key = digest([settings, cfg])
    phase = "case_audit"
    backend = None
    device = None
    base_mem = None
    before_fp8 = None
    attempt_start = time.perf_counter()
    opt = cfg.startswith("combo")
    pending = []
    specs = []
    attempt = dict(attempt=args.attempt, config=cfg, requested_cap=args.cap)

    def save_status(status, **extra):
        json_out(attempt_path, dict(**attempt, status=status, phase=phase,
                                          model_loaded_memory=base_mem, before_fp8_memory=before_fp8,
                                          attempt_elapsed_ms=(time.perf_counter()-attempt_start)*1000,
                                          **extra))

    save_status("RUNNING")
    try:
        for i, row in enumerate(rows):
            path = cases / f"{i:03d}.json"
            if path.exists():
                doc = read_json(path)
                check(doc["key"] == key and doc["data"]["qid"] == row["question_id"]
                           and doc["sha"] == digest(doc["data"]), f"Cached case mismatch: {path}")
            else:
                pending.append((i, row, path))
        if not pending:
            phase = "complete"
            save_status("COMPLETE", resumed_complete=True)
            return
        if opt and any(cases.glob("*.json")):
            check(plan_path.exists(), "Existing QA without locked Graph plan")
        phase = "load"
        session = uuid.uuid4().hex
        session_path = sessions / f"{session}.json"
        pipe = Pipeline.from_local(args.model_dir, args.weight if pct < 100 else None, args.device)
        device = pipe.model.device
        builder = RequestBuilder(pipe)
        release_cache(device)
        torch.cuda.reset_peak_memory_stats(device)
        base_mem = memory(device)
        verification = None
        with torch.inference_mode():
            if opt:
                phase = "dev_shape_plan"
                candidates = shape_specs(pipe, dev, pct)
                specs = candidates[:args.cap]
                check(bool(specs), "No valid Dev shapes")
                expected_plan = dict(key=key, config=cfg, requested_max=MAX_GRAPHS,
                                     effective_cap=args.cap, graph_specs=specs)
                if plan_path.exists():
                    check(read_json(plan_path) == expected_plan, "Locked Graph plan mismatch")
                phase = "fp8_setup"
                release_cache(device)
                before_fp8 = memory(device)
                print(f"{cfg}: before FP8 free={before_fp8['free_gib']:.3f} GiB "
                      f"(need >=3.755 GiB for weights + headroom), cap={args.cap}", flush=True)
                backend = GraphBackend(pipe.model, HIST["free_gib"])
                dev_lookup = lookup(dev)
                phase = "graph_capture"
                backend.setup_shared(builder, dev_lookup, specs, pct, strict=True)
                phase = "graph_verify"
                verification = backend.verify_cross_shape(builder, dev_lookup, specs, pct)
                check(verification["checked"] == 2 * len(specs)
                           and set(verification["lengths"]) == {s["length"] for s in specs}
                           and (len(specs) < 2 or verification["clone_isolation"]),
                           "Graph verification incomplete")
            setup_mem = memory(device)
            phase = "warmup"
            for row in dev[:WARMUP_N]:
                measure(pipe, builder, row, pct, backend)
            phase = "lock_plan"
            if opt and not plan_path.exists():
                # The formal plan is immutable once setup has passed, before any QA.
                json_out(plan_path, expected_plan)
            json_out(session_path, dict(
                session=session, config=cfg, graph_specs=specs, graph_validation=verification,
                capture=backend.capture_rows if backend else [],
                capture_setup_total_ms=sum(r["setup_ms"] for r in backend.capture_rows) if backend else 0,
                quant_setup_ms=backend.setup_quant_ms if backend else 0,
                model_loaded_memory=base_mem, backend_setup_memory=setup_mem, warmed_memory=memory(device),
                attempt=args.attempt, requested_cap=args.cap,
            ))
            phase = "evaluate"
            start = time.perf_counter()
            for completed, (i, row, path) in enumerate(pending, 1):
                data = measure(pipe, builder, row, pct, backend)
                data.update(config=cfg, session=session)
                json_out(path, dict(key=key, sha=digest(data), data=data))
                if completed == 1 or completed % 25 == 0 or completed == len(pending):
                    print(f"{cfg} | {completed}/{len(pending)} new QA | {(time.perf_counter() - start)/60:.1f} min", flush=True)
        phase = "complete"
        save_status("COMPLETE", captured_shapes=len(specs))
    except Exception as exc:
        diagnostic = None
        if device is not None:
            try:
                diagnostic = memory(device)
            except Exception:
                pass
        save_status("FAILED", error_type=type(exc).__name__, message=str(exc),
                    memory_error=is_memory_error(exc), failure_memory=diagnostic,
                    plan_locked=plan_path.exists(), completed_cases=len(list(cases.glob("*.json"))),
                    graph_specs=specs, partial_capture=backend.capture_rows if backend else [],
                    capture_stop=backend.capture_stop if backend else None,
                    trace=traceback.format_exc())
        raise
    finally:
        if backend is not None:
            backend.close()
