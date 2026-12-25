"""Independent CPU report for complete final benchmark records."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import zipfile

import numpy as np

CONFIGS = dict(native100=100, bf16_40=40, bf16_30=30, bf16_20=20, bf16_10=10,
               combo_40=40, combo_30=30, combo_20=20, combo_10=10)
LATENCIES = ("prefill_ms", "ttft_ms", "e2e_ms", "tpot_ms")
METRICS = LATENCIES + ("prefill_event_ms", "peak_allocated_mib", "peak_reserved_mib",
                       "K", "generated_tokens", "selector_ms", "compact_ms")


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def json_out(p, x):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def csv_out(p, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = p.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                        for k, v in row.items()})
    os.replace(tmp, p)


def describe(values):
    x = np.array([v for v in values if v is not None], dtype=float)
    if not x.size:
        return dict(n=0, mean=None, p50=None, p95=None, max=None)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite benchmark measurement")
    return dict(n=int(x.size), mean=float(x.mean()), p50=float(np.median(x)),
                p95=float(np.quantile(x, .95)), max=float(x.max()))


def paired(rows, baseline, boots=10000):
    deltas = np.array([r["score"] - b["score"] for r, b in zip(rows, baseline, strict=True)])
    clusters = defaultdict(list)
    for r, b, delta in zip(rows, baseline, deltas, strict=True):
        if (r["qid"], r["iid"]) != (b["qid"], b["iid"]):
            raise ValueError("Incorrect QA pairing")
        clusters[r["iid"]].append(delta)
    s = np.array([sum(a) for a in clusters.values()])
    n = np.array([len(a) for a in clusters.values()])
    rng = np.random.default_rng(20261224)
    bootstrap = []
    for offset in range(0, boots, 250):
        ix = rng.integers(len(s), size=(min(250, boots - offset), len(s)))
        bootstrap.extend((s[ix].sum(axis=1) / n[ix].sum(axis=1)).tolist())
    lo, hi = np.quantile(bootstrap, [.025, .975]) * 100
    return dict(delta_pp=float(deltas.mean() * 100), ci_low_pp=float(lo), ci_high_pp=float(hi),
                n_image_clusters=len(n), bootstrap_replicates=boots,
                improved=int(np.sum(deltas > 1e-8)), harmed=int(np.sum(deltas < -1e-8)),
                zero_to_positive=sum(b["score"] == 0 and r["score"] > 0 for r, b in zip(rows, baseline)),
                positive_to_zero=sum(b["score"] > 0 and r["score"] == 0 for r, b in zip(rows, baseline)),
                exact_ids=sum(r["ids"] == b["ids"] for r, b in zip(rows, baseline)))


def load_config_records(out, settings, cfg):
    expected = settings["evaluated_qids"]
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("Invalid evaluated cohort")
    if settings["mode"] == "run" and (len(expected) != 500 or expected != settings["history"]["qaids"]):
        raise ValueError("Formal cohort must be the exact Stage8 500 QA")
    pct = CONFIGS[cfg]
    area = out / cfg
    session_ids, graph_lengths = set(), {}
    session_rows = []
    expected_key = digest([settings, cfg])
    plan = None
    if cfg.startswith("combo"):
        plan = read_json(area / "graph_plan.json")
        if (plan["key"] != expected_key or plan["config"] != cfg
                or not 1 <= len(plan["graph_specs"]) <= plan["effective_cap"] <= 7
                or len({v["length"] for v in plan["graph_specs"]}) != len(plan["graph_specs"])):
            raise ValueError(f"Invalid locked Graph plan: {cfg}")
    session_files = sorted((area / "sessions").glob("*.json"))
    for p in session_files:
        row = read_json(p)
        if row["config"] != cfg or row["session"] in session_ids:
            raise ValueError(f"Session identity mismatch: {p}")
        if plan is not None:
            if (row["graph_specs"] != plan["graph_specs"]
                    or row["requested_cap"] != plan["effective_cap"]
                    or {c["length"] for c in row["capture"]} != {v["length"] for v in plan["graph_specs"]}
                    or row["graph_validation"]["checked"] != 2 * len(plan["graph_specs"])
                    or set(row["graph_validation"]["lengths"]) != {v["length"] for v in plan["graph_specs"]}
                    or (len(plan["graph_specs"]) > 1 and not row["graph_validation"]["clone_isolation"])):
                raise ValueError(f"Session changed Graph plan or lacked verification: {p}")
        elif row["graph_specs"] or row["capture"]:
            raise ValueError(f"Unexpected Graph on BF16: {p}")
        session_ids.add(row["session"])
        graph_lengths[row["session"]] = {v["length"] for v in row["graph_specs"]}
        session_rows.append(row)
    expected_files = {f"{i:03}.json" for i in range(len(expected))}
    if {p.name for p in (area / "cases").glob("*.json")} != expected_files:
        raise RuntimeError(f"Incomplete or extra cases in {cfg}")
    results = []
    expected_key = digest([settings, cfg])
    for i, qid in enumerate(expected):
        p = area / "cases" / f"{i:03}.json"
        data = read_json(p)
        r = data["data"]
        if (data["key"] != expected_key or data["sha"] != digest(r)
            or (r["qid"], r["config"], r["pct"]) != (qid, cfg, pct)
            or r["session"] not in session_ids):
            raise ValueError(f"Case identity mismatch: {p}")
        expected_k = max(1, (r["N"] * pct + 50) // 100)
        if (r["K"] != expected_k or r["G"] + r["L"] != r["K"]
            or r["prefill_kv"] != r["P"] - r["N"] + r["K"] or r["prefill_kv"] != r["compact_P"]
            or r["generated_tokens"] != len(r["ids"]) or not 1 <= len(r["ids"]) <= 32
            or r["final_kv"] != r["compact_P"] + len(r["ids"]) - 1
            or (r["tpot_ms"] is None) != (len(r["ids"]) == 1)
            or not 0 < r["prefill_ms"] <= r["ttft_ms"] <= r["e2e_ms"]
            or not 0 <= r["score"] <= 1):
            raise ValueError(f"Invalid physical/timing record: {p}")
        for metric in METRICS:
            if r[metric] is not None and (not math.isfinite(r[metric]) or r[metric] < 0):
                raise ValueError(f"Invalid {metric}: {p}")
        path = "bf16_eager"
        if cfg.startswith("combo"):
            path = ("mlp_fp8+graph" if r["compact_P"] in graph_lengths[r["session"]]
                    else "mlp_fp8:uncaptured")
        if r["actual_path"] != path:
            raise ValueError(f"Unexpected replay/miss path: {p}")
        results.append(r)
    return results, session_rows


def check_pair(bf, combo, pct):
    for a, b in zip(bf, combo, strict=True):
        for k in ("qid", "iid", "N", "K", "G", "L", "P", "compact_P", "keep_sha", "compact_prompt_sha"):
            if a[k] != b[k]:
                raise ValueError(f"BF16/FP8 mask or prompt drift at {a['qid']} rate {pct} ({k})")


def load_records(out, settings):
    records, session_rows = {}, []
    for cfg in CONFIGS:
        records[cfg], sessions = load_config_records(out, settings, cfg)
        session_rows.extend(sessions)
    for pct in (40, 30, 20, 10):
        check_pair(records[f"bf16_{pct}"], records[f"combo_{pct}"], pct)
    return records, session_rows

def render(out, summary, smoke):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .24, "savefig.bbox": "tight"})
    series = [("V4J BF16", "bf16_", "#3059a6"), ("V4J MLP FP8 + CUDA Graph", "combo_", "#00836e")]
    rates = (10, 20, 30, 40)
    native = summary["native100"]
    suffix = " · Dev smoke" if smoke else " · fixed Holdout_500"

    def save(fig, name):
        for extension in ("svg", "png"):
            fig.savefig(out / f"{name}.{extension}", dpi=180)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.1), layout="constrained")
    for label, p, color in series:
        ax.plot(rates, [summary[p + str(i)]["accuracy_pct"] for i in rates], "o-", label=label, color=color)
    ax.scatter(100, native["accuracy_pct"], marker="D", color="#444444", label="Native BF16")
    ax.set(xlabel="Visual token retention (%)", ylabel="TextVQA soft accuracy (%)",
           title="Accuracy vs retention" + suffix, xticks=[*rates, 100])
    ax.legend(loc="best")
    save(fig, "accuracy_retention")

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.7), layout="constrained")
    for ax, metric, title in zip(axes, LATENCIES[:3], ("Decoder prefill", "TTFT", "End-to-end"), strict=True):
        for label, p, color in series:
            ax.plot(rates, [summary[p + str(i)]["speedup"][metric]["p50"] for i in rates],
                    "o-", label=label, color=color)
        ax.scatter(100, 1, marker="D", color="#444444", label="Native BF16")
        ax.axhline(1, color="#666666", lw=.8, ls=":")
        ax.set(xlabel="Retention (%)", title=title, xticks=[*rates, 100])
    axes[0].set_ylabel("P50 speedup vs native (×)")
    axes[-1].legend(loc="best", fontsize=8)
    fig.suptitle("Latency speedup" + suffix)
    save(fig, "latency_speedup")

    fig, ax = plt.subplots(figsize=(7.7, 4.3), layout="constrained")
    for label, p, color in series:
        v = [summary[p + str(i)] for i in rates]
        xs = [r["metrics"]["e2e_ms"]["p50"] for r in v]
        ys = [r["accuracy_pct"] for r in v]
        ax.plot(xs, ys, "o-", label=label, color=color)
        for x, y, pct in zip(xs, ys, rates):
            ax.annotate(f"{pct}%", (x, y), xytext=(5, 6 if p == "bf16_" else -12),
                        textcoords="offset points", fontsize=8, color=color)
    ax.scatter(native["metrics"]["e2e_ms"]["p50"], native["accuracy_pct"], color="#444444", marker="D", label="Native BF16")
    ax.set(xlabel="End-to-end P50 (ms)", ylabel="TextVQA soft accuracy (%)", title="Accuracy vs latency" + suffix)
    ax.legend(loc="best")
    save(fig, "accuracy_latency")


def export(out):
    settings = read_json(out / "settings.json")
    records, sessions = load_records(out, settings)
    native = records["native100"]
    native_stats = {k: describe(r[k] for r in native) for k in LATENCIES}
    details, table, diffs, path_rows = {}, [], [], []
    used_sessions = {r["session"] for rows in records.values() for r in rows}
    for cfg in CONFIGS:
        rr = records[cfg]
        path_counts = dict(Counter(r["actual_path"] for r in rr))
        stats = {k: describe(r[k] for r in rr) for k in METRICS}
        speedup = {}
        for metric in LATENCIES:
            speedup[metric] = {
                agg: native_stats[metric][agg] / stats[metric][agg]
                if native_stats[metric][agg] is not None and stats[metric][agg] else None
                for agg in ("mean", "p50", "p95")
            }
        accuracy = float(np.mean([r["score"] for r in rr]) * 100)
        vs_native = paired(rr, native)
        bf = records[f"bf16_{CONFIGS[cfg]}"] if cfg.startswith("combo") else None
        vs_bf16 = paired(rr, bf) if bf is not None else None
        capture = [c for s in sessions if s["config"] == cfg and s["session"] in used_sessions for c in s["capture"]]
        hit = path_counts.get("mlp_fp8+graph", 0)
        misses = path_counts.get("mlp_fp8:uncaptured", 0)
        plan = (read_json(out / cfg / "graph_plan.json") if bf is not None else None)
        graph_shapes = [v["length"] for v in plan["graph_specs"]] if plan else []
        attempts = [read_json(p) for p in sorted((out / cfg / "attempts").glob("*.json"))]
        failed_attempts = sum(a["status"] == "FAILED" for a in attempts)
        details[cfg] = dict(graph_shapes=graph_shapes, graph_shape_count=len(graph_shapes),
                            stage8_40_shapes_reproduced=(len(graph_shapes)==7 if cfg=="combo_40" else None),
                            failed_attempts=failed_attempts, qa=len(rr), retention_pct=CONFIGS[cfg], accuracy_pct=accuracy,
                            metrics=stats, speedup=speedup, vs_native=vs_native, vs_same_retention_bf16=vs_bf16,
                            actual_paths=path_counts, graph_hit_rate=hit/len(rr) if bf is not None else None,
                            graph_hits=hit, fallback_requests=misses, capture_setup_ms=describe(c["setup_ms"] for c in capture),
                            retained_visual_pct=float(np.mean([r["K"]/r["N"] for r in rr]) * 100))
        table.append(dict(config=cfg, qa=len(rr), retention_pct=CONFIGS[cfg], accuracy_pct=accuracy, **vs_native,
                          graph_shape_count=len(graph_shapes), graph_shapes=graph_shapes,
                          failed_attempts=failed_attempts, graph_hits=hit, graph_misses=misses, graph_hit_rate=details[cfg]["graph_hit_rate"],
                          paired_vs_bf16_delta_pp=vs_bf16["delta_pp"] if vs_bf16 else None,
                          paired_vs_bf16_ci_low_pp=vs_bf16["ci_low_pp"] if vs_bf16 else None,
                          paired_vs_bf16_ci_high_pp=vs_bf16["ci_high_pp"] if vs_bf16 else None,
                          **{f"{metric}_{k}": x for metric, m in stats.items() for k, x in m.items()},
                          **{f"{metric}_speedup_{k}": x for metric, m in speedup.items() for k, x in m.items()}))
        for path, count in sorted(path_counts.items()):
            subset = [r for r in rr if r["actual_path"] == path]
            path_rows.append(dict(config=cfg, actual_path=path, qa=count, **{
                f"{metric}_{k}": value for metric in LATENCIES
                for k, value in describe(r[metric] for r in subset).items()}))
        comparisons = [("native100", native)]
        if bf is not None:
            comparisons.append((f"bf16_{CONFIGS[cfg]}", bf))
        for label, other in comparisons:
            for r, b in zip(rr, other, strict=True):
                diffs.append(dict(
                    config=cfg, reference=label, qid=r["qid"], iid=r["iid"], score=r["score"],
                    score_reference=b["score"], delta=r["score"]-b["score"],
                    prediction=r["prediction"], prediction_reference=b["prediction"],
                    changed_ids=r["ids"] != b["ids"],
                ))
    smoke = settings["mode"] == "smoke"
    render(out, details, smoke)
    csv_out(out / "per_qa.csv", [r for v in records.values() for r in v])
    csv_out(out / "performance.csv", table)
    csv_out(out / "paired_qa.csv", diffs)
    csv_out(out / "improved.csv", [r for r in diffs if r["delta"] > 1e-8])
    csv_out(out / "harmed.csv", [r for r in diffs if r["delta"] < -1e-8])
    csv_out(out / "actual_paths.csv", path_rows)
    csv_out(out / "graph_capture.csv", [dict(session=s["session"], config=s["config"], **r)
                                       for s in sessions for r in s["capture"]])
    state = "SMOKE_PASS" if smoke else "COMPLETE"
    note = (
        "TTFT: synchronized wall time from image path/question through first token ID. "
        "E2E: same start through decoded text, excludes TextVQA scoring and exports. "
        "Prefill: synchronized wall time from compact prompt to first token ID including graph copies and KV. "
        "TPOT: first-to-last token ID time divided by generated_tokens-1, including EOS if generated. "
        "Setup, capture, warmup and model loading are outside steady-state request latency. "
        "The reused input builder synchronizes and checks layout inside each request. "
        "Torch allocator peaks include resident runtime allocations and graph pools. "
        "Speedups are ratios of the matching native and candidate summary statistics."
    )
    json_out(out / "summary.json", dict(status=state, evaluations=sum(map(len, records.values())),
                                      configs=details, sessions=sessions, timing_protocol=note))
    lines = ["# Molmo2 Accuracy and Latency Benchmark", "", f"Status: {state}",
             f"GPU: {settings['gpu']}", f"PyTorch: {settings['torch']} · CUDA: {settings['cuda']}",
             f"Manifest SHA-256: {settings['history']['manifest_sha']}", "", note, "",
             "Stage8 complement is a fixed evaluation cohort previously used in the project. "
             "Each configuration runs in a fresh process. Resumed measurements can span process sessions. "
             "FP8 applies to the 72 prefill MLP projections. Decode uses original BF16 with the actual request KV. "
             "All requests, including explicit uncaptured FP8 fallback, enter optimized aggregate latency.",
             "Graph shape lists (Dev-only) are locked before any evaluated QA and never change on resume. "
             "A one-shape run cannot test cross-shape isolation. Failed attempts and actual shapes are included. "
             "If combo_40 has fewer than seven shapes, it is not the original Stage8 Graph configuration.", "",
             "| Config | QA | Accuracy | Prefill P50 ms | TTFT P50 ms | E2E P50 ms |",
             "|---|---:|---:|---:|---:|---:|"]
    for cfg, d in details.items():
        m = d["metrics"]
        lines.append(f"| {cfg} | {d['qa']} | {d['accuracy_pct']:.2f}% | {m['prefill_ms']['p50']:.2f} | "
                     f"{m['ttft_ms']['p50']:.2f} | {m['e2e_ms']['p50']:.2f} |")
    (out / "reproducibility.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_out(out / "progress.json", dict(status=state))


def zip_run(out, partial=False):
    path = out.with_name(out.name + ("_partial_analysis.zip" if partial else "_analysis.zip"))
    temp = path.with_suffix(".tmp")
    extensions = {".csv", ".json", ".md", ".png", ".svg"}
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.suffix in extensions:
                z.write(p, p.relative_to(out).as_posix())
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None:
            raise RuntimeError("Analysis ZIP failed CRC")
    os.replace(temp, path)
    return path
