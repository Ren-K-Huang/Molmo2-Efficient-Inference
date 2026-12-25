"""CPU regression tests. No GPU, model or actual holdout data required."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from molmo2_efficiency.benchmark import report
from molmo2_efficiency.benchmark import _controller as runner
from molmo2_efficiency.benchmark import __main__ as cli


class PolicyTests(unittest.TestCase):
    def fake_run(self, phases, plan=None, smoke_plan=None, committed=False):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            target = out / "combo_40"
            (target / "attempts").mkdir(parents=True)
            if plan:
                report.json_out(target / "graph_plan.json", {"effective_cap": plan})
            if committed:
                (target / "cases").mkdir()
                (target / "cases" / "000.json").write_text("{}")
            calls = []
            def fake_child(argv, check):
                cap = int(argv[argv.index("--cap") + 1])
                attempt = argv[argv.index("--attempt") + 1]
                calls.append(cap)
                phase, mem = phases[len(calls) - 1]
                report.json_out(target / "attempts" / (attempt + ".json"),
                                dict(status="COMPLETE" if phase == "complete" else "FAILED",
                                     phase=phase, memory_error=mem))
                return SimpleNamespace(returncode=0 if phase == "complete" else 1)
            with patch.object(runner.subprocess, "run", fake_child), patch.object(runner.time, "sleep"):
                result = runner.run_config(None, out, "combo_40", smoke_plan)
            return calls, result

    def test_graph_retries(self):
        calls, result = self.fake_run([("graph_capture", True), ("graph_verify", True), ("complete", False)])
        self.assertEqual(calls, [7, 6, 5])
        self.assertIsNone(result)

    def test_FP8_retry_same_cap(self):
        calls, result = self.fake_run([("fp8_setup", True), ("fp8_setup", True)])
        self.assertEqual(calls, [7, 7])
        self.assertIsNotNone(result)

    def test_lock_and_eval_failure(self):
        for phase, mem, pl, committed in [("graph_capture", True, 5, False),
                                           ("warmup", True, None, True),
                                           ("evaluate", True, None, False),
                                           ("graph_verify", False, None, False)]:
            calls, result = self.fake_run([(phase, mem)], plan=pl, committed=committed)
            self.assertEqual(calls, [pl or 7])
            self.assertIsNotNone(result)

    def test_smoke_cap_and_minimum(self):
        calls, result = self.fake_run([("graph_capture", True), ("graph_capture", True)],
                                       smoke_plan={"effective_cap": 2})
        self.assertEqual(calls, [2, 1])
        self.assertIsNotNone(result)

    def test_controller_continues_after_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "trial"
            out.mkdir()
            calls = []
            def run_config(args, path, cfg, smoke_plan):
                calls.append(cfg)
                return {"message": "synthetic memory failure"} if cfg == "combo_40" else None
            args = SimpleNamespace(mode="smoke")
            with patch.multiple(cli, run_config=run_config,
                                load_config_records=lambda *a: ([], [])):
                result = cli.orchestrate(args, out, {})
            self.assertEqual(result, 2)
            self.assertEqual(calls, list(report.CONFIGS))
            progress = report.read_json(out / "progress.json")
            self.assertEqual(progress["configs"]["combo_40"]["status"], "FAILED")
            self.assertEqual(progress["configs"]["combo_10"]["status"], "COMPLETE")
            self.assertTrue(out.with_name(out.name + "_partial_analysis.zip").exists())

    def test_output_claim_allows_formal_sibling_but_protects_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            (parent / "trial_smoke_analysis.zip").touch()
            formal = parent / "trial"
            formal.mkdir()
            cli.claim_output(formal)
            cli.claim_output(formal)
            legacy = parent / "legacy"
            legacy.mkdir()
            (legacy / "settings.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "new Stage 4 run name"):
                cli.claim_output(legacy)


def make_data(out):
    qids = [f"q{i}" for i in range(500)]
    settings = dict(mode="run", history={"qaids": qids, "manifest_sha": "fake"},
                    evaluated_qids=qids, gpu="synthetic", torch="synthetic", cuda="synthetic")
    report.json_out(out / "settings.json", settings)
    for cfg,pct in report.CONFIGS.items():
        area = out / cfg
        for name in ("sessions","cases","attempts"):
            (area / name).mkdir(parents=True)
        key = report.digest([settings,cfg])
        combo = cfg.startswith("combo")
        k = pct
        length = 20 + k
        specs = [{"length":length}] if combo else []
        session = cfg + "_session"
        if combo:
            report.json_out(area / "graph_plan.json", dict(key=key, config=cfg,
                requested_max=7, effective_cap=1, graph_specs=specs))
        report.json_out(area / "sessions" / (session + ".json"),
            dict(config=cfg, session=session, requested_cap=1 if combo else 0,
                 graph_specs=specs, graph_validation=dict(checked=2, lengths=[length],
                   clone_isolation=False) if combo else None,
                 capture=[dict(length=length,setup_ms=10)] if combo else []))
        report.json_out(area / "attempts" / "test.json", dict(status="COMPLETE"))
        for i,qid in enumerate(qids):
            r=dict(qid=qid, iid=f"image_{i//2}", config=cfg, pct=pct, session=session,
                   N=100,K=k,G=k//2,L=k-k//2,P=120,compact_P=length,
                   prefill_kv=length,final_kv=length+1,generated_tokens=2,ids=[1,2],
                   score=.9 if i%4 else 0, prediction="test",
                   prefill_ms=10+pct, ttft_ms=20+pct, e2e_ms=30+pct,tpot_ms=10,
                   prefill_event_ms=8+pct, peak_allocated_mib=10000,peak_reserved_mib=12000,
                   selector_ms=1,compact_ms=1,keep_sha=f"keep_{i}_{k}",compact_prompt_sha=f"prompt_{i}_{k}",
                   actual_path="mlp_fp8+graph" if combo else "bf16_eager")
            report.json_out(area / "cases" / f"{i:03}.json",
                dict(key=key,sha=report.digest(r),data=r))
    return settings


class ReportTests(unittest.TestCase):
    def test_report_4500_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results"
            out.mkdir()
            settings = make_data(out)
            report.export(out)
            summary = report.read_json(out / "summary.json")
            self.assertEqual(summary["evaluations"],4500)
            self.assertEqual(summary["status"],"COMPLETE")
            self.assertEqual(summary["configs"]["combo_40"]["graph_shape_count"],1)
            self.assertFalse(summary["configs"]["combo_40"]["stage8_40_shapes_reproduced"])
            for name in ("accuracy_retention","latency_speedup","accuracy_latency"):
                for ext in ("png","svg"):
                    self.assertGreater((out / f"{name}.{ext}").stat().st_size,100)
            z = report.zip_run(out)
            with zipfile.ZipFile(z) as arc:
                self.assertIsNone(arc.testzip())
            part = report.zip_run(out,partial=True)
            self.assertTrue(part.name.endswith("_partial_analysis.zip"))
            p = out / "combo_40" / "sessions" / "combo_40_session.json"
            doc = report.read_json(p)
            doc["graph_specs"] = [{"length":61}]
            report.json_out(p,doc)
            with self.assertRaises(ValueError):
                report.load_config_records(out,settings,"combo_40")
            doc["graph_specs"] = [{"length":60}]
            report.json_out(p,doc)
            p = out / "combo_40" / "cases" / "000.json"
            doc = report.read_json(p)
            doc["data"]["keep_sha"]="different"
            doc["sha"]=report.digest(doc["data"])
            report.json_out(p,doc)
            with self.assertRaisesRegex(ValueError,"mask or prompt drift"):
                report.load_records(out,settings)


if __name__ == "__main__":
    unittest.main()
