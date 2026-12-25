"""Shared-pool CUDA Graphs and per-request KV isolation for MLP FP8 prefill."""

from types import SimpleNamespace
import time

import torch

from ._integrity import check
from .generation import prefill, verify_cache
from .fp8 import FP8Backend, MemoryBudget, memory, release_cache, sync


class GraphBackend(FP8Backend):
    """Exact lengths, selected and verified with development requests only."""

    mode = "mlp_fp8+graph"

    def __init__(self, model, free_gib):
        self.graphs = {}
        self.graph_log = []
        self.pool = None
        self.graph_stream = None
        self.capture_rows = []
        self.safe_count = 0
        self.capture_attempted = 0
        self.capture_stop = None
        super().__init__(model, free_gib)


    @staticmethod
    def graph_key(c):
        return int(c["x"].shape[1])


    def run(self, c):
        n = self.graph_key(c)
        if n not in self.graphs:
            return self.raw(c), "mlp_fp8:uncaptured"
        static, graph, captured = self.graphs[n]
        for key in ("x", "pos", "mask", "types", "ids"):
            check(static[key].shape == c[key].shape and static[key].dtype == c[key].dtype, "graph input layout")
            static[key].copy_(c[key])
        graph.replay()
        # Avoid mutating the graph-owned DynamicCache during decode.
        from transformers.cache_utils import DynamicCache
        cache = DynamicCache()
        for i, layer in enumerate(captured.past_key_values.layers):
            cache.update(layer.keys.clone(), layer.values.clone(), i)
        return SimpleNamespace(logits=captured.logits.clone(), past_key_values=cache), self.mode


    @torch.inference_mode()
    def check_graph(self, c):
        """Exact same-input replay check against uncaptured backend, not BF16 quantization error."""
        expected=self.raw(c)
        got,path=self.run(c)
        check(path==self.mode,"expected captured path")
        verify_cache(expected,c["x"].shape[1])
        verify_cache(got,c["x"].shape[1])
        check(torch.allclose(expected.logits,got.logits,rtol=1e-3,atol=2e-3)
              and torch.equal(expected.logits.argmax(-1),got.logits.argmax(-1)),
              "graph logits/first ID mismatch")
        for a,b in zip(expected.past_key_values.layers,got.past_key_values.layers,strict=True):
            check(torch.allclose(a.keys,b.keys,rtol=1e-3,atol=2e-3)
                  and torch.allclose(a.values,b.values,rtol=1e-3,atol=2e-3),
                  "graph replay KV mismatch")


    @torch.inference_mode()
    def capture_one(self,c):
        """All graphs use a single side stream and shared private pool. Independent graphs,
        never concurrent; static outputs may alias after subsequent replays.
        """
        dev=self.m.device
        n=self.graph_key(c)
        check(n not in self.graphs,"duplicate graph shape")
        static={k:v.clone() if torch.is_tensor(v) else v for k,v in c.items()}
        if self.graph_stream is None:
            self.graph_stream=torch.cuda.Stream(device=dev)
            self.pool=torch.cuda.graph_pool_handle()
        s=self.graph_stream
        s.wait_stream(torch.cuda.current_stream(dev))
        self.active=True
        try:
            with torch.cuda.stream(s):
                for _ in range(2):
                    warm=prefill(self.m,static)
                    del warm
                s.synchronize()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=s,pool=self.pool):
                    captured=prefill(self.m,static)
            torch.cuda.current_stream(dev).wait_stream(s)
            sync(dev)
            self.graphs[n]=(static,graph,captured)
            verify_cache(captured,n)
            self.graph_log.append(n)
        finally:
            self.active=False


    @torch.inference_mode()
    def setup_shared(self,builder,dev_rows,specs,pct,strict=False):
        """Capture Dev-selected exact lengths before held-out evaluation.
        Early stop is allowed only while selecting a configuration on Dev.
        Final rebuild must reproduce all locked lengths or fail before any Holdout.
        """
        dev=self.m.device
        for spec in specs:
            release_cache(dev)
            before=memory(dev)
            # Leave reserve for ordinary forward/clone/decode, not just capture.
            if before["free_gib"] < self.free_gib+0.25:
                self.capture_stop=f"headroom before shape {spec['length']}"
                if strict or len(self.graphs)<2:
                    raise MemoryBudget(self.capture_stop)
                break
            self.capture_attempted+=1
            t=time.perf_counter()
            c,info=builder.prepare(dev_rows[spec["qid"]],[pct])[pct]
            check(self.graph_key(c)==spec["length"],"Dev compaction length changed")
            self.capture_one(c)
            del c,info
            release_cache(dev)
            after=memory(dev)
            self.capture_rows.append(dict(length=spec["length"],qid=spec["qid"],
                                           setup_ms=(time.perf_counter()-t)*1000,
                                           before=before,after=after))
            if after["free_gib"] < self.free_gib:
                # Shared pool may retain allocations even if dropping last graph.
                # Do not continue in this process; controller retries smaller prefix.
                raise MemoryBudget(f"after shape {spec['length']}: free={after['free_gib']:.2f} GiB")
            self.safe_count=len(self.graphs)
        check(len(self.graphs)>=min(2,len(specs)),"too few captured shapes")
        if strict:
            check(set(self.graphs)=={s["length"] for s in specs},"locked graph capture not reproduced")
        self.memory_log.append({"phase":"after_capture",**memory(dev)})


    @torch.inference_mode()
    def verify_cross_shape(self,builder,dev_rows,specs,pct):
        """Two sweeps in different shape order against raw backend, plus clone persistence.
        Check full 36-layer KV and logits for each requested real input.
        """
        if not self.graphs:
            return {"checked":0,"clone_isolation":False}
        kept=[s for s in specs if s["length"] in self.graphs]
        check(len(kept)==len(self.graphs),"missing capture spec")
        checked=0
        # Check non-monotonic order on alternate questions of the same exact length.
        sequences=[kept,list(reversed(kept))]
        for i,seq in enumerate(sequences):
            for spec in seq:
                q=spec["qid"] if i==0 else spec["alternate_qid"]
                c,_=builder.prepare(dev_rows[q],[pct])[pct]
                check(self.graph_key(c)==spec["length"],"alternate input length changed")
                self.check_graph(c)
                checked+=1
                del c
        # Independently verify that out-of-pool copied KV from graph A is unchanged
        # after replaying graph B, then A again. Sample slices across every layer;
        # check_graph above validates entire tensors for each shape and input.
        isolated=False
        if len(kept)>=2:
            ca,_=builder.prepare(dev_rows[kept[0]["qid"]],[pct])[pct]
            cb,_=builder.prepare(dev_rows[kept[-1]["qid"]],[pct])[pct]
            original,path=self.run(ca)
            check(path==self.mode,"graph A unexpectedly fell back")
            sample=lambda out:[z[:, :, -1:, :].clone() for l in out.past_key_values.layers
                               for z in (l.keys,l.values)]
            snap=sample(original)
            logits=original.logits.clone()
            other,path=self.run(cb)
            check(path==self.mode,"graph B unexpectedly fell back")
            del other
            replay,path=self.run(ca)
            check(path==self.mode,"graph A unexpectedly fell back")
            del replay
            sync(self.m.device)
            check(torch.equal(logits,original.logits) and
                  all(torch.equal(a,b) for a,b in zip(snap,sample(original),strict=True)),
                  "shared-pool output/KV overwritten")
            isolated=True
            del ca,cb,original,snap,logits
        release_cache(self.m.device)
        return dict(checked=checked,clone_isolation=isolated,
                    lengths=[s["length"] for s in kept],
                    alternate_distinct=sum(s["qid"]!=s["alternate_qid"] for s in kept))


    def close(self):
        # Avoid replaying after references are cleared. A failed capture terminates worker.
        self.graphs.clear()
        super().close()
        self.pool=None
        self.graph_stream=None
