"""Pinned cache ingestion, same-image batch planning and V4B warm start."""

from collections import defaultdict
import json
import random
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from .._integrity import check as ensure
from ..predictor import Predictor4B
from ._io import digest, load, read, sha, tensor_hash
from .losses import J

CACHE_AUDIT_SHA = "93363d387c4ab33e6e91e78965cf494d3e6ce30eb8e6cf77933f97b031a6c32d"
PLAN_SHA = "84e607a841169ef107b010f5e92c1a5d73be1dbfbd1281bc9fc11812ef60f1f0"
V4B_RUN = "3b1bc23a524704cdd3540db954fe3395a0ccab46f523113eda4003ce34065574"
V4B_SHA = "7e51cbf598f6ba30e1d13c5efaf73248176c1cb65b5adda675566e995f920ec2"
FIELDS = ("V", "xy", "view", "seq_index", "boxes", "grid", "pool", "tiling", "crop_ids")
N = 6731


def group(rows):
    by = defaultdict(list)
    ensure(len({r['qid'] for r in rows})==len(rows),'duplicate question_id')
    for i,r in enumerate(rows):
        by[r['iid']].append(i)
    for iid,ids in by.items():
        ensure(len(ids)<=2, f'unexpected >2 QA for image {iid}')
        if len(ids)==2:
            a,b = [rows[i] for i in ids]
            ensure(a['alignment']==b['alignment'] and not torch.equal(a['q_ids'],b['q_ids']),
                   f'unaligned or duplicate questions for {iid}')
    return list(by.values())


def batches(groups, epoch):
    # Keep every real pair intact, distribute pairs evenly over mixed batches.
    rng = random.Random(J['seed']+epoch)
    singles = [g for g in groups if len(g)==1]
    pairs = [g for g in groups if len(g)==2]
    rng.shuffle(singles)
    rng.shuffle(pairs)
    count = (len(singles)+2*len(pairs)+15)//16
    blocks = [[] for _ in range(count)]
    for j,g in enumerate(pairs):
        blocks[j%count].append(g)
    for block in blocks:
        while singles and sum(map(len,block))<16:
            block.append(singles.pop())
    ensure(not singles,'incomplete packing')
    for block in blocks:
        rng.shuffle(block)
        idx, links = [], []
        for g in block:
            if len(g)==2:
                links.append((len(idx),len(idx)+1))
            idx.extend(g)
        yield idx,links


class DevDataset:
    """The frozen Dev case order and same-image groups."""

    def __init__(self, rows):
        self.rows = rows
        self.groups = group(rows)


def stamp(path):
    stat=path.stat()
    return stat.st_size,stat.st_mtime_ns


class FullTrainDataset:
    """Use the exact 4B full-cache question embeddings and original Stage1 features/labels."""
    def __init__(self, rows):
        self.rows = rows
        self.groups = group(rows)
        self.stamps = {}
        self.paths = [Path(r['path']) for r in rows]
        ensure(len(set(self.paths)) == len(rows), 'duplicate source paths')
        for path in self.paths:
            ensure(path.is_file(), 'missing Stage1 feature: '+str(path))

    def fetch(self, ids):
        result = []
        for i in ids:
            r, path = self.rows[i], self.paths[i]
            before = stamp(path)
            first = i not in self.stamps
            ensure(first or self.stamps[i] == before, 'Stage1 file changed: '+str(path))
            d = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
            ident = d['identity']
            ensure(ident['metadata_sha256'] == r['meta'] and ident['question_id'] == r['qid']
                   and ident['image_id'] == r['iid'], 'Stage1 QA identity drift: '+str(path))
            if first:
                hashes = ident['tensor_sha256']
                ensure(digest({k:v for k,v in ident.items() if k!='metadata_sha256'}) == r['meta'],
                       'Stage1 metadata drift: '+str(path))
                ensure(hashes['V'] == r['vhash']
                       and digest({k:hashes[k] for k in FIELDS if k in hashes}) == r['alignment'],
                       'Stage1 alignment drift: '+str(path))
                for k in set(FIELDS).intersection(hashes) | {'V','a','q_ids','xy','view','seq_index','q'}:
                    ensure(tensor_hash(d[k]) == hashes[k], 'Stage1 tensor hash drift: '+str(path)+' '+k)
                ensure(all(torch.equal(d[k],r[k]) for k in ('a','q_ids','xy')),
                       'source 4B labels/IDs/XY differ: '+str(path))
                n, l = len(r['a']), len(r['q_ids'])
                v, q, idx, view = d['V'], r['Q'], d['seq_index'], d['view']
                ensure(n>1 and l>0 and v.shape==(n,2560) and q.shape==(l,2560)
                       and v.dtype in (torch.bfloat16,torch.float32)
                       and q.dtype in (torch.bfloat16,torch.float32)
                       and r['xy'].shape==(n,2) and idx.shape==view.shape==(n,)
                       and bool((idx.diff()>0).all()) and bool(((view==0)|(view==1)).all())
                       and bool((view==0).any()) and bool((view==1).any())
                       and bool((view[1:].long()>=view[:-1].long()).all())
                       and v.isfinite().all() and q.isfinite().all()
                       and r['a'].isfinite().all() and (r['a']>=0).all()
                       and torch.allclose(q.float().mean(0),d['q'],rtol=1e-5,atol=1e-7),
                       'Stage1 feature shape/layout/Question mean drift: '+str(path))
            ensure(stamp(path)==before,'source changed during read')
            self.stamps[i] = before
            result.append(dict(r,V=d['V']))
        return result


def full_plan(groups):
    ensure(len(groups)==4731 and sum(len(g)==2 for g in groups)==2000
           and sum(len(g)==1 for g in groups)==2731, 'expected 2000 paired images, 2731 singles')
    expected = {tuple(sorted(g)) for g in groups if len(g)==2}
    hashes = []
    for ep in range(1,6):
        schedule = list(batches(groups,ep))
        links = [tuple(sorted((ids[i],ids[j]))) for ids,p in schedule for i,j in p]
        ensure(len(schedule)==421 and sorted(i for ids,_ in schedule for i in ids)==list(range(N))
               and all(0<len(ids)<=J['batch'] for ids,_ in schedule)
               and len(links)==2000 and set(links)==expected, 'full epoch coverage')
        hashes.append(digest(schedule))
    return digest(hashes)


def pack(rows, device):
    def pad(key):
        return pad_sequence([r[key] for r in rows],batch_first=True).to(device)
    def valid(key, size):
        lengths = [len(r[key]) for r in rows]
        ensure(min(lengths)>0, 'empty token sequence')
        return torch.arange(size,device=device)[None,:] < torch.tensor(lengths,device=device)[:,None]
    a,q = pad('a'),pad('Q')
    return (pad('V'),q,pad('xy'),valid('Q',q.shape[1])), a, valid('a',a.shape[1])


def fixed_reference() -> dict:
    return read(Path(__file__).with_name("reference.json"))


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def verify_model_assets(model_dir: Path, ref: dict) -> None:
    for name, expected in ref["model_files"].items():
        print(f"Verifying model asset {name}", flush=True)
        ensure(sha(model_dir / name) == expected, f"Model asset differs: {name}")


def verify_dev_tensor(payload: dict, row: dict, h: dict, ref: dict) -> None:
    identity = payload["identity"]
    expected = dict(run=ref["pins"]["dev_version"], index=h["index"], question_id=h["qid"],
                    image_id=h["image"], N=h["N"], manifest=ref["dev_manifest"],
                    source=ref["dev_source"], model=ref["pins"]["model"],
                    case_sha=ref["dev_case_sha"][f"{h['index']:03d}"])
    ensure({k: v for k, v in identity.items()
            if k not in ("metadata_sha256", "tensor_sha256")} == expected, "Dev identity differs")
    ensure(digest({k: v for k, v in identity.items() if k != "metadata_sha256"})
           == row["meta"] == identity["metadata_sha256"], "Dev metadata hash differs")
    n = h["N"]
    specs = dict(V=((n, 2560), torch.bfloat16), q=((2560,), torch.float32),
                 a=((n,), torch.float32), xy=((n, 2), torch.float32), view=((n,), torch.uint8),
                 seq_index=((n,), torch.int64), q_ids=((len(row["Q"]),), torch.int64))
    ensure(set(payload) == {"identity", *specs}, "Dev cache fields differ")
    for name, (shape, dtype) in specs.items():
        val = payload[name]
        ensure(val.shape == shape and val.dtype == dtype and val.isfinite().all()
               and tensor_hash(val) == identity["tensor_sha256"][name],
               f"Dev tensor differs: {name}")
    ensure(all(torch.equal(payload[k], row[k]) for k in ("a", "xy", "q_ids"))
           and tensor_hash(payload["V"]) == row["vhash"]
           and (payload["seq_index"].diff() > 0).all() and payload["view"].max() <= 1
           and payload["xy"].min() >= 0 and payload["xy"].max() <= 1
           and payload["a"].min() >= 0 and payload["a"].sum() > 0
           and torch.allclose(row["Q"].float().mean(0), payload["q"], rtol=1e-5, atol=1e-7),
           "Dev tensor alignment differs")


def load_source(cache: Path, manifest: Path, image_root: Path | None, ref: dict):
    """Read the exact V4B bundle, then bind its archived Dev ordering and images."""
    audit = read(cache / "audit.json")
    features = cache / "features.pt"
    ensure(digest(audit) == CACHE_AUDIT_SHA and audit["status"] == "PASS"
           and audit["pins"] == ref["pins"]
           and sha(features) == audit["features_sha"]
           and sha(cache / "manifest.csv") == audit["manifest_sha"], "Frozen V4B cache differs")
    data = torch.load(features, weights_only=True, map_location="cpu", mmap=True)
    train = FullTrainDataset(data["train"])
    dev = DevDataset(data["dev"])
    ensure(len(train.rows) == N and len(dev.rows) == 200 and len(dev.groups) == 100
           and all(len(g) == 2 for g in dev.groups)
           and digest([r["meta"] for r in dev.rows]) == ref["pins"]["dev_hash"]
           and not {r["iid"].casefold() for r in train.rows} & {r["iid"].casefold() for r in dev.rows},
           "Unexpected split or Train/Dev overlap")
    ensure(all(0 < len(r["Q"]) <= 4096 and len(r["a"]) > 1 and r["a"].sum() > 0
               for r in train.rows + dev.rows), "Invalid question sequence or Teacher labels")
    plan = full_plan(train.groups)
    ensure(plan == PLAN_SHA, "Historical five-epoch batch plan differs")
    ensure(sha(manifest) == ref["dev_manifest"], "Use the original byte-identical dev_200.jsonl")
    rows = jsonl(manifest)
    byid = {r["question_id"]: r for r in rows}
    ensure(len(byid) == len(rows) == 200 and all(r["split"] == "val" for r in rows),
           "Invalid Dev manifest")
    seen, pairs = {}, []
    for cached, h in zip(dev.rows, ref["dev_rows"], strict=True):
        row = byid[h["qid"]]
        iid = row["image_id"]
        ensure(iid == h["image"] == cached["iid"] and h["qid"] == cached["qid"]
               and len(row["answers"]) == 10, "Dev case identity differs")
        path = Path(row["image_path"])
        if image_root is not None:
            path = image_root / path.name
        ensure(path.stem.casefold() == iid.casefold(), "Dev image path differs")
        if path not in seen:
            seen[path] = sha(path)
        ensure(seen[path] == ref["dev_image_sha"][iid], f"Dev image bytes differ: {path}")
        verify_dev_tensor(load(cached["path"]), cached, h, ref)
        pairs.append(({**row, "image_path": str(path)}, h))
    return audit, train, dev, pairs, plan


def warm_start(run_path: Path, device: torch.device, ref: dict):
    """Load original V4B epoch 3 and initialize a trainable main branch."""
    training = read(run_path / "training.json")
    identity = read(run_path / "identity.json")
    path = run_path / "checkpoints" / "best.pt"
    ensure(training["status"] == "COMPLETE" and training["run"] == identity["run"] == V4B_RUN
           and identity["cache"] == CACHE_AUDIT_SHA and identity["config"] == ref["v4b_config"]
           and training["best_sha"] == sha(path) == V4B_SHA, "Original V4B warm start required")
    state = load(path)
    ensure(state["run"] == V4B_RUN and state["epoch"] == training["best_epoch"] == 3,
           "Unexpected V4B checkpoint epoch")
    net = Predictor4B()
    net.load_state_dict(state["model"], strict=True)
    net.aux.requires_grad_(False)
    return net.eval().to(device), dict(path=str(run_path.resolve()), sha=V4B_SHA, epoch=3)
