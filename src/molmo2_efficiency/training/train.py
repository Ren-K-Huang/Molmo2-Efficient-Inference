"""Train the original V4J objective and select by Dev_200 physical accuracy."""

import copy
import os
import random
import traceback
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .._integrity import check as ensure
from ..model_adapter import load_model
from ._io import atomic_json, avg, csvwrite, digest, load, memory, now, output_lock, read, reset, save_pt, sha
from ._evaluation import compare, evaluate, probe_row
from .dataset import batches, fixed_reference, load_source, pack, verify_model_assets, warm_start
from .losses import J
from .losses import objective


def optimizer(model):
    model.aux.requires_grad_(False)
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                             lr=J['lr'],weight_decay=J['weight_decay'])


def train_one(model,opt,data,groups,ep,device):
    begin=now(device)
    reset(device)
    model.train()
    draws=np.zeros((2,4),dtype=np.int64)
    n=links=0
    costs=[]
    for step,(ids,pairs) in enumerate(batches(groups,ep),1):
        rows=data.fetch(ids)
        inputs,_,_=pack(rows,device)
        opt.zero_grad(set_to_none=True)
        s=model(*inputs)['s']
        loss,counts=objective(s,rows,pairs,ep,step)
        loss.backward()
        norms=[]
        for mod in (model.vision,model.question,model.main):
            norms.append(torch.nn.utils.clip_grad_norm_(mod.parameters(),float('inf'),error_if_nonfinite=True))
        ensure(all(p.grad is None for p in model.aux.parameters()),'auxiliary gradient')
        opt.step()
        draws+=counts
        costs.append(torch.stack([loss.detach(),*norms]).cpu().tolist()+[len(rows)])
        n+=len(rows)
        links+=len(pairs)
        if step%100==0: print(f'Epoch {ep} step {step} loss {costs[-1][0]:.5f}',flush=True)
    ar=np.array(costs)
    ensure(n==sum(map(len,groups)) and links==sum(len(g)==2 for g in groups)
           and np.isfinite(ar).all() and (ar[:,1:4].max(0)>0).all()
           and (draws.sum(1)==n*100).all(),'training coverage or gradients')
    rec=dict(steps=step,qa=n,paired_images=links,sampled_loss=float(np.average(ar[:,0],weights=ar[:,-1])),
             seconds=now(device)-begin,**memory(device))
    for j,name in enumerate(['vision','question','main'],1):rec['grad_'+name]=float(ar[:,j].mean())
    for b,counts in zip(J['budgets'],draws):
        for kind,count in zip(['hard','boundary','random','question'],counts):
            rec[f'{kind}_{b}']=int(count)
    return rec


def fixed_groups(train):
    rng=random.Random(J['seed'])
    return (rng.sample([x for x in train.groups if len(x)==2],J['fixed_train_probe_pairs'])+
            rng.sample([x for x in train.groups if len(x)==1],J['fixed_train_probe_singles']))


@torch.no_grad()
def probe(model,train,groups,device):
    model.eval()
    flat=[i for g in groups for i in g]
    all_rows=[]
    for start in range(0,len(flat),16):
        rows=train.fetch(flat[start:start+16])
        inputs,_,_=pack(rows,device)
        s=model(*inputs)['s'].cpu().numpy()
        for j,r in enumerate(rows):
            all_rows.append(probe_row(s[j,:len(r['a'])],r['a'].numpy()))
    return dict(qa=len(flat),**avg(all_rows))


def selection(epoch,stats):
    def mean(field):
        return round(sum(stats[f'{field}_{b}'] for b in J['budgets'])/2,12)
    return (mean('accuracy'),int(epoch==0),mean('overlap'),mean('mass'),-epoch)


def table(history):
    records=[]
    for x in history:
        row=dict(epoch=x['epoch'],primary=x['key'][0],best_epoch=x['best_epoch'])
        for section in ['dev','train_probe','training']:
            row.update({section+'_'+k:v for k,v in x[section].items()})
        records.append(row)
    keys=dict.fromkeys(k for row in records for k in row)
    return [{**keys,**row} for row in records]


def fit(model,train,device,out,run,assess,probe_groups,compare_fn=compare):
    # Save optimizer and model BEFORE evaluating each epoch. Each QA also commits independently.
    opt=optimizer(model)
    ck=out/'checkpoints'
    ck.mkdir(exist_ok=True)
    history=[]
    diffs=[]
    best_key=None
    best_ep=0
    last_improvement=0
    parent=None
    for ep in range(J['epochs']+1):
        directory=out/f'epoch_{ep:02d}'
        directory.mkdir(exist_ok=True)
        f=ck/f'epoch_{ep:02d}.pt'
        receipt=directory/'receipt.json'
        finished=directory/'complete.json'
        if not f.exists():
            ensure(not receipt.exists() and not finished.exists(),'missing saved weights')
            stats=train_one(model,opt,train,train.groups,ep,device) if ep else {}
            save_pt(f,dict(run=run,epoch=ep,parent=parent,model=model.state_dict(),
                           optimizer=opt.state_dict(),training=stats))
        weight=sha(f)
        stamp=dict(run=run,epoch=ep,parent=parent,weight=weight)
        if receipt.exists():ensure(read(receipt)==stamp,'checkpoint hash mismatch')
        state=load(f)
        ensure(all(state[k]==stamp[k] for k in ['run','epoch','parent']),'checkpoint identity')
        model.load_state_dict(state['model'],strict=True)
        opt.load_state_dict(state['optimizer'])
        stats=state['training']
        del state
        if not receipt.exists():atomic_json(receipt,stamp)
        if finished.exists():
            saved=read(finished)
            result=saved['result']
            ensure(saved['stamp']==stamp and digest(result)==saved['sha'],'invalid epoch record')
            for name,value in result['files'].items():
                ensure(sha(directory/name)==value,'invalid report '+name)
        else:
            print(f'Epoch {ep}: fixed training probe and Dev physical evaluation',flush=True)
            model.eval()
            probe_stats=probe(model,train,probe_groups,device)
            dev_stats=assess(model,directory,ep,weight)
            files={x.name:sha(x) for x in directory.glob('*') if x.is_file() and x.name!='receipt.json'
                   and x.suffix in ['.json','.csv']}
            result=dict(train_probe=probe_stats,dev=dev_stats,files=files)
            atomic_json(finished,dict(stamp=stamp,result=result,sha=digest(result)))
        key=selection(ep,result['dev'])
        if best_key is None or key[0]>best_key[0]:last_improvement=ep
        if best_key is None or key>best_key:
            best_ep,best_key=ep,key
        record=dict(epoch=ep,key=list(key),best_epoch=best_ep,training=stats,**result)
        history.append(record)
        csvwrite(out/'epochs.csv',table(history))
        diffs.extend(compare_fn(out,ep))
        if diffs: csvwrite(out/'comparison.csv',diffs)
        print(f"Epoch {ep} Acc11={result['dev']['accuracy_11']:.2%} Acc22={result['dev']['accuracy_22']:.2%} "
              f"Acc43={result['dev']['accuracy_43']:.2%} mean={key[0]:.2%} best={best_ep}",flush=True)
        atomic_json(out/'progress.json',dict(completed_epoch=ep,best_epoch=best_ep,primary=best_key[0]))
        parent=weight
        if ep-last_improvement>=J['patience']:break
    chosen=ck/f'epoch_{best_ep:02d}.pt'
    ensure(sha(chosen)==read(out/f'epoch_{best_ep:02d}'/'receipt.json')['weight'],'best weights changed')
    st=load(chosen)
    model.load_state_dict(st['model'],strict=True)
    save_pt(ck/'best.pt',dict(epoch=best_ep,run=run,model=model.state_dict()))
    atomic_json(out/'training.json',dict(status='COMPLETE',run=run,best_epoch=best_ep,
                epochs=len(history)-1,best_sha=sha(ck/'best.pt'),epoch0=history[0]['dev'],
                best=history[best_ep]['dev'],best_mean=best_key[0],gain_pp=100*(best_key[0]-history[0]['key'][0]),
                holdout_read=0,selected_by='Dev only; intervals descriptive after selection'))
    print('Best checkpoint:',ck/'best.pt',flush=True)
    return best_ep


def archive(out):
    target=out.parent/(out.name+'_analysis.zip')
    tmp=target.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for pattern in ('*.json','*.csv','epoch_??/*.json','epoch_??/*.csv'):
            for path in sorted(out.glob(pattern)):
                if path.is_file() and path.resolve().is_relative_to(out.resolve()):
                    z.write(path,path.relative_to(out).as_posix())
    with zipfile.ZipFile(tmp) as z:
        ensure(z.testzip() is None,'bad archive')
    os.replace(tmp,target)
    print('Analysis ZIP:',target,flush=True)


def environment(device_index: int, ref: dict):
    """Select the historically qualified CUDA and Transformers stack."""
    import transformers

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    ensure(torch.cuda.is_available(), "CUDA is required for a real Stage 3 run")
    ensure(str(torch.__version__) == ref["torch"] and transformers.__version__ == ref["transformers"],
           f"Expected Torch {ref['torch']} and Transformers {ref['transformers']}")
    device = torch.device("cuda", device_index)
    torch.cuda.set_device(device)
    ensure(torch.cuda.is_bf16_supported(), "CUDA BF16 support is required")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(J["seed"])
    return device


def source_hash() -> str:
    package = Path(__file__).resolve().parent.parent
    return digest({p.relative_to(package).as_posix(): sha(p)
                   for p in sorted(package.rglob("*"))
                   if p.is_file() and p.suffix in (".py", ".json")})


def run(args, out: Path, smoke_only: bool) -> None:
    ref = fixed_reference()
    device = environment(args.device, ref)
    print("Checking original training cache, Dev_200 and V4B warm start", flush=True)
    audit, data, dev, pairs, plan = load_source(args.cache, args.dev_manifest, args.image_root, ref)
    model, ck = warm_start(args.v4b_run, device, ref)
    probe_groups = fixed_groups(data)
    identity = dict(code=source_hash(), cache=digest(audit), checkpoint=ck, config=J,
                    torch=str(torch.__version__), transformers=ref["transformers"],
                    device=torch.cuda.get_device_name(device), plan=plan, train_probe=digest(probe_groups),
                    model=digest(ref["model_files"]), train=6731, dev=200, holdout_read=0,
                    teacher="cached GxA Top-k only", schema="molmo2-stage3-v4j-1")
    key = digest(identity)
    identity["run"] = key
    ip = out / "identity.json"
    if ip.exists():
        ensure(read(ip) == identity, "Run identity changed. Use a new output directory.")
    else:
        ensure(not (out / "checkpoints").exists(), "Existing weights lack a matching run identity")
        atomic_json(ip, identity)
    atomic_json(out / "train_probe.json", probe_groups)
    smoke = out / "smoke.json"
    if smoke.exists():
        proof = read(smoke)
        ensure(proof["run"] == key and proof["status"] == "PASS", "Smoke identity differs")
    else:
        test = copy.deepcopy(model)
        groups = probe_groups[:16] + probe_groups[
            J["fixed_train_probe_pairs"]:J["fixed_train_probe_pairs"] + 32
        ]
        before = {name: p.detach().clone() for name, p in test.named_parameters()}
        stats = train_one(test, optimizer(test), data, groups, 1, device)
        for module in ("vision", "question", "main", "aux"):
            changed = any(not torch.equal(before[name], param)
                          for name, param in test.named_parameters() if name.startswith(module + "."))
            ensure(changed == (module != "aux"), "Unexpected smoke parameter update: " + module)
        del test, before
        torch.cuda.empty_cache()
        atomic_json(smoke, dict(run=key, status="PASS", discarded=True, stats=stats))
    print("64-QA smoke check passed. The smoke weights were discarded.", flush=True)
    if smoke_only:
        return
    verify_model_assets(args.model_dir, ref)
    runtime = None

    def get_runtime():
        nonlocal runtime
        if runtime is None:
            backbone, processor = load_model(args.model_dir, args.device)
            runtime = SimpleNamespace(model=backbone, processor=processor)
        return runtime

    def assess(net, folder, ep, weight):
        stats = evaluate(net, dev, pairs, folder, key, weight, get_runtime, ep)
        if ep == 0:
            expected = {11: .7115, 22: .7415, 43: .7765}
            delta = {str(b): round(100 * (stats[f"accuracy_{b}"] - v), 6) for b, v in expected.items()}
            atomic_json(folder / "baseline_replay.json", dict(delta_pp=delta, exact=not any(delta.values())))
            if any(delta.values()):
                print("WARNING: Epoch 0 differs from historical V4B (pp):", delta, flush=True)
        return stats

    fit(model, data, device, out, key, assess, probe_groups)


def claim_output(out: Path) -> None:
    marker = out / "stage3_run.json"
    archive_path = out.parent / (out.name + "_analysis.zip")
    if marker.is_file():
        ensure(read(marker) == {"schema": "molmo2-stage3-v4j-1"}, "Unexpected run marker")
    else:
        ensure(not archive_path.exists() and all(p.name == "stage3.lock" for p in out.iterdir()),
               "Choose an empty Stage 3 output directory; existing artifacts are protected")
        atomic_json(marker, {"schema": "molmo2-stage3-v4j-1"})


def execute(args, smoke_only: bool = False) -> None:
    out = args.out.resolve()
    inputs = (args.cache, args.v4b_run, args.model_dir)
    ensure(all(not out.is_relative_to(p.resolve()) for p in inputs),
           "Choose a new output directory outside the source assets")
    out.mkdir(parents=True, exist_ok=True)
    with output_lock(out):
        claim_output(out)
        try:
            run(args, out, smoke_only)
        except (Exception, KeyboardInterrupt):
            atomic_json(out / "error.json", dict(traceback=traceback.format_exc()))
            archive(out)
            raise
        else:
            (out / "error.json").unlink(missing_ok=True)
            archive(out)
