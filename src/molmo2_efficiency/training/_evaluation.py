"""Rank, mass, question-response metrics and greedy Dev evaluation."""

import random
from collections import defaultdict

import numpy as np
import torch

from .._integrity import check as ensure
from ..pruning import k_for, top
from ..textvqa import textvqa_score
from ._io import atomic_json, avg, csvwrite, digest, load, now, read
from .losses import J, complete_loss
from .teacher import online, compact, decode_for_eval

RATIOS = (43, 22, 11)
RANK_BUDGETS = (43, 22, 11, 5)


def ranks(z):
    _, inv, cnt = np.unique(z, return_inverse=True, return_counts=True)
    return (cnt.cumsum() - (cnt + 1) / 2)[inv]


def metrics(s, a, budgets=RANK_BUDGETS):
    z = np.asarray(s, dtype=np.float64)
    y = np.asarray(a, dtype=np.float64)
    ensure(
        z.shape == y.shape
        and y.ndim == 1
        and np.isfinite(z).all()
        and np.isfinite(y).all()
        and (y >= 0).all()
        and y.sum() > 0,
        "invalid score or teacher",
    )
    p = ranks(z)
    p -= p.mean()
    t = ranks(y)
    t -= t.mean()
    den = np.linalg.norm(p) * np.linalg.norm(t)
    out = dict(spearman=float(p @ t / den) if den else None)
    iz = np.argsort(-z, kind="stable")
    iy = np.argsort(-y, kind="stable")
    for pct in budgets:
        k = k_for(len(z), pct)
        oracle = y[iy[:k]].sum()
        found = y[iz[:k]].sum()
        out[f"overlap_{pct}"] = len(set(iz[:k]) & set(iy[:k])) / k
        out[f"mass_{pct}"] = float(found / y.sum())
        out[f"oracle_mass_{pct}"] = float(oracle / y.sum())
        out[f"relative_mass_{pct}"] = float(found / oracle)
    return out


def top_set(x, k):
    return set(np.argsort(-np.asarray(x), kind="stable")[:k].tolist())


def pair_record(iid, qids, teacher, prediction):
    n = len(teacher[0])
    ensure(
        n > 0
        and all(len(x) == n and np.isfinite(x).all() for x in (*teacher, *prediction)),
        "pair length or nonfinite",
    )
    rec = dict(iid=iid, qid_a=qids[0], qid_b=qids[1], N=n)
    for pct in RANK_BUDGETS:
        k = k_for(n, pct)
        t0, t1 = (top_set(x, k) for x in teacher)
        p0, p1 = (top_set(x, k) for x in prediction)
        t = len(t0 & t1) / k
        p = len(p0 & p1) / k
        # Signed difference of overlap; positive => predictor changes fewer tokens.
        tg = (t0 - t1, t1 - t0)
        pg = (p0 - p1, p1 - p0)
        intersection = sum(len(a & b) for a, b in zip(tg, pg))
        changed_teacher = sum(map(len, tg))
        changed_pred = sum(map(len, pg))
        rec.update(
            {
                f"K_{pct}": k,
                f"teacher_overlap_{pct}": t,
                f"predictor_overlap_{pct}": p,
                f"teacher_change_{pct}": 1 - t,
                f"predictor_change_{pct}": 1 - p,
                f"predictor_minus_teacher_overlap_{pct}": p - t,
                f"abs_overlap_gap_{pct}": abs(p - t),
                f"directional_changed_recall_{pct}": intersection / changed_teacher
                if changed_teacher
                else None,
                f"directional_changed_precision_{pct}": intersection / changed_pred
                if changed_pred
                else None,
                f"matched_teacher_changed_tokens_{pct}": intersection,
                f"teacher_changed_tokens_{pct}": changed_teacher,
                f"predictor_changed_tokens_{pct}": changed_pred,
            }
        )
    return rec


@torch.no_grad()
def physical(rt, model, row, h, cache, qseq):
    m = rt.model
    dev = m.device
    start = now(dev)
    prompt,x,idx,fields = online(rt,row)
    common = 1000*(now(dev)-start)
    n = len(idx)
    ensure(n==h['N'] and all(torch.equal(t.cpu(),cache[k]) for k,t in fields.items()),
           'online features differ from verified Dev cache')
    question = m.model.transformer.wte(fields['q_ids'][None])
    ensure(torch.equal(question[0].cpu(),qseq),'question token sequence drift')
    order = list(RATIOS)
    random.Random(J['seed']+h['index']).shuffle(order)
    records = []
    first = None
    for pct in order:
        k = k_for(n,pct)
        begin = now(dev)
        q = m.model.transformer.wte(fields['q_ids'][None])
        pred = model(fields['V'][None],q,fields['xy'][None],
                     torch.ones(q.shape[:2],device=dev,dtype=torch.bool))['s'][0]
        keep = top(pred,k)
        chosen = now(dev)
        c = compact(prompt,x,idx,keep)
        packed = now(dev)
        gen, kv = decode_for_eval(m,c)
        ensure(len(kv)==len(gen['ids']) and kv[-1]['length']==gen['final_kv']
               and gen['actual_P']==x.size(1)-n+k and len(keep)==k
               and (keep.diff()>0).all(),'physical or KV mismatch')
        if first is None:
            first = pred
        ensure(torch.equal(pred,first),'prediction changed between budgets')
        text = rt.processor.tokenizer.decode(gen['ids'],skip_special_tokens=True)
        acc = float(textvqa_score(text,row['answers']))
        records.append(dict(index=h['index'],qid=row['question_id'],iid=row['image_id'],
                       pct=pct,N=n,K=k,keep=keep.tolist(),prediction=text,score=acc,
                       shared_input_ms=common,selection_ms=1000*(chosen-begin),
                       compact_ms=1000*(packed-chosen),
                       pipeline_ttft_ms=common+1000*(packed-begin)+gen['ttft_ms'],**gen))
    return dict(records=records,scores=first.cpu().tolist())


def verify_case(case, h, cache):
    z = torch.tensor(case['scores'],dtype=torch.float32)
    n = h['N']
    ensure(z.shape==(n,) and z.isfinite().all(),'invalid stored scores')
    rows = case['records']
    ensure(len(rows)==len(RATIOS) and {r['pct'] for r in rows}==set(RATIOS),'budget coverage')
    for r in rows:
        k = k_for(n,r['pct'])
        ensure((r['index'],r['qid'],r['iid'],r['N'],r['K'])==
               (h['index'],h['qid'],h['image'],n,k) and r['keep']==top(z,k).tolist()
               and r['actual_P']==r['original_P']-n+k and len(r['ids'])>0
               and r['final_kv']==r['actual_P']+len(r['ids'])-1 and 0<=r['score']<=1,
               'invalid physical case')
    return metrics(z.numpy(),cache['a'].numpy())


def sensitivity(data,scores,out):
    pairs,qa = [],[]
    for i,j in data.groups:
        rows = [data.rows[k] for k in (i,j)]
        teacher = [r['a'].numpy() for r in rows]
        pred = [scores[i],scores[j]]
        pairs.append(pair_record(rows[0]['iid'],[r['qid'] for r in rows],teacher,pred))
        for k,r in enumerate(rows):
            normal,swap = [metrics(s,teacher[k]) for s in (pred[k],pred[1-k])]
            qa.append(dict(iid=r['iid'],qid=r['qid'],**normal,
                      **{'swap_mass_'+str(b):swap[f'mass_{b}'] for b in RATIOS}))
    csvwrite(out/'dev_pairs.csv',pairs)
    csvwrite(out/'dev_questions.csv',qa)
    summary = {}
    for b in RATIOS:
        def count(key):
            return sum(r[f'{key}_{b}'] for r in pairs)
        hits = count('matched_teacher_changed_tokens')
        t,p = count('teacher_changed_tokens'),count('predictor_changed_tokens')
        summary[str(b)] = dict(teacher_changes=t,predictor_changes=p,directional_matches=hits,
            directional_precision=hits/p if p else None,directional_recall=hits/t if t else None,
            normal_minus_swap_mass=float(np.mean([r[f'mass_{b}']-r[f'swap_mass_{b}'] for r in qa])))
    atomic_json(out/'sensitivity.json',summary)


def probe_row(s,a):
    row=metrics(s,a,budgets=RATIOS)
    for b in J['budgets']:
        row[f'all_pairs_loss_{b}']=complete_loss(s,a,b)
    return row


def evaluate(model,dev,pairs,out,run,weight_sha,get_rt,epoch):
    model.eval()
    folder=out/'generation'
    folder.mkdir(exist_ok=True)
    scores,results,quality={},[],[]
    warm=False
    for i,(row,h) in enumerate(pairs):
        path=folder/f'{i:03d}.json'
        r=dev.rows[i]
        ensure((r['qid'],r['iid'])==(row['question_id'],row['image_id']),'Dev order drift')
        cached=load(r['path'])
        ensure(cached['identity']['metadata_sha256']==r['meta'] and torch.equal(cached['a'],r['a']),'Dev target mismatch')
        if path.exists():
            entry=read(path)
            case=entry['case']
            ensure(entry['digest']==digest(case) and case['run']==run and case['weight']==weight_sha
                   and case['epoch']==epoch,'changed QA checkpoint '+str(path))
        else:
            rt=get_rt()
            if not warm:
                physical(rt,model,row,h,cached,r['Q'])
                warm=True
            case=dict(run=run,weight=weight_sha,epoch=epoch,**physical(rt,model,row,h,cached,r['Q']))
        verify_case(case,h,cached)
        if not path.exists():
            atomic_json(path,dict(digest=digest(case),case=case))
        scores[i]=np.asarray(case['scores'])
        m=probe_row(scores[i],cached['a'].numpy())
        quality.append(m)
        for record in case['records']:
            b=record['pct']
            results.append(dict(**record,mass=m[f'mass_{b}'],oracle_mass=m[f'oracle_mass_{b}'],
                             overlap=m[f'overlap_{b}'],spearman=m['spearman']))
        if (i+1)%20==0: print(f'Epoch {epoch} physical {i+1}/200',flush=True)
    ensure(len(results)==600 and len(scores)==200,'incomplete Dev evaluation')
    sensitivity(dev,scores,out)
    csvwrite(out/'physical.csv',results)
    summary=[]
    for b in RATIOS:
        rows=[r for r in results if r['pct']==b]
        z=dict(pct=b,accuracy=float(np.mean([r['score'] for r in rows])))
        for field in ['mass','oracle_mass','overlap','K']:
            z[field]=float(np.mean([r[field] for r in rows]))
        for field in ['selection_ms','compact_ms','ttft_ms','pipeline_ttft_ms','decode_total_ms']:
            z[field+'_p50'],z[field+'_p95']=np.percentile([r[field] for r in rows],[50,95]).tolist()
        summary.append(z)
    csvwrite(out/'summary.csv',summary)
    dev_stats=avg(quality)
    dev_stats.update({f"accuracy_{r['pct']}":r['accuracy'] for r in summary})
    return dev_stats


def compare(out,ep):
    import csv
    def load_scores(e):
        with (out/f'epoch_{e:02d}'/'physical.csv').open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        data={(r['iid'],r['qid'],int(r['pct'])):float(r['score']) for r in rows}
        ensure(len(data)==len(rows)==600,'comparison coverage')
        return data
    before=load_scores(0)
    after=load_scores(ep)
    ensure(before.keys()==after.keys(),'unpaired QA')
    report=[]
    for tag,bs in [('11',[11]),('22',[22]),('43',[43]),('mean_11_22',[11,22])]:
        by=defaultdict(list)
        for key,v in before.items():
            if key[2] in bs:by[key[0]].append(after[key]-v)
        ensure(len(by)==100 and all(len(x)==2*len(bs) for x in by.values()),'image clusters')
        delta=np.array([np.mean(v) for v in by.values()])
        sims=np.random.default_rng(J['seed']).choice(delta,(10000,100)).mean(1)
        lo,hi=np.quantile(sims,[.025,.975])
        report.append(dict(epoch=ep,budget=tag,delta_pp=float(delta.mean()*100),
            low_pp=float(lo*100),high_pp=float(hi*100),images_up=int((delta>1e-8).sum()),
            images_down=int((delta< -1e-8).sum())))
    return report
