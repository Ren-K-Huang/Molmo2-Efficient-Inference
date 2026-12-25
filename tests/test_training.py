"""CPU regression tests for the Stage 3 refactor and its frozen math."""

import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch

from molmo2_efficiency._integrity import check as ensure
from molmo2_efficiency.predictor import Predictor4B
from molmo2_efficiency.pruning import k_for
from molmo2_efficiency.textvqa import ANSWER_PROCESSOR, majority_target, textvqa_score
from molmo2_efficiency.training import _evaluation, teacher
from molmo2_efficiency.training._evaluation import evaluate, compare
from molmo2_efficiency.training._io import load, save_pt
from molmo2_efficiency.training.dataset import full_plan
from molmo2_efficiency.training.losses import J, complete_loss, objective, sample
from molmo2_efficiency.training.train import archive, claim_output, fit, fixed_groups, selection


def check_samples():
    rng=np.random.default_rng(77)
    rows=[dict(a=torch.tensor(rng.random(n)),iid=i//2,alignment='a') for i,n in enumerate([725,725,658,784])]
    for b in J['budgets']:
        rows[1]["a"]=torch.tensor(rng.random(725))
        for mode in ['random','perfect','tied','equal_pair']:
            if mode=='equal_pair':rows[1]['a']=rows[0]['a'].clone()
            s=rng.normal(size=(4,784))
            if mode=='perfect':
                for i,r in enumerate(rows):s[i,:len(r['a'])]=r['a'].numpy()
            if mode=='tied':s[:]=0.
            plan=sample(rows,[(0,1)],s,b,55)
            ensure(np.array_equal(plan,sample(rows,[(0,1)],s,b,55)),'repeatability')
            ensure(not np.array_equal(plan,sample(rows,[(0,1)],s,b,56)),'resampling')
            qsets=[]
            for i,row in enumerate(rows):
                a=row['a'].numpy()
                k=k_for(len(a),b)
                t=set(np.argsort(-a,kind='stable')[:k])
                pred=set(np.argsort(-s[i,:len(a)],kind='stable')[:k])
                qa=set()
                for q,x,y,kind in plan[plan[:,0]==i]:
                    ensure(x in t and y not in t and 0<=y<len(a),'bad supervision')
                    if kind==0:ensure(x not in pred and y in pred,'bad hard')
                    if kind==3:qa.add((x,y))
                qsets.append(qa)
            ensure(qsets[0]=={(y,x) for x,y in qsets[1]} and not (qsets[2]|qsets[3]),'wrong flip pairs')
            if mode=='perfect':ensure(not (plan[:,3]==0).any(),'unexpected hard')
            if mode=='equal_pair':ensure(not (plan[:,3]==3).any(),'identical sets')
            if mode=='random':ensure(np.bincount(plan[:,3]).tolist()==[160,80,80,80],'target mix')
    z=torch.zeros(1,100,requires_grad=True)
    x=[dict(a=torch.arange(100,dtype=torch.float32))]
    loss,_=objective(z,x,[],1,1)
    loss.backward()
    ensure(abs(loss.item()-np.log(2))<1e-6 and z.grad[0,-1]<0 and z.grad[0,0]>0,'wrong gradient sign')
    ensure(complete_loss(np.arange(100),np.arange(100),11)<complete_loss(-np.arange(100),np.arange(100),11),'wrong exact loss')
    groups=[[i,i+1] for i in range(0,4000,2)]+[[i] for i in range(4000,6731)]
    full_plan(groups)
    print('PASS paired batches (6731 x 5), 40/20/20/20 draws, hard errors, ties, masking and gradients')


class Tiny:
    def __init__(self):
        self.groups=[[0,1],[2],[3]]
        v=torch.randn(40,2560)
        self.rows=[dict(V=v,Q=torch.randn(3+i,2560),xy=torch.rand(40,2),a=torch.rand(40),
                        iid='p' if i<2 else str(i),alignment='t') for i in range(4)]
        self.rows[1]['xy']=self.rows[0]['xy']
    def fetch(self,idx):return [self.rows[i] for i in idx]


def check_resume(out):
    model=Predictor4B()
    device=torch.device('cpu')
    original={k:v.detach().clone() for k,v in model.state_dict().items()}
    data=Tiny()
    called=[]
    def assess(net,folder,ep,weight):
        called.append(ep)
        if called==[0,1]:raise KeyboardInterrupt()
        return dict(accuracy_11=.72-.01*ep,accuracy_22=.74,accuracy_43=.77,
                    overlap_11=.6,overlap_22=.7,mass_11=.42,mass_22=.6)
    def go():
        return fit(model,data,device,out,'synthetic',assess,data.groups,lambda *args:[])
    try:go()
    except KeyboardInterrupt:pass
    else: raise AssertionError('not interrupted')
    ensure(go()==0 and called==[0,1,1,2],'bad recovery or patience')
    ensure(all(torch.equal(v,original[k]) for k,v in load(out/'checkpoints/best.pt')['model'].items()),'epoch 0 not restored')
    trained=load(out/'checkpoints/epoch_01.pt')['model']
    ensure(torch.equal(original['aux.1.weight'],trained['aux.1.weight']) and
           not torch.equal(original['main.1.weight'],trained['main.1.weight']),'wrong modules trained')
    base=assess(model,None,0,None)
    ensure(selection(0,base)>selection(1,base) and selection(1,dict(base,accuracy_11=.73))>selection(0,base),'tie-breaker')
    print('PASS real V4B parameter update, frozen aux, interrupted evaluation, patience, epoch 0 fallback')


class MockBlock(torch.nn.Module):
    def forward(self,x,**kw):return x


class MockModel(torch.nn.Module):
    device=torch.device('cpu')
    generation_config=NS(eos_token_id=2)
    def __init__(self):
        super().__init__()
        # Simple deterministic mock. Distinct output when the retained scalar sum changes.
        self.model=NS(transformer=NS(blocks=[MockBlock()],
                                      wte=torch.nn.Embedding(5,8)))
        with torch.no_grad():self.model.transformer.wte.weight.zero_()
    def forward(self,position_ids,cache_position,attention_mask,inputs_embeds=None,
                input_ids=None,past_key_values=None,token_type_ids=None,
                use_cache=False,logits_to_keep=1,**kw):
        n=attention_mask.shape[-1]
        k=1 if isinstance(logits_to_keep,int) else len(logits_to_keep)
        logits=torch.zeros(1,k,5)
        if inputs_embeds is not None:
            # Answer embeddings are zero; summing inputs gives consistent prefix J.
            v=float(inputs_embeds[...,0].sum())/100
            logits[...,1]=v
            logits[...,2]=-5.
        else:
            logits[...,2]=10.
        kv=torch.zeros(1,1,n,2)
        return NS(logits=logits,past_key_values=NS(layers=[NS(keys=kv,values=kv)],get_seq_length=lambda:n))


def check_physical(out):
    rt=NS(model=MockModel().eval(),
          processor=NS(tokenizer=NS(decode=lambda ids,**kw:'yes')))
    class FakePred(torch.nn.Module):
        def forward(self,v,q,xy,mask):return dict(s=v[:,:,0])
    n=50
    idx=torch.arange(n)+1
    seq=torch.zeros(1,n+3,dtype=torch.long)
    seq[0,idx]=4
    prompt=dict(input_ids=seq,attention_mask=torch.ones_like(seq),token_type_ids=(seq==4).long())
    x=torch.randn(1,n+3,8)
    fields=dict(V=x[0,idx],xy=torch.rand(n,2),q_ids=torch.tensor([1,2]))
    a=torch.rand(n)
    cache=dict(identity=dict(metadata_sha256='t'),a=a,**fields)
    path=out/'cache.pt'
    save_pt(path,cache)
    data=NS(groups=[[2*i,2*i+1] for i in range(100)],rows=[])
    pairs=[]
    for i in range(200):
        qid=str(i)
        iid=str(i//2)
        data.rows.append(dict(qid=qid,iid=iid,path=path,Q=torch.zeros(2,8),a=a,meta='t'))
        pairs.append((dict(question_id=qid,image_id=iid,answers=['yes'] * 10),dict(qid=qid,image=iid,N=n,index=i)))
    ep=out/'epoch_00'
    ep.mkdir()
    def online(rt,row):return prompt,x,idx,fields
    with patch.object(_evaluation,'online',online):
        stats=evaluate(FakePred(),data,pairs,ep,'mock','weights',lambda:rt,0)
        stats2=evaluate(FakePred(),data,pairs,ep,'mock','weights',lambda:None,0)
        ensure(stats==stats2 and stats['accuracy_11']==1,'cached replay')
    ensure(all(x['delta_pp']==0 for x in compare(out,0)),'bootstrap')
    archive(out)
    with zipfile.ZipFile(out.parent/(out.name+'_analysis.zip')) as z:
        ensure('epoch_00/physical.csv' in z.namelist() and not any(n.endswith('.pt') for n in z.namelist()),'archive')
    print('PASS 600 synthetic physical generations, stored QA replay, position and KV checks, bootstrap and ZIP')


class DifferentiableDecoder(torch.nn.Module):
    """Use a prefix sum of token features to obtain a known Teacher gradient."""

    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(10, 2)
        self.blocks = torch.nn.ModuleList([MockBlock()])
        with torch.no_grad():
            self.embed.weight.zero_()
        self.model = NS(transformer=NS(wte=self.embed, blocks=self.blocks))
        self.seen_rows = None

    def forward(self, inputs_embeds, logits_to_keep, **kw):
        h = self.blocks[0](inputs_embeds)
        sums = h[..., 0].cumsum(1)[:, logits_to_keep]
        values = torch.stack([torch.zeros_like(sums), sums, torch.zeros_like(sums)], -1)
        self.seen_rows = logits_to_keep.tolist()
        return NS(logits=values)


class Stage3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(17)

    def test_fixed_train_probe_groups_are_deterministic(self):
        pairs = [[i, i + 1] for i in range(0, 4000, 2)]
        singles = [[i] for i in range(4000, 6731)]
        dataset = NS(groups=pairs + singles)
        picked = fixed_groups(dataset)
        self.assertEqual(picked, fixed_groups(dataset))
        split = J["fixed_train_probe_pairs"]
        self.assertEqual(len(picked), split + J["fixed_train_probe_singles"])
        self.assertEqual([len(group) for group in picked[:split]], [2] * split)
        self.assertTrue(all(len(group) == 1 for group in picked[split:]))
        self.assertEqual(len(set(map(tuple, picked))), len(picked))

    def test_sampling_and_formal_schedule(self):
        check_samples()

    def test_actual_optimizer_checkpoint_resume_and_aux_frozen(self):
        with tempfile.TemporaryDirectory() as d:
            check_resume(Path(d))

    def test_600_dev_generations_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            check_physical(Path(d))

    def test_historical_outputs_are_protected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            old = root / "original"
            old.mkdir()
            (old / "training.json").write_text('{"historical":true}', encoding="utf8")
            with self.assertRaisesRegex(ValueError, "existing artifacts are protected"):
                claim_output(old)
            self.assertFalse((old / "stage3_run.json").exists())
            new = root / "stage3"
            new.mkdir()
            claim_output(new)
            claim_output(new)

    def test_teacher_label_shift_and_analytic_gradient(self):
        model = DifferentiableDecoder().eval().requires_grad_(False)
        v = torch.tensor([[0.25, 0.5], [0.5, 0.5]])
        e = torch.zeros_like(v)
        x = torch.zeros(1, 5, 2)
        idx = torch.tensor([1, 2])
        x[0, idx] = v
        prompt = dict(input_ids=torch.tensor([[1, 9, 9, 3, 4]]),
                      attention_mask=torch.ones(1, 5, dtype=torch.long),
                      token_type_ids=torch.tensor([[0, 1, 1, 0, 0]]))
        ans = torch.tensor([1, 0])
        meta = dict(visual_positions=[1, 2], question_positions=[3])
        tf, labels, rows = teacher.teacher_forcing(prompt, ans)
        self.assertEqual(tf["input_ids"].tolist(), [[1, 9, 9, 3, 4, 1, 0]])
        self.assertEqual(labels.tolist(), [[-100, -100, -100, -100, -100, 1, 0]])
        self.assertEqual(rows.tolist(), [4, 5])
        with patch.object(teacher, "extract", return_value=(v, e, x, idx)):
            result, audit = teacher.label_prompt(model, prompt, ans, meta, torch.tensor([3]))
        value = torch.tensor(.75)
        prob = value.exp() / (2 + value.exp())
        expected = (1 - 2 * prob).abs() * v[:, 0]
        torch.testing.assert_close(result["a"], expected)
        self.assertEqual(model.seen_rows, audit["logit_rows"])
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_textvqa_majority_and_ten_annotation_scoring(self):
        cases = ["The cat", "cat", "dog", "dog"]
        self.assertEqual(majority_target(cases, ANSWER_PROCESSOR)["target_answer"], "The cat")
        self.assertAlmostEqual(textvqa_score("cat", cases + ["bird"] * 6), 0.6)
        with self.assertRaises(ValueError):
            textvqa_score("cat", cases)
