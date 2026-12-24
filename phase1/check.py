"""Run from a versioned checkout with PYTHONPATH pointing at that checkout."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets, transforms
import only_train_once
from only_train_once.optimizer.selection import select

root = Path(os.environ["OTO_ROOT"])
out = Path(os.environ["RUN_DIR"])
assert Path(only_train_once.__file__).resolve().parents[1] == Path(__file__).resolve().parents[1]
base = root / "test/Ablation/resnet110_cifar100"
sys.path.append(str(base))
from model.model import resnet110


def selection_checks():
    group = dict(global_start_idx=0, num_groups=5)
    plan = select([.8,.4,.7,.1,.9], [group], [4], 1, 1)
    assert plan.selected == [3]
    assert select([1]*5,[group],[0],2,1).selected == [1,2]
    assert select([1]*5,[group],[],9,1).selected == [0,1,2,3]
    rng = np.random.default_rng(42)
    for _ in range(1000):
        sizes = rng.integers(1, 20, size=4)
        groups = [dict(global_start_idx=int(sum(sizes[:j])), num_groups=int(n))
                  for j,n in enumerate(sizes)]
        n = int(sum(sizes))
        scores = rng.integers(0, 8, size=n)
        used = np.flatnonzero(rng.random(n)<.3).tolist()
        k = int(rng.integers(n+5))
        d = int(rng.choice([1,2,4,8]))
        p = select(scores, groups, used, k, d)
        free = sorted(set(range(n))-set(used), key=lambda i:(scores[i],i))
        assert p.raw == free[:k]
        if d==1:
            owner = np.repeat(np.arange(len(groups)),sizes)
            slots = np.bincount(owner[free],minlength=len(groups))
            chosen = []
            for i in free:
                if len(chosen)==k:
                    break
                if slots[owner[i]]>1:
                    slots[owner[i]]-=1
                    chosen.append(i)
            assert p.selected==chosen
            assert len(chosen)==min(k,sum(max(0,len(set(range(g['global_start_idx'],
                    g['global_start_idx']+g['num_groups']))-set(used))-1) for g in groups))
            continue
        expected = []
        for g in groups:
            start = g['global_start_idx']
            pool = [i for i in free if start<=i<start+g['num_groups']]
            chosen = [i for i in pool if i in free[:k]]
            while chosen and (len(pool)==len(chosen) or (len(pool)-len(chosen))%d):
                chosen.pop()
            assert sorted(i-start for i in chosen)==p.local.get(id(g),[])
            expected.extend(chosen)
        assert p.selected == [i for i in free if i in expected]
    print("selection: 1003 cases passed", flush=True)


def boundary_check():
    """Exercise an actual decision change and a rejected stale commit."""
    from only_train_once.optimizer.hesso import HESSO
    from only_train_once.optimizer.alpha_scheduler import LossGuidedAlphaScheduler
    from only_train_once.transform import TensorTransform

    class Fixture(HESSO):
        def compute_grad_variant(self):
            pass

        def compute_importance_scores(self):
            self._reaggregate_overall_from_alpha(self.alpha_scheduler.alpha)

    class Linear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([2., 1., 3.]))

        def forward(self, x):
            return x @ self.w

    model = Linear()
    b = Fixture.__new__(Fixture)
    b._alpha_keys = list("ABCDE")
    b.importance_score_criteria = dict.fromkeys(b._alpha_keys, .2)
    b.device = "cpu"
    b.num_steps = b.curr_pruning_period = b.start_pruning_step = 0
    b.pruning_periods = b.group_divisible = b.target_num_redundant_groups = 1
    b.active_num_redundant_groups = [1]
    b.pruned_group_idxes = []
    scores = torch.tensor([[.1,.3,.9],[.3,.1,.9]]+[[.2,.2,.9]]*3)
    group = dict(global_start_idx=0,num_groups=3,params=[model.w],p_names=['w'],
                 p_transform=[TensorTransform.BASIC],is_prunable=True,is_auxiliary=False,
                 auxiliary_ngs=[],pruned_idxes=[],active_redundant_idxes=[],
                 importance_scores={},_raw_scores=dict(zip(b._alpha_keys,scores)))
    b.param_groups = [group]
    sch = LossGuidedAlphaScheduler(b._alpha_keys,device="cpu",
                                  cfg=dict(diagnostic_dir=str(out/"boundary"),eval_drop_ratio=0.))
    b.alpha_scheduler = sch
    sch.attach_backend(b)
    before = b.selection_plan(sch.alpha)
    sch.update(model,torch.nn.MSELoss(),torch.ones(1,3),torch.tensor([6.]))
    after = b.selection_plan(sch.alpha)
    assert before.selected == [0] and after.selected == [1]
    b.num_steps += 1
    saved = b.global_scores
    b.global_scores = [torch.tensor([0.,1.,2.])]
    try:
        b.identify_redundant_groups()
    except RuntimeError as exc:
        assert 'plans differ' in str(exc)
    else:
        raise AssertionError("Stale decision accepted")
    assert not b.pruned_group_idxes and not group['active_redundant_idxes']
    b.global_scores = saved
    b.identify_redundant_groups()
    assert b.pruned_group_idxes == group['active_redundant_idxes'] == [1]
    return dict(before=before.selected,after=after.selected,committed=b.pruned_group_idxes,
                stale_rejected=True)


def verify_state(model, scheduler, batches, loss):
    backend = scheduler.backend
    plans = []
    for sign in [1,-1]:
        a = scheduler.alpha.clone()
        a[0] += sign*.03
        plans.append(backend.selection_plan(a))
    original = {k:v.clone() for k,v in model.state_dict().items()}
    modes = [m.training for m in model.modules()]
    rng = torch.get_rng_state()
    def check():
        assert all(torch.equal(v,original[k]) for k,v in model.state_dict().items())
        assert modes == [m.training for m in model.modules()]
        assert torch.equal(rng,torch.get_rng_state())
    def evaluate(p):
        values = scheduler._evaluate(model,loss,batches,p,.7)
        check()
        return values
    fwd = [evaluate(p) for p in plans]
    rev = [evaluate(p) for p in reversed(plans)]
    assert all(torch.equal(a,b) for a,b in zip(fwd,reversed(rev)))
    def fail(*args):
        torch.rand(1)
        raise RuntimeError('injected')
    try:
        scheduler._evaluate(model,fail,batches,plans[0],0.)
    except RuntimeError as exc:
        assert str(exc)=='injected'
    else:
        raise AssertionError('injected error swallowed')
    check()


def run(rho, div, model_state, x, y, stress=False):
    torch.manual_seed(42)
    dest = out / (('stress_' if stress else '') + 'rho_%s_div_%d' % (rho, div))
    dest.mkdir()
    model = resnet110(num_classes=100)
    model.load_state_dict(model_state,strict=True)
    oto = only_train_once.OTO(model=model, dummy_input=x[:1])
    cfg = dict(eps=.19 if stress else .03, diagnostic_dir=str(dest), eval_drop_ratio=rho, min_gap_std=1e8,
               warmup_updates=0, eval_batch_limit=2, eval_batch_grow_every=1)
    opt = oto.hesso(variant='sgd',lr=.01,first_momentum=.9,second_momentum=0.,
                    dampening=0.,weight_decay=1e-4,target_group_sparsity=.5,
                    start_pruning_step=0,pruning_periods=4,pruning_steps=12,
                    group_divisible=div,device='cpu',alpha_scheduler_cfg=cfg)
    opt.active_num_redundant_groups=[128,96,0,80] if stress else [22,16,0,10]
    opt.target_num_redundant_groups=sum(opt.active_num_redundant_groups)
    sch=opt.alpha_scheduler
    loss=torch.nn.CrossEntropyLoss()
    model.train()
    batches=[(x[4:6],y[4:6]),(x[6:8],y[6:8])]
    for i in range(12):
        opt.zero_grad()
        loss(model(x[:4]),y[:4]).backward()
        if opt.will_enter_new_period_on_next_step():
            model.bn1.eval()
            snapshot={k:v.clone() for k,v in model.state_dict().items()}
            sch.update(model,loss,batches,None)
            assert model.training and not model.bn1.training
            assert all(torch.equal(v,snapshot[k]) for k,v in model.state_dict().items())
            if i==0:
                verify_state(model,sch,batches,loss)
            model.train()
        opt.step()
        actual=[]
        for group in opt.param_groups:
            if group['is_prunable'] and not group['is_auxiliary']:
                actual.extend(group['global_start_idx']+j for j in
                              group['pruned_idxes']+group['active_redundant_idxes'])
        assert sorted(actual)==sorted(opt.pruned_group_idxes)
    records=[json.loads(line) for line in (dest/'zo.jsonl').read_text().splitlines()]
    def rows(kind):
        return [r for r in records if r['event']==kind]
    assert len(rows('commit'))==4 and all(r['match'] for r in rows('commit'))
    assert len(rows('candidate'))==30 and len(rows('update'))==3
    assert not any(r['period']==2 for r in rows('candidate'))
    # Rebuild all candidate decisions independently from the saved score matrices.
    layout=rows('config')[0]['layers']
    for r in rows('candidate'):
        with np.load(dest / 'scores' / f"step_{r['step']:08d}.npz") as snap:
            # Replay with the exact normalized FP32 coefficients used on device.
            a=np.asarray(r['weights'],dtype=np.float32)
            assert np.allclose(a,r['alpha'],rtol=1e-6,atol=1e-8)
            score=sum(w*snap[key] for w,key in zip(a,sch.keys))
            used=set(snap['used'].tolist())
            free=sorted(set(range(len(score)))-used,key=lambda j:(score[j],j))
            raw=free[:opt.active_num_redundant_groups[r['period']]]
            assert raw==r['raw']
            if div==1:
                pool = set(free)
                for layer in layout:
                    active = [j for j in free if layer['start']<=j<layer['start']+layer['size']]
                    if active:
                        pool.remove(active[-1])
                assert [j for j in free if j in pool][:len(raw)]==r['selected']
                continue
            picked=set()
            for layer in layout:
                group=set(range(layer['start'],layer['start']+layer['size']))-used
                chosen=[j for j in raw if j in group]
                while chosen and (len(group)==len(chosen) or (len(group)-len(chosen))%div):
                    chosen.pop()
                picked.update(chosen)
            assert picked==set(r['selected'])
    if stress:
        assert any(r['switched'] for r in rows('coordinate'))
        if rho!=1:
            assert any(r['step_l1']>1e-6 for r in rows('update'))
    if rho==1:
        assert not any(r['gradient'] for r in rows('coordinate'))
    assert len(set(opt.pruned_group_idxes))==len(opt.pruned_group_idxes)
    return dict(rho=rho,stress=stress,divisible=div,commits=4,matched=4,probes=len(rows('candidate')),
                nonzero=sum(abs(r['gradient'])>1e-7 for r in rows('coordinate')),
                switched=sum(r['switched'] for r in rows('coordinate')),
                changed=sum(r['changed'] for r in rows('update')),
                shortfall=sum(r['shortfall'] for r in rows('commit')),
                selected=len(opt.pruned_group_idxes))


if __name__=='__main__':
    torch.set_num_threads(2)
    selection_checks()
    ckpt=base/'model/best_model.pth'
    state=torch.load(ckpt,map_location='cpu',weights_only=True)
    state=state.get('state_dict',state.get('model',state))
    state={k.removeprefix('module.'):v for k,v in state.items()}
    data=datasets.CIFAR100(str(root.parent/'data/cifar100'),train=True,download=False,
        transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize(
            (.5071,.4867,.4408),(.2675,.2565,.2761))]))
    x=torch.stack([data[i][0] for i in range(8)])
    y=torch.tensor(data.targets[:8])
    report=dict(boundary=boundary_check(),version=os.environ['REV'],torch=torch.__version__,python=sys.version,
                source=only_train_once.__file__,device='cpu',seed=42,
                checkpoint=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                train_ids=list(range(4)),probe_ids=[[4,5],[6,7]],selection_cases=1003,
                quotas=[22,16,0,10],stress_quotas=[128,96,0,80],results=[])
    for rho,div,stress in [(0.,1,False),(.7,1,False),(1.,1,False),(.7,2,False),
                           (0.,1,True),(.7,1,True),(1.,1,True)]:
        result=run(rho,div,state,x,y,stress)
        print(result,flush=True)
        report['results'].append(result)
    (out/'summary.json').write_text(json.dumps(report,indent=2))
