import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR100
import only_train_once
from probes import Paired, fork, log

root = Path(os.environ.get('OTO_ROOT','/workspace/OTOv2_v2'))
base = root/'test/Ablation/resnet110_cifar100'
sys.path.append(str(base))
from model.model import resnet110
assert Path(only_train_once.__file__).resolve().parents[1] == Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split(seed):
    data = CIFAR100(root.parent/'data/cifar100',train=True,download=False)
    rng = np.random.default_rng(seed)
    y = np.asarray(data.targets)
    order = np.stack([rng.permutation(np.flatnonzero(y==i)) for i in range(100)])
    groups = [rng.permutation(part.flatten()) for part in np.split(order,[400,450,475],axis=1)]
    assert len(np.unique(np.concatenate(groups)))==50000
    np.savez('ids.npz',**dict(zip(('train','search','diagnostic','validation'),groups)))
    return [tensors(data,ids) for ids in groups]


def tensors(data, ids):
    x = torch.as_tensor(data.data[ids],device='cuda').permute(0,3,1,2).contiguous().float()/255
    y = torch.as_tensor(np.asarray(data.targets)[ids],device='cuda')
    return x,y


def normalize(x):
    return (x-mean)/std


def batches(pair):
    return list(zip(normalize(pair[0]).split(125),pair[1].split(125)))


def augment(pair, epoch):
    # The exact epoch tensor is reused in every one-period recovery branch.
    x,y = pair
    gen = torch.Generator(device='cuda').manual_seed(seed*10000+epoch)
    order = torch.randperm(len(y),device='cuda',generator=gen)
    offsets = torch.randint(9,(2,len(y),1,1),device='cuda',generator=gen)
    flip = torch.randint(2,(len(y),1,1),device='cuda',generator=gen).bool()
    cols = torch.arange(32,device='cuda')
    yy = offsets[0]+cols[:,None]
    xx = offsets[1]+torch.where(flip,31-cols,cols)
    padded = torch.nn.functional.pad(x,(4,4,4,4)).permute(0,2,3,1)
    images = padded[order[:,None,None],yy,xx].permute(0,3,1,2).contiguous()
    return list(zip(normalize(images).split(128),y[order].split(128)))


@torch.no_grad()
def evaluate(model, pair):
    mode = model.training
    model.eval()
    x,y = pair
    pred = torch.cat([model(normalize(b)) for b in x.split(250)])
    model.train(mode)
    result = dict(loss=criterion(pred,y).item(), top1=100*(pred.argmax(1)==y).sum().item()/len(y))
    if not np.isfinite(result['loss']):
        raise ValueError('non-finite evaluation loss')
    return result


@torch.no_grad()
def size(model):
    model.eval()
    macs = []
    def count(m, inputs, output):
        macs.append(output.numel()*m.weight[0].numel())
    handles = [m.register_forward_hook(count) for m in model.modules()
               if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear))]
    model(torch.zeros(1,3,32,32,device='cuda'))
    for h in handles:
        h.remove()
    return dict(params=sum(p.numel() for p in model.parameters()),conv_linear_macs=sum(macs))


def recovery(model,opt,steps,branches,held,p):
    measured = {}
    start_step = opt.num_steps
    for name,(a,ids) in branches.items():
        key = tuple(sorted(ids))
        if key not in measured:
            with torch.random.fork_rng(devices=[0]):
                alt,b = fork(model,opt,a,ids)
                b.step()
                for x,y in steps[1:]:
                    b.zero_grad()
                    criterion(alt(x),y).backward()
                    b.step()
                measured[key] = evaluate(alt,held)
                assert opt.num_steps == start_step and b.num_steps == start_step+len(steps)
                del alt,b
        log('recovery.jsonl',period=p,method=name,selected=ids,**measured[key])
    return measured


def train():
    train_data,search,held,val = split(args.split_seed)
    if smoke:
        train_data = tuple(t[:384] for t in train_data)
        val = tuple(t[:250] for t in val)
    if args.validation_only:
        test = val
    else:
        test_data = CIFAR100(root.parent/'data/cifar100',train=False,download=False)
        test = tensors(test_data,np.arange(250 if smoke else 10000))
    pool,diagnostic = batches(search),batches(held)
    ckpt = base/'model/best_model.pth'
    if args.p2:
        ckpt = root/'experiments/adamcf_pretrain/public01/img_compatible.pth'
        assert digest(ckpt)=='ac1b3f12dfc149e41e75635c0be8978bdb07d8273640279f717e69ff7cbfffea'
    state = torch.load(ckpt,map_location='cpu',weights_only=True)
    state = state.get('state_dict',state.get('model',state))
    model=resnet110(num_classes=100)
    model.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()})
    model.cuda()
    initial = size(model)
    oto=only_train_once.OTO(model=model,dummy_input=train_data[0][:1])
    warm,periods,ft = (1,3,1) if smoke else (5,100,100)
    n = (len(train_data[1])+127)//128
    criteria = 'default'
    if args.rms:
        criteria = dict.fromkeys(('l1_avg_magnitude','rms_magnitude','cosine_similarity',
                                  'fisher','grad_weight_product'),.2)
    opt = oto.hesso(importance_score_criteria=criteria,variant='sgd',lr=.01,first_momentum=.9,second_momentum=0.,
        dampening=0.,weight_decay=1e-4,target_group_sparsity=.5,
        start_pruning_step=warm*n,pruning_periods=periods,pruning_steps=periods*n,
        pruning_schedule_mode='uniform',group_divisible=1,device='cuda',
        alpha_scheduler_cfg=dict(lr=args.alpha_lr,diagnostic_dir='diagnostics',eval_drop_ratio=.7 if arm=='soft' else 0.,
            start_after_period=periods if arm=='uniform' else 0, warmup_updates=0,eval_batch_limit=4,
            eval_batch_grow_every=1,eps=.19 if smoke else .03,min_gap_std=1e6 if smoke else .2))
    if smoke:
        opt.target_num_redundant_groups = 304
        opt.active_num_redundant_groups = opt._build_period_quota(304, periods, 'uniform')
    total = 304 if smoke else 1064
    targets = [(2*j*total+periods)//(2*periods) for j in range(periods+1)]
    quotas = [b-a for a,b in zip(targets,targets[1:])]
    if list(opt.active_num_redundant_groups) != quotas or opt.target_num_redundant_groups != total:
        raise ValueError("Expected cumulative uniform pruning quotas")

    scheduler_class = Paired
    if args.p2:
        from phase6.selector import Bank
        opt.alpha_floor=0.0
        opt.alpha_scheduler_cfg.min_gap_std=float(1e30)
        scheduler_class=Bank
    elif arm in ('E','F','G','H'):
        from phase5.direct import Direct
        assert args.rms
        scheduler_class = Direct
    sch = scheduler_class(opt._alpha_keys,device='cuda',cfg=opt.alpha_scheduler_cfg)
    sch.attach_backend(opt)
    sch.arm, sch.seed, sch.probe_data = arm,seed,(model,criterion,pool,diagnostic)
    opt.alpha_scheduler=sch
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=warm+periods)
    assert sch.cfg.lr == args.alpha_lr
    meta=dict(magnitude=sch.keys[1],alpha_lr=sch.cfg.lr,split_seed=args.split_seed,
        endpoint_split='validation' if args.validation_only else 'test',
        batch_size=128,prune_lr=.01,finetune_lr=.001,rev=os.environ['REV'],arm=arm,seed=seed,smoke=smoke,initial=initial,
        epochs=[warm,periods,ft],checkpoint=digest(ckpt),model_source=digest(base/'model/model.py'),
        device=torch.cuda.get_device_name(),torch=torch.__version__,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
        steps=n,pruning_schedule='uniform',lr_schedule='cosine',quotas=quotas,paired=arm in ('hard','soft'))
    if args.p2:
        meta.update(p2=True,mean=mean.flatten().tolist(),std=std.flatten().tolist(),
                    pool=sch.rules(),initial_validation=evaluate(model,val))
        if not smoke:
            assert initial['params']==1736564 and initial['conv_linear_macs']==253155584
    Path('meta.json').write_text(json.dumps(meta,indent=2))
    for epoch in range(warm+periods):
        tick=time.monotonic()
        model.train()
        steps=augment(train_data,epoch)
        total=torch.zeros((),device='cuda')
        measured=None
        p=epoch-warm
        for j,(x,y) in enumerate(steps):
            opt.zero_grad()
            loss=criterion(model(x),y)
            total+=loss.detach()*len(y)
            loss.backward()
            if opt.will_enter_new_period_on_next_step():
                assert j==0 and p==opt.curr_pruning_period
                sch.branches={}
                if args.p2:
                    from phase6.selector import stamp
                    begin=stamp()
                sch.update(model,criterion,pool,None)
                if args.p2:
                    sch._record('period_time',seconds=stamp()-begin)
                if sch.branches:
                    assert torch.equal(sch.alpha,sch.branches[arm][0])
                    if p in (0,10,20,30,40,50,60,70,80):
                        measured=recovery(model,opt,steps,sch.branches,held,p)
            opt.step()
        if p >= 0:
            executed = len(opt.pruned_group_idxes)
            if executed != targets[p+1] or opt.curr_pruning_period != p+1:
                raise RuntimeError(f'Period {p}: {executed} groups vs {targets[p+1]} planned')
        if measured is not None:
            prod=evaluate(model,held)
            expected=measured[tuple(sorted(sch.branches[arm][1]))]
            log('recovery.jsonl',period=p,method='production',**prod)
            if abs(prod['loss']-expected['loss'])>1e-4:
                raise AssertionError((prod,expected))
        stats=evaluate(model,val)
        log('epochs.jsonl',stage='prune',epoch=epoch+1,period=p,lr=opt.param_groups[0]['lr'],
            selected=len(opt.pruned_group_idxes),alpha=sch.alpha.tolist(),train_loss=total.item()/len(train_data[1]),
            validation=stats,seconds=time.monotonic()-tick)
        sched.step()
        print('prune',epoch+1,stats,flush=True)
        if epoch==warm-1 or (p+1)%10==0 or epoch==warm+periods-1:
            torch.save(dict(model=model.state_dict(),alpha=sch.state_dict(),selected=opt.pruned_group_idxes),
                       f'checkpoints/epoch_{epoch+1}.pt')
    events=[json.loads(t) for t in Path('diagnostics/zo.jsonl').read_text().splitlines()]
    commits=[r for r in events if r['event']=='commit']
    assert len(commits)==periods and all(r['match'] for r in commits)
    for p, commit in enumerate(commits):
        assert commit['period']==p and commit['quota']==quotas[p]
        assert len(commit['selected'])==quotas[p] and commit['shortfall']==0
    assert len(set(opt.pruned_group_idxes))==len(opt.pruned_group_idxes)
    assert sum(r['shortfall'] for r in commits)+len(opt.pruned_group_idxes)==sum(meta['quotas'])
    if len(opt.pruned_group_idxes)!=sum(meta['quotas']):
        raise AssertionError('incomplete unit-divisibility budget')
    masked=evaluate(model,test)
    model.eval()
    oto.construct_subnet(out_dir=str(Path('export').resolve()))
    net=torch.load(oto.compressed_model_path,map_location='cuda',weights_only=False).cuda()
    compact=size(net)
    assert compact['params']<initial['params']
    metrics=dict(masked=masked,compact=compact,pruned=evaluate(net,test),matched=len(commits),
                 selected=len(opt.pruned_group_idxes),shortfall=sum(r['shortfall'] for r in commits))
    Path('pruned.json').write_text(json.dumps(metrics,indent=2))
    optimizer=torch.optim.SGD(net.parameters(),lr=.001,momentum=.9,weight_decay=5e-4,nesterov=True)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=ft)
    for i in range(ft):
        tick=time.monotonic()
        net.train()
        ft_total=torch.zeros((),device='cuda')
        for x,y in augment(train_data,epoch+1+i):
            optimizer.zero_grad()
            loss=criterion(net(x),y)
            ft_total+=loss.detach()*len(y)
            loss.backward()
            optimizer.step()
        stats=evaluate(net,val)
        log('epochs.jsonl',stage='finetune',train_loss=ft_total.item()/len(train_data[1]),epoch=i+1,lr=optimizer.param_groups[0]['lr'],
            validation=stats,seconds=time.monotonic()-tick)
        scheduler.step()
        print('finetune',i+1,stats,flush=True)
    torch.save(net.state_dict(),'checkpoints/finetuned.pt')
    metrics['finetuned']=evaluate(net,test)
    Path('final.json').write_text(json.dumps(metrics,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=['uniform','hard','soft','random','A','B','C','D','E','F','G','H'])
    parser.add_argument('--p2',action='store_true')
    parser.add_argument('--rms',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--alpha-lr',type=float,default=.02)
    parser.add_argument('--split-seed',type=int)
    parser.add_argument('--validation-only',action='store_true')
    args=parser.parse_args()
    if args.p2:
        if args.arm not in 'ABCDEF' or not args.rms:
            parser.error('P2 requires A-F and --rms')
    elif args.arm in 'ABCD':
        parser.error('A-D require --p2')
    if args.split_seed is None:
        args.split_seed=args.seed
    if not 0 < args.alpha_lr < 1:
        parser.error('alpha-lr must be in (0,1)')
    seed,arm,smoke=args.seed,args.arm,args.smoke
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    mean=torch.tensor([.5071,.4867,.4408],device='cuda')[None,:,None,None]
    std=torch.tensor([.2675,.2565,.2761],device='cuda')[None,:,None,None]
    if args.p2:
        mean=torch.tensor([.4914,.4822,.4465],device='cuda')[None,:,None,None]
        std=torch.tensor([.2023,.1994,.2010],device='cuda')[None,:,None,None]
    criterion=torch.nn.CrossEntropyLoss()
    Path('checkpoints').mkdir()
    Path('export').mkdir()
    train()
