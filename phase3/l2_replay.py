"""Frozen L2 audit. Execute from the completed phase3 directory, DEST outside it."""
import csv,json,os,sys
from pathlib import Path
import numpy as np
import torch
from torchvision.datasets import CIFAR100
sys.path.append('/workspace/OTOv2_v2/test/Ablation/resnet110_cifar100')
from model.model import resnet110

dest=Path(os.environ['DEST'])
keys=['l1_avg_magnitude','l2_avg_magnitude','cosine_similarity','fisher','grad_weight_product']
def events(d):
    return [json.loads(l) for l in open(d/'diagnostics/zo.jsonl')]
def alphas(d):
    return np.array([r['alpha'] for r in events(d) if r['event']=='update'],np.float32)
def rank(a):
    _,ix,n=np.unique(a,return_inverse=True,return_counts=True)
    return (np.cumsum(n)-n/2)[ix]
def norm(x):
    return x/(np.sqrt(np.square(x).sum()+1e-8)+1e-8)
def save(name,rows):
    with (dest/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

@torch.inference_mode()
def run(seed,arm):
    d=Path('confirm')/str(seed)/arm
    e=events(d)
    layers=e[0]['layers']
    groups={i:(g['names'],i-g['start']) for g in layers for i in range(g['start'],g['start']+g['size'])}
    shared=np.array([len(names)>3 for names,c in groups.values()])
    cuts=np.array([g['start'] for g in layers])
    check=[r for r in e if r['event']=='commit']
    starts=[r for r in e if r['event']=='start']
    weights=alphas(d.parent/'reduced')
    assert len(check)==len(starts)==len(weights)==100
    model=resnet110(num_classes=100).cuda().eval()
    params=dict(model.named_parameters())
    assert all(params[k].shape[0]==g['size'] for g in layers for k in g['names'])
    N=np.array([sum(params[k][0].numel() for k in names) for names,_ in groups.values()])
    assert len(N)==2128 and shared.sum()==112
    if seed==101 and arm=='uniform':
        save('groups',[dict(id=i,n=N[i],shared=int(shared[i]),channel=c,params=' '.join(names)) for i,(names,c) in groups.items()])
        np.savetxt(dest/'fixed.txt',fixed)
    records=[];details=[];sizes=[];errors=[]
    for j,(pre,co) in enumerate(zip(starts,check),1):
        assert pre['keys']==keys
        with np.load(d/f"diagnostics/scores/step_{pre['step']:08d}.npz") as f:
            X=np.stack([f[t] for t in keys])
            free=np.ones(len(N),bool);free[f['used']]=False
        quota=co['quota']
        active=np.flatnonzero(free)
        R=X.copy()
        R[1]=norm(X[1]*(N+1e-6)/np.sqrt(N))
        if j%10==1:
            snap=j-1
            state=torch.load(d/f'checkpoints/epoch_{snap+5}.pt',map_location='cpu',weights_only=True)
            assert set(state['selected'])==set(np.flatnonzero(~free))
            model.load_state_dict(state['model'])
            sq=np.concatenate([sum(params[k].double().reshape(g['size'],-1).square().sum(1)
                                   for k in g['names']).cpu().numpy() for g in layers])
            direct=np.sqrt(sq/N)
            l2=norm(np.sqrt(sq)/(N+1e-6))
            err=float(abs(l2-X[1]).max())
            re=float(abs(norm(direct)-R[1]).max())
            assert err<1e-5 and re<1e-5,(seed,arm,j,err,re)
            errors.append(dict(period=j,l2_max_error=err,rms_max_error=re))
            cache={}
        def measure(pick):
            key=tuple(sorted(pick))
            if key not in cache:
                model.load_state_dict(state['model'])
                for i in key:
                    names,c=groups[i]
                    for k in names:params[k][c].zero_()
                pred=torch.cat([model(b) for b in x.split(250)])
                cache[key]=(int((pred.argmax(1)==y).sum())/25,
                            torch.nn.functional.cross_entropy(pred,y).item())
            return cache[key]
        # Evaluate all exact checkpoint-aligned periods, plus all last 20 periods.
        evaluate=(j%10==1 or j>80)
        if evaluate:
            base,loss=measure([])
            assert abs(base-epochs[d][snap+4])<.05
        for name,v in [('L1',X[0]),('L2',X[1]),('RMS',R[1]),('F',X[3]),('GW',X[4])]:
            sizes.append(dict(period=j,criterion=name,spearman=np.corrcoef(rank(N[free]),rank(v[free]))[0,1],
                    shared_median=np.median(v[free&shared]),internal_median=np.median(v[free&~shared])))
        u=np.ones(5,np.float32)
        a=weights[j-1]
        for method,B,w in [('equal',X,u),('rms',R,u),('noL1',X,u*[0,1,1,1,1]),
                           ('noL2',X,u*[1,0,1,1,1]),('noL1_rms',R,u*[0,1,1,1,1]),
                           ('adaptive',X,a),('adaptive_rms',R,a),('fixed',X,fixed),('fixed_rms',R,fixed)]:
            w=np.asarray(w,np.float32);w=w/w.sum()
            s=sum(t*b for t,b in zip(B,w))
            idx=active[np.argsort(s[active],kind='stable')]
            last=np.zeros(len(layers),dtype=int)
            np.maximum.at(last,np.searchsorted(cuts,idx,side='right')-1,np.arange(len(idx)))
            order=np.delete(idx,last)
            pick=order[:quota].tolist()
            if method==('equal' if arm=='uniform' else 'adaptive'):
                assert set(pick)==set(co['selected']),(seed,arm,j)
            r=dict(period=j,method=method,pick=' '.join(map(str,pick)),
                   main=' '.join(str(i) for i in pick if shared[i]),n_shared=int(shared[pick].sum()),
                   layer2=sum(784<=i<816 for i in pick),swap=len(set(pick)-set(co['selected'])))
            if evaluate:
                top,ce=measure(pick)
                r.update(snapshot=snap,base=base,top=top,drop=base-top,delta_loss=ce-loss)
            records.append(r)
            if j>=80:
                for i in (452,462,786,793,803,812,813):
                    if not free[i]:continue
                    q=np.flatnonzero(order==i)
                    details.append(dict(period=j,method=method,id=i,rank=int(q[0]+1) if len(q) else None,
                         removed=int(i in pick),L2_rank=int((X[1,free]<X[1,i]).sum()+1),
                         RMS_rank=int((R[1,free]<R[1,i]).sum()+1)))
    for suffix,data in [('plans',records),('ranks',details),('size',sizes),('errors',errors)]:
        save(f'{seed}_{arm}_{suffix}',data)
    print(seed,arm,len(records),flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    fixed=np.concatenate([alphas(Path(f'dev/{s}/hard_0.005')) for s in [42,43,44]]).mean(0)
    ds=CIFAR100('/workspace/data/cifar100',train=True,download=False)
    ids=np.load('confirm/101/uniform/ids.npz')['validation']
    x=torch.as_tensor(ds.data[ids],device='cuda').permute(0,3,1,2).contiguous().float()/255
    x=(x-torch.tensor([.5071,.4867,.4408],device='cuda')[None,:,None,None])/torch.tensor([.2675,.2565,.2761],device='cuda')[None,:,None,None]
    y=torch.as_tensor(np.asarray(ds.targets)[ids],device='cuda')
    epochs={}
    for arg in sys.argv[1:]:
        seed,arm=arg.split(':')
        d=Path('confirm')/seed/arm
        assert np.array_equal(ids,np.load(d/'ids.npz')['validation'])
        epochs[d]=[json.loads(l)['validation']['top1'] for l in open(d/'epochs.jsonl')]
        run(int(seed),arm)
