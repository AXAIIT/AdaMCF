"""Frozen-forward analysis only. Run on the existing phase 3 directory."""
import json,sys,csv,os
from pathlib import Path
import numpy as np
import torch
from torchvision.datasets import CIFAR100
sys.path.append('/workspace/OTOv2_v2/test/Ablation/resnet110_cifar100')
from model.model import resnet110

@torch.inference_mode()
def run(seed,arm):
 d=Path('confirm')/str(seed)/arm
 events=[json.loads(l) for l in open(d/'diagnostics/zo.jsonl')]
 groups={i:(g['names'],i-g['start']) for g in events[0]['layers'] for i in range(g['start'],g['start']+g['size'])}
 plans=[r['selected'] for r in events if r['event']=='commit']
 m=resnet110(num_classes=100).cuda().eval()
 params=dict(m.named_parameters())
 path=Path(os.environ['DEST'])/f'{seed}_{arm}.csv'
 with path.open('w',newline='') as f:
  out=csv.writer(f);out.writerow(['seed','arm','snapshot','period','case','id','groups','top1','loss'])
  for snap in [80,90,100]:
   state=torch.load(d/f'checkpoints/epoch_{snap+5}.pt',map_location='cpu',weights_only=True)
   used=set(sum(plans[:snap],[]))
   assert set(state['selected'])==used
   cache={}
   def score(j,mode,ids,i=''):
    key=tuple(sorted(set(ids)-used))
    if key not in cache:
     m.load_state_dict(state['model'])
     for idx in key:
      names,c=groups[idx]
      for name in names:params[name][c].zero_()
     logits=torch.cat([m(b) for b in x.split(250)])
     cache[key]=(float((logits.argmax(1)==y).sum())/25,torch.nn.functional.cross_entropy(logits,y).item())
    out.writerow([seed,arm,snap,j,mode,i,' '.join(map(str,key)),*cache[key]])
    return cache[key][0]
   v=score(snap,'base',[])
   ref=json.loads((d/'epochs.jsonl').read_text().splitlines()[snap+4])['validation']['top1']
   assert abs(v-ref)<.05,(v,ref)
   for i in [452,462,786,793,803,812,813]:
    if i not in used:score(snap,'single',[i],i)
   score(snap,'four',[786,793,803,812])
   for j in range(snap+1,min(snap+10,100)+1):
    pick=plans[j-1]
    shared=[i for i in pick if (784<=i<816 or 448<=i<464)]
    if shared or (seed<=102 and j in [97,99]):
     score(j,'plan',pick)
     score(j,'only_shared',shared)
     score(j,'without_shared',[i for i in pick if i not in shared])
     for i in pick:
      score(j,'single',[i],i)
      score(j,'omit',[k for k in pick if k!=i],i)
     if shared:
      alt=json.load(open(Path(os.environ['DEST'])/'swaps.json'))[f'{seed}_{j}']
      score(j,'swap',alt)
   f.flush()

if __name__=='__main__':
 torch.set_num_threads(2)
 ds=CIFAR100('/workspace/data/cifar100',train=True,download=False)
 ids=np.load('confirm/101/uniform/ids.npz')['validation']
 x=torch.as_tensor(ds.data[ids],device='cuda').permute(0,3,1,2).contiguous().float()/255
 x=(x-torch.tensor([.5071,.4867,.4408],device='cuda')[None,:,None,None])/torch.tensor([.2675,.2565,.2761],device='cuda')[None,:,None,None]
 y=torch.as_tensor(np.asarray(ds.targets)[ids],device='cuda')
 for seed in range(101,106):
  for arm in ['uniform','reduced']:
   run(seed,arm)
   print(seed,arm,flush=True)
