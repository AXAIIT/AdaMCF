"""Reuse original A/B, fit C/D from dense weights and audit actual RMS inputs."""
import argparse,sys,threading
from pathlib import Path
import numpy as np
import torch

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'phase3'))
from sweep import batch, monitor, write, read, rows, REV, CONF

old=Path('/workspace/OTOv2_v2/experiments/adamcf_phase3/runs/20261224T170234Z_uniform_lr_17615bd/confirm')
source={'A':'uniform','B':'reduced'}


def verify(path,label,seed,smoke):
    meta=read(path/'meta.json')
    src=old/str(seed)/source['A' if label=='C' else 'B']
    orig=read(src/'meta.json')
    for key in ('checkpoint','model_source','initial','arm','split_seed','seed','alpha_lr',
                'batch_size','prune_lr','finetune_lr','torch','lr_schedule','pruning_schedule'):
        assert meta[key]==orig[key],key
    assert meta['magnitude']=='rms_magnitude'
    if not smoke:
        assert orig['quotas']==meta['quotas'] and meta['steps']==orig['steps']
        ref=rows(src/'epochs.jsonl')[:5]
        for a,b in zip(rows(path/'epochs.jsonl')[:5],ref):
            assert abs(a['train_loss']-b['train_loss'])<1e-5
    log=rows(path/'diagnostics/zo.jsonl')
    starts=[r for r in log if r['event']=='start']
    assert starts[0]['keys'][1]=='rms_magnitude'
    assert np.allclose(starts[0]['alpha'],.2) and not any(starts[0]['ema'])
    if label=='C':
        assert all(np.allclose(r['alpha'],.2) for r in starts)
    else:
        assert log[0]['config']['lr']==.005 and log[0]['config']['eval_drop_ratio']==0
        assert any(r['event']=='update' and r['step_l1']>0 for r in log)
    errors=[]
    for i in range(0,len(starts),10):
        epoch=i+meta['epochs'][0]
        ckpt=torch.load(path/f'checkpoints/epoch_{epoch}.pt',map_location='cpu',weights_only=True)
        scores=[]
        for layer in log[0]['layers']:
            n=layer['size']
            parts=[ckpt['model'][k].double().reshape(n,-1) for k in layer['names']]
            scores.append(torch.cat(parts,dim=1).square().mean(1).sqrt())
        x=torch.cat(scores).numpy()
        x/=np.sqrt(x@x+1e-8)+1e-8
        with np.load(path/f"diagnostics/scores/step_{starts[i]['step']:08d}.npz") as f:
            assert 'l2_avg_magnitude' not in f and set(f['used'])==set(ckpt['selected'])
            errors.append(float(np.max(np.abs(x-f['rms_magnitude']))))
    assert max(errors)<1e-6,errors
    write(path/'rms_check.json',dict(errors=errors,source=str(src)))


def main(smoke):
    assert REV and __debug__
    write('status','RUNNING')
    stop=threading.Event()
    t=threading.Thread(target=monitor,args=(stop,5 if smoke else 60),daemon=True)
    t.start()
    try:
        seeds=CONF[:2] if smoke else CONF
        for seed in seeds:
            for arm in source.values():
                d=old/str(seed)/arm
                assert (d/'status').read_text().strip()=='PASSED'
                assert read(d/'meta.json')['rev'].startswith('17615bd')
                assert read(d/'final.json')['selected']==1064
        jobs=[(s,label,arm,lr) for s in seeds for label,arm,lr in [('D','hard',.005),('C','uniform',.02)]]
        write('protocol.json',dict(rev=REV,baseline=str(old),arms=source,jobs=jobs,smoke=smoke,
              primary='D-C final test Top-1',interaction='(D-C)-(B-A)'))
        result=batch('rms',jobs,smoke,extra=['--rms'],reference=old/'101/uniform/ids.npz')
        for seed,label,arm,lr in jobs:
            verify(Path('rms')/str(seed)/label,label,seed,smoke)
        write('results.json',result)
        write('status','PASSED')
    except Exception:
        write('status','FAILED')
        raise
    finally:
        stop.set()
        t.join()


if __name__=='__main__':
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args().smoke)
