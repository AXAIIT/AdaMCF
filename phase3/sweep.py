"""Four exclusive GPU workers, seed pairing, validation-only selection and audit."""
import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
from pathlib import Path
import queue
import statistics
import subprocess
import sys
import threading
import time
import traceback

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'phase2'))
from analyze import analyze, rows

DEV=(42,43,44)
CONF=(101,102,103,104,105)
GRID=(.02,.01,.005,.0025)
REV=os.environ.get('REV')
BASE=Path.cwd()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write(path, value):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False) if not isinstance(value,str)
                   else value+'\n',encoding='utf8')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def audit(d,stage,seed,label,arm,lr,smoke):
    m=read(d/'meta.json')
    assert (m['rev'],m['arm'],m['seed'],m['split_seed'],m['smoke'])==(REV,arm,seed,42,smoke)
    assert m['endpoint_split']==('validation' if stage=='dev' else 'test')
    assert m['pruning_schedule']=='uniform' and m['alpha_lr']==lr
    assert m['epochs']==([1,3,1] if smoke else [5,100,100])
    trace=rows(d/'diagnostics/zo.jsonl')
    cfg=trace[0]['config']
    assert cfg['lr']==lr and cfg['eval_drop_ratio']==(.7 if arm=='soft' else 0.)
    count=3 if smoke else 100
    total=304 if smoke else 1064
    commits=[r for r in trace if r['event']=='commit']
    updates=[r for r in trace if r['event']=='update']
    assert len(commits)==len(m['quotas'])==count
    assert len(list((d/'diagnostics/scores').glob('*.npz')))==count
    assert not any(r['event'] in ('rejected','error') for r in trace)
    assert sum(r['event']=='candidate' for r in trace)==len(updates)*10
    assert (len(updates)==0)==(arm=='uniform')
    if arm in ('hard','soft'):
        assert len(rows(d/'paired.jsonl'))==len(updates)
    ids=set()
    for i,r in enumerate(commits):
        assert r['match'] and r['period']==i and not r['shortfall']
        assert len(r['selected'])==m['quotas'][i]==r['quota']
        ids.update(r['selected'])
        assert len(ids)==(2*(i+1)*total+count)//(2*count)
    epochs=rows(d/'epochs.jsonl')
    assert len(epochs)==sum(m['epochs'])
    assert all(np.isfinite(e['train_loss']) and np.isfinite(e['validation']['loss']) for e in epochs)
    assert (d/'checkpoints/finetuned.pt').is_file() and list((d/'export').glob('*_compressed.pt'))
    f=read(d/'final.json')
    assert f['matched']==count and f['selected']==total and not f['shortfall']
    if stage=='dev':
        assert f['finetuned']==epochs[-1]['validation']
    result=analyze(d)
    write(d/'summary.json',result)
    diag=result['paired'].get(arm,{})
    return dict(stage=stage,seed=seed,label=label,arm=arm,alpha_lr=lr,
        split=m['endpoint_split'],pruned=f['pruned']['top1'],final=f['finetuned']['top1'],
        val_final=epochs[-1]['validation']['top1'],val_loss=epochs[-1]['validation']['loss'],
        mac_drop=100*(1-f['compact']['conv_linear_macs']/m['initial']['conv_linear_macs']),
        param_drop=100*(1-f['compact']['params']/m['initial']['params']),
        selected=len(ids),matched=count,updates=len(updates),changed=sum(u['changed'] for u in updates),
        movement=sum(u['step_l1'] for u in updates),clipped=sum(u['clipped'] for u in updates),
        same=diag.get('same'),opposite=diag.get('opposite'),delta=diag.get('mean_delta'),
        seconds=sum(e['seconds'] for e in epochs),gpu=m['gpu'],checkpoint=m['checkpoint'],
        model_source=m['model_source'],rev=m['rev'])


def batch(stage,jobs,smoke,*,extra=(),reference=None):
    work=queue.Queue()
    outputs=[]
    for job in jobs:
        work.put(job)

    def worker(gpu):
        while True:
            try:
                seed,label,arm,lr=work.get_nowait()
            except queue.Empty:
                return
            d=BASE/stage/str(seed)/label
            d.mkdir(parents=True,exist_ok=True)
            if not (d/'final.json').exists():
                if (d/'status').exists():
                    raise RuntimeError(f'Archive incomplete attempt before restarting {d}')
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=str(ROOT),
                    OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
                cmd=[sys.executable,'-u',str(ROOT/'phase2/train.py'),arm,'--seed',str(seed),
                     '--split-seed','42','--alpha-lr',str(lr)]
                cmd.extend(extra)
                if smoke:
                    cmd.append('--smoke')
                if stage=='dev':
                    cmd.append('--validation-only')
                write(d/'command.json',dict(argv=cmd,gpu=gpu,started=now()))
                write(d/'status','RUNNING')
                try:
                    with (d/'console.log').open('w') as out:
                        subprocess.run(cmd,cwd=d,env=env,stdout=out,stderr=subprocess.STDOUT,
                                       check=True,timeout=4*3600)
                except Exception:
                    write(d/'status','FAILED')
                    raise
            try:
                result=audit(d,stage,seed,label,arm,lr,smoke)
                write(d/'audit.json',result)
                write(d/'status','PASSED')
                outputs.append(result)
                print(now(),d,result['final'],flush=True)
            except Exception:
                write(d/'status','AUDIT_FAILED')
                raise
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        futures=[pool.submit(worker,i) for i in range(4)]
        for f in concurrent.futures.as_completed(futures):
            f.result()
    assert len(outputs)==len(jobs)
    assert len({(v['checkpoint'],v['model_source']) for v in outputs})==1
    with np.load(reference or BASE/'dev/42/hard_0.02/ids.npz') as ref:
        for seed,label,arm,lr in jobs:
            with np.load(BASE/stage/str(seed)/label/'ids.npz') as data:
                assert all(np.array_equal(data[k],ref[k]) for k in ref.files)
    return sorted(outputs,key=lambda r:(r['seed'],r['label']))


def monitor(done,delay):
    while not done.is_set():
        try:
            gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,temperature.gpu,power.draw','--format=csv,noheader'],text=True,timeout=15)
            states={}
            for path in BASE.glob('*/*/*/status'):
                state=path.read_text().strip()
                info=dict(status=state)
                f=path.parent/'epochs.jsonl'
                if f.exists() and state=='RUNNING':
                    es=rows(f)
                    if es:
                        info['latest']=es[-1]
                        info['completed_epochs']=len(es)
                    info['idle_seconds']=int(time.time()-f.stat().st_mtime)
                states[str(path.parent.relative_to(BASE))]=info
            item=dict(time=now(),gpu=gpu.splitlines(),jobs=states)
            write('progress.json',item)
            with open('monitor.jsonl','a') as log:
                print(json.dumps(item),file=log)
        except Exception:
            traceback.print_exc()
        done.wait(delay)


def main(smoke):
    write('protocol.json',dict(rev=REV,smoke=smoke,dev=DEV,confirmation=CONF,
        alpha_grid=GRID,split_seed=42,selection='max mean final validation top1 among lower rates; tie: lower mean validation loss then higher LR'))
    write('status','RUNNING')
    done=threading.Event()
    t=threading.Thread(target=monitor,args=(done,5 if smoke else 60),daemon=True)
    t.start()
    try:
        jobs=[(s,f'hard_{lr}','hard',lr) for s in (DEV[:1] if smoke else DEV) for lr in GRID]
        dev=batch('dev',jobs,smoke)
        write('dev.json',dev)
        scores=[]
        for lr in GRID:
            group=[r for r in dev if r['alpha_lr']==lr]
            scores.append(dict(lr=lr,top1=statistics.mean(r['val_final'] for r in group),
                               loss=statistics.mean(r['val_loss'] for r in group)))
        chosen=min(scores[1:],key=lambda r:(-round(r['top1'],10),r['loss'],-r['lr']))['lr']
        write('selection.json',dict(chosen=chosen,validation=scores))
        arms=[('hard','hard',.02),('soft','soft',.02),('reduced','hard',chosen),
              ('random','random',.02),('uniform','uniform',.02)]
        jobs=[(seed,*a) for seed in (CONF[:1] if smoke else CONF) for a in arms]
        confirm=batch('confirm',jobs,smoke)
        assert len({(v['checkpoint'],v['model_source']) for v in dev+confirm})==1
        write('confirm.json',confirm)
        write('status','PASSED')
    except Exception:
        write('status','FAILED')
        raise
    finally:
        done.set()
        t.join()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    assert REV and __debug__
    main(args.smoke)
