"""Four-GPU E-H runs, original C/D retained as paired reference arms."""
import argparse,sys,threading
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'phase3'))
from sweep import batch, monitor, write, read, rows, REV, CONF
old=Path('/workspace/OTOv2_v2/experiments/adamcf_phase4/runs/20261227T033045Z_rms_d3b8d00/rms')


def verify(path,label,seed,smoke):
    m=read(path/'meta.json')
    for letter in 'CD':
        src=old/str(seed)/letter
        orig=read(src/'meta.json')
        assert orig['rev'].startswith('d3b8d00') and read(src/'final.json')['matched']==100
        for key in ('checkpoint','model_source','initial','split_seed','seed','batch_size',
                    'prune_lr','finetune_lr','torch','lr_schedule','pruning_schedule','magnitude'):
            assert m[key]==orig[key],key
        if not smoke:
            assert orig['quotas']==m['quotas'] and m['steps']==orig['steps']
            for a,b in zip(rows(path/'epochs.jsonl')[:5],rows(src/'epochs.jsonl')[:5]):
                assert abs(a['train_loss']-b['train_loss'])<1e-5
    events=rows(path/'diagnostics/zo.jsonl')
    starts={r['period']:r for r in events if r['event']=='start'}
    commits={r['period']:r for r in events if r['event']=='commit'}
    decisions=[r for r in events if r['event']=='search']
    assert np.allclose(starts[0]['alpha'],.2)
    assert len(decisions)==sum(not r['skip'] for r in starts.values())
    for r in decisions:
        p=r['period']
        assert r['held']['actual']==r['held'][label]
        assert set(commits[p]['selected'])==set(r['held'][label]['selected'])
        assert r['evaluated']<=r['unique']<=r['raw']
        assert r['evaluated'] or r['unique']==1
        if label in 'GH':
            assert not r['risk']
        if p+1 in starts:
            upd=next(q for q in events if q['period']==p and q['event']=='update')
            assert starts[p+1]['alpha']==upd['alpha']


def main(smoke):
    assert REV and __debug__
    write('status','RUNNING')
    stop=threading.Event()
    t=threading.Thread(target=monitor,args=(stop,5 if smoke else 60),daemon=True)
    t.start()
    try:
        seeds=CONF[:1] if smoke else CONF
        jobs=[(s,a,a,.005) for s in seeds for a in 'EFGH']
        write('protocol.json',dict(rev=REV,baseline=str(old),jobs=jobs,smoke=smoke,
              policy='E direct; F 2%; G protect + 1.5%; H protect + 2% and 75% votes',
              alpha='inherit first representative on changed set only; SGD alpha_lr unused',
              primary='final test Top-1',timing='every fifth period, before diagnostics'))
        result=batch('search',jobs,smoke,extra=['--rms'],reference=old/'101/C/ids.npz')
        for seed,label,arm,lr in jobs:
            verify(Path('search')/str(seed)/label,label,seed,smoke)
        write('results.json',result)
        write('status','PASSED')
    except Exception:
        write('status','FAILED')
        raise
    finally:
        stop.set()
        t.join()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args().smoke)
