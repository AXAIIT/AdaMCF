"""Partial and final summaries are rebuilt from append-only logs."""
import json
import math
import statistics
from pathlib import Path


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines(True) if line.endswith('\n')]


def mean(values):
    return statistics.mean(values) if values else None


def analyze(d):
    result = {}
    report = rows(d/'paired.jsonl')
    for method in ['hard','soft','hard_matched','soft_matched','random']:
        changes, deltas, cosines = [], [], []
        same = opposite = single = both = 0
        for r in report:
            dec = r['decisions']
            if method not in dec:
                continue
            diff = dec[method]['mean'] - dec['before']['mean']
            deltas.append(diff)
            if set(dec[method]['selected']) != set(dec['before']['selected']):
                changes.append(diff)
            if method not in ('hard','soft'):
                continue
            a,b = r[method],r['held']
            denom = math.hypot(*a)*math.hypot(*b)
            if denom>1e-14:
                cosines.append(sum(x*y for x,y in zip(a,b))/denom)
            for x,y in zip(a,b):
                if max(abs(x),abs(y))<=1e-7:
                    both+=1
                elif min(abs(x),abs(y))<=1e-7:
                    single+=1
                elif x*y>0:
                    same+=1
                else:
                    opposite+=1
        if deltas:
            result[method]=dict(trials=len(deltas),changed=len(changes),mean_delta=mean(deltas),
                changed_mean=mean(changes),wins=sum(v < -1e-7 for v in changes),
                losses=sum(v > 1e-7 for v in changes))
            if method in ('hard','soft'):
                result[method].update(same=same,opposite=opposite,single_zero=single,both_zero=both,
                    cosine=mean(cosines),cosine_n=len(cosines),
                    same_rate=same/(same+opposite) if same+opposite else None)
    recovery = rows(d/'recovery.jsonl')
    base = {r['period']:r['loss'] for r in recovery if r['method']=='before'}
    recovery_delta = {}
    for k in ('hard','soft','random'):
        values = [r['loss']-base[r['period']] for r in recovery if r['method']==k]
        if values:
            recovery_delta[k]=dict(n=len(values),mean_delta=mean(values),values=values)
    epochs = rows(d/'epochs.jsonl')
    return dict(latest=epochs[-1] if epochs else None, paired=result,recovery=recovery_delta,
                pruned=read(d/'pruned.json'),final=read(d/'final.json'))


if __name__=='__main__':
    arms = ['hard','soft','uniform','random']
    report = {a:analyze(Path(a)) for a in arms}
    if all(d['final'] for d in report.values()):
        for key in ('pruned','finetuned'):
            top = {a:report[a]['final'][key]['top1'] for a in arms}
            report[key+'_diff_pp'] = dict(soft_minus_hard=top['soft']-top['hard'],
                hard_minus_random=top['hard']-top['random'],hard_minus_uniform=top['hard']-top['uniform'])
    Path('summary.tmp').write_text(json.dumps(report,indent=2,allow_nan=False))
    Path('summary.tmp').replace('summary.json')
