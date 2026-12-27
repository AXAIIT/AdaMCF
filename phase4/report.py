"""Run in the completed phase4 directory. The original A/B tree stays read-only."""
import csv,json,math,statistics as st
from pathlib import Path
import numpy as np


def read(p):
    return json.loads(Path(p).read_text())


def logs(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def save(name,rows):
    with open(name+'.csv','w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def fmt(v):
    return f'{st.mean(v):.3f} ± {st.stdev(v):.3f}'


protocol=read('protocol.json')
assert not protocol['smoke'] and Path('status').read_text().strip()=='PASSED'
old=Path(protocol['baseline'])
seeds=list(range(101,106))
records=[]; curves=[]; shared=[]; plans=[]; paired=[]; diag=[]
sets={}
for s in seeds:
    warm=None
    for k in 'ABCD':
        path=(old/str(s)/protocol['arms'][k] if k in 'AB' else Path('rms')/str(s)/k)
        m=read(path/'meta.json')
        f=read(path/'final.json')
        hist=logs(path/'epochs.jsonl')
        events=logs(path/'diagnostics/zo.jsonl')
        assert len(hist)==205 and m['seed']==s and m['endpoint_split']=='test'
        if warm is None:
            warm=[e['train_loss'] for e in hist[:5]]
        assert np.allclose(warm,[e['train_loss'] for e in hist[:5]],atol=1e-5)
        with np.load(path/'ids.npz') as ids,np.load(old/'101/uniform/ids.npz') as ref:
            assert all(np.array_equal(ids[n],ref[n]) for n in ids.files)
        config=events[0]
        layout=config['layers']
        if not records:
            reference=layout
        assert layout==reference
        starts=[r for r in events if r['event']=='start']
        assert starts[0]['keys'][1]==('l2_avg_magnitude' if k in 'AB' else 'rms_magnitude')
        assert config['config']['eval_drop_ratio']==0
        commits=[r for r in events if r['event']=='commit']
        updates=[r for r in events if r['event']=='update']
        assert len(commits)==100 and all(r['match'] and not r['shortfall'] for r in commits)
        assert (len(updates)>0)==(k in 'BD')
        if k in 'BD':
            assert config['config']['lr']==.005
        ids=set(); counts=[0]*3
        for j,r in enumerate(commits,1):
            ids.update(r['selected'])
            assert len(ids)==round(10.64*j)
            before,after=hist[j+3],hist[j+4]
            plans.append(dict(seed=s,arm=k,period=j,quota=r['quota'],selected=r['selected'],
                val_before=before['validation']['top1'],val_after=after['validation']['top1'],
                alpha=after['alpha']))
            for i in r['selected']:
                for stage,(lo,hi) in enumerate([(448,464),(784,816),(1424,1488)]):
                    if lo<=i<hi:
                        counts[stage]+=1
                        shared.append(dict(seed=s,arm=k,period=j,id=i,layer=stage+1,
                            channel=i-lo,period_delta=after['validation']['top1']-before['validation']['top1']))
        sets[s,k]=ids
        val=[h['validation']['top1'] for h in hist[104:]]
        for j,v in enumerate(val):
            curves.append(dict(seed=s,arm=k,epoch=j,validation=v))
        row=dict(seed=s,arm=k,pruned=f['pruned']['top1'],final=f['finetuned']['top1'],
            mac=100*(1-f['compact']['conv_linear_macs']/m['initial']['conv_linear_macs']),
            params=100*(1-f['compact']['params']/m['initial']['params']),
            val0=val[0],early=st.mean(val[1:6]),val10=st.mean(val[6:11]),val20=st.mean(val[11:21]),
            layer1=counts[0],layer2=counts[1],layer3=counts[2],
            worst=max(r['val_before']-r['val_after'] for r in plans[-20:]),
            changes=sum(r['changed'] for r in updates),movement=sum(r['step_l1'] for r in updates),
            updates=len(updates),last_alpha=hist[104]['alpha'],revision=m['rev'])
        records.append(row)
        if k in 'BD':
            probes=logs(path/'paired.jsonl')
            assert len(probes)==len(updates)
            diff=[];same=opp=0
            for r in probes:
                for a,b in zip(r['hard'],r['held']):
                    if min(abs(a),abs(b))>1e-7:
                        same+=a*b>0
                        opp+=a*b<0
                before,after=[r['decisions'][v] for v in ('before','hard')]
                if set(before['selected'])!=set(after['selected']):
                    diff.append(after['mean']-before['mean'])
            assert len(diff)==row['changes']
            diag.append(dict(seed=s,arm=k,nonzero=same+opp,same=same,opposite=opp,
                changed=len(diff),better=sum(x< -1e-7 for x in diff),worse=sum(x>1e-7 for x in diff),
                average=sum(diff)/len(probes)))
save('endpoints',records)
save('validation',curves)
save('shared',shared)
save('plans',plans)
save('direction',diag)
save('structure',[dict(seed=s,**{a+b:len(sets[s,a]-sets[s,b]) for a,b in ['AB','CD','AC','BD']}) for s in seeds])
lines=['# 均匀剪枝 2×2 因子实验','',
       'ResNet-110 / CIFAR-100，5 个训练种子共用预训练模型和数据分区。A、B 复用第三阶段结果。C、D 独立从原始预训练模型出发。B、D 均为硬掩码，融合权重学习率 0.005，初始等权。','',
       '## 测试集与资源消耗','',
       '|方案|剪后 Top-1|末轮 Top-1|MACs 降幅|参数降幅|',
       '|---|---:|---:|---:|---:|']
labels=['A 原 L2 等权','B 原 L2 自适应','C RMS 等权','D RMS 自适应']
def values(k,metric):
    return [r[metric] for r in records if r['arm']==k]
for label in labels:
    lines.append('|'+label+'|'+'|'.join(fmt(values(label[0],n)) for n in ['pruned','final','mac','params'])+'|')
for metric in ['final','pruned','mac','params','val0','early','val10','val20','worst']:
    a,b,c,d=[np.array(values(k,metric)) for k in 'ABCD']
    for name,v in [('D-C',d-c),('B-A',b-a),('C-A',c-a),('D-B',d-b),('interaction',(d-c)-(b-a)),
                   ('RMS main',((c-a)+(d-b))/2),('adaptive main',((b-a)+(d-c))/2)]:
        avg=float(v.mean())
        h=2.7764451051977987*float(v.std(ddof=1))/math.sqrt(5)
        paired.append(dict(metric=metric,effect=name,mean=avg,lo=avg-h,hi=avg+h,
            positive=int(sum(v>1e-7)),negative=int(sum(v< -1e-7)),**dict(zip(map(str,seeds),v))))
save('effects',paired)
for metric,title in [('final','微调末轮测试 Top-1'),('pruned','物理压缩后测试 Top-1')]:
    lines+=['','## '+title,'','|种子|A|B|C|D|D−C|','|---|---:|---:|---:|---:|---:|']
    for i,s in enumerate(seeds):
        v=[values(k,metric)[i] for k in 'ABCD']
        lines.append(f'|{s}|'+ '|'.join(f'{x:.2f}' for x in v)+f'|{v[3]-v[2]:+.2f}|')
    lines+=['','|配对差值|均值|95% 区间|正 / 负|','|---|---:|---:|---:|']
    for r in paired:
        if r['metric']==metric:
            lines.append('|{effect}|{mean:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{positive} / {negative}|'.format(**r))
lines+=['','## 结构和早期恢复','',
        '|方案|Layer1 / 2 / 3 共享组删除总数|前五轮验证精度|最后20期最大单期验证损伤|当期换组次数合计|',
        '|---|---|---:|---:|---:|']
for label in labels:
    k=label[0]
    lines.append('|'+label+'|'+' / '.join(str(sum(values(k,x))) for x in ['layer1','layer2','layer3'])+
                 '|'+fmt(values(k,'early'))+'|'+fmt(values(k,'worst'))+'|'+str(sum(values(k,'changes')))+'|')
lines+=['','主对比是末轮 D−C。交互项为 (D−C)−(B−A)。区间是按种子配对的双侧 t 区间，df=4，未做多重比较校正。区间含零不能认定等效。其他对比用于解释差异。各组删除 1,064 组，计算量仍可能不同。MACs 只计卷积及全连接。早期验证分区可能被原预训练模型见过，不能代替测试集。逐周期结果不是独立种子。']
Path('report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
