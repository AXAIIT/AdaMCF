"""Summarize complete trajectories and paired shadow decisions. Run from sweep output."""
from pathlib import Path
from collections import defaultdict
import csv,json,math,statistics as st
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from direct import choose


def read(p):
    return json.loads(Path(p).read_text())


def logs(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def save(name,rows):
    with open(name+'.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def ci(values):
    avg=st.mean(values)
    half=2.7764451052*st.stdev(values)/math.sqrt(5)
    return dict(mean=avg,low=avg-half,high=avg+half,win=sum(x>1e-7 for x in values),
                loss=sum(x< -1e-7 for x in values),**dict(zip(map(str,seeds),values)))


def fmt(v):
    return f'{st.mean(v):.3f} ± {st.stdev(v):.3f}'


seeds=range(101,106)
arms='CDEFGH'
protocol=read('protocol.json')
assert not protocol['smoke'] and Path('status').read_text().strip()=='PASSED'
old=Path(protocol['baseline'])
end=[];periods=[];timings=[];shadow=[];admission=[];curves=[]
contrasts=[('gain','E'),('F','gain'),('F','E'),('G','plain15'),('guard2','F'),
           ('H','vote2'),('H','guard2'),('vote2','F'),('guard2','G')]
for seed in seeds:
    for arm in arms:
        path=(old if arm in 'CD' else Path('search'))/str(seed)/arm
        meta=read(path/'meta.json')
        events=logs(path/'diagnostics/zo.jsonl')
        layout=events[0]['layers']
        if not end:
            reference=layout
        assert reference==layout and meta['seed']==seed
        with np.load(path/'ids.npz') as split,np.load(old/'101/C/ids.npz') as ref:
            assert all(np.array_equal(split[k],ref[k]) for k in ref.files)
        shared={i for g in layout if len(g['names'])>3 for i in range(g['start'],g['start']+g['size'])}
        assert len(shared)==112
        hist=logs(path/'epochs.jsonl')
        assert len(hist)==205 and meta['pruning_schedule']=='uniform'
        def index(event):
            return {r['period']:r for r in events if r['event']==event}
        starts,updates,commits,search=map(index,['start','update','commit','search'])
        probes=defaultdict(list)
        for r in events:
            if r['event']=='candidate':
                probes[r['period']].append(r)
        assert len(commits)==len(starts)==100
        used=set()
        for p in range(100):
            c=commits[p];b=starts[p]
            used.update(c['selected'])
            assert c['match'] and len(used)==round(10.64*(p+1)) and not c['shortfall']
            periods.append(dict(seed=seed,arm=arm,p=p+1,quota=c['quota'],selected=c['selected'],
                before=b['selected'],shared=sorted(shared.intersection(c['selected'])),
                alpha=hist[p+5]['alpha'],skip=b['skip']))
            if p not in search:
                continue
            r=search[p];held=r['held'];base=frozenset(r['baseline'])
            assert base==set(b['selected']) and len(probes[p])==10
            pool={}
            for trial in probes[p]:
                k=frozenset(trial['selected'])
                if k in pool:
                    assert np.array_equal(pool[k],np.asarray(trial['losses']))
                pool[k]=np.asarray(trial['losses'])
            valid_e=True
            if r['evaluated']:
                valid_e=choose('E',pool,base,shared)==set(held['E']['selected'])
                if not valid_e:
                    assert arm!='E' and base not in pool and r['raw']==11
                    assert set(held['E']['selected'])==base
                    assert np.mean(r['ref_losses'])<=min(v.mean() for v in pool.values())
                pool[base]=np.array(r['ref_losses'])
                for name in held:
                    if name not in ('actual','before','E'):
                        assert choose(name,pool,base,shared)==set(held[name]['selected'])
            def val(name):
                q=held[name]['losses']
                return st.mean(q) if q is not None else 0.
            for a,h in contrasts:
                if not valid_e and h=="E":continue
                shadow.append(dict(seed=seed,arm=arm,p=p+1,left=a,right=h,
                    different=int(set(held[a]['selected'])!=set(held[h]['selected'])),
                    gain=val(h)-val(a)))
            gain=val('before')-val(arm)
            admission.append(dict(seed=seed,arm=arm,p=p+1,accepted=int(base!=set(c['selected'])),
                    gain=gain,valid_e=valid_e,protected=r['protect'],risk=r['risk'],batches=r['batches'],
                    raw=r['raw'],unique=r['unique'],evaluated=r['evaluated'],bench=r['benchmark'],
                    evaluation_s=r['eval_s'],raw_evaluation_s=r['raw_eval_s'],
                    generation_s=r['generation_s'],apply_s=r['apply_s'],diagnostics_s=r['diagnostic_s']))
        f=read(path/'final.json')
        assert f['selected']==1064 and f['matched']==100
        val=[r['validation']['top1'] for r in hist[104:]]
        curves.extend(dict(seed=seed,arm=arm,epoch=i,val=v) for i,v in enumerate(val))
        end.append(dict(seed=seed,arm=arm,pruned=f['pruned']['top1'],final=f['finetuned']['top1'],
            mac=100*(1-f['compact']['conv_linear_macs']/meta['initial']['conv_linear_macs']),
            params=100*(1-f['compact']['params']/meta['initial']['params']),
            v1_5=st.mean(val[1:6]),v6_10=st.mean(val[6:11]),v11_20=st.mean(val[11:21]),
            changes=sum(r['changed'] for r in updates.values()),movement=sum(r['step_l1'] for r in updates.values()),
            s1=len(used.intersection(range(448,464))),s2=len(used.intersection(range(784,816))),
            s3=len(used.intersection(range(1424,1488))),alpha=hist[104]['alpha'],
            worst=max(hist[i+4]['validation']['top1']-hist[i+5]['validation']['top1'] for i in range(80,100)),
            prune_seconds=sum(e['seconds'] for e in hist[:105]),ft_seconds=sum(e['seconds'] for e in hist[105:]),
            rev=meta['rev']))
        if arm in 'EFGH':
            bench=[r for r in search.values() if r['benchmark']]
            assert bench
            overhead=sum(r['generation_s']+r['apply_s'] for r in bench)
            timings.append(dict(seed=seed,arm=arm,n=len(search),benchmark=len(bench),
               raw=sum(r['raw']*r['batches'] for r in search.values()),
               unique=sum(r['unique']*r['batches'] for r in search.values()),
               actual=sum(r['evaluated']*r['batches'] for r in search.values()),
               skip=sum(not r['evaluated'] for r in search.values()),
               raw_eval=sum(r['raw_eval_s'] for r in bench),dedup_eval=sum(r['eval_s'] for r in bench),
               raw_core=overhead+sum(r['raw_decision_s'] for r in bench),
               dedup_core=overhead+sum(r['decision_s'] for r in bench),
               eval_s=sum(r['eval_s'] for r in search.values()),
               core_s=sum(r['generation_s']+r['apply_s']+r['decision_s'] for r in search.values()),
               diag_s=sum(r['diagnostic_s'] for r in search.values())))
save('endpoints',end);save('timing',timings);save('periods',periods);save('validation',curves)
save('shadow',shadow);save('admission',admission)
def vals(arm,key):
    return [r[key] for r in end if r['arm']==arm]
effects=[]
for a,b in ('EC','ED','FE','GF','HF','HG','FC','FD','GC','GD','HC','HD'):
    for key in ['final','pruned','mac','params','v1_5','v6_10','v11_20','worst']:
        effects.append(dict(left=a,right=b,metric=key,**ci([x-y for x,y in zip(vals(a,key),vals(b,key))])))
save('effects',effects)
local=[]
for a,b in contrasts:
    r=[t for t in shadow if t['left']==a and t['right']==b]
    local.append(dict(left=a,right=b,total=len(r),changed=sum(t['different'] for t in r),
        better=sum(t['gain']>1e-7 for t in r),worse=sum(t['gain']< -1e-7 for t in r),
        **ci([st.mean(t['gain'] for t in r if t['seed']==s) for s in seeds])))
save('local',local)
L=['# ResNet-110 / CIFAR-100 候选搜索实验','',
   '原 RMS 等权 C、零阶 D 沿用第四阶段记录。新增 E 直接搜索，F 要求下降 2%，G 保护共享通道且普通候选需下降 1.5%，H 保护共享通道且普通候选需下降 2% 并至少 75% 微批改善。五个配对种子，均匀剪枝。','',
   '|方法|剪后 Top-1|微调末轮 Top-1|MACs 降幅|参数降幅|平均换组期数|','|---|---:|---:|---:|---:|---:|']
for a in arms:
    L.append('|'+a+'|'+'|'.join(fmt(vals(a,k)) for k in ['pruned','final','mac','params','changes'])+'|')
L+=['','## 末轮逐种子测试精度','','|种子|C|D|E|F|G|H|','|---|---:|---:|---:|---:|---:|---:|']
for i,s in enumerate(seeds):
    L.append(f'|{s}|'+ '|'.join(f"{vals(a,'final')[i]:.2f}" for a in arms)+'|')
L+=['','## 配对差值（百分点）','','|对比|均差|95% t 区间|正 / 负|','|---|---:|---:|---:|']
for r in effects:
    if r['metric']=='final':
        L.append('|{left}−{right}|{mean:+.3f}|[{low:+.3f}, {high:+.3f}]|{win} / {loss}|'.format(**r))
L+=['','## 搜索计时与独立硬掩码损失','','|组|微批前向原始→实际|评估加速|搜索核心加速|每次训练搜索核心秒数|改善/恶化|保护次数|',
    '|---|---:|---:|---:|---:|---:|---:|']
for a in 'EFGH':
    t=[r for r in timings if r['arm']==a]
    def total(k):return sum(r[k] for r in t)
    z=[r for r in admission if r['arm']==a]
    L.append(f"|{a}|{total('raw')}→{total('actual')}|{total('raw_eval')/total('dedup_eval'):.2f}×|{total('raw_core')/total('dedup_core'):.2f}×|{total('core_s')/5:.2f}|{sum(r['gain']>1e-7 for r in z)} / {sum(r['gain']< -1e-7 for r in z)}|{sum(bool(r['protected']) for r in z)}|")
L+=['','每五期在相同模型和微批上实际运行两种评估方式，核对结果。核心耗时对两侧计入相同的候选生成、建立索引及提交开销，不含日志、独立诊断、正常网络训练。仅有原集合时省略评估。原始总轮次耗时含重复计时和诊断开销，不可据此推断端到端加速。','',
    '## 同状态决策对照','','|对比|不同决定数|改善/恶化|平均诊断损失下降|','|---|---:|---:|---:|']
for r in local:
    L.append('|{left}−{right}|{changed}|{better} / {worse}|{mean:+.7f}|'.format(**r))
L+=['','gain 为只接受正改善，plain15 为 1.5% 阈值，guard2 为结构保护加 2% 阈值，vote2 为 2% 阈值加 75% 投票。正数代表左侧诊断损失更低。保护分支仅要求搜索损失下降并禁止新增共享组。局部替代方案不写回，不代表独立训练。','',
    '每组的五个种子共用初始权重和固定分区。区间未作多重检验校正。E 与 D 的差异包含直接继承候选权重和去掉 EMA 等变化。G、H 与 F 的完整训练差异不能单独归因为结构保护。实际 MACs 会随结构变化。']
L.append(f"历史 F/G/H 轨迹有 {sum(not r['valid_e'] for r in admission)} 条 E 影子选择将额外基准当作第 11 个候选，相关局部对比已剔除。正式 E 均为十选一。")
Path('report.md').write_text('\n'.join(L),encoding='utf8')
