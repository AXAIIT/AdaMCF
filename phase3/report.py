"""Export validated seed-level measurements and paired, two-sided Student intervals."""
from collections import Counter
from pathlib import Path
import csv
import json
import math
import statistics as stats
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'phase2'))
from analyze import rows, read


def save(name,records):
    with Path(name+'.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def mean_sd(v):
    return f'{stats.mean(v):.2f} ± {stats.stdev(v):.2f}'


def report():
    protocol=read(Path('protocol.json'))
    assert not protocol['smoke'] and Path('status').read_text().strip()=='PASSED'
    dev=read(Path('dev.json'))
    results=read(Path('confirm.json'))
    choice=read(Path('selection.json'))['chosen']
    assert len(dev)==12 and len(results)==25
    save('seed_metrics',dev+results)
    quota=[]
    trace=[]
    for r in dev+results:
        d=Path(r['stage'])/str(r['seed'])/r['label']
        e=rows(d/'diagnostics/zo.jsonl')
        commits=[t for t in e if t['event']=='commit']
        assert len(commits)==100 and all(t['match'] for t in commits)
        assert Counter(len(t['selected']) for t in commits)=={10:36,11:64}
        for i,t in enumerate(commits):
            quota.append(dict(stage=r['stage'],seed=r['seed'],label=r['label'],period=i+1,
                              quota=t['quota'],actual=len(t['selected']),match=t['match']))
        for t in rows(d/'paired.jsonl'):
            before=t['decisions']['before']
            for k,v in t['decisions'].items():
                if k=='before':
                    continue
                trace.append(dict(stage=r['stage'],seed=r['seed'],label=r['label'],period=t['period']+1,
                    trial=k,replacements=len(set(v['selected'])-set(before['selected'])),
                    displacement=sum(abs(x-y) for x,y in zip(v['alpha'],before['alpha'])),
                    held_delta=v['mean']-before['mean']))
    save('period_quota',quota)
    save('trials',trace)
    lines=['# ResNet-110 / CIFAR-100 均匀剪枝与硬掩码学习率消融','',
           f"训练版本 {protocol['rev']}。每次运行预热 5 轮、剪枝 100 轮、物理压缩、微调 100 轮。每 25 期删除 266 组，总计 1,064 组。所有组使用同一个起始模型和固定分区，训练顺序与增强按种子配对。",'',
           '## 开发阶段 · 只使用验证集','',
           '改变的是准则融合权重 α 的学习率。按三个开发种子的末轮验证准确率选择一个较低学习率，平分时先看平均验证损失，再取较大学习率。0.02 始终作为原始对照进入独立验证。','',
           '|α 学习率|42|43|44|微调末轮均值 ± SD|平均 MACs 降幅 %|平均累计 L1 位移|平均换组周期数|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for lr in protocol['alpha_grid']:
        g=sorted([r for r in dev if r['alpha_lr']==lr],key=lambda r:r['seed'])
        assert [r['seed'] for r in g]==protocol['dev'] and all(r['split']=='validation' for r in g)
        v=[r['val_final'] for r in g]
        av=lambda k:stats.mean(r[k] for r in g)
        lines.append(f"|{lr}|"+'|'.join(f'{x:.2f}' for x in v)+
                     f"|{mean_sd(v)}|{av('mac_drop'):.2f}|{av('movement'):.4f}|{av('changed'):.1f}|")
    names={'hard':'硬掩码 0.02','reduced':f'硬掩码 {choice}','soft':'软掩码 ρ=0.7','uniform':'固定等权','random':'随机翻转硬差分'}
    lines+=['','## 确认阶段 · 独立训练种子与官方测试集','',
            '各列均为五个种子的均值 ± 样本标准差。精度与资源降幅单位为 %。只统计卷积和全连接 MACs。','',
            '|方法|剪后 Top-1|末轮 Top-1|MACs 降幅|参数降幅|累计 L1 位移|换组周期数|',
            '|---|---:|---:|---:|---:|---:|---:|']
    groups={}
    for k,name in names.items():
        g=sorted([r for r in results if r['label']==k],key=lambda r:r['seed'])
        assert [r['seed'] for r in g]==protocol['confirmation'] and all(r['split']=='test' for r in g)
        groups[k]=g
        lines.append('|'+name+'|'+'|'.join(mean_sd([r[key] for r in g]) for key in
                    ['pruned','final','mac_drop','param_drop','movement','changed'])+'|')
    lines+=['','### 微调末轮逐种子 Top-1','', '|种子|'+'|'.join(names.values())+'|','|---|---:|---:|---:|---:|---:|']
    for i,seed in enumerate(protocol['confirmation']):
        lines.append(f'|{seed}|'+ '|'.join(f"{g[i]['final']:.2f}" for g in groups.values())+'|')
    lines+=['','### 末轮配对差值','',
            '差值按前者减后者计算，单位为百分点。区间为双侧 95% 配对 t 区间，5 个种子、4 个自由度。未做多重比较校正。','',
            '|对比|均差|95% 区间|胜 / 平 / 负|','|---|---:|---:|---:|']
    pairs=[]
    for left,right in [('reduced','hard'),('soft','reduced'),('soft','hard'),('soft','uniform'),
                       ('reduced','uniform'),('hard','uniform'),('hard','random'),('soft','random')]:
        for metric in ('pruned','final','mac_drop','param_drop'):
            dif=[x[metric]-y[metric] for x,y in zip(groups[left],groups[right])]
            avg=stats.mean(dif)
            half=2.7764451051977987*stats.stdev(dif)/math.sqrt(5)
            win,tie=sum(x>0 for x in dif),dif.count(0)
            pairs.append(dict(left=left,right=right,metric=metric,mean=avg,lower=avg-half,upper=avg+half,
                              win=win,tie=tie,loss=5-win-tie,**dict(zip(map(str,protocol['confirmation']),dif))))
            if metric=='final':
                lines.append(f'|{names[left]} − {names[right]}|{avg:+.3f}|[{avg-half:+.3f}, {avg+half:+.3f}]|{win} / {tie} / {5-win-tie}|')
    save('paired_differences',pairs)
    lines+=['','## 零阶方向与实际决策','',
            '参考值为独立诊断集上的硬掩码差分。先计算各训练种子中双非零坐标的同号率，再对五个比例取均值。换组后损失按新减旧计算，负值代表改善。','',
            '|组别|同号率 %|双非零坐标合计|换组后改善 / 恶化 / 平|全更新平均损失差|',
            '|---|---:|---:|---:|---:|']
    for k in ('hard','reduced','soft'):
        g=groups[k]
        sign=[100*r['same']/(r['same']+r['opposite']) for r in g]
        changes=[t['held_delta'] for t in trace if t['stage']=='confirm' and t['label']==k
                 and t['trial']==g[0]['arm'] and t['replacements']]
        wins,loses=sum(x< -1e-7 for x in changes),sum(x>1e-7 for x in changes)
        lines.append(f"|{names[k]}|{mean_sd(sign)}|{sum(r['same']+r['opposite'] for r in g)}|{wins} / {loses} / {len(changes)-wins-loses}|{stats.mean(r['delta'] for r in g):+.7f}|")
    lines+=['','同一训练的周期与坐标并非独立重复。结果反映同一预训练模型、同一数据分区下的训练随机性。预训练时可能见过诊断及验证样本。不同结构即使删除相同数量的组，实际计算量也可能不同。随机方向对照采用硬掩码 0.02 的差分，不能单独隔离软掩码方向的效应。']
    Path('report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    report()
