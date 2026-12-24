"""Generate the completed-run comparison and paired decision audit."""
import csv
import json
import statistics
from pathlib import Path
from analyze import rows,read,analyze

arms=['hard','soft','uniform','random']
labels=['硬掩码','软掩码 0.7','固定等权','硬掩码随机翻转方向']
data={a:analyze(Path(a)) for a in arms}
def percent(x):
    return '无可比项' if x is None else f'{100*x:.2f}%'

def write_table(name,items):
    with open(name,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)

meta=read(Path('hard/meta.json'))
assert not meta['smoke']
assert meta['pruning_schedule']=='uniform'
quota_rows=[dict(period=j,planned=(1064*j+50)//100-(1064*(j-1)+50)//100,
                 cumulative=(1064*j+50)//100) for j in range(1,101)]
text=['# AdaMCF 第二阶段 GPU 实验 · 均匀剪枝预算', '',
      f"训练版本 {meta['rev']}，随机种子 {meta['seed']}，模型 ResNet-110，数据集 CIFAR-100。",'',
      '四组均采用累计均匀取整，每 25 期删除 266 组。固定等权指五个准则的融合权重。四条轨迹各执行 5 轮预热、100 轮剪枝和 100 轮微调。以下为独立测试集固定终点。', '',
      '|组别|剪后 Top-1|微调末轮 Top-1|卷积与全连接 MACs 降幅|参数降幅|删除组数|预算缺口|',
      '|---|---:|---:|---:|---:|---:|---:|']
endpoints=[]
periods=[]
for a,label in zip(arms,labels):
    path=Path(a)
    info=read(path/'meta.json')
    assert all(info[k]==meta[k] for k in ['rev','seed','checkpoint','quotas','initial','model_source'])
    f=data[a]['final']
    assert f['matched']==100 and len(rows(path/'epochs.jsonl'))==205
    macs,params=[1-f['compact'][k]/info['initial'][k] for k in ['conv_linear_macs','params']]
    pr,ft=f['pruned']['top1'],f['finetuned']['top1']
    endpoints.append(dict(arm=a,pruned=pr,finetuned=ft,mac_reduction=macs,param_reduction=params,
                          selected=f['selected'],shortfall=f['shortfall']))
    text.append(f"|{label}|{pr:.2f}|{ft:.2f}|{percent(macs)}|{percent(params)}|{f['selected']}|{f['shortfall']}|")
    events=rows(path/'diagnostics/zo.jsonl')
    assert all(r['match'] for r in events if r['event']=='commit')
    commits=[r for r in events if r['event']=='commit']
    assert len(commits)==100 and info['pruning_schedule']=='uniform'
    for j,r in enumerate(commits):
        count=len(r['selected'])
        assert j==r['period'] and count==r['quota']==quota_rows[j]['planned'] and r['shortfall']==0
        quota_rows[j][a]=count
    if a not in ('hard','soft'):
        continue
    paired=rows(path/'paired.jsonl')
    assert len(paired)==sum(r['event']=='update' for r in events)
    for r in paired:
        base=r['decisions']['before']
        for k,d in r['decisions'].items():
            if k=='before':
                continue
            periods.append(dict(trajectory=a,period=r['period'],trial=k,
                replacements=len(set(d['selected'])-set(base['selected'])),
                alpha_l1=sum(abs(u-v) for u,v in zip(d['alpha'],base['alpha'])),
                delta=d['mean']-base['mean']))
write_table('quotas.csv',quota_rows)
write_table('endpoints.csv',endpoints)
write_table('decisions.csv',periods)
text.extend(['','## 同状态方向诊断','',
  '以独立诊断样本上的硬掩码损失为参照。损失差为更新后减更新前，负值较好。方向同号率只统计双方非零的坐标。', '',
  '|轨迹|试探方案|更新次数|换组次数|改善 / 恶化|平均损失差|同号率|双非零坐标数|',
  '|---|---|---:|---:|---:|---:|---:|---:|'])
for a in arms[:2]:
    for k,r in data[a]['paired'].items():
        den=r.get('same',0)+r.get('opposite',0)
        text.append(f"|{a}|{k}|{r['trials']}|{r['changed']}|{r['wins']} / {r['losses']}|{r['mean_delta']:+.7f}|{percent(r.get('same_rate'))}|{den or '—'}|")
text.extend(['','## 同一周期训练后的恢复结果',''])
for a in arms[:2]:
    for k,v in data[a]['recovery'].items():
        text.append(f"- {a} 轨迹的 {k} 方案相对冻结当期权重的平均损失差为 {v['mean_delta']:+.7f}，共 {v['n']} 个周期。")
text.extend(['','## 终点差值',''])
for metric in ('pruned','finetuned'):
    vals={r['arm']:r[metric] for r in endpoints}
    for a,b in [('soft','hard'),('hard','random'),('hard','uniform'),('soft','uniform')]:
        text.append(f"- {metric} 阶段 {a} 减 {b} 为 {vals[a]-vals[b]:+.2f} 个百分点。")
text.extend(['','同一训练轨迹内各周期存在相关性。此次仅一个种子，预训练模型可能见过诊断样本。请结合实际资源降幅解读终点差值，不能据此认定统计显著、等效或普遍最优。'])
Path('report.md').write_text('\n'.join(text)+'\n',encoding='utf8')

# Compare sets directly. Equal losses alone do not establish identical structures.
text.extend(['','## 候选集合与实际更新幅度','',
             '同一状态下比较软硬试探，配对步长取两个实际 L1 位移中的较小值。两者都大于 1e−7 时才计入匹配对照。', '',
             '|参考轨迹|未匹配时选择不同|匹配后选择不同|实际累计 L1 位移|实际更新相对随机试探的胜 / 负 / 平|',
             '|---|---:|---:|---:|---:|'])
for a in ('hard','soft'):
    experiments=rows(Path(a)/'paired.jsonl')
    def compare(x,y):
        pairs=[r['decisions'] for r in experiments if x in r['decisions'] and y in r['decisions']]
        diff=sum(set(t[x]['selected'])!=set(t[y]['selected']) for t in pairs)
        return f'{diff}/{len(pairs)}'
    movement=sum(r['step_l1'] for r in rows(Path(a)/'diagnostics/zo.jsonl') if r['event']=='update')
    delta=[r['decisions'][a]['mean']-r['decisions']['random']['mean'] for r in experiments]
    wins=sum(v < -1e-7 for v in delta)
    losses=sum(v > 1e-7 for v in delta)
    text.append(f"|{a}|{compare('hard','soft')}|{compare('hard_matched','soft_matched')}|{movement:.5f}|{wins} / {losses} / {len(delta)-wins-losses}|")
text.extend(['','匹配试探沿用同一历史 EMA，只改变当前步骤。随机试探基于硬掩码梯度，不能替代完整的软掩码随机方向训练。','',
             '## 各轨迹最终删除集合的差异',''])
sets={}
for a in arms:
    sets[a]={i for r in rows(Path(a)/'diagnostics/zo.jsonl') if r['event']=='commit' for i in r['selected']}
    assert len(sets[a])==data[a]['final']['selected']
for i,a in enumerate(arms):
    for b in arms[i+1:]:
        text.append(f'- {a} 相对 {b} 独有 {len(sets[a]-sets[b])} 个删除组，反向为 {len(sets[b]-sets[a])} 个。')
Path('report.md').write_text('\n'.join(text)+'\n',encoding='utf8')
