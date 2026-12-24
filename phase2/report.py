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
text=['# AdaMCF 第二阶段 GPU 实验', '',
      f"训练版本 {meta['rev']}，随机种子 {meta['seed']}，模型 ResNet-110，数据集 CIFAR-100。",'',
      '四条轨迹各执行 5 轮预热、100 轮剪枝和 100 轮微调。以下为独立测试集固定终点。', '',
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
