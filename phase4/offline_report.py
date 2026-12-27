"""Build a reader-facing summary from offline_search.py outputs."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
d=Path('search')
def read(n):return list(csv.DictReader(open(d/(n+'.csv'),encoding='utf-8-sig')))
data={(r['rule'],r['scope']):r for r in read('summary')}
labels={'ZO':'原零阶更新','direct':'直接搜索','t2':'阈值 2%','vote75':'微批 75%','protect_gain':'仅保护共享组','hybrid0_t1.5':'保护 + 1.5%','hybrid75_t2':'保护 + 2% + 75%','hybrid0_t3':'保护 + 3%'}
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
fig,axes=plt.subplots(1,2,figsize=(13,4.9),layout='constrained')
for ax,key,title,color in zip(axes,['net','harm'],['独立诊断损失净下降之和（越大越好）','恶化事件损失增量之和（越小越好）'],['#007c77','#b85637']):
 vals=[float(data[k,'all'][key]) for k in labels]
 ax.barh(list(labels.values()),vals,color=color,height=.61);ax.invert_yaxis()
 ax.set_title(title,loc='left');ax.set_xlim(0,max(vals)*1.22)
 for i,v in enumerate(vals):ax.text(v,i,f' {v:.4f}',va='center')
 ax.spines[['right','top','bottom']].set_visible(False);ax.set_xticks([])
fig.savefig(d/'benefit.png',dpi=150)
L=['# D 组候选搜索离线回放','',
'以每个周期更新前的原删除集合为基准，比较硬掩码交叉熵。单周期收益为基准诊断损失减所选方案诊断损失。净收益为各周期收益之和，恶化量只累加负收益的绝对值。两者均非准确率或训练累计损失。绝对差 ≤ 1e−7 记持平。','',
'![收益与风险](benefit.png)','',
'## 可复核口径','',
'数据为 5 个种子 × 100 期 × 10 个候选。按同一周期内删除 ID 集合去重，剩 1,271 条。200 期没有不同选择，8 期未观测原计划的搜索损失。每个候选搜索用 1–4 个微批，诊断用另外 4 批。候选搜索损失用于选组，诊断损失仅用于回放打分和跨种子参数比较。诊断池跨周期复用。需要基准却缺失的策略保留原计划，common 限 477 个有基准且有 4 批的周期。','',
'直接搜索取十个候选中硬搜索均值最小者，平分按记录顺序。阈值为相对原计划的搜索损失下降比例。微批规则至少有三批，要求至少指定比例的批次出现严格改善，同时均值改善。SE 要求配对损失改善均值大于 1 或 2 倍样本标准误，仅用作启发式规则。先筛选再取最低搜索均值。','',
'结构保护方案禁止新增任何共享组删除。优先找能够保住原计划中至少一个共享通道、且搜索均值改善的候选。保护优先分支不额外要求百分比或投票。若没有，普通替换按阈值与可选的投票条件接受。没有通过者维持原计划。不是永久禁止删除共享通道。','',
'## 主要结果','',
'|方案|换组|改善|恶化|净收益|恶化量|最坏恶化|保护次数|','|---|---:|---:|---:|---:|---:|---:|---:|']
for k,n in labels.items():
 r=data[k,'all']
 L.append(f"|{n}|{r['changes']}|{r['wins']}|{r['losses']}|"+'|'.join(f'{float(r[v]):.5f}' for v in ['net','harm','worst'])+f"|{r['protect']}|")
L+=['','## 如何选策略','',
'优先控制严重损伤时，保护 + 2% + 75% 是平衡候选。相较直接搜索，它把恶化量降低约 92.8%，但平均净收益差的五种子配对区间跨零。若强调最简规则，普通 2% 已很接近，投票额外作用有限。保护 + 1.5% 的总收益最高；3% 的零恶化只在 24 次接受中观察到，并非安全保证。','',
'13 个共享保护机会全部改善，收益合计 1.63338。另 487 个没有安全保护候选的周期中，保护 + 2% + 75% 改善 19 次、恶化 7 次、净收益 0.18681。种子 104 没有这种保护机会。事件集中在少量 Layer1 组，不能跨模型泛化。','',
'按种子留一，每折只按其他四个种子的净收益选择普通阈值与微批比例。结构策略五折均选 1.5% 且不加投票，留出合计 41 胜 12 负；无结构策略 44 胜 18 负。规则设计已参考同一批历史数据，留一只隔离选参，不能替代外部确认。','',
'## 文件索引','',
'summary.csv 汇总各规则。scope=internal 表示无安全共享保护候选的周期，不能理解为一定没有共享组。events.csv 记录每个方案的换组和独立损失差 delta（新减旧）。unique_candidates.csv 保存去重候选及每批损失。seeds.csv 为逐种子结果。folds.csv 和 heldout_events.csv 为留一验证。comparisons.csv 为每期净收益差与五个种子配对 t 区间。oracle 通过诊断标签选组，仅代表候选池加原计划的回放上界。','',
'所有替代决策均从原 D 轨迹重新出发，没有写回权重或结构。未测试梯度、EMA、结构恢复和最终精度的连锁变化。相同组数不保证相同 MACs。']
(d/'report.md').write_text('\n'.join(L),encoding='utf8')
