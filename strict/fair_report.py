"""Self-contained viewer for all measured target/tolerance pairs."""

import csv
import json
from zipfile import ZipFile

from grid import out
from guard import authorize

authorize()


def read(k):
    with (out / (k + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


data = {"overview": read("overview"), "rows": read("by_method")}
page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>公共预算 · 五方法比较</title>
<style>body{background:#f1f5f8;color:#18334e;font:16px/1.72 system-ui;max-width:1120px;padding:2%;margin:auto}section{background:white;border-radius:16px;padding:22px;margin:16px 0}small{color:#466585}table{font-size:14px;border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid #dae3eb;padding:6px}div{overflow:auto}.hot,tr:hover{background:#e2f6f0}select{font-size:16px;padding:7px}b{color:#007364}h2{font-size:20px}svg{width:100%;max-height:270px}#list tr{cursor:pointer}</style>
<small>ResNet-56　/　CIFAR-10　/　Seed 42　/　仅冻结评价</small><h1>公共双预算对五种方法的影响</h1>
<p>以任意两方法的差值都不超过 0.5 个百分点为目标，各自对目标允许 ±0.25。优先压低最坏终点换组数时采用 <b>50.90% / 56.25%</b>。若更关注累计干预，可对照 <b>51% / 56%</b>。两者仍存在方法间偏差。这里没有新训练精度。</p>
<section><label>目标与容差　<select id="choice"></select></label><p id="sum"></p><div id="detail"></div>
<p>理论最少为给定共享结构的事后下界。累计计入反复调整，终点只计与原删除集合的单侧差。转场宽度为第二、三阶段首块的内部通道数。</p>
<h2>独立诊断交叉熵变化</h2><select id="mode"><option value="path">逐期回放终点一次性施加</option><option value="step">当前周期小预算</option><option value="ten">未来 10 期合并删除</option><option value="finish">当前得分直接剪完</option></select>
<select id="epoch"><option>70</option><option selected>80</option><option>90</option></select> 期后冻结
<svg id="bars" viewBox="0 0 1000 260"></svg><p>负值代表干预后损伤减小。每行与该方法自己的无约束方案相减。缺失表示该模式未测或该前缀已不可达。横轴范围按当前选择调整。冻结时跳过中间恢复，尤其不能用合并删除的结果推断微调精度。</p><div id="freedom"></div>
<p>每期按删除集合去重后累加。若候选全部须修复，该期原候选直接可用数为零。修复后同结构可能按不同权重分化。偏离原轨迹后沿用的历史评分可能包含已归零的通道。</p></section>
<section><h2>14 套目标与容差组合</h2><p>点击任一行切换。最大差值是五组实际减少率的极差，单位为百分点。诊断列为最坏额外 CE，只有五组均可评价时显示。</p><div id="list"></div></section>
<section><h2>口径与限制</h2>
<p>五组均为 100 期删除 536 组，保留各自共享结构。A 为等权，B 仅激活 RMS，C 为预选固定权重，S 动态单选，G21 三准则动态网格。THOP 稠密基准 255,231,232 FLOPs 和 853,018 个参数。</p>
<p>初始网格 FLOPs 减少 43%–55%，参数减少 52%–61%，步长 0.25 个百分点。按单次换组的最大资源变化给出下界。宽容差和窄容差分别对下界 ≤44 和 ≤48 的 261、455 点逐期回放，其他点不能降低已找到的最坏终点差。紧容差下再对 50.5%–51.5% 和 55.9%–56.4% 按 0.05 细化 231 点。按最大终点差、最大干预期数、终点差之和依次比较。没有连续全域最优保证。</p>
<p>15 个历史检查点，500 张搜索、另外 2,500 张诊断。均使用已有权重和准则矩阵，不更新 BN。筛选和诊断来自同一随机种子，诊断图像跨预算复用，细化阶段属于探索性分析。独立实验分支，使用前须告知用户。</p></section>
<script>const data=DATA,el=id=>document.getElementById(id),f=(v,n=3)=>v===''?'—':Number(v).toFixed(n),options=data.overview;
function table(name,head,rows){el(name).innerHTML='<table><thead><tr>'+head.split(' ').map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(v=>'<tr>'+v.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
for(let x of options)el('choice').add(new Option(x.F+'% / '+x.P+'%　±'+x.tol+' pp',x.key));el('choice').value='tight_fine_U';
function draw(){const k=el('choice').value,rr=data.rows.filter(r=>r.key===k),b=options.find(r=>r.key===k);
el('sum').textContent='五组最大 FLOPs 差 '+f(b.span_Fcut)+' pp，最大参数差 '+f(b.span_Pcut)+' pp。合计干预 '+b.sum_events+' 期，最大终点换组 '+b.max_changes+' 组。';
table('detail','方法 FLOPs减少% 参数减少% 理论最少 首次干预 干预期数 累计 终点 转场宽度',rr.map(r=>[r.arm,f(r.Fcut),f(r.Pcut),r.minimum,r.first||'—',r.events,r.cumulative,r.changes,r.stage2+' / '+r.stage3]));
table('freedom','方法 原始结构 直接可行 修复后结构 需全修复期数 存在历史失配期数',rr.map(r=>[r.arm,r.raw,r.viable,r.fixed,r.blocked,r.stale]));
table('list','FLOPs% 参数% 容差 最大F差 最大P差 最大换组 总换组 总期数 70期最坏 80期最坏',options.map(r=>[r.F,r.P,r.tol,f(r.span_Fcut),f(r.span_Pcut),r.max_changes,r.sum_changes,r.sum_events,f(r.worst70),f(r.worst80)]));
document.querySelectorAll('#list tbody tr').forEach((r,i)=>{r.className=options[i].key===k?'hot':'';r.onclick=()=>{el('choice').value=options[i].key;draw()}});
let key=el('mode').value+el('epoch').value+'_difference',scale=Math.max(.001,...rr.map(r=>Math.abs(+r[key]))),s='<path d="M495 0V255" stroke="#405677"/>';
rr.forEach((r,i)=>{let v=r[key],y=i*51+10,w=340*(+v)/scale;s+='<text x="10" y="'+(y+20)+'">'+r.arm+'</text><rect x="'+(495+Math.min(0,w))+'" y="'+y+'" width="'+Math.abs(w)+'" height="26" fill="'+(w>0?'#c75739':'#098575')+'"/><text x="866" y="'+(y+20)+'">'+f(v,6)+'</text>'});el('bars').innerHTML=s}
document.onchange=draw;draw()</script></html>"""
(out / "report.html").write_text(
    page.replace("DATA", json.dumps(data)), encoding="utf8"
)
with ZipFile(out / "fair56.zip", "w", 8) as z:
    for p in [
        out / "report.html",
        *out.glob("*.csv"),
        *out.glob("*targets.json"),
        *out.glob("*frozen/measured/*.json"),
        *out.glob("*frozen/monitor.log"),
    ]:
        z.write(p, p.relative_to(out))
with ZipFile(out / "fair56.zip") as z:
    assert z.testzip() is None
