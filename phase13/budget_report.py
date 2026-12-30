"""Build standalone explorer from budget.py CSV outputs."""

import csv
import json
from pathlib import Path
from zipfile import ZipFile

out = Path("budget")


def read(name):
    with (out / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


series = {}
for r in read("trajectory"):
    series.setdefault(r["arm"], [[0, 0]]).append([float(r["Fcut"]), float(r["Pcut"])])
data = {"series": series, "natural": read("natural"), "solutions": read("solutions")}
page = """<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>G21 双预算复核</title>
<style>body{font:16px/1.7 system-ui;max-width:1110px;margin:auto;padding:3%;background:#f2f6fa;color:#14304b}section{margin:18px 0;background:white;border-radius:16px;padding:22px}small{color:#526379}b{color:#007768}table{width:100%;white-space:nowrap;border-collapse:collapse;font-variant-numeric:tabular-nums;text-align:right;font-size:14px}td,th{padding:5px;border-bottom:1px solid #dce5ed}tr:hover,.on{background:#e6f6f2}select{font-size:16px;padding:5px}input{width:65%;vertical-align:middle}svg{width:100%}div{overflow:auto}h2{font-size:20px}</style>
<small>ResNet-56　/　CIFAR-10　/　Seed 42　/　1,000 个已记录周期</small>
<h1>哪些结构可以同时匹配 G21？</h1>
<p>基准为 124,723,968 FLOPs 与 382,362 个参数，对应 51.133% 与 55.175% 的减少率。10 组实测终点均与 THOP 一致。下文以百分点表示容差，离线结构没有重新训练。</p>
<section><label>方法 <select id="arm"></select></label>　<label>两项各允许 ± <select id="tol"><option>0</option><option>0.1</option><option>0.3</option><option selected>0.5</option><option>1</option></select> 个百分点</label>
<p>蓝色为 <b>FLOPs 减少率</b>，橙色为参数减少率。细虚线表示 G21 同期值，水平色带为最终目标区间。</p>
<svg viewBox="0 0 1010 365" id="chart"></svg>
<input type=range min=0 max=100 value=100 id="t"><b id="period"></b><p id="desc"></p></section>
<section><h2>原轨迹与结构可行性</h2><div><table><thead><tr><th>方法</th><th>最近期</th><th>最大偏差</th><th>最少换组</th><th>可保留前缀</th><th>最晚干预期</th><th>晚干预换组</th><th>最少换组后各阶段内部宽度</th></tr></thead><tbody id="tb"></tbody></table></div>
<p>最近期使两项绝对偏差中较大的一项最小。最少换组按最终删除集合单侧差计数，前缀为达到最少换组时可原样保留的最长连续周期数。晚干预允许增加换组数。点击方法行可切换曲线。</p>
<p id="info"></p></section>
<section><h2>如何保留空间选择</h2><p>保留各方法自己的共享组、每层至少一个通道及 536 组总预算。按同等删除成本合并成五类，分别是第一阶段全部内部通道、第二阶段首块和其余块、第三阶段首块和其余块。对每种共享宽度，枚举五类剩余数量，精确计算卷积、BN 和分类层的 FLOPs 与参数。候选成本相同的组仍由各方法排序。</p>
<p>若本期提案执行后至少有一个达标终点可以仅靠继续删除达到，保留该提案。否则对每个候选分别做最少替换并在新结构上重新评价。控制组和动态方法共用相同约束。历史最优修复用了未来结构信息，不能直接作为在线成绩。非零容差能保留更多跨阶段选择。只对比 G21 目标会偏向 G21，建议加独立预算复核。</p>
<p>CSV 中 examples 仅为可行结构示例，不能用来估算精度。boundary 中的损失差只对应第一次受限时已记录的备选结构与当时原方案，负值表示改善。并列与重复结构已按日志去重。没有记录的替代方案不推算损失。</p></section>
<script>const data=DATA,get=k=>document.getElementById(k),names=Object.keys(data.series),x=i=>55+9.15*i,y=v=>325-v*4.85;names.forEach(n=>get('arm').add(new Option(n,n)));get('arm').value='C';
function draw(){let a=get('arm').value,t=+get('t').value,tol=+get('tol').value,base=data.series.G21[100],u=data.series[a][t],s='';
for(let i=0;i<=60;i+=10)s+='<path stroke="#dde5ed" d="M55 '+y(i)+'H970"/><text x="10" y="'+(y(i)+4)+'">'+i+'%</text>';
for(let i=0;i<=100;i+=10)s+='<text x="'+(x(i)-8)+'" y="354">'+i+'</text>';
['#1763a9','#c35d21'].forEach((c,j)=>{s+='<rect x="55" y="'+y(base[j]+tol)+'" width="915" height="'+Math.max(1,9.7*tol)+'" fill="'+c+'" opacity=".17"/>';for(const n of ['G21',a])s+='<polyline fill="none" stroke="'+c+'" stroke-width="'+(n===a?3:1.5)+'" stroke-dasharray="'+(n===a?'none':'5 5')+'" points="'+data.series[n].map((v,i)=>x(i)+','+y(v[j])).join(' ')+'"/>';s+='<circle cx="'+x(t)+'" cy="'+y(u[j])+'" r="6" fill="'+c+'"/>'});
get('chart').innerHTML=s;get('period').textContent=' 第 '+t+' 期　'+u.map(z=>z.toFixed(3)+'%').join(' / ');get('desc').textContent='相对于 G21 终点，FLOPs 与参数减少率分别偏差 '+u.map((z,i)=>(z-base[i]).toFixed(3)).join('、')+' 个百分点。';
get('tb').innerHTML='';for(let r of data.natural){let v=data.solutions.find(z=>z.arm===r.arm&&+z.tol===tol),row=get('tb').insertRow();row.className=r.arm===a?'on':'';row.onclick=()=>{get('arm').value=r.arm;draw()};for(let z of [r.arm,r.nearest,(+r.worst).toFixed(3),...(v?[v.edits,v.prefix_min_edits,+v.last===100?'无需':+v.last+1,v.late_edits,v.after]:['不可行','—','—','—','—'])])row.insertCell().textContent=z;
if(r.arm===a)get('info').textContent=v?a+' 可行的五类宽度组合共 '+v.patterns+' 种。最少换组时的两项偏差为 '+(+v.errF).toFixed(4)+'、'+(+v.errP).toFixed(4)+' 个百分点。':a+' 在原有共享通道和总组数条件下无解。'}
}document.oninput=draw;draw()</script></html>"""
(out / "report.html").write_text(
    page.replace("DATA", json.dumps(data)), encoding="utf8"
)
with ZipFile("budget.zip", "w", 8) as z:
    for p in [*out.glob("*.csv"), out / "report.html"]:
        z.write(p, p.name)
with ZipFile("budget.zip") as z:
    assert z.testzip() is None
