"""Generate a self-contained viewer, in output/search_scale."""

import csv
import json
from pathlib import Path


def read(name):
    with open(name + ".csv", encoding="utf-8-sig") as f:
        return [
            {
                k: r[k]
                for k in (
                    "group",
                    "method",
                    "policy",
                    "val",
                    "diag",
                    "cost",
                    "match",
                    "hit",
                    "lost",
                    "regret",
                    "harm",
                    "top",
                )
            }
            for r in csv.DictReader(f)
        ]


page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>候选规模与搜索样本量</title>
<style>body{font:16px/1.6 system-ui;color:#17304e;background:#f1f5fa;max-width:1100px;margin:auto;padding:24px}section{margin:16px auto;padding:20px;background:white;border-radius:16px}small{color:#546982}select{font:inherit}table{border-collapse:collapse;width:100%;text-align:right;font-variant-numeric:tabular-nums}th,td{border-bottom:1px solid #dce5ed;padding:5px}canvas{width:100%}span{margin-right:18px}b{color:#057465}h2{font-size:20px}</style>
<small>ADAMCF　/　300 个冻结快照　/　无训练更新</small>
<h1>增加搜索图片，还是提前淘汰候选？</h1>
<select id="group"><option value="56">ResNet-56 主比较</option><option value="56_G21">56 · G21 轨迹</option><option value="56_C">56 · C 轨迹</option><option value="56_S">56 · S 轨迹</option><option value="110">ResNet-110 全部</option><option value="110_G21">110 · G21</option><option value="110_C">110 · 历史 C</option><option value="110_S">110 · S</option><option value="old_C">56 · 原始 C</option><option value="old_S">56 · 原始 S</option></select>
<select id="key"><option value="val">验证损失差 ×1000 ↓</option><option value="diag">诊断损失差 ×1000 ↓</option><option value="regret">池内选择遗憾 ×1000 ↓</option><option value="hit">池内验证最优命中率 % ↑</option><option value="match">与 5000 张选择一致率 % ↑</option><option value="harm">相对 E 损失增加超 0.005 的比例 % ↓</option><option value="top">验证 Top-1 差 pp ↑</option><option value="cost">每状态候选图片前向量 ↓</option></select>
<section><h2>固定样本量</h2><div id="legend"></div><canvas width=1900 height=650 id="plot"></canvas><table id="tab"></table><small>损失与 Top-1 以等权 E 为参照。横轴按档位等距排列。固定 C、D、E 不需搜索，池内命中与一致率不具有比较意义。</small></section>
<section><h2>逐步搜索　<select id="method"><option>G21</option><option>G11</option><option>G5</option><option>G3</option><option>G2</option></select></h2><table id="costs"></table><p>错淘率为全量搜索赢家在淘汰步骤中被删除的比例，提前停止造成的分歧另计。前向量按不同结构与增量样本数计算，不能直接换算成训练耗时。</p></section>
<script>const data=DATA,$=id=>document.getElementById(id),names=['G2','G3','G5','G11','G21'],cols=['#7b668e','#607c89','#00816f','#ce651e','#1859b1'],sizes=[125,250,500,1000,2500,5000],lab={stable:'累计赢家稳定即停',strict:'新增批也一致再停',half:'500 起减半',late:'1000 起减半',early:'125 起减半',short:'500 起保留 5/3/2',two:'500 后保留 2',hybrid:'减半与稳定早停',cap1:'125 起至 1000',cap2:'250 起至 1000',cap3:'500 起至 2500'};
function table(id,head,rows){$(id).innerHTML='<tr>'+head.map(h=>'<th>'+h+'</th>').join('')+'</tr>'+rows.map(r=>'<tr>'+r.map(t=>'<td>'+t+'</td>').join('')+'</tr>').join('')}
function draw(){let a=data.filter(t=>t.group==$('group').value),k=$('key').value,scale=['val','diag','regret'].includes(k)?1000:['top','cost'].includes(k)?1:100,F=m=>sizes.map(n=>+a.find(t=>t.method==m&&t.policy==n)[k]*scale),lines=names.map(F),g=$('plot').getContext('2d'),lo=Math.min(0,...lines.flat()),hi=Math.max(0,...lines.flat()),x=i=>175+320*i,y=v=>573-507*(v-lo)/(hi-lo||1);
$('legend').innerHTML=names.map((n,i)=>'<span style="color:'+cols[i]+'">● '+n+'</span>').join('');
g.clearRect(0,0,1900,650);g.font='25px system-ui';g.fillStyle='#476886';
for(let j=0;j<=5;j++){let t=lo+(hi-lo)*j/5;g.fillText(t.toFixed(k=='cost'?0:3),14,y(t)+8);g.strokeStyle='#dce6ef';g.lineWidth=2;g.beginPath();g.moveTo(160,y(t));g.lineTo(1790,y(t));g.stroke();g.fillText(sizes[j],x(j)-26,625)}
g.fillRect(160,y(0),1630,2);lines.forEach((l,i)=>{g.strokeStyle=g.fillStyle=cols[i];g.lineWidth=5;g.beginPath();l.forEach((v,j)=>g.lineTo(x(j),y(v)));g.stroke();l.forEach((v,j)=>{g.beginPath();g.arc(x(j),y(v),8,0,7);g.fill()})});
table('tab',['方法',...sizes],['C','D','E',...names].map(m=>[m,...F(m).map(v=>m[0]!='G'&&['hit','match','regret'].includes(k)?'—':v.toFixed(k=='cost'?0:3))]));
table('costs',['策略','前向量','验证差 ×1000','诊断差 ×1000','一致率 %','错淘率 %'],a.filter(t=>t.method==$('method').value).map(t=>[lab[t.policy]||t.policy,Math.round(t.cost),(1000*t.val).toFixed(3),(1000*t.diag).toFixed(3),(100*t.match).toFixed(1),lab[t.policy]?(100*t.lost).toFixed(1):'—']))}
document.onchange=draw;draw()</script></html>"""
Path("explore.html").write_text(
    page.replace("DATA", json.dumps(read("fixed") + read("adaptive"))), encoding="utf8"
)
