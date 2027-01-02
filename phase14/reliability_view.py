"""Local, descriptive threshold explorer. No fitting or training."""

import csv
import json
from pathlib import Path


def read(name):
    with open(name + ".csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


page = """<!doctype html><meta charset="utf-8"><title>G21 搜索可靠性</title>
<style>body{font:16px/1.6 system-ui;color:#163654;background:#f3f6f9;max-width:1080px;margin:auto;padding:24px}section{padding:22px;border-radius:16px;background:white;margin:16px 0}small{color:#506579}table{border-collapse:collapse;width:100%;font-size:14px;text-align:right}td,th{padding:6px;border-bottom:1px solid #e1e7ee}canvas{width:100%}input{width:42%;vertical-align:middle}select{font:inherit}b{color:#087761}em{color:#b44822}h2{font-size:20px}</style>
<small>RESNET-56　/　CIFAR-10　/　500 个历史状态</small>
<h1>搜索收益能否迁移到诊断集？</h1>
<p>去重后整体 Spearman 相关系数为 0.554，搜索前三名内为 −0.007。选择不同阈值查看换组代价。此页展示已有数据上的描述性结果，留一种子验证详见 folds.csv。</p>
<section>种子 <select id="seed"><option value="all">全部</option><option>0</option><option>1</option><option>2</option><option>42</option><option>123</option></select>
　阈值 <input id="cut" type="range" min="0" max="75" value="32"><strong id="v"></strong> <button onclick="document.getElementById('cut').value=32;draw()">恢复 0.032</button>
<p id="result"></p><canvas width="1800" height="820" id="graph"></canvas><p id="tip"></p>
<small>横轴为 C 减 G21 搜索损失，右侧通过阈值。纵轴为 G21 减 C 诊断损失，绿色表示改善，橙色表示恶化。每点代表一个周期，移动指针查看依赖组。搜索平局时保留 C。</small></section>
<section><h2>通过阈值的状态 · 按诊断损失差降序</h2><table id="tab"></table></section>
<script>const rows=DATA,$=id=>document.getElementById(id),c=$('graph'),g=c.getContext('2d'),x=v=>160+v*21000,y=v=>385-v*10800;
let data=[];
function draw(){
let t=+$('cut').value/1000;$('v').textContent=t.toFixed(3);
data=rows.filter(r=>$('seed').value=='all'||r.seed==$('seed').value);
let a=data.filter(r=>+r.search_gain>t).sort((a,b)=>b.gap-a.gap);
$('result').innerHTML='<b>换组 '+a.length+' / '+data.length+'　改善 '+a.filter(r=>r.gap<0).length+'　恶化 '+a.filter(r=>r.gap>0).length+'　相对 C 的全状态平均诊断差 '+(a.reduce((v,r)=>v+Number(r.gap),0)/data.length).toFixed(7)+'</b>';
g.clearRect(0,0,c.width,c.height);g.font='25px system-ui';
for(let i=-3;i<=3;i++){let b=y(i/100);g.fillStyle='#445876';g.fillText((i/100).toFixed(2),40,b+9);g.fillStyle=i?'#e2e9ef':'#879ab0';g.fillRect(160,b,1580,2)}
for(let i=0;i<=7;i++){let b=x(i/100);g.fillStyle='#445876';g.fillText((i/100).toFixed(2),b-18,772);g.fillStyle='#dee5ec';g.fillRect(b,45,1,680)}
g.fillStyle='#284d8a';g.fillRect(x(t),45,3,680);
for(let r of data){g.globalAlpha=+r.search_gain>t?.92:.35;g.fillStyle=r.gap>0?'#ce5424':r.gap<0?'#008778':'#657186';g.beginPath();g.arc(x(r.search_gain),y(r.gap),7,0,2*Math.PI);g.fill()}g.globalAlpha=1;
$('tab').innerHTML='<tr><th>种子</th><th>周期</th><th>权重</th><th>搜索收益</th><th>诊断差</th><th>投票</th><th>替换组数</th></tr>'+a.map(r=>'<tr>'+[r.seed,r.period,r.weights,(+r.search_gain).toFixed(6),(+r.gap).toFixed(6),r.consistency+'/4',r.swaps].map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('');
$('tip').textContent='移动指针查看详情';
}
c.onpointermove=e=>{let dist=r=>Math.hypot(x(r.search_gain)-e.offsetX*1800/c.clientWidth,y(r.gap)-e.offsetY*820/c.clientHeight),r=data.reduce((a,b)=>dist(a)<dist(b)?a:b);$('tip').textContent='Seed '+r.seed+' · 第 '+r.period+' 期 · 诊断差 '+(+r.gap).toFixed(6)+' · 仅 G21 删除 '+r.g_only+' · 仅 C 删除 '+r.c_only};
document.oninput=draw;draw()</script>"""
Path("explore.html").write_text(
    page.replace("DATA", json.dumps(read("states"))), encoding="utf8"
)
