"""Offline paired seed explorer. Run after stats.py."""

import csv
import json
from pathlib import Path


def rows(name):
    with open(name + ".csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


data = {}
for row in rows("results"):
    data[row["arm"]] = {**row, "curve": []}
for row in rows("curves"):
    data[row["arm"]]["curve"].append(float(row["top1"]))
page = """<!doctype html><meta charset=utf-8><title>五种子配对分析</title>
<style>body{max-width:1050px;margin:auto;background:#f1f5fa;color:#12314c;font:16px/1.65 system-ui;padding:25px}section{background:white;padding:20px;border-radius:14px;margin:15px 0}select{font:inherit;padding:4px}table{width:100%;text-align:right;border-collapse:collapse}td,th{padding:6px;border-bottom:1px solid #dae5ef}canvas{width:100%}small{color:#49657c}b{color:#04725e}</style>
<small>RESNET-56　/　CIFAR-10　/　25 条完整轨迹</small>
<h1>动态融合的收益能否跨种子保持？</h1>
<p>G21 最佳精度均值 93.684%。四项配对差的 95% t 区间均跨零。只有 C 的 FLOPs 配置在五个种子上全部达标。固定比例的结果同时反映了结构选择和资源差异。</p>
<section>对照 <select id="group"><option value="CF">C · FLOPs 52.15%</option><option value="SF">S · FLOPs 46.55%</option><option value="CP">C · 参数 49.07%</option><option value="SP">S · 参数 51.59%</option></select>
种子 <select id="seed"><option value="all">全部均值</option><option value="new">新增均值</option><option>0</option><option>1</option><option>2</option><option>42</option><option>123</option></select>
区间 <select id="start"><option value="250">末 50 轮</option><option value="200">末 100 轮</option><option value="0">全部 300 轮</option></select>
<p id="headline"></p><canvas id="plot" width="1800" height="600"></canvas><div id="tip"></div>
<small>蓝线为 G21 每轮测试精度减去对照，单位为百分点。移动光标查看数据。菜单百分比为设定组剪枝率。</small></section>
<section><h2>逐种子对照</h2><table id="t"></table><small>差值均为 G21 减对照。资源列比较降幅，正数表示 G21 压缩更多。容差为对应资源降幅 ±0.5 个百分点。Seed 42 用于标定，四个新增种子未再调参。</small></section>
<script>
const d=DATA,$=id=>document.getElementById(id),c=$('plot'),g=c.getContext('2d'),ss=[0,1,2,42,123],avg=a=>a.reduce((x,y)=>x+y,0)/a.length,fmt=x=>x.toFixed(3);
function draw(pos=299){
let tag=$('group').value,sel=$('seed').value,ids=ss.filter(i=>sel=='all'||(sel=='new'&&i!=42)||sel==String(i)),a=+$('start').value;
let ref=i=>d[i+'_G21'],ctrl=i=>d[i+'_'+tag],gap=(i,k)=>ref(i)[k]-ctrl(i)[k],match=i=>Math.abs(+ctrl(i).delta_pp)<=.5;
$('headline').innerHTML='<b>最佳精度差 '+fmt(avg(ids.map(i=>gap(i,'best'))))+' 个百分点</b>　达标 '+ids.filter(match).length+' / '+ids.length+'　末 50 轮均值差 '+fmt(avg(ids.map(i=>gap(i,'tail50'))));
$('t').innerHTML='<tr><th>Seed</th><th>G21 最佳%</th><th>对照最佳%</th><th>最佳差</th><th>末轮差</th><th>FLOPs 差</th><th>参数差</th><th>达标</th></tr>'+ss.map(i=>'<tr>'+[i,ref(i).best,ctrl(i).best,...['best','last','flops','params'].map(k=>fmt(gap(i,k))),match(i)?'是':'否'].map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('');
let v=Array.from({length:300},(_,j)=>avg(ids.map(i=>ref(i).curve[j]-ctrl(i).curve[j]))),m=Math.max(.1,...v.slice(a).map(Math.abs))*1.03,x=j=>120+1610*(j-a)/(299-a),y=z=>277-233*z/m;
g.clearRect(0,0,1800,600);g.font='24px system-ui';g.fillStyle='#49657c';
for(let z of [-m,-m/2,0,m/2,m]){g.fillText(z.toFixed(2),10,y(z)+8);g.fillStyle=z?'#dce6ee':'#8097ae';g.fillRect(120,y(z),1610,2);g.fillStyle='#49657c'}
g.strokeStyle='#1267ac';g.lineWidth=3;g.beginPath();for(let j=a;j<300;j++)g.lineTo(x(j),y(v[j]));g.stroke();
for(let n=0;n<=5;n++){let j=Math.round(a+n*(299-a)/5);g.fillText(j+1,x(j)-12,570)}
pos=Math.max(a,Math.min(pos,299));g.fillRect(x(pos),35,2,490);$('tip').textContent='第 '+(pos+1)+' 轮　精度差 '+fmt(v[pos])+' 个百分点';
}
document.onchange=()=>draw();c.onpointermove=e=>{let a=+$('start').value;draw(Math.round(a+(299-a)*(e.offsetX/c.clientWidth*1800-120)/1610))};draw()</script>"""
Path("paired.html").write_text(page.replace("DATA", json.dumps(data)), encoding="utf8")
