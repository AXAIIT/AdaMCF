"""Offline explorer for the frozen panel."""

import csv
import json
from pathlib import Path

with open("states.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>局部融合冻结消融</title>
<style>body{font:16px/1.6 system-ui;color:#15344d;background:#f2f6fa;margin:auto;max-width:1080px;padding:24px}section{background:white;padding:24px;border-radius:15px;margin:15px 0}small{color:#506579}select{font:inherit}table{width:100%;text-align:right;border-collapse:collapse}td,th{padding:7px;border-bottom:1px solid #e1e7ee}b{color:#097362}em{color:#ba512d;font-style:normal}div{display:flex;align-items:center;height:34px}span{width:12%}i{width:70%;position:relative;height:22px;border-left:1px solid #cbd6e3;background:linear-gradient(to right,transparent 49.85%,#a7bac8 49.85%,#a7bac8 50.15%,transparent 50.15%)}u{position:absolute;height:20px}</style>
<small>ADAMCF　／　300 个冻结状态　／　8 种选择方法</small>
<h1>动态融合能否超过等权？</h1>
<section><select id="set"><option value="main">ResNet-56 五种子主比较</option><option value="G21">56 · G21 轨迹</option><option value="C*">56 · C 轨迹</option><option value="S*">56 · S 轨迹</option><option>CF</option><option>CP</option><option>SF</option><option>SP</option><option value="C">56 · 原始 C</option><option value="S">56 · 原始 S</option><option value="110">ResNet-110 全部</option><option value="110G21">110 · G21</option><option value="110C">110 · 历史 C</option><option value="110S">110 · S</option></select>
<select id="metric"><option value="gap">验证集 2500</option><option value="diag_gap">诊断集 2500</option><option value="orig_gap">原始搜索与诊断批</option><option value="all_gap">5000 张搜索，验证集 2500</option></select>
<select id="period"><option value="0">全部周期</option><option value="1">前半程</option><option value="2">后半程</option></select>
<p id="stat"></p><div id="bars" style="display:block;height:auto"></div>
<small>横轴为交叉熵差 × 1000。绿色表示优于等权 E，橙色表示劣于 E。各图刻度自动调整，右侧标出实际差值。</small></section>
<section><h2>常规 500 张搜索的结果</h2><table><thead><tr><th>方法</th><th>不同结构数均值</th><th>与 E 不同</th><th>验证 CE 损伤</th><th>Top-1 差 (pp)</th></tr></thead><tbody id="tab"></tbody></table><p id="seeds"></p>
<small>每个状态对 10 个搜索批分别选优再取均值。上方切换评价口径仅改变条形图。C 为激活 RMS 权重 0.6，D 为 0.4，E 为 0.5，余量为 GW。ResNet-110 只有 Seed 42，其历史 C 来源使用三准则 (0.6, 0.2, 0.2)。冻结指标不代表最终微调精度。</small></section>
<script>const data=DATA,$=s=>document.getElementById(s),avg=(a,k)=>a.reduce((s,r)=>s+Number(r[k]),0)/a.length,methods=['C','D','E','G2','G3','G5','G11','G21'];
function draw(){let t=$('set').value,p=+$('period').value,k=$('metric').value;
let z=data.filter(r=>(!p||(p===1?r.period<=50:r.period>50))&&(t.startsWith('110')?r.depth==110&&(t==='110'||t.slice(3)===r.tag):r.depth==56&&(t==='main'? !['C','S'].includes(r.tag):t.endsWith('*')?r.tag.length===2&&r.tag[0]===t[0]:r.tag===t)));
let arr=methods.map(m=>z.filter(r=>r.method===m)),v=arr.map(a=>1000*avg(a,k)),max=Math.max(0.00001,...v.map(Math.abs));
$('stat').textContent=z.length/8+' 个状态 · 相对等权的平均损失差';
$('bars').innerHTML=v.map((b,i)=>'<div><span>'+methods[i]+'</span><i><u style="background:'+(b<0?'#108675':'#d8764b')+';left:'+(50+Math.min(0,49*b/max))+'%;width:'+49*Math.abs(b)/max+'%"></u></i>　'+b.toFixed(4)+'</div>').join('');
$('tab').innerHTML=arr.map((a,i)=>'<tr><td>'+methods[i]+'</td><td>'+avg(a,'unique').toFixed(2)+'</td><td>'+(avg(a,'different')*100).toFixed(1)+'%</td><td>'+avg(a,'val_damage').toFixed(6)+'</td><td>'+avg(a,'acc_gap').toFixed(4)+'</td></tr>').join('');
$('seeds').textContent='G2 相对 E 的验证 CE 差 × 1000　'+[...new Set(arr[3].map(r=>r.seed))].map(s=>'Seed '+s+'　'+(1000*avg(arr[3].filter(r=>r.seed==s),'gap')).toFixed(4)).join('　')}
document.onchange=draw;draw()</script></html>"""
Path("explore.html").write_text(html.replace("DATA", json.dumps(rows)), encoding="utf8")
