"""Create an offline, dependency-free explorer from recovery_audit.py outputs."""

import csv
import json
from pathlib import Path

root = Path("recovery")


def table(name):
    with (root / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def rows(name, keys):
    return [[r[k] for k in keys.split()] for r in table(name)]


data = dict(
    events=rows("periods", "seed arm p ids drop remain1 remain3 remain5 remain10 ce"),
    layers=rows("widths", "layer start orig width"),
    runs=rows("runs", "seed arm pruned final"),
    summ=rows("summary", "scope h rate ever n"),
    perf=rows("layers", "scope target feature r skill folds"),
)
html = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>剪枝轨迹与网络宽度</title>
<style>
body{max-width:1180px;margin:2em auto;background:#f3f6f8;color:#183447;font:15px system-ui,"Microsoft Yahei";padding:0 12px}section{background:white;border:1px solid #dde7ed;border-radius:14px;padding:20px;margin:18px 0;overflow:auto}h2{margin-top:0}p{color:#496572}select,input,button{font:inherit;padding:6px;border:1px solid #aec4d2;border-radius:6px;margin:3px;background:white;color:inherit}button{cursor:pointer;color:#007769}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;text-align:right}td,th{padding:7px 10px;border-bottom:1px solid #ebeff2;white-space:nowrap}th{background:#edf4f7;position:sticky;top:0}td:first-child,th:first-child{text-align:left}.track{height:10px;background:#edf2f4;width:150px;border-radius:5px}.track div{background:#2275a9;height:100%;border-radius:5px}.scroll{max-height:520px;overflow:auto}.warn{color:#a13f20}.ok{color:#08715e}
</style>
<h1>ResNet-110 · CIFAR-100　剪枝轨迹与网络宽度</h1>
<p>30 条完整训练轨迹　 /　 3,000 个剪枝周期　 /　 2,128 个依赖组　 /　 5 个配对种子</p>
<section><h2>01　损伤后回到原精度的比例</h2>观察窗口 <select id="h"><option>1</option><option>3</option><option>5</option><option selected>10</option></select> 期
<p>仅纳入当期验证精度下降且后续窗口完整的周期。窗口内曾恢复的样本可能再次下降。</p><div id="summary"></div></section>
<section><h2>02　追踪同一依赖组</h2>组 ID <input type="number" min="0" max="2127" value="454" id="gid"> <span id="quick"></span>
<p id="info"></p><p>表中数值为相对删除前一期的验证精度缺口（百分点）。橙色表示仍低于原水平，绿色表示已恢复。左右比较包含同期其他组的删除和后续训练。无完整窗口用 — 表示。</p>
<div class="scroll" id="tracks"></div></section>
<section><h2>03　逐层剩余宽度与测试精度</h2>层 <select id="layer"></select>　范围 <select id="arms"><option>CDEFGH</option><option>EFGH</option></select>
<p id="stat"></p><p>层名按阶段和残差块编号，从 1 开始。B 代表块内第一卷积，shared 代表跨块共享宽度。末轮差值以同种子所选方法的均值为基准。</p><div class="scroll" id="widths"></div></section>
<script>
const D=DATA_HERE,$=id=>document.getElementById(id), names=D.layers.slice(0,57),options=['全部','含共享组','普通组','下降至少 1 点','下降不足 0.5 点','下降 0.5 至不足 1 点',...'CDEFGH','1–20','21–40','41–60','61–80','81–100'];
function bar(v){return '<div class="track"><div style="width:'+100*v+'%"></div></div>'}
function num(v){return v===''?'—':'<span class="'+(v>0?'warn':'ok')+'">'+(+v).toFixed(2)+'</span>'}
function grid(id,headers,t){$(id).innerHTML='<table><thead><tr>'+headers.split('|').map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+t.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
function summary(){grid('summary','范围|下降次数|期末恢复|恢复率|曾恢复',D.summ.filter(x=>x[1]==$('h').value).map(([k,h,r,v,n],i)=>[options[i],n,bar(r),(100*r).toFixed(1)+'%',(100*v).toFixed(1)+'%']))}
function track(){let g=+$('gid').value;if(g<0||g>2127||!Number.isInteger(g))return;let l=names.find(x=>g>=+x[1]&&g<+x[1]+ +x[2]);let t=D.events.filter(r=>r[3].split(' ').includes(String(g)));$('info').textContent=l[0]+'　组内通道索引 '+(g-l[1])+'　删除 '+t.length+' 次，保留 '+(30-t.length)+' 次';
grid('tracks','运行|删除期|时间|当期|+1|+3|+5|+10|当期交叉熵变化|末轮测试 %',D.runs.map(([s,a,p,f])=>{let r=t.find(v=>v[0]==s&&v[1]==a);return r?[s+a,r[2],bar(r[2]/100),...r.slice(4,9).map(num),(+r[9]).toFixed(4),f]:[s+a,'保留','','','','','','','',f]}))}
function width(){let j=$('layer').selectedIndex,k=names[j][0],arms=$('arms').value,v=D.perf.find(r=>r[0]==arms&&r[1]=='final'&&r[2]==k);
$('stat').textContent='原宽度 '+names[j][2]+'　'+(v?'种子内相关 '+(+v[3]).toFixed(3)+'　留一种子均方误差降低 '+(100*v[4]).toFixed(1)+'%　改善 '+v[5]+'/5 折，单层筛选仅供探索':'宽度恒定，无法估计相关性');
grid('widths','运行|剩余宽度|保留比例|剪后测试 %|末轮测试 %|末轮差值',D.runs.map(([s,a,p,f],i)=>{if(!arms.includes(a))return null;let w=D.layers[57*i+j][3],m=D.runs.filter(r=>r[0]==s&&arms.includes(r[1])).reduce((x,r)=>x+ +r[3],0)/arms.length;return [s+a,w,bar(w/names[j][2]),p,f,(f-m).toFixed(3)]}).filter(Boolean))}
$('quick').innerHTML=[448,454,456,457,458,459,461].map(i=>'<button>'+i+'</button>').join('');$('quick').onclick=e=>{if(e.target.tagName=='BUTTON'){$('gid').value=e.target.textContent;track()}};$('layer').innerHTML=names.map(n=>'<option>'+n[0]+'</option>').join('');$('layer').value='S3_B10';$('layer').onchange=$('arms').onchange=width;$('h').onchange=summary;$('gid').oninput=track;summary();track();width()
</script></html>"""
(root / "explorer.html").write_text(
    html.replace("DATA_HERE", json.dumps(data, separators=(",", ":"))), encoding="utf8"
)
