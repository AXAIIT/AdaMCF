"""Self-contained training curves for the paired 300-epoch trials."""

import csv
import json
from pathlib import Path


def read(name):
    with open(name + ".csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


data = {}
for r in read("curves"):
    data.setdefault(r["arm"], []).append(
        [float(r[x]) for x in ("top1", "train_loss", "test_loss", "lr")]
    )
page = """<!doctype html><html lang=zh-CN><meta charset=utf-8><title>充分微调后的融合对照</title>
<style>body{font:16px/1.7 system-ui;color:#192e45;background:#f3f6fa;margin:auto;max-width:1100px;padding:26px}section{background:white;padding:24px;border-radius:16px;margin:20px 0}select,button{padding:6px;font-size:15px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:6px;text-align:right;border-bottom:1px solid #dde4ed}tr:hover{background:#f2f6ff}small{color:#415974}label{margin-right:13px;font-weight:bold}canvas{width:100%;height:360px}#tip{min-height:60px}input{accent-color:#03766f}</style>
<small>ADAMCF　／　RESNET-56　／　CIFAR-10　／　SEED 42</small>
<h1>充分微调后的融合对照</h1>
<p>同一预训练模型，均匀删除 536 组。微调使用 5 万张训练图像，SGD 初始学习率 0.03，逐步余弦退火。最佳值为测试集 300 轮最高值，单种子下存在选择偏差。</p>
<section><h2>逐轮曲线</h2><select id="metric"><option>测试 Top-1 (%)</option><option>训练交叉熵</option><option>测试交叉熵</option><option>学习率</option></select>
<select id="range"><option value="1">全部 300 轮</option><option value="201">最后 100 轮</option><option value="251" selected>最后 50 轮</option><option value="291">最后 10 轮</option></select>
<select id="ref"><option value="">绝对值</option></select>
<p id="keys"></p><canvas width="2000" height="720" id="plot"></canvas><div id="tip"></div>
<small>勾选方法并移动光标查看每轮数据。选择参照后绘制当轮差值，精度差单位为百分点。</small></section>
<section><h2>压缩与恢复</h2><table><thead><tr><th>方法</th><th>FLOPs 减少%</th><th>参数减少%</th><th>剪后%</th><th>最佳%</th><th>轮次</th><th>末轮%</th><th>末10均值%</th><th>末50均值%</th></tr></thead><tbody>"""
for r in read("results"):
    page += (
        "<tr>"
        + "".join(
            "<td>"
            + (
                r[k]
                if k in ("arm", "epoch")
                else format(float(r[k]), ".3f" if k.startswith("tail") else ".2f")
            )
            + "</td>"
            for k in [
                "arm",
                "flops",
                "params",
                "pre",
                "best",
                "epoch",
                "last",
                "tail10",
                "tail50",
            ]
        )
        + "</tr>"
    )
page += """</tbody></table><p>A 等权，B 激活 RMS，C 固定 (0, 0.6, 0.4)，S 动态单准则，G21 与 G66 在三准则三角网格搜索。五准则的 A5、C5、S5、D5 分别对应等权、预选固定、动态单准则和 21 候选搜索。不同方法的实际结构、参数量和 FLOPs 有差异。</p></section><script>
const data=DATA,colors=['#996418','#566471','#1a68c3','#883fc6','#00816f','#d34723','#7c9042','#c52688','#626ac0','#11223f'],names=Object.keys(data),el=id=>document.getElementById(id),c=el('plot'),g=c.getContext('2d');
names.forEach((n,i)=>{el('keys').insertAdjacentHTML('beforeend','<label style="color:'+colors[i]+'"><input type=checkbox id="b'+i+'" '+(['G21','C','S','D5','C5','S5'].includes(n)?'checked':'')+'>'+n+'</label>');el('ref').add(new Option('减去 '+n,n))})
function draw(pos=299){
let a=+el('range').value-1,m=el('metric').selectedIndex,b=el('ref').value,ids=names.filter((n,i)=>el('b'+i).checked),v=(n,i)=>data[n][i][m]-(b?data[b][i][m]:0),Y=ids.flatMap(n=>data[n].slice(a).map((r,i)=>v(n,i+a))),lo=Math.min(...Y),hi=Math.max(...Y),x=i=>150+1800*(i-a)/(299-a),y=t=>625-565*(t-lo)/(hi-lo||1);
g.clearRect(0,0,2000,720);el('tip').textContent='';if(!ids.length)return;
g.font='26px system-ui';g.fillStyle='#425772';g.lineWidth=2;for(let j=0;j<=5;j++){let t=lo+(hi-lo)*j/5;g.strokeStyle='#e1e6ef';g.beginPath();g.moveTo(150,y(t));g.lineTo(1950,y(t));g.stroke();g.fillText(t.toFixed(m===0?2:5),8,y(t)+8);let i=Math.round(a+(299-a)*j/5);g.fillText(i+1,x(i)-15,680)}
pos=Math.max(a,Math.min(299,pos));g.fillRect(x(pos),34,2,610);el('tip').innerHTML='第 '+(pos+1)+' 轮　';
for(let n of ids){let color=colors[names.indexOf(n)];g.strokeStyle=color;g.lineWidth=4;g.beginPath();for(let i=a;i<300;i++)g.lineTo(x(i),y(v(n,i)));g.stroke();el('tip').innerHTML+='<b style="color:'+color+'">'+n+' '+v(n,pos).toFixed(m===0?2:6)+'</b>　'}
}
document.onchange=()=>draw();c.onpointermove=e=>{let a=+el('range').value-1;draw(Math.round(a+(299-a)*(e.offsetX/c.clientWidth*2000-150)/1800))};draw()</script></html>""".replace(
    "DATA", json.dumps(data)
)
if any("-" in arm for arm in data):
    page = (
        page.replace("充分微调后的融合对照", "自然剪枝 · FLOPs 对齐")
        .replace(
            "均匀删除 536 组",
            "各方法均匀剪枝 100 期，名称后缀为删除组数，G21 沿用 536 组",
        )
        .replace(
            "G21 与 G66 在三准则三角网格搜索。五准则的 A5、C5、S5、D5 分别对应等权、预选固定、动态单准则和 21 候选搜索。",
            "G21 在三准则三角网格搜索。勾选的默认组合按 FLOPs 最接近 G21 选取，偏差须另查表格。",
        )
    )
    closest = [
        min(
            (row for row in read("results") if row["arm"].startswith(k)),
            key=lambda row: abs(float(row["delta_pp"])),
        )["arm"]
        for k in "ABCSG"
    ]
    page = page.replace("['G21','C','S','D5','C5','S5']", json.dumps(closest)).replace(
        "'#11223f']",
        "'#11223f',...Array.from({length:naturalCount},(_,i)=>'hsl('+((i*139)%360)+' 60% 38%)')]".replace(
            "naturalCount", str(len(data))
        ),
    )
if read("results")[0].get("metric") == "params":
    page = page.replace("FLOPs 对齐", "参数量对齐").replace(
        "按 FLOPs 最接近", "按参数量最接近"
    )
Path("curves.html").write_text(page, encoding="utf8")
