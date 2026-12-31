"""Self-contained training curves for the paired 300-epoch trials."""

import csv
import json
import os
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from budget56 import require

require()
os.chdir("../live56_results")


def read(name):
    with open(name + ".csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


data = {}
for r in read("curves"):
    data.setdefault(r["arm"], []).append(
        [float(r[x]) for x in ("top1", "train_loss", "test_loss", "lr")]
    )
page = """<!doctype html><html lang=zh-CN><meta charset=utf-8><title>严格双预算下的融合对照</title>
<style>body{font:16px/1.7 system-ui;color:#192e45;background:#f3f6fa;margin:auto;max-width:1100px;padding:26px}section{background:white;padding:24px;border-radius:16px;margin:20px 0}select,button{padding:6px;font-size:15px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:6px;text-align:right;border-bottom:1px solid #dde4ed}tr:hover{background:#f2f6ff}small{color:#415974}label{margin-right:13px;font-weight:bold}canvas{width:100%;height:360px}#tip{min-height:60px}input{accent-color:#03766f}</style>
<small>ADAMCF　／　RESNET-56　／　CIFAR-10　／　SEED 42</small>
<h1>严格双预算下的融合对照</h1>
<p>目标为 FLOPs 减少 51%、参数减少 56%，各容差 ±0.25 个百分点。同一预训练模型，均匀删除 536 组。微调使用 5 万张训练图像，SGD 初始学习率 0.03，逐步余弦退火。最佳值为测试集 300 轮最高值，单种子下存在选择偏差。</p>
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
                else format(float(r[k]), ".4f" if k.startswith("tail") else ".2f")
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
page += """</tbody></table><p>A 等权，B 激活 RMS，C 固定 (0, 0.6, 0.4)，S 动态单准则，G21 在三准则三角网格搜索。G21 相对 C 和 S 的末 50 轮平均分别提高 0.254 和 0.169 个百分点。A 与 G21 末 50 轮平均同为 93.5176%，A 的最佳轮高 0.08 个百分点。</p></section>"""


def table(title, labels, values):
    return (
        "<section><h2>"
        + title
        + "</h2><table><thead><tr>"
        + "".join("<th>" + x + "</th>" for x in labels.split())
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join("<td>" + str(x) + "</td>" for x in row) + "</tr>"
            for row in values
        )
        + "</tbody></table></section>"
    )


def fmt(r, k):
    return format(float(r[k]), ".4f")


page += table(
    "同一方法加入双预算后与历史无约束组的差值",
    "方法 剪后差 最佳差 末50轮差 首次干预 干预期数 终点换组 决策秒 预算检查秒",
    [
        [
            r["arm"],
            *[fmt(r, k) for k in ("pre_pp", "best_pp", "tail50_pp")],
            r["first"],
            r["events"],
            r["final_diff"],
            fmt(r, "decision_s"),
            fmt(r, "guard_s"),
        ]
        for r in read("results")
    ],
)
page += "<p>历史对照也微调 300 轮，加入预算同时改变了结构和计算量。终点换组为最终删除集合单侧差。决策秒含候选生成、预算检查和必要搜索，额外诊断不计入。</p>"
page += table(
    "G21 相对各组的同轮精度差（百分点）",
    "基线 1–100 101–200 201–250 251–300 末10轮 末50轮胜/平/负",
    [
        [
            a,
            *[fmt(x, "gap") for x in r[:5]],
            "/".join(r[3][k] for k in ("wins", "ties", "losses")),
        ]
        for a in "ABCS"
        for r in [[x for x in read("pairs") if x["baseline"] == a]]
    ],
)
page += table(
    "G21 的预算干预期",
    "周期 原胜者权重 约束后权重 直接可用结构 换组数 修复ΔCE 再选ΔCE 净ΔCE",
    [
        [
            x["period"],
            x["native_alpha"],
            x["alpha"],
            x["viable"],
            x["changed_groups"],
            *[fmt(x, k) for k in ("repair_ce", "reselect_ce", "delta_ce")],
        ]
        for x in read("periods")
        if x["arm"] == "G21" and x["changed"] == "1"
    ],
)
page += "<p>修复差以当期原胜者为参照，再选差衡量对投影后的候选重新选权的收益，均以独立诊断交叉熵计，负值有利。各期均值与完整训练结果分开解释。500 张搜索、500 张诊断图像按期循环，分区互不重合。</p>"
page += table(
    "G21 轨迹上同状态的独立诊断",
    "参考组 100期平均ΔCE 前91期 后9期 胜/平/负",
    [
        [
            a,
            *[format(mean(v), ".6f") for v in (r, r[:91], r[91:])],
            "/".join(
                map(
                    str,
                    [
                        sum(x < -1e-6 for x in r),
                        sum(abs(x) <= 1e-6 for x in r),
                        sum(x > 1e-6 for x in r),
                    ],
                )
            ),
        ]
        for a in "ABCS"
        for r in [[float(x["gap"]) for x in read("comparisons") if x["baseline"] == a]]
    ],
)
page += "<p>同状态 S 在三个已修复的单准则候选中选择。A、B、C 为同状态下各自的已修复候选。微调曲线来自各自独立训练。所有数据仅用于严格双预算研究。</p>"
page += """<script>
const data=DATA,colors=['#996418','#566471','#1a68c3','#883fc6','#00816f','#d34723','#7c9042','#c52688','#626ac0','#11223f'],names=Object.keys(data),el=id=>document.getElementById(id),c=el('plot'),g=c.getContext('2d');
names.forEach((n,i)=>{el('keys').insertAdjacentHTML('beforeend','<label style="color:'+colors[i]+'"><input type=checkbox id="b'+i+'" '+(['G21','C','S','A','B'].includes(n)?'checked':'')+'>'+n+'</label>');el('ref').add(new Option('减去 '+n,n))})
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
Path("curves.html").write_text(page, encoding="utf8")

with ZipFile("strict56.zip", "w", 8) as z:
    for p in [
        *Path().glob("*.csv"),
        Path("curves.html"),
        Path("progress.md"),
        *Path("full").glob("*/*.json*"),
        *Path("full").glob("*/ids.npz"),
        Path("monitor.jsonl"),
    ]:
        z.write(p)
with ZipFile("strict56.zip") as z:
    assert z.testzip() is None
