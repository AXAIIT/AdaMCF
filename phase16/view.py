"""Aggregate elapsed times, D-state replay and standalone training plot."""

import csv
import json
from pathlib import Path
from statistics import mean


def read(k):
    with open(k + ".csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(k, rows):
    with open(k + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


rows = read("results")
hist = read("curves")
ps = read("periods")
rep = read("replay")
cost = []
data = {}
paired = []
for net in ("56", "110"):
    data[net] = {}
    subset = {r["arm"]: r for r in rows if r["net"] == net}

    def elapsed(arm, net=net):
        if arm == "C":
            return None
        return json.loads(Path(f"full/{net}_{arm}/final.json").read_bytes())["wall_s"]

    for arm, r in subset.items():
        d = subset["D"]
        selected = [p for p in ps if p["net"] == net and p["arm"] == arm]
        ft = [
            p
            for p in hist
            if p["net"] == net and p["arm"] == arm and p["stage"] == "ft"
        ]
        data[net][arm] = {
            "top1": [float(t["top1"]) for t in ft],
            "loss": [float(t["loss"]) for t in ft],
            "train": [float(t["train_loss"]) for t in ft],
            "damage": [float(t["damage"]) for t in selected],
            "decision": [float(t["decision"]) for t in selected],
            "images": [int(t["search_fw"]) * 125 for t in selected],
        }
        rr = [t for t in rep if t["net"] == net and t["arm"] == arm]
        cost.append(
            {
                "net": net,
                "arm": arm,
                "wall_s": elapsed(arm),
                "images": int(r["fw"]) * 125,
                "decision_s": r["decision"],
                "gpu_s": r["gpu_s"],
                "image_saving": 100 * (1 - int(r["fw"]) / int(d["fw"])),
                "decision_saving": 100
                * (1 - float(r["decision"]) / float(d["decision"])),
                "gpu_saving": 100 * (1 - float(r["gpu_s"]) / float(d["gpu_s"]))
                if arm != "C"
                else None,
                "wall_saving": 100 * (1 - elapsed(arm) / elapsed("D"))
                if arm != "C"
                else None,
                "replay_match": sum(int(t["match"]) for t in rr) if rr else None,
                "replay_diag": mean(float(t["diag_gap"]) for t in rr) if rr else None,
            }
        )
    for arm in "ABDEF":
        for base in ["C", "D"]:
            if arm == base:
                continue
            a = data[net][arm]["top1"]
            b = data[net][base]["top1"]
            paired.append(
                {
                    "net": net,
                    "arm": arm,
                    "base": base,
                    "best": max(a) - max(b),
                    "last": a[-1] - b[-1],
                    "tail50": mean(a[-50:]) - mean(b[-50:]),
                    "wins50": sum(i > j for i, j in zip(a[-50:], b[-50:])),
                    "ties50": sum(i == j for i, j in zip(a[-50:], b[-50:])),
                }
            )
write("cost", cost)
write("paired", paired)
html = """<!doctype html><meta charset=utf-8><title>在线剪枝 · 搜索规模与决策成本</title>
<style>body{font:16px/1.75 system-ui;color:#173652;max-width:1100px;margin:auto;background:#f3f6fa;padding:24px}section{background:white;padding:22px;border-radius:14px;margin:16px auto}small{color:#45617a}select{font:inherit}canvas{width:100%}label{padding-right:22px}table{border-collapse:collapse;width:100%;text-align:right}td,th{padding:6px;border-bottom:1px solid #e1e7ee}</style>
<small>SEED 42　／　50% 组稀疏率　／　100 期均匀剪枝</small><h1>全量搜索与逐轮淘汰</h1>
<select id="net"><option value="56">ResNet-56 / CIFAR-10</option><option value="110">ResNet-110 / CIFAR-100</option></select>
<section><select id="metric"><option value="top1">微调测试 Top-1 (%)</option><option value="loss">微调测试损失</option><option value="train">微调训练损失</option><option value="damage">剪枝诊断损伤</option><option value="decision">每期决策秒数</option><option value="images">每期搜索图片前向量</option></select>
<select id="tail"><option value="50">最后 50 轮</option><option value="500">全部</option><option value="100">最后 100 轮</option></select>
<select id="base"><option value="">绝对值</option><option value="C">减去 C</option><option value="D">减去 D</option></select>
<p id="keys"></p><canvas width=1900 height=660 id="plot"></canvas><p id="tip"></p><small>移动指针查看逐轮数据。A 固定等权，B 为 G5 搜索 1000 张，C 为历史 G21 搜索 500 张，D 全量 5000 张，E 从 500 张减半，F 从 1000 张减半。</small></section>
<section><table id="tab"></table><small>精度单位为 %，资源列为减少率 %。C 复用历史记录，未提供可比的单次端到端耗时。实验只有一个种子。</small></section>
<script>const d=DATA,rows=ROWS,cost=COST,$=id=>document.getElementById(id),c=$('plot'),g=c.getContext('2d'),names=[...'ABCDEF'],colors=['#637284','#04796a','#955922','#b9395c','#2853bb','#824dbc'];
$('keys').innerHTML=names.map((a,i)=>'<label style="color:'+colors[i]+'"><input checked type="checkbox" id="'+a+'">'+a+'</label>').join('');
function draw(f=1){
let net=$('net').value,t=d[net],k=$('metric').value,b=$('base').value,ns=names.filter(a=>$(a).checked),n=t.A[k].length,l=Math.max(0,n-Number($('tail').value)),v=(a,i)=>t[a][k][i]-(b?t[b][k][i]:0),z=ns.flatMap(a=>t[a][k].slice(l).map((_,j)=>v(a,j+l))),hi=Math.max(...z),lo=Math.min(...z),x=i=>170+1640*(i-l)/(n-l-1),y=u=>570-(u-lo)*520/(hi-lo||1);
$('tab').innerHTML='<tr>'+['方法','FLOPs','参数','剪后','最佳','轮次','末轮','末50','决策 s','总分钟'].map(h=>'<th>'+h+'</th>').join('')+'</tr>'+rows.filter(r=>r.net==net).map(r=>{let w=cost.find(q=>q.net==net&&q.arm==r.arm).wall_s;return '<tr>'+[r.arm,(+r.Fcut).toFixed(2),(+r.Pcut).toFixed(2),r.pre,r.best,r.epoch,r.last,(+r.tail50).toFixed(3),(+r.decision).toFixed(1),w?(w/60).toFixed(1):'—'].map(h=>'<td>'+h+'</td>').join('')+'</tr>'}).join('');
g.clearRect(0,0,1900,660);$('tip').textContent='';if(!ns.length)return;
g.font='24px system-ui';for(let j=0;j<=5;j++){let i=Math.round(l+(n-l-1)*j/5),u=lo+(hi-lo)*j/5;g.fillStyle='#45617a';g.fillText(i+1,x(i)-15,628);g.fillText(u.toFixed(k=='images'?0:4),5,y(u)+8);g.fillStyle='#dae5ef';g.fillRect(165,y(u),1650,2)}
for(let a of ns){g.strokeStyle=colors[names.indexOf(a)];g.lineWidth=4;g.beginPath();for(let i=l;i<n;i++)g.lineTo(x(i),y(v(a,i)));g.stroke()}
let i=Math.round(l+Math.max(0,Math.min(1,f))*(n-l-1));g.fillStyle='#45617a';g.fillRect(x(i),35,2,550);$('tip').textContent='第 '+(i+1)+' 轮　'+ns.map(a=>a+' '+v(a,i).toFixed(k=='images'?0:4)).join('　')}
document.onchange=()=>draw();c.onpointermove=e=>draw((e.offsetX/c.clientWidth*1900-170)/1640);draw()</script>"""
Path("curves.html").write_text(
    html.replace("DATA", json.dumps(data))
    .replace("ROWS", json.dumps(rows))
    .replace("COST", json.dumps(cost)),
    encoding="utf8",
)
