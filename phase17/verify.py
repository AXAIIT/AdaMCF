import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

old = {
    r["arm"]: r
    for r in csv.DictReader(open("../scale_training/results.csv", encoding="utf-8-sig"))
    if r["net"] == "110"
}
stats = []
curves = []
for a in "ABCDEF":
    d = Path("raw") / a
    m = json.loads((d / "meta.json").read_bytes())
    f = json.loads((d / "final.json").read_bytes())
    r = old[a]
    ck = (
        Path(
            "../scale_training/full/110_" + a
            if a != "C"
            else "../phase11_seed42/full/110/G21"
        )
        / "checkpoints/pruned_initial.pt"
    )
    if ck.exists():
        assert hashlib.sha256(ck.read_bytes()).hexdigest() == m["sha256"]
    else:
        assert a == "C" and Path("c_sha.txt").read_text().split()[0] == m["sha256"]
    assert (
        m["compact"]["params"] == int(r["params"])
        and m["compact"]["macs"] == int(r["macs"])
        and m["pre"]["top1"] == float(r["pre"])
    )
    es = list(map(json.loads, (d / "epochs.jsonl").read_bytes().splitlines()))
    assert len(es) == 200
    for i, t in enumerate(es):
        assert (
            abs(t["lr"] - 0.005 * (1 + math.cos(math.pi * i / 200))) < 1e-10
            and t["n"] == 50000
            and t["steps"] == 391
        )
        curves.append(
            {
                "arm": a,
                "epoch": i + 1,
                "train": t["loss"],
                "test": t["test"]["loss"],
                "top1": t["test"]["top1"],
                "lr": t["lr"],
                "seconds": t["seconds"],
            }
        )
    x = [t["test"]["top1"] for t in es]
    assert (
        f["best"] == max(x) and f["epoch"] == x.index(max(x)) + 1 and f["last"] == x[-1]
    )
    stats.append(
        dict(
            arm=a,
            old=r["best"],
            **f,
            tail10=mean(x[-10:]),
            tail50=mean(x[-50:]),
            delta=round(max(x) - float(r["best"]), 3),
            delta50=round(mean(x[-50:]) - float(r["tail50"]), 4),
        )
    )
for name, rr in [("refit", stats), ("curves", curves)]:
    with open(name + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rr[0]))
        w.writeheader()
        w.writerows(rr)


def read(name):
    with open(name + ".csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


data = {"recovery": read("recovery"), "budget": read("budget"), "ft": curves}
page = """<!doctype html><meta charset=utf-8><title>决策分歧与微调恢复</title><style>body{font:16px/1.7 system-ui;max-width:1050px;color:#163450;background:#f1f6fa;margin:auto;padding:24px}section{padding:22px;background:white;border-radius:15px;margin:20px 0}canvas{width:100%}select{font:inherit}small{color:#617389}</style>
<h1>首次分歧之后，差异如何演变？</h1>
<section><select id="net"><option>110</option><option>56</option></select>
<select id="metric"><option value="gap">剪枝验证精度差 pp</option><option value="loss_gap">验证损失差</option><option value="swaps">累计单侧不同组数</option><option value="Fgap">FLOPs 降幅差 pp</option><option value="Pgap">参数降幅差 pp</option><option value="h1">第一阶段中间宽度和</option><option value="h2">第二阶段中间宽度和</option><option value="h3">第三阶段中间宽度和</option><option value="top1">110 新微调测试精度 %</option></select>
<p id="desc"></p><canvas id="plot" width=1800 height=630></canvas><div id="tip"></div><small>移动指针查看周期值。精度和资源差均为对应组减 D。首次分歧前差值记为 0。宽度为各残差块中间通道数之和。微调视图仅展示 CIFAR-100 的 200 轮补充实验。</small></section>
<script>const data=DATA,$=id=>document.getElementById(id),c=$('plot'),g=c.getContext('2d'),colors={A:'#965329',B:'#774cb6',C:'#168270',D:'#202e4e',E:'#1265dc',F:'#d74936'};
function draw(f=1){let k=$('metric').value,t=k=='top1'?'ft':k.startsWith('h')?'budget':'recovery',n=t=='ft'?200:100,arms=t=='recovery'?'EF':'ABCDEF',v={};$('net').disabled=t=='ft';for(let a of arms){v[a]=Array(n).fill(0);for(let r of data[t])if(r.arm==a&&(t=='ft'||r.net==$('net').value))v[a][+(r.epoch||r.period)-1]=+r[k]}
let z=Object.values(v).flat(),lo=Math.min(...z),hi=Math.max(...z),x=i=>155+i*1580/(n-1),y=h=>548-500*(h-lo)/(hi-lo||1);g.clearRect(0,0,1800,630);g.font='24px system-ui';for(let j=0;j<6;j++){let h=lo+(hi-lo)*j/5,i=Math.round(j*(n-1)/5);g.fillStyle='#45617a';g.fillText(h.toFixed(3),5,y(h)+7);g.fillText(i+1,x(i)-10,600);g.fillStyle='#dae4ee';g.fillRect(155,y(h),1580,2)}
for(let a of arms){g.strokeStyle=colors[a];g.lineWidth=4;g.beginPath();v[a].forEach((h,i)=>g.lineTo(x(i),y(h)));g.stroke()}
let i=Math.max(0,Math.min(n-1,Math.round(f*(n-1))));g.fillStyle='#71859c';g.fillRect(x(i),36,2,520);$('desc').innerHTML=[...arms].map(a=>'<b style="color:'+colors[a]+'">● '+a+'</b>').join('　　 ');$('tip').textContent='第 '+(i+1)+' 轮　'+[...arms].map(a=>a+' '+v[a][i].toFixed(4)).join('　')}
document.onchange=()=>draw();c.onpointermove=e=>draw((e.offsetX*1800/c.clientWidth-155)/1580);draw()</script>"""
Path("explore.html").write_text(page.replace("DATA", json.dumps(data)), encoding="utf8")
