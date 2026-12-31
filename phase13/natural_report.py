"""Build the pilot manifest and a standalone chart from natural.py outputs."""

import csv
import itertools
import json
import math
from pathlib import Path
from zipfile import ZipFile

out = Path("../natural56_calibration")


def read(k):
    with (out / (k + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


data = read("pilot")
curves = read("prefix")
target = [51.13295225562364, 55.175389030477675]
manifest = []
for r in data:
    n = int(r["groups"])
    rate = math.ceil(n * 10000 / 1072) / 10000
    assert int(1072 * rate) == n == round(1072 * rate)
    counts = [(2 * j * n + 100) // 200 for j in range(101)]
    q = [v - u for u, v in itertools.pairwise(counts)]
    assert sum(q) == n and max(q) - min(q) == 1
    method = r["arm"]
    r["setting"] = f"{rate:.4f}"
    manifest.append(
        {
            "panel": r["metric"],
            "arm": method,
            "target_groups": n,
            "rate_if_floor": rate,
            "requested_group_pct": 100 * n / 1072,
            "uniform_quotas": q,
            "action": "reuse" if method == "G21" else "pilot_only",
        }
    )
(out / "pilot_manifest.json").write_text(
    json.dumps(
        {
            "execute": False,
            "net": "ResNet-56",
            "dataset": "CIFAR-10",
            "total_groups": 1072,
            "seed": 42,
            "mode": "unconstrained",
            "periods": 100,
            "reference": "natural G21",
            "jobs": manifest,
        },
        indent=2,
    ),
    encoding="utf8",
)


def table(title, rows):
    return (
        "<div><table><thead><tr>"
        + "".join("<th>" + h + "</th>" for h in title.split())
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join("<td>" + str(x) + "</td>" for x in r) + "</tr>"
            for r in rows
        )
        + "</tbody></table></div>"
    )


def rng(r, k):
    v = sorted([float(r[k + "cut"]), float(r["replay" + k])])
    return f"{v[0]:.2f} – {v[1]:.2f}"


page = """<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>自然剪枝率标定</title>
<style>body{font:16px/1.7 system-ui;color:#1a344c;background:#f4f7fa;margin:auto;padding:3%;max-width:1080px}section{background:white;padding:22px;border-radius:14px;margin:16px 0}select{font:inherit}table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right;font-size:14px}th,td{padding:6px;border-bottom:1px solid #e3ebef}div{overflow:auto}small{color:#507087}svg{width:100%}tr:hover{background:#eef8f6}input{width:75%}b{color:#007b6b}</style>
<small>RESNET-56　/　CIFAR-10　/　SEED 42　/　仅无约束剪枝</small><h1>从目标资源反推删除组数</h1>
<p>自然 G21 删除 536 / 1,072 组，THOP 实测剩余 124.724M FLOPs 和 382,362 个参数。参考减少率为 51.133% 和 55.175%。只调整全程删除组数，不限制阶段宽度，不替换依赖组。</p>
<section><h2>查看不同设定的预期资源</h2><select id="arm"></select> <select id="panel"><option value="F">对齐 FLOPs</option><option value="P">对齐参数</option></select> <button id="reset">回到首轮试点</button><svg id="graph" viewBox="0 0 1040 390"></svg>
<p><b>绿色为 FLOPs 减少率</b>，橙色为参数减少率。横轴为设定组稀疏率，虚线段为超出原轨迹的估算，圆点为原 100 期中的实际期末结构。水平线是 G21 目标。</p>
<input id="n" type=range min=430 max=656><p id="readout"></p><p id="replay"></p></section>"""
for k, label in [("F", "计算量对齐主实验"), ("P", "参数量对齐补充实验")]:
    page += (
        "<section><h2>"
        + label
        + "</h2>"
        + table(
            "方法 设定组数 折合组稀疏率% 向下取整输入 FLOPs减少% 参数减少% 每期组数与期数",
            [
                [
                    r["arm"],
                    r["groups"],
                    round(float(r["group_pct"]), 3),
                    r["setting"],
                    rng(r, "F"),
                    rng(r, "P"),
                    r["quotas"],
                ]
                for r in data
                if r["metric"] == k
            ],
        )
        + "<p>区间只表示两种估算的差异，不是置信区间。优先直接传整数目标；向下取整输入仅适用于总分组数恰好为 1,072 的实现。G21 两栏复用同一结果。</p></section>"
    )
page += (
    "<section><h2>单一设定率的局限</h2>"
    + table(
        "方法 折中删除组数 组稀疏率% FLOPs减少% 参数减少% 最大偏差pp",
        [
            [
                r["arm"],
                r["groups"],
                *[round(float(r[x]), 3) for x in ("group_pct", "Fcut", "Pcut")],
                round(max(abs(float(r["Fgap"])), abs(float(r["Pgap"]))), 3),
            ]
            for r in read("initial")
            if r["metric"] == "both"
        ],
    )
    + """<p>折中点仅基于轨迹模型，目标是使两项绝对偏差的较大值最小。该表用于说明为何分开比较，不作为训练约束。</p></section>
<section><h2>可复核范围</h2><p>按历史得分、已删掩码、当期实际权重和每层最少保留一个通道的规则，复原每个周期的组内顺序。整数前缀是结构推算，周期结束点与日志核对。超出 536 组后用全程比例、末 10/20/40 期边际变化、最后一期冻结排序、最近十期平均分排序的中位估计。滚动回测只检验旧轨迹内的外推误差。</p>
<p>第二种估算用新总组数均匀分配给 100 期，沿用旧得分与旧权重重排。旧模型已经剪掉而新排序仍保留的通道可能带有零得分。动态方法改变预算还会重新选权，故重排仅作敏感性检查。围绕轨迹反推值 ±15 组取两种估算最大偏差最小的首轮点。任何新设定都需要真实剪枝后核验，不能由曲线推断精度。</p></section>
<script>const series=DATA,plans=PLAN,alt=ALT,el=k=>document.getElementById(k),X=n=>70+(n-430)*4.1,Y=v=>344-(v-32)*6.35;
for(let a of Object.keys(series))el('arm').add(new Option(a,a));
function draw(reset=false){let a=el('arm').value,k=el('panel').value,p=plans.find(x=>x.arm===a&&x.metric===k);if(reset)el('n').value=p.groups;let n=+el('n').value,v=series[a],s='';
for(let i=35;i<=80;i+=5)s+='<path d="M70 '+Y(i)+'H997" stroke="#e2e9ed"/><text x="12" y="'+(Y(i)+5)+'">'+i+'%</text>';
for(let i=40;i<=60;i+=2)s+='<text x="'+(X(i*10.72)-10)+'" y="375">'+i+'%</text>';
['#007b6b','#ca6518'].forEach((color,j)=>{s+='<path stroke="'+color+'" stroke-dasharray="3 5" d="M70 '+Y([51.133,55.175][j])+'H997"/>';for(let [lo,hi] of [[430,536],[536,656]])s+='<polyline stroke="'+color+'" stroke-width="3" stroke-dasharray="'+(lo===536?'6 5':'none')+'" fill="none" points="'+v.slice(lo,hi+1).map((r,i)=>X(i+lo)+','+Y(r[j])).join(' ')+'"/>';v.forEach((r,i)=>{if(i>=430&&r[2]==='endpoint')s+='<circle cx="'+X(i)+'" cy="'+Y(r[j])+'" r="3.5" fill="'+color+'"/>'})});
el('graph').innerHTML=s+'<path stroke="#283f5b" d="M'+X(n)+' 25V344"/>';el('readout').textContent='删除 '+n+' 组，折合 '+(100*n/1072).toFixed(3)+'%。'+({endpoint:'原轨迹期末',rank_prefix:'原排序前缀',extrapolation:'外推'})[v[n][2]]+'下，两项减少率为 '+v[n][0].toFixed(3)+'% 和 '+v[n][1].toFixed(3)+'%。';
let r=alt.find(x=>x.arm===a&&x.metric===k&&+x.groups===n);el('replay').textContent=r?'100 期改配额重排估计为 '+(+r.Fcut).toFixed(3)+'% 和 '+(+r.Pcut).toFixed(3)+'%。':'该组数未做 100 期改配额重排。'}
el('n').oninput=()=>draw();el('arm').onchange=el('panel').onchange=el('reset').onclick=()=>draw(true);draw(true)</script></html>"""
)
series = {
    a: [
        [float(x["Fcut"]), float(x["Pcut"]), x["source"]]
        for x in curves
        if x["arm"] == a
    ]
    for a in ["A", "B", "C", "S", "G21"]
}
page = (
    page.replace("DATA", json.dumps(series))
    .replace("PLAN", json.dumps(data))
    .replace("ALT", json.dumps(read("schedule_replay")))
)
(out / "report.html").write_text(page, encoding="utf8")
with ZipFile(out / "natural56.zip", "w", 8) as z:
    for p in [*out.glob("*.csv"), out / "report.html", out / "pilot_manifest.json"]:
        z.write(p, p.name)
with ZipFile(out / "natural56.zip") as z:
    assert z.testzip() is None
print([(r["arm"], r["metric"], r["setting"]) for r in data])
