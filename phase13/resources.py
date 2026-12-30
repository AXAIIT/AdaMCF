"""Post-hoc resource audit on the ten paired Seed 42 runs, no training."""

import csv
import itertools
import json
from pathlib import Path

import numpy as np


def save(key, rows):
    with open(key + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def rank(v):
    return [((v < t).sum() + (v <= t).sum() + 1) / 2 for t in v]


def profile(w):
    f = p = 0
    prev = w[27]
    data = {}
    for i, h in enumerate([32, 16, 8]):
        out = w[27 + i]
        hidden = w[i * 9 : i * 9 + 9]
        kernel = 27 * prev if i == 0 else 0
        bn = prev if i == 0 else 0
        for u in hidden:
            kernel += 9 * (prev + out) * u
            bn += u + out
            prev = out
        params = kernel + 2 * bn
        flops = (2 * kernel + 8 * bn) * h * h
        data.update(
            {
                f"width{i + 1}": sum(hidden),
                f"output{i + 1}": out,
                f"F{i + 1}": flops,
                f"P{i + 1}": params,
            }
        )
        f += flops
        p += params
    data.update(flops=f + 20 * prev, params=p + 10 * prev + 10)
    return data


with open("results.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 10
table = []
for r in rows:
    k = r["arm"]
    d = (
        Path("five/full") / k
        if k.endswith("5")
        else Path("../phase12_seed42/full") / ("FT" + k[1:])
        if k.startswith("G")
        else Path("refit/full") / ("FT" + k)
    )
    w = list(map(len, json.loads((d / "pruned.json").read_bytes())["widths"]))
    u = profile(w)
    th = json.loads((d / "thop.json").read_bytes())
    assert all(u[key] == v for key, v in th["compact"].items())
    table.append(
        {
            "arm": k,
            **u,
            "Fcut": float(r["flops"]),
            "Pcut": float(r["params"]),
            **{a: float(r[a]) for a in ["best", "last", "tail50"]},
        }
    )
save("resources", table)
pairs = []
for a, b in itertools.combinations(table, 2):
    pairs.append(
        {
            "a": a["arm"],
            "b": b["arm"],
            "distance": max(abs(a[t] - b[t]) for t in ["Fcut", "Pcut"]),
            **{t: a[t] - b[t] for t in ["Fcut", "Pcut", "best", "tail50", "last"]},
        }
    )
save("matches", sorted(pairs, key=lambda x: x["distance"]))
v = np.array(
    [[r[k] for r in table] for k in ["Fcut", "Pcut", "best", "tail50", "last"]]
)
print(np.corrcoef(v)[:2], np.corrcoef([rank(t) for t in v])[:2])
print("VIF", 1 / (1 - np.corrcoef(v)[0, 1] ** 2))
base = next(r for r in table if r["arm"] == "G21")
for r in table:
    print(
        r["arm"],
        *(round((base[t] / r[t] - 1) * 100, 2) for t in ["flops", "params"]),
        *[base["F" + str(i)] - r["F" + str(i)] for i in [1, 2, 3]],
    )
html = """<!doctype html><html lang=zh-CN><meta charset=utf-8><title>ResNet-56 资源与精度</title><style>body{font:16px/1.65 system-ui;max-width:1040px;margin:3% auto;background:#f3f6fa;color:#132d48}section{background:white;padding:24px;margin:16px;border-radius:15px}table{width:100%;text-align:right;border-collapse:collapse}td,th{padding:6px;border-bottom:1px solid #dde6ed}tr:hover{background:#ecfaf8}svg{width:100%}select{font-size:16px;padding:5px}small{color:#516674}</style><section><small>ResNet-56　/　CIFAR-10　/　Seed 42　/　536 组</small><h1>计算量、参数量与精度</h1><p>十组实验的两项压缩率相关系数为 −0.994。改变横轴可查看同一批结构在不同预算下的表现。选中点或表格行可切换参照。</p><select id="x"><option value="flops">剩余 FLOPs (M)</option><option value="params">剩余参数 (K)</option><option value="Fcut">FLOPs 减少 (%)</option></select> <select id="y"><option value="best">最佳 Top-1 (%)</option><option value="tail50">最后 50 轮平均 (%)</option><option value="last">末轮 (%)</option><option value="Pcut">参数减少 (%)</option></select><svg viewBox="0 0 1000 400" id="chart"></svg><b id="label"></b></section><section><h2>实际结构及相对差值</h2><p>三个阶段均为 9 个残差块的内部通道数之和。差值均取该行减选中方法。FLOPs 和参数为剩余量。</p><div style="overflow:auto"><table><thead><tr><th>组</th><th>阶段1</th><th>阶段2</th><th>阶段3</th><th>FLOPs M</th><th>参数 K</th><th>最佳%</th><th>末50%</th><th>Δ计算%</th><th>Δ参数%</th></tr></thead><tbody id="tb"></tbody></table></div><small>最佳精度取测试集最高轮，存在选择偏差。横轴采用绝对资源时越靠左越省，采用压缩率时越靠右越省。仅做描述性比较。</small></section><script>
const rows=DATA,get=id=>document.getElementById(id);let current="G21";
function draw(k){current=k;let b=rows.find(r=>r.arm===k),x=get("x").value,y=get("y").value,scale=x==="flops"?1e6:x==="params"?1000:1;
let xx=rows.map(r=>r[x]/scale),yy=rows.map(r=>r[y]),l=Math.min(...xx),h=Math.max(...xx),u=Math.min(...yy),v=Math.max(...yy),s="";
for(let i=0;i<=5;i++){let a=80+i*166,t=340-i*58;s+='<path stroke="#d6dfe8" d="M80 '+t+'H910 M'+a+' 50V340"/><text x="5" y="'+(t+5)+'">'+(u+(v-u)*i/5).toFixed(3)+'</text><text x="'+(a-18)+'" y="372">'+(l+(h-l)*i/5).toFixed(2)+'</text>'}
get("tb").innerHTML="";let used=[];
rows.forEach((r,i)=>{let a=80+830*(xx[i]-l)/(h-l),t=340-290*(yy[i]-u)/(v-u),c=r===b?"#ce4a23":"#087b78",ty=t-12;while(used.some(([px,py])=>Math.abs(px-a)<50&&Math.abs(py-ty)<18))ty+=21;used.push([a,ty]);s+='<g data-k="'+r.arm+'" fill="'+c+'" style="cursor:pointer"><title>'+r.arm+' '+xx[i].toFixed(4)+' / '+yy[i].toFixed(4)+'</title><circle cx="'+a+'" cy="'+t+'" r="7"/><text x="'+(a+6)+'" y="'+ty+'">'+r.arm+'</text></g>';get("tb").innerHTML+='<tr style="cursor:pointer;color:'+c+'" data-k="'+r.arm+'">'+[r.arm,r.width1,r.width2,r.width3,(r.flops/1e6).toFixed(2),(r.params/1000).toFixed(2),r.best.toFixed(2),r.tail50.toFixed(4),((r.flops/b.flops-1)*100).toFixed(2),((r.params/b.params-1)*100).toFixed(2)].map(v=>'<td>'+v+'</td>').join("")+'</tr>'});get("chart").innerHTML=s;get("label").textContent="参照方法　"+k;document.querySelectorAll("[data-k]").forEach(el=>el.onclick=()=>draw(el.dataset.k))}
document.onchange=()=>draw(current);draw(current)</script></html>"""
Path("resources.html").write_text(
    html.replace("DATA", json.dumps(table)), encoding="utf8"
)
