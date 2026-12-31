import csv
import json
from statistics import mean
from zipfile import ZipFile

from budget56 import ROOT
from guard import authorize

authorize()
out = ROOT.parent / "live56_results/AG"


def read(name):
    with (out / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, records):
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


d = out.parent / "full/G21"
p = list(map(json.loads, (d / "periods.jsonl").read_bytes().splitlines()))
bank = json.loads((d / "meta.json").read_bytes())["weights"]
fixed = []
for j, w in enumerate(bank):
    t = [r["sets"][r["map"][j]] for r in p]
    gaps = [
        mean(r["sets"][r["map"][r["winner"]]]["held"]) - mean(x["held"])
        for x, r in zip(t, p)
    ]
    fixed.append(
        {
            "index": j,
            "weights": str(w),
            "search": mean(mean(x["search"]) for x in t),
            "diagnosis": mean(mean(x["held"]) for x in t),
            "gap": mean(gaps),
            "win": sum(x < -1e-6 for x in gaps),
            "lose": sum(x > 1e-6 for x in gaps),
        }
    )
save("fixed", fixed)
j = min(fixed, key=lambda r: r["search"])["index"]
dec = read("decisions")
for x, r in zip(dec, p):
    loss = lambda i, r=r: mean(r["sets"][r["map"][i]]["held"])
    x["grid_gap"] = loss(r["winner"]) - loss(j)
    x["strong"] = int(x["robust"] == "1" and x["grid_gap"] < -1e-6)
save("screened", dec)
summary = []
for label in ("A", "robust", "strong"):
    group = [
        x
        for x in dec[:90]
        if (float(x["A_gap"]) < -1e-6 if label == "A" else int(x[label]))
    ]
    for h in (1, 3, 5, 10):
        summary.append(
            {
                "group": label,
                "n": len(group),
                "h": h,
                "instant": mean(float(x["A_gap"]) for x in group),
                "relative_pp": mean(float(x[f"top1_diff_{h}"]) for x in group),
                "relative_ce": mean(float(x[f"loss_diff_{h}"]) for x in group),
                "gap_pp": mean(float(x[f"top1_gap_{h}"]) for x in group),
                "ahead": sum(float(x[f"top1_gap_{h}"]) > 0 for x in group),
            }
        )
save("matched", summary)
page = """<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>A 与 G21 的结构和时机</title>
<style>body{font:16px/1.7 system-ui;background:#f4f6f9;color:#19304a;max-width:1100px;margin:auto;padding:2%}section{border-radius:15px;background:white;margin:18px 0;padding:22px}small{color:#476584}table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid #e0e7ef;padding:6px}tr:hover{background:#ddf3f0}th{position:sticky;top:0;background:#f0f6f8}div{overflow:auto;max-height:440px}select{font-size:16px;padding:6px}input{width:70%}svg{width:100%}b{color:#007960}em{font-style:normal;color:#8a4c16}</style>
<small>ResNet-56　/　CIFAR-10　/　Seed 42　/　严格双预算</small><h1>相同的末轮精度，不同的删除时机</h1>
<p>A 等权，G21 每期搜索三准则网格。A0、G0 为同种子、同微调配置的无约束参考。预算收紧后，两方法的宽度差异缩小，最后 50 轮平均均为 93.5176%。最佳轮 A 为 93.83%，G21 为 93.75%。</p>
<section><h2>累计删除集合</h2><select id="pair"></select><svg viewBox="0 0 1030 295" id="plot"></svg><p><b>绿色为单侧不同组数</b>　<em>棕色为宽度差绝对值之和的一半</em>。两条线间的差值表示在每块内仍可一对一互换的不同通道数量。</p><input type=range id="t" min=1 max=100 value=100><p id="tip"></p></section>
<section><h2>所有残差块的内部宽度</h2><p>下标从 0 开始。末三列统计严格双预算下的删除集合。</p>"""


def table(title, rs):
    return (
        "<div><table><thead><tr>"
        + "".join("<th>" + h + "</th>" for h in title.split())
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join("<td>" + str(v) + "</td>" for v in r) + "</tr>" for r in rs
        )
        + "</tbody></table></div>"
    )


page += table(
    "卷积 原宽 A0 G0 A G21 同删 仅A删 仅G21删",
    [
        [
            x[k]
            for k in [
                "block",
                "size",
                "A0",
                "G0",
                "A",
                "G21",
                "both",
                "only_A",
                "only_G21",
            ]
        ]
        for x in read("blocks")
    ],
)
page += "</section><section><h2>逐周期决策与后续恢复</h2><p>在 G21 状态比较候选，ΔCE 为动态减参考，负值有利。简单对照包括等权、C 和三个单准则。标星要求胜过全部简单对照和沿用上期权重，至少 3/4 诊断微批胜过 A，且胜过事后按平均搜索 CE 选出的 (0, 0.4, 0.6)。后续为两条真实轨迹的验证精度差，正值有利于 G21。空白表示没有完整观察窗口。星号仅供定位，不能作显著性检验。</p>"
page += table(
    "期 权重 对AΔCE 对最优简单ΔCE 对上期ΔCE 暂缓组 保留到终点数 +1期 +3期 +5期 +10期",
    [
        [
            x["t"] + ("★" if x["strong"] else ""),
            x["weight"],
            *[
                format(float(x[k]), "+.5f") if x[k] else ""
                for k in ("A_gap", "best_simple", "prev")
            ],
            x["spared"],
            x["persist"],
            *[
                format(float(x[f"top1_gap_{h}"]), "+.2f") if x[f"top1_gap_{h}"] else ""
                for h in [1, 3, 5, 10]
            ],
        ]
        for x in dec
    ],
)
page += (
    "</section><section><h2>逐组删除时间</h2><p>空白表示保留到终点。时间差为 G21 减 A，正值表示 G21 删得更晚。</p>"
    + table(
        "ID 卷积 局部索引 A0 G0 A G21 时间差",
        [
            [
                x[k]
                for k in ("gid", "block", "local", "A0", "G0", "A", "G21", "G_minus_A")
            ]
            for x in read("groups")
        ],
    )
    + "</section>"
)
page += (
    "<section><h2>同一万张图像的配对测试</h2>"
    + table(
        "状态 A% G21% 均对 仅A对 仅G21对 均错 预测相同 McNemar双侧p",
        [
            [
                x[k]
                for k in (
                    "model",
                    "A",
                    "G",
                    "both_right",
                    "A_only",
                    "G_only",
                    "both_wrong",
                    "same_prediction",
                )
            ]
            + [round(float(x["mcnemar"]), 4)]
            for x in read("predictions")
        ],
    )
    + "<p>测试集选最佳轮带有选择偏差，精确检验仅描述这对固定模型。图像配对不能替代多种子复验。</p></section>"
)
page += """<script>
const rows=DATA, el=k=>document.getElementById(k), name=x=>x.left+' / '+x.right;
for(let n of new Set(rows.map(name)))el('pair').add(new Option(n,n));
function show(){let r=rows.filter(x=>name(x)===el('pair').value),i=+el('t').value-1,v=r[i],X=j=>60+9.5*j,Y=x=>252-x*2.15,s='';
for(let a=0;a<=100;a+=20)s+='<path stroke="#dfe6ec" d="M60 '+Y(a)+'H1000"/><text x="18" y="'+(Y(a)+5)+'">'+a+'</text>';
for(let a=10;a<=100;a+=10)s+='<text x="'+(X(a-1)-10)+'" y="280">'+a+'</text>';
for(let [k,c] of [['different','#007960'],['width_distance','#b86c23']])s+='<polyline fill="none" stroke="'+c+'" stroke-width="3" points="'+r.map((a,j)=>X(j)+','+Y(+a[k])).join(' ')+'"/>';
el('plot').innerHTML=s+'<path stroke="#182f46" d="M'+X(i)+' 20v232"/>';el('tip').textContent='第 '+v.t+' 期　累计各删 '+v.n+' 组　共同删除 '+v.shared+'　单侧差 '+v.different+'　宽度差 '+v.width_distance+'　块内差 '+v.within_layer+'　Jaccard '+(+v.jaccard).toFixed(3)}
document.oninput=show;show()</script></html>""".replace(
    "DATA", json.dumps(read("trajectory"))
)
(out / "report.html").write_text(page, encoding="utf8")
with ZipFile(out / "AG.zip", "w", 8) as z:
    for p in [
        *out.glob("*.csv"),
        out / "report.html",
        *out.glob("*.npz"),
        *out.glob("*.json"),
    ]:
        z.write(p, p.name)
with ZipFile(out / "AG.zip") as z:
    assert z.testzip() is None
