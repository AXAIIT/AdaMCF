"""Report for paired strict-budget replicas, kept separate from natural baselines."""

import csv
import json
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

from budget56 import require

require()
out = Path("../multi56_results")


def read(k):
    with (out / (k + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(k, rows):
    with (out / (k + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def table(title, labels, data):
    return (
        "<section><h2>"
        + title
        + "</h2><div><table><thead><tr>"
        + "".join("<th>" + x + "</th>" for x in labels.split())
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join("<td>" + str(v) + "</td>" for v in row) + "</tr>"
            for row in data
        )
        + "</tbody></table></div></section>"
    )


summary = read("results")
stats = read("stats")
periods = read("periods")
curves = read("curves")
arms = ["A", "B", "C", "S", "G21"]
seeds = ["0", "1", "2", "42", "123"]
baseline = {}
series = {}
moves = []
for r in summary:
    a = r["arm"]
    s = r["seed"]
    baseline[s, a] = r
    series.setdefault(s, {})[a] = [
        [round(float(v[k]), 8) for k in ("top1", "train_loss", "test_loss", "lr")]
        for v in curves
        if v["seed"] == s and v["arm"] == a
    ]
    d = [v for v in periods if v["arm"] == a and v["seed"] == s]
    changed = [v for v in d if int(v["changed"])]
    moves.append(
        {
            "seed": s,
            "arm": a,
            "events": len(changed),
            "all_mean": mean(float(v["delta_ce"]) for v in d),
            "changed_avg": mean(float(v["delta_ce"]) for v in changed)
            if changed
            else "",
            "changed_median": median(float(v["delta_ce"]) for v in changed)
            if changed
            else "",
            "improved": sum(float(v["delta_ce"]) < -1e-6 for v in changed),
            "worse": sum(float(v["delta_ce"]) > 1e-6 for v in changed),
            "repair": mean(float(v["repair_ce"]) for v in d),
            "reselect": mean(float(v["reselect_ce"]) for v in d),
            "unique_weights": len({v["alpha"] for v in d}),
            "direct": sum(int(v["viable"]) for v in d)
            / sum(int(v["raw_unique"]) for v in d),
        }
    )
save("intervention", moves)
for group, ss in [("全部", seeds), ("新增四组种子", ["0", "1", "2", "123"])]:
    series[group] = {
        a: [
            [mean(series[s][a][i][j] for s in ss) for j in range(4)] for i in range(300)
        ]
        for a in arms
    }


def fmt(x, k):
    return format(float(x[k]), ".4f")


page = """<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>严格双预算 · 五种子配对</title>
<style>body{background:#f2f6f8;color:#193750;max-width:1160px;padding:3%;margin:auto;font:16px/1.7 system-ui}section{background:white;border-radius:14px;padding:20px;margin:18px 0}table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}td,th{padding:6px;border-bottom:1px solid #dde5eb}tr:hover{background:#ecf9f6}div{overflow:auto;max-height:500px}select{font-size:15px;padding:4px}small{color:#567084}label{padding-right:12px;font-weight:bold}canvas{width:100%;height:340px}#tip{min-height:44px}</style>
<small>ResNet-56　/　CIFAR-10　/　5 × 5　/　51% FLOPs　/　56% 参数　/　±0.25 个百分点</small>
<h1>严格双预算下的配对重复实验</h1>
<p>每种方法都接受相同的结构预算修正。A 为等权、B 为激活 RMS、C 为固定 (0, 0.6, 0.4)、S 为动态单选、G21 为三准则网格。无约束算法消融应单独报告。Seed 42 沿用旧结果并参与过预算选择，新增四个种子另列。所有模型从同一份 93.27% 预训练权重出发。</p>
<section><h2>300 轮微调轨迹</h2><select id="seed"></select> <select id="metric"><option>测试 Top-1 %</option><option>训练 CE</option><option>测试 CE</option><option>学习率</option></select> <select id="range"><option value="1">全部 300 轮</option><option value="201">最后 100 轮</option><option value="251" selected>最后 50 轮</option><option value="291">最后 10 轮</option></select> <select id="ref"><option value="">绝对值</option></select><p id="keys"></p>
<canvas width="2000" height="680" id="chart"></canvas><div id="tip"></div><small>相对值取各方法减去选定的参考方法。鼠标悬停查看各轮数值。跨种子平均曲线的峰值与各自最佳轮的平均值含义不同。</small></section>"""
page += table(
    "方法均值与种子间样本标准差",
    "方法 剪后% 最佳% 末轮% 末50轮均值% FLOPs减少% 参数减少% 介入期 数值修正耗时秒 决策秒",
    [
        [
            x["arm"],
            *[
                f"{float(x[k]):.3f} ± {float(x[k + '_sd']):.3f}"
                for k in ["pre", "best", "last", "tail50"]
            ],
            *[
                fmt(x, k)
                for k in ["flops", "params", "events", "guard_s", "decision_s"]
            ],
        ]
        for x in read("overall")
    ],
)
page += table(
    "各自最佳测试精度",
    "种子 A B C S G21 G21减A",
    [
        [
            s,
            *[baseline[s, a]["best"] for a in arms],
            format(
                float(baseline[s, "G21"]["best"]) - float(baseline[s, "A"]["best"]),
                "+.2f",
            ),
        ]
        for s in seeds
    ],
)
page += table(
    "配对差值 · G21 减各对照（百分点）",
    "基线 指标 均值 配对标准差 95%下界 95%上界 双侧p 胜/平/负 新增四种子均值",
    [
        [
            x["baseline"],
            x["metric"],
            *[fmt(x, k) for k in ("avg", "sd", "lo", "hi", "p")],
            "/".join(x[k] for k in ("wins", "ties", "losses")),
            fmt(x, "new4"),
        ]
        for x in stats
        if x["metric"] in ("best", "tail50", "last", "pre")
    ],
)
page += "<p>主比较是 G21 减 A 的各自最佳轮差。区间为配对差的 t 区间，依赖近似正态假设。p 为双侧精确符号翻转检验，假设零效应下差值符号可交换。5 对数据最小可能 p 为 0.0625。其余比较为探索性分析，未做多重校正。测试集选择最佳轮存在选择偏差。</p>"
page += table(
    "逐次执行记录",
    "种子 方法 FLOPs减少% 参数减少% 剪后 最佳 最佳轮 末轮 末50 首次干预 干预期数 无可行候选期数 换组数",
    [
        [
            r["seed"],
            r["arm"],
            *[fmt(r, k) for k in ("flops", "params", "pre", "best")],
            r["epoch"],
            r["last"],
            fmt(r, "tail50"),
            r["first"] or "—",
            r["events"],
            r["blocked"],
            r["changed_groups"],
        ]
        for r in summary
    ],
)
page += table(
    "G21 同状态诊断与最终结构",
    "种子 基线 删除重合率% 不同删除期数 诊断CE差 胜/平/负",
    [
        [
            x["seed"],
            x["baseline"],
            round(float(x["overlap"]) * 100, 2),
            x["different"],
            format(float(x["diag"]), "+.6f"),
            "/".join(x[k] for k in ("wins", "ties", "losses")),
        ]
        for x in read("structure")
    ],
)
page += "<p>诊断 CE 差在同一 G21 网络状态下比较预算修正后的候选，负值有利。删除重合率在两条独立训练轨迹的终点计算。干预期按当期受控与原始赢家的实际删除集合不同计数。</p>"
page += """<script>
const data=DATA,colors=['#996418','#566471','#1a68c3','#883fc6','#00816f'],names=['A','B','C','S','G21'],el=id=>document.getElementById(id),c=el('chart'),g=c.getContext('2d');
for(let s of ['全部','新增四组种子','0','1','2','42','123'])el('seed').add(new Option(s,s));
names.forEach((n,i)=>{el('keys').insertAdjacentHTML('beforeend','<label style="color:'+colors[i]+'"><input type=checkbox id="b'+i+'" checked>'+n+'</label>');el('ref').add(new Option('减去 '+n,n))})
function draw(pos=299){
let d=data[el('seed').value],a=+el('range').value-1,m=el('metric').selectedIndex,b=el('ref').value,ids=names.filter((n,i)=>el('b'+i).checked),v=(n,i)=>d[n][i][m]-(b?d[b][i][m]:0),Y=ids.flatMap(n=>d[n].slice(a).map((r,i)=>v(n,i+a))),lo=Math.min(...Y),hi=Math.max(...Y),x=i=>150+1800*(i-a)/(299-a),y=t=>605-550*(t-lo)/(hi-lo||1);
g.clearRect(0,0,2000,680);el('tip').textContent='';if(!ids.length)return;
g.font='26px system-ui';g.fillStyle='#425772';g.lineWidth=2;for(let j=0;j<=5;j++){let t=lo+(hi-lo)*j/5;g.strokeStyle='#e1e6ef';g.beginPath();g.moveTo(150,y(t));g.lineTo(1950,y(t));g.stroke();g.fillText(t.toFixed(m===0?3:6),8,y(t)+8);let i=Math.round(a+(299-a)*j/5);g.fillText(i+1,x(i)-15,660)}
pos=Math.max(a,Math.min(299,pos));g.fillRect(x(pos),34,2,580);el('tip').innerHTML='第 '+(pos+1)+' 轮　';
for(let n of ids){let color=colors[names.indexOf(n)];g.strokeStyle=color;g.lineWidth=4;g.beginPath();for(let i=a;i<300;i++)g.lineTo(x(i),y(v(n,i)));g.stroke();el('tip').innerHTML+='<b style="color:'+color+'">'+n+' '+v(n,pos).toFixed(m===0?4:6)+'</b>　'}
}
document.onchange=()=>draw();c.onpointermove=e=>{let a=+el('range').value-1;draw(Math.round(a+(299-a)*(e.offsetX/c.clientWidth*2000-150)/1800))};draw()</script></html>""".replace(
    "DATA", json.dumps(series)
)
(out / "report.html").write_text(page, encoding="utf8")

shifts = []
for s in seeds:
    for a in arms:
        path = (
            out / "full" / s if s != "42" else out.parent / "live56_results/full"
        ) / a
        records = list(
            map(json.loads, (path / "periods.jsonl").read_bytes().splitlines())
        )
        for r in records:
            raw = set(r["sets"][r["raw_map"][r["native"]]]["ids"])
            chosen = set(r["chosen"])
            for side, items in (("added", chosen - raw), ("deferred", raw - chosen)):
                for gid in sorted(items):
                    shifts.append(
                        {
                            "seed": s,
                            "arm": a,
                            "period": r["period"],
                            "side": side,
                            "gid": gid,
                            "stage": 1 + sum(gid >= k for k in [144, 432, 1008]),
                            "delta_ce": r["delta_ce"],
                        }
                    )
save("shifts", shifts)


def moved(s, a, side):
    data = [x for x in shifts if x["seed"] == s and x["arm"] == a and x["side"] == side]
    return " / ".join(str(sum(x["stage"] == j for x in data)) for j in range(1, 5))


note = table(
    "当期最终决策相对当期无约束赢家的改动",
    "种子 方法 新增删除 暂缓删除",
    [
        [s, a, moved(s, a, "added"), moved(s, a, "deferred")]
        for s in seeds
        for a in arms
    ],
)
note += "<p>各列依次为第一、二、三阶段内部组与共享组的事件次数，重复暂缓可重复计数。A 的 168 次新增删除中 167 次来自第一阶段。受控 A 的结果包含预算修正贡献。事件表的 delta_ce 为该期整个集合的差值，不能按事件累加。</p>"
page = page.replace("<script>", note + "<script>")
(out / "report.html").write_text(page, encoding="utf8")
with ZipFile(out / "paired56.zip", "w", 8) as z:
    for p in [
        out / "report.html",
        *out.glob("*.csv"),
        *out.glob("*.json*"),
        *out.glob("full/*/*/verified.sha256"),
    ]:
        z.write(p, p.relative_to(out))
with ZipFile(out / "paired56.zip") as z:
    assert z.testzip() is None
