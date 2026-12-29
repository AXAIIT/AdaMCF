"""From unpacked phase10 run, summarize frozen decisions, timings and controls."""

import csv
import json
import math
from itertools import combinations
from pathlib import Path
from statistics import mean, median

import numpy as np


def save(k, v):
    with open(k + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=v[0])
        w.writeheader()
        w.writerows(v)


def group(v, cols):
    h = {}
    for x in v:
        h.setdefault(tuple(x[k] for k in cols), []).append(x)
    return h


def avg(v, k):
    return mean(float(x[k]) for x in v)


cand = []
cycles = []
pairs = []
exact = []
extra = []
for d in sorted(Path(".").glob("*_*/data.json")):
    r = json.loads(d.read_bytes())
    net = r["depth"]
    m = np.array(r["metrics"])
    assert m.shape == (len(r["sets"]), 2, 8) and np.isfinite(m).all()
    search = m[:, 0, :4].mean(1)
    held = m[:, 0, 4:].mean(1)
    base = np.mean(r["base"][0][4:])
    drop = np.mean(r["base"][1][4:]) - m[:, 1, 4:].mean(1)
    sets = list(map(set, r["sets"]))
    assert len(r["cycles"]) == 56
    for (src, q), g in group(r["cycles"], ["src", "q"]).items():
        head = {"net": net, "seed": r["seed"], "source": src, "q": q}
        a = {v["pool"]: v for v in g}
        assert len(a) == 7
        S = a["S3"]["chosen"]
        E = a["Equal"]["chosen"]
        ref = a["G66"]["chosen"]
        single = set(a["S3"]["indices"])
        union = {j for t in g for j in t["indices"]}
        minsearch = min(search[list(union)])
        for label, v in a.items():
            js = v["indices"]
            U = list(dict.fromkeys(js))
            j = min(U, key=search.__getitem__)
            assert j == v["chosen"] and len(js) == len(r["grids"][label])
            assert v["forward250"] == (0 if len(U) == 1 else 2 * len(U))
            for w, i in zip(r["grids"][label], js):
                assert abs(sum(w) - 1) < 1e-6 and len(sets[i]) == q
                cand.append(
                    dict(
                        **head,
                        pool=label,
                        L=w[0],
                        Act=w[1],
                        GW=w[2],
                        id=i,
                        ids=" ".join(map(str, sorted(sets[i]))),
                        search=search[i],
                        held=held[i],
                        damage=held[i] - base,
                        drop=drop[i],
                        **{f"ce{k + 1}": x for k, x in enumerate(m[i, 0])},
                        **{f"acc{k + 1}": x for k, x in enumerate(m[i, 1])},
                    )
                )
            dist = [len(sets[h] - sets[k]) / q for h, k in combinations(U, 2)]
            row = dict(
                **head,
                pool=label,
                raw=len(js),
                unique=len(U),
                distinct_rate=len(U) / len(js),
                novel_sets=len(set(U) - single),
                distance=mean(dist) if dist else 0,
                id=j,
                winner=" ".join(map(str, r["grids"][label][js.index(j)])),
                novel=int(j not in single),
                same66=int(j == ref),
                shared=sum(i >= r["internal"] for i in sets[j]),
                base=base,
                search=search[j],
                regret=search[j] - minsearch,
                damage=held[j] - base,
                drop=drop[j],
                oracle=min(held[U]) - base,
                forward250=v["forward250"],
                generation_ms=v["generation"] * 1000,
                decision_ms=v["decision"] * 1000,
                diagnostic_ms=v["diagnostics"] * 1000,
                gpu=r["gpu"],
            )
            cycles.append(row)
            for control in ["S3", "Equal", "G66", "G10", "G15", "G21"]:
                b = a[control]["chosen"]
                pairs.append(
                    dict(
                        **head,
                        pool=label,
                        control=control,
                        held=held[j] - held[b],
                        search=search[j] - search[b],
                        drop=drop[j] - drop[b],
                        swaps=len(sets[j] - sets[b]),
                    )
                )
            if not label.startswith("G"):
                continue
            plus = U + ([] if E in U else [E])
            alt = min(plus, key=search.__getitem__)
            extra.append(
                dict(
                    **head,
                    pool=label,
                    extra=int(E not in U),
                    changed=int(j != alt),
                    damage=held[alt] - base,
                    delta=held[alt] - held[j],
                )
            )
            # Exact random-subset expectation for the search winner at matched cost.
            for mode in ("all", "fusion"):
                ids = (
                    U
                    if mode == "all"
                    else list(
                        dict.fromkeys(
                            i for i, w in zip(js, r["grids"][label]) if max(w) < 1
                        )
                    )
                )
                ordered = sorted(ids, key=search.__getitem__)
                k = min(len(ids), len(single))

                def expect(b, k=k, held=held):
                    n = len(b)
                    return sum(
                        held[t] * math.comb(n - 1 - h, k - 1) / math.comb(n, k)
                        for h, t in enumerate(b[: n - k + 1])
                    )

                delta = expect(ordered) - expect(
                    sorted(dict.fromkeys(a["S3"]["indices"]), key=search.__getitem__)
                )
                exact.append(dict(**head, pool=label, mode=mode, k=k, delta=delta))
assert len(cycles) == 560 and len(cand) == 40 * 2 * 122
for name, rows in [
    ("candidates", cand),
    ("cycles", cycles),
    ("paired", pairs),
    ("center", extra),
    ("matched", exact),
]:
    save(name, rows)
for name, v, keys, values in [
    (
        "summary",
        cycles,
        "net source q pool",
        "unique distinct_rate novel_sets distance novel same66 search regret damage drop oracle forward250 generation_ms decision_ms",
    ),
    ("effects", pairs, "net source q pool control", "held search drop swaps"),
    ("center_summary", extra, "net source q pool", "extra changed damage delta"),
    ("matched_summary", exact, "net source q pool mode", "k delta"),
]:
    res = []
    for key, b in group(v, keys.split()).items():
        assert len(b) == 5
        row = dict(zip(keys.split(), key)) | {k: avg(b, k) for k in values.split()}
        if name == "effects":
            ds = [x["held"] for x in b]
            row.update(
                win=sum(x < -1e-6 for x in ds),
                tie=sum(abs(x) <= 1e-6 for x in ds),
                loss=sum(x > 1e-6 for x in ds),
                median=median(ds),
            )
        if name == "summary":
            row.update(median_ms=median(x["decision_ms"] for x in b))
        res.append(row)
    save(name, res)
print(len(cand), len(cycles))

# Select a fixed weight by mean search CE on the other four sampling seeds.
fixed = []
for (net, src, q, label), g in group(cand, ["net", "source", "q", "pool"]).items():
    if not label.startswith("G"):
        continue
    indexed = group(g, ["L", "Act", "GW"])
    for seed in (42, 0, 1, 2, 3):
        fit = {
            w: avg([v for v in a if v["seed"] != seed], "search")
            for w, a in indexed.items()
        }
        key = min(fit, key=fit.get)
        f = next(v for v in indexed[key] if v["seed"] == seed)
        u = min([v for v in g if v["seed"] == seed], key=lambda x: x["search"])
        fixed.append(
            {
                "net": net,
                "source": src,
                "q": q,
                "pool": label,
                "seed": seed,
                "fixed": str(key),
                "fixed_damage": f["damage"],
                "dynamic_damage": u["damage"],
                "delta": u["held"] - f["held"],
                "same": int(u["id"] == f["id"]),
            }
        )
save("fixed", fixed)


# Compact human-readable audit. Run on the original archive.
def table(rows, cols):
    def fmt(x):
        return f"{float(x):.6f}" if isinstance(x, (float, np.floating)) else str(x)

    return "\n".join(
        ["|" + "|".join(cols.split()) + "|", "|" + "---|" * len(cols.split())]
        + ["|" + "|".join(fmt(x[k]) for k in cols.split()) + "|" for x in rows]
    )


report = """# L1、激活 RMS、GW 三角网格冻结比较

**建议** 以 G21 为主候选，G6 为低成本对照，G66 只作高密度参照。G21 在复用批次下两模型 20% 单步压力测试均值最低。复用条件下 G21 对 G66 的中位决策耗时降低约 68%。在 500 张校准条件下 110 的最低损伤转为 G66。此选择来自对已有诊断结果的探索，尚未在独立轨迹验证。

## 设计和限制

每个模型使用一个预训练检查点，56/10 为 akamaster Option A，110/100 为 RepDistiller。种子 42、0、1、2、3 是取样和增强重复。使用 phase9 的相同输入索引及归一化评分。Reuse 取首批训练模式激活（128/64 张，批统计），Cal500 取 500 张无增强冻结 BN 激活。激活统计和搜索、诊断的图片分离。两套权重的预训练可能见过这些样本。每次从原始模型独立施加掩码，不更新或累积。每个“周期”由模型、种子、激活来源、预算与搜索方案定义。6/11 接近单期，另三档约 5%、10%、20% 依赖组。不能换算为等 FLOPs 或连续剪枝精度。

三个非负整数之和为 n，各除以 n 得到 L1、Act、GW 权重。S3 为三顶点。G6/10/15/21/66 的 n 分别为 2/3/4/5/10。各网格并不全部嵌套，G66 包含 G21。仅 G10 自带严格等权。每个方案按删除 ID 去重，先比较 500 张搜索图的平均 CE，平局优先较小 L1 再较小 Act。单一结构不做选择前向，分数另行补记。独立诊断 500 张不参与选优。所有方案单独计算搜索耗时，固定等权只用生成时间。诊断复用相同结构缓存，不可用诊断耗时比较成本。

cycles.csv 有 560 行，candidates.csv 有 9,760 行。ce1–4 为搜索，ce5–8 为诊断，acc 同序。各微批 125 张，实际 GPU 每次前向合并两批。id 只在同一模型和种子下唯一。damage 为诊断 CE 减稠密基线，drop 为诊断精度下降百分点。distance 是池内不同结构两两平均替换组数除以预算。novel 是胜者无法由三个顶点直接取得的比例。regret 是搜索 CE 相对当期所有网格与等权并集最小值的差。oracle 仅是事后诊断下界。耗时为同步墙钟，含 CPU 排序、去重和 GPU 搜索，不含初始评分、诊断、导出和训练，每状态执行一次并跨五次抽样取中位。显卡日志见 out.tgz 内 gpu.jsonl。

## 独立价值

20% 压力档复用时，G21 在 56 对 S3 为 4 胜 1 平，对等权 5 胜。110 两项均 5 胜。fixed.csv 用其余四个种子的搜索均值选定同模型同预算的固定网格权重，再对留下的种子测诊断。56 的动态 G21 相对这个固定参照平均降低约 0.08082，110 五次均选 (0.6,0.2,0.2)，没有动态增益。各次共享同一模型，差异只反映取样条件。不能宣称自适应对两个模型都优于优秀固定权重。

matched.csv 对所有去重结构或仅非顶点权重的结构做等数量比较。每侧随机抽取 k 个不同结构，以搜索排序第 i 名赢得抽样的概率 C(N−i,k−1)/C(N,k) 加权诊断 CE。非顶点权重仍可能映射成顶点结构。20% 时各网格的非顶点三选一对 110 均改善，56 仅 G6 改善。不能把完整网格相对 S3 的收益全部归给准则融合。center.csv 检查在原网格末尾补入等权，20% 复用时 G21 两模型均未改变赢家。

"""
for net in [56, 110]:
    for src in ["Reuse", "Cal500"]:
        agg = []
        for (q, label), g in sorted(
            group(
                [x for x in cycles if x["net"] == net and x["source"] == src],
                ["q", "pool"],
            ).items(),
            key=lambda z: (z[0][0], z[1][0]["raw"]),
        ):
            agg.append(
                dict(
                    q=q,
                    pool=label,
                    **{
                        k: avg(g, k)
                        for k in [
                            "unique",
                            "distance",
                            "novel",
                            "damage",
                            "drop",
                            "forward250",
                        ]
                    },
                    ms=median(x["decision_ms"] for x in g),
                )
            )
        report += (
            f"## ResNet-{net} · {src}\n\n"
            + table(agg, "q pool unique distance novel damage drop forward250 ms")
            + "\n\n"
        )
Path("report.md").write_text(report, encoding="utf8")
