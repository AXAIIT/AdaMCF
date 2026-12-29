"""Run after dense_results.py from the extracted archive."""

import csv
from pathlib import Path

import numpy as np


def data(name):
    with open(name + ".csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with open(name + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


perf = data("performance")
effects = data("effects")
audit = data("audit")
byseed = data("pairs")
overview = []
for net in ["56", "110"]:
    for seed in ("42", "0", "1", "2", "3"):
        z = np.load(net + "_" + seed + "/scores.npz")["z"]
        overview.append(
            dict(
                net=net,
                seed=seed,
                **{
                    key: int((z[i] == 0).sum())
                    for i, key in enumerate(["Reuse", "Aug", "Clean", "Cal500"], 5)
                },
            )
        )
save("zeros", overview)
paired = []
for x in effects:
    if x["pool"] != "mixed":
        continue
    v = [
        y
        for y in byseed
        if all(
            y[k] == x[k] for k in ["net", "q", "pool", "left", "right", "source", "ref"]
        )
    ]
    assert len(v) == 5
    a = np.array([float(t["held"]) for t in v])
    paired.append(
        dict(
            **x,
            robust_wins=sum(a < -1e-6),
            near=sum(abs(a) <= 1e-6),
            robust_losses=sum(a > 1e-6),
            **{"seed_" + t["seed"]: t["held"] for t in v},
        )
    )
save("mixed_paired", paired)
n = 0
with open("candidates.csv", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        n += 1
        assert (
            abs(sum(float(row[k]) for k in ["wL", "wR", "w3", "wF", "wG"]) - 1) < 1e-5
        )
        for i, k in ((1, "search"), (5, "held")):
            assert (
                abs(
                    sum(float(row["ce" + str(z)]) for z in range(i, i + 4)) / 4
                    - float(row[k])
                )
                < 1e-8
            )
assert n == 65200
text = f"""# 公开预训练模型冻结评价 · 8 种准则组合

原始权重 SHA-256 与种子见 audit.csv。ResNet-56/CIFAR-10 的 akamaster Option A 在测试集 9327/10000，RepDistiller ResNet-110/CIFAR-100 7431/10000。每个任务仅一份稠密权重，42、0、1、2、3 是抽样和增强种子。候选共 {n:,} 条，跨状态相加的实际去重结构为 {sum(int(t["distinct"]) for t in audit):,}。每条记录均校验了权重、搜索与诊断分批均值。相同状态同一删除集合复用结果。

## 设计

- 仅稠密起点，每个预算独立施加临时硬掩码，不累积删除。56 的 27 个块内部 1008 组，Option A 的中心通道跨阶段对齐合并为 64 个共享组，共 1072。110 的 54 个块内部 2016 组和三个投影阶段 112 个共享组，共 2128。每层最少保留一个通道。该组映射用于冻结对照，未物理导出网络。56 的简化对齐规则仍需在正式压紧时处理补零索引。组数比例不代表 FLOPs。
- 6/11 组模拟常规单期，54/106 和 107/213 分别接近 5% 和 10%。前两档损伤近零后追加 214/426 组约 20% 压力测试，属于探索。不能将这些结果当作多周期训练或微调效果。
- 按类别分离 SGD、搜索、诊断和保留集。搜索与诊断各 500 张、各 4 批，每个种子各取不同段。它们与采集批次隔离，预训练可能已见过。只按搜索 CE 最低选优，出现并列按候选文件顺序。未按诊断结果选权重。
- 训练批次为 128/64，常规零填充裁剪与随机翻转。用副本的批统计前向求取一次冻结梯度，关闭 BN 运行缓冲更新，没有优化器、参数更新或训练。梯度加 1e-4/5e-4 权重衰减，无历史动量。准则按组为平均绝对值、权重均方根、(1−cos)/2 或激活均方根、梯度平方和、绝对权重梯度乘积之和。各列全局 L2 归一化。
- Reuse 在求梯度同一次前向上采集激活，不加模型前向，但仍有归约成本。Aug 是同图冻结 BN，Clean 同样本无增强冻结 BN，Cal500 是包含 Clean 的 500 张无增强图片。内部用 BN1 后 ReLU，跨块和跨阶段共享组以所有关联残差输出均方平均开方。scores.npz 储存 z 矩阵行序 L、R、Cos、F、G、Reuse、Aug、Clean、Cal500。ids 前 500 为采集池，后两段为搜索和诊断。每个状态核对了模型参数、缓冲及有无 hook 输出，掩码图复核两个结构，含共享组最多的一个。
- 代号 L=L1，R=权重 RMS，A=激活 RMS，F=Fisher，G=GW。Q5-O 为 L/R/Cos/F/G，Q5-A 为 L/R/A/F/G，Q4-A 为 L/A/F/G，Q4-B 为 R/A/F/G，Q3-A 为 L/A/G，Q3-B 为 R/A/G，Q2-A 为 L/A，Q1-A 为 A。比较 Q4-A 与 Q3-A 或 Q4-B 与 Q3-B 检验 Fisher。
- mixed 统一使用原 53 个非单准则模板，删除项归零并重归一。Q1-A 等价于单激活。all 包括有效纯准则，single 只用纯准则，equal 是等权，M5 为先前固定五融合模板。结构数因重复而不同。candidates.csv 中 rule 表示原模板名称，第三槽 w3 的真实含义由 source 指定。ce1–4 是搜索，ce5–8 是独立诊断，acc 同序。损伤 damage 为诊断 CE 减未删基线，drop 为基线减诊断 Top-1 百分点。oracle 仅是事后下界。
- 逐种子配对差见 mixed_paired.csv。负 held 表示左侧改善。robust_wins/near/robust_losses 以 ±1e-6 CE 作数值容差。各模型的五次抽样不代表五份独立权重。

"""
for net in ["56", "110"]:
    text += f"## ResNet-{net} · 诊断 CE 增量\n\n"
    for pool in ["mixed", "all", "equal", "M5"]:
        x = [r for r in perf if r["net"] == net and r["pool"] == pool]
        text += f"### {pool}\n\n|组合|组数|复用或原 Cos|同图冻结 BN|无增强小批|500 张|\n|---|---:|---:|---:|---:|---:|\n"
        for q in sorted({r["q"] for r in x}, key=int):
            for tag in sorted({r["tag"] for r in x}, reverse=True):
                y = {
                    r["source"]: float(r["damage"])
                    for r in x
                    if r["tag"] == tag and r["q"] == q
                }
                text += (
                    f"|{tag}|{q}|"
                    + "|".join(
                        f"{y[k]:.6f}" if k in y else "—"
                        for k in [
                            "Cos" if tag == "Q5-O" else "Reuse",
                            "Aug",
                            "Clean",
                            "Cal500",
                        ]
                    )
                    + "|\n"
                )
        text += "\n"
Path("report.md").write_text(text, encoding="utf8")
# Uniform subsets of k distinct structures. Exact expected diagnostic CE
# for the lowest search CE, preserving the original order on ties.
import math

groups = {}
with open("candidates.csv", encoding="utf-8-sig") as f:
    for x in csv.DictReader(f):
        if x["rule"] in ("Cos", "L1", "GW", "RMS", "Fisher") or x["tag"] == "Q1-A":
            continue
        if x["source"] not in ("Cos", "Reuse", "Cal500"):
            continue
        groups.setdefault((x["net"], x["q"], x["seed"]), {}).setdefault(
            (x["tag"], x["source"]), {}
        ).setdefault(x["structure"], x)
matched = []
for (net, q, seed), pool in groups.items():
    size = min(map(len, pool.values()))
    for (tag, src), v in pool.items():
        ordered = sorted(v.values(), key=lambda r: float(r["search"]))
        n = len(v)
        weights = [
            math.comb(n - i - 1, size - 1) / math.comb(n, size)
            for i in range(n - size + 1)
        ]
        assert abs(sum(weights) - 1) < 1e-9
        expected = sum(w * float(x["damage"]) for w, x in zip(weights, ordered))
        matched.append(
            {
                "net": net,
                "q": q,
                "seed": seed,
                "k": size,
                "tag": tag,
                "source": src,
                "expected_damage": expected,
            }
        )
with open("matched.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=matched[0])
    w.writeheader()
    w.writerows(matched)
text += """
## 额外核查 · 匹配去重结构预算

每一模型、预算、抽样下，在各多准则组合的 Cos、Reuse 和 Cal500 可用配置中取最小去重数 k，剔除纯准则。对每一池均匀抽取 k 个独立结构后按搜索 CE 选最低者，通过组合数精确加权得出期望诊断损伤。排序从 1 起，第 i 项成为赢家的概率为 C(n−i,k−1)/C(n,k)。此处为随机子集期望，非重新训练。完整结果见 matched.csv。

|模型|组数|组合|来源|平均 k|期望损伤|
|---|---:|---|---|---:|---:|
"""
for net in ["56", "110"]:
    for q in ["107", "214"] if net == "56" else ["213", "426"]:
        for tag in ["Q5-O", "Q5-A", "Q4-A", "Q4-B", "Q3-A", "Q3-B", "Q2-A"]:
            g = [
                x
                for x in matched
                if x["net"] == net
                and x["q"] == q
                and x["tag"] == tag
                and x["source"] != "Cal500"
            ]
            text += f"""|{net}|{q}|{tag}|{g[0]["source"]}|{np.mean([x["k"] for x in g]):.1f}|{np.mean([x["expected_damage"] for x in g]):.6f}|\n"""
Path("report.md").write_text(text, encoding="utf8")
text += """
## 结论与复现边界

1. 小预算下无法区分。500 张校准图上激活 RMS 恰为零的组在 56 有 46–49 个，在 110 有 168–170 个。它们仅表示本样本上未响应。首期近零损伤不能说明长期剪枝等效。
2. 两套网络各 5 次配对抽样，复用时 20% 压力档 Q5-A 对 Q5-O 全部降低独立 CE。改为等权时 56 反向，10% 档 110 也无此优势。改善随预算与选择机制变化。
3. 20% 档 56 的 Q4-B 优于 Q4-A，110 方向相反。L1 与 RMS 排序相关性高，保留哪项仍依架构和组合而定。Q3-A 在两套模型的等结构预算随机子集期望下均最低，但同另一幅值搭配时去 Fisher 的结果不稳定，不能断言 Fisher 无效。
4. Q3-A 在 110 上使用 64 张无增强图的损伤接近 500 张，复用增强批次则大于 500 张，五次抽样均如此。正式训练前建议保留无增强小批对照。复用不需另做采集前向，未测整轮训练加速。
5. 本次仅为冻结单步比较。每个任务只有一份公开权重。微批和候选数量不等价于独立重复。报告不涉及正式微调、长期泛化或物理压紧后加速。两种架构、任务、批次与衰减都不同，不将跨任务差异归于单个因素。

## 文件说明

在解压目录使用 tar -xzf out.tgz 可得到十个状态的 data.json、scores.npz 与日志。用 Python 3 和 NumPy 从归档目录依次运行 phase6/dense_results.py、phase6/dense_report.py 可复算表格。重跑原始冻结评价还需服务器上的数据和模型环境。candidates.csv 中所有行保留同一结构的权重映射，禁止把重复映射视作独立评价。原始抽样结果见 selected.csv、pairs.csv 和 rank.csv。
"""
Path("report.md").write_text(text, encoding="utf8")
