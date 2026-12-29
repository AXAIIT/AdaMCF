"""Generate the descriptive tables after reuse_results.py and reuse_bench.py."""

import csv
import json
from pathlib import Path
from statistics import median


def rows(k):
    return list(csv.DictReader(open(k + ".csv", encoding="utf-8-sig")))


def tab(k, cols, where=lambda r: True):
    def fmt(v):
        return f"{float(v):.6f}" if "." in v else v

    return "\n".join(
        ["|" + "|".join(cols.split()) + "|", "|" + "---|" * len(cols.split())]
        + [
            "|" + "|".join(fmt(x[z]) for z in cols.split()) + "|"
            for x in rows(k)
            if where(x)
        ]
    )


stats = rows("states")
timings = list(map(json.loads, Path("timing.jsonl").read_bytes().splitlines()))
assert len(timings) == 21
for x in timings:
    x["extra_reuse"] = x["reuse"] - x["base"]
with open("timing.csv", "w", encoding="utf-8-sig", newline="") as h:
    w = csv.DictWriter(h, fieldnames=timings[0])
    w.writeheader()
    w.writerows(timings)
d = {k: median(v[k] for v in timings) for k in list(timings[0])[2:]}
n = sum(int(x["plans"]) for x in stats)
distinct = sum(int(x["distinct"]) for x in stats)
cached = sum(int(x["cache"]) for x in stats)
text = (
    f"""# P2 结构化剪枝冻结消融 · 50 个检查点

**复核范围**　原 F 组 Seed 101–105，剪枝第 1、11、…、91 期开始前。每次保留原历史，追加 10 或 11 个硬掩码，评估后还原。覆盖 {n:,} 条候选映射，{distinct:,} 个状态内去重结构，其中 {cached:,} 个复用上一阶段相同检查点、样本、删除 ID 的结果，{distinct - cached:,} 个新评价。复核了 2,900 个旧删除集合，权重和 BN 数值未改变。没有执行训练或更新优化器。

## 读表

- A500、A128、A32 使用同一 500 张训练样本的前 N 张，标准化、无随机增强、BN 使用冻结统计。A500 沿用上轮。Aug 依据原训练随机数规则重建首批 128 张随机裁剪与翻转的图片，BN 冻结。Reuse 使用与 Aug 完全相同的图片，以该批次统计量归一化，不写入 BN 缓冲。只改变打分时的激活来源，所有虚拟删除损失均在相同 eval 模式计算。历史未存原批字节，复用是确定性重建与冻结模拟。Aug 与 A128 同时改变了样本和增强，不能单独归因为增强。原实验为 batch 128，RepDistiller 的 64 张尚未直接测量。
- 各状态使用另外 500 张搜索和 500 张独立诊断，分别 4×125。候选按搜索平均 CE 最低选取，平手沿用原顺序。诊断与当期训练/搜索输入分离，仍属于预训练见过的训练集，轮转且跨种子共享。均值按状态等权。每种子 10 个状态相关，禁止将候选条数视为独立样本量。只测当前一步，无完整轨迹精度结论。
- 内部组取 bn1 后 ReLU 输出的均方根，共享组取对应阶段 18 块输出的均方等权平均再开方，最后全局 L2 归一化。Cos 为历史方向分数。Red 为组内卷积核拼接后与其他存活通道的最大绝对余弦相似度之补，排除自身。Taylor 在与 A128 相同的 128 张上用冻结网络求门控敏感度，取每个位置输出与其损失梯度乘积跨样本空间求和的绝对值，共享组跨块平均。仅 Taylor 计算激活梯度。它是局部响应近似，非完整共享组联合求导。后两种方案均非 RMS 变体。
- Q5 = L1、权重 RMS、第三槽、Fisher、GW。第三槽由 source 指定。noL1/noRMS/noF/noG 各删一项。RAG = 权重 RMS、激活、GW。RAF 以 Fisher 代替 GW。其余缩写按字母组合，L=L1、R=权重 RMS、A=激活、F=Fisher、G=GW。A 单独使用时 33 个模板全部合并成一种结构。AG 只留激活与 GW。RA 只留权重 RMS 与激活。移除准则后投影并归一化，纯零权重剔除。
- mix33 为等权和 random0–31，所有消融主比较使用这 33 个固定融合模板，去重数仍会变化。M5 为 random1、21、10、15、20。equal 是各自等权。C 沿用 random1 的投影。all 为 mix33 加仍有效的单准则，S 只选单准则。full58 只比较 Q5，含额外 20 个局部模板。B12 沿用先前探索名单并剔除失效项。不同池的搜索成本、单准则数量不等。第三槽模板名 Cos 请结合 source 解读。
- damage 为追加删除后诊断 CE 减本状态基线。drop 为诊断 Top-1 下降百分点。held 为诊断 CE，越小越好。配对表取左减右，wins 表示左边损失更低。without91 排除第 91 期，仅用于敏感性分析。oracle 是按诊断集回看能达到的下界，不用于选择。

## 1　准则删减与样本量

"""
    + tab(
        "performance",
        "source tag n unique held damage drop shared",
        lambda x: x["pool"] == "mix33",
    )
    + """

## 2　配对敏感性

"""
    + tab(
        "effects",
        "left right held median wins ties losses acc swaps without91",
        lambda x: (
            x["pool"] == "mix33"
            and (
                x["right"]
                in [
                    "A500/Q5",
                    "Reuse/Q5",
                    "A500/noL1",
                    "Reuse/noL1",
                    "Aug/Q5",
                    "A128/Q5",
                    "Cos/Q5",
                ]
            )
        ),
    )
    + """

## 3　替代方案与单独打分

rho500 和 rhoGW 是未删除通道上的 Spearman。overlap 为单独用第三槽选择时，与 A500 删除 ID 的交集占当期配额比例。shared 为平均共享删除数量。

"""
    + tab("correlation", "source rho500 rhoGW overlap damage drop shared")
    + """

### 全 58 候选和等权验证

"""
    + tab(
        "performance",
        "pool source n unique damage drop",
        lambda x: x["pool"] in ["full58", "equal", "M5"] and x["tag"] == "Q5",
    )
    + f"""

## 4　采集成本

一张 3090，Seed 101，第 1/51/91 期各 7 次随机顺序重复，每次 5 次前向取同步墙钟均值。统一输入，隔离统计开销，非整轮测速。表内为 21 次测量的中位数，单位 ms。复用增量为逐次相减后取中位数。没有计入训练反向、数据加载、在线优化器、磁盘或候选搜索。

|普通 128 前向|128 前向并统计|复用增量|额外 32|额外 128|额外 500|
|---:|---:|---:|---:|---:|---:|
|{d["base"]:.3f}|{d["reuse"]:.3f}|{d["extra_reuse"]:.3f}|{d["extra32"]:.3f}|{d["extra128"]:.3f}|{d["extra500"]:.3f}|

逐条映射见 candidates.csv。ce1–4、acc1–4 属于搜索，5–8 属于独立诊断。ids 为本次删除组，structure 仅在单个状态内唯一。原始包 out.tgz 内有输入索引、分数、层映射、检查点哈希和分批结果。候选独立诊断全覆盖限于声明的模板，未重训或重新搜索权重。
"""
)
Path("report.md").write_text(text, encoding="utf8")
print(d)

text += """
## 5　主要结果与解释

主分析使用 mix33 的配对独立诊断 CE 增量。16 个子集都是固定加入激活，再任意保留 L1、权重 RMS、Fisher、GW。相同 33 个投影权重模板可能折叠成不同数目的唯一结构。因而以下差异同时包含了评分信息和可搜索结构的变化。受试状态已用于过往候选开发，所有最优组合均是探索结果。

- 在 500 张固定校准样本下，去 Fisher 的四准则损伤为 0.013591，五种子均优于五准则。复用批次时同一四准则升至 0.020415。选择评分方式时需要一并确定样本来源。
- 复用 128 张增强批次的优先组合是 L1、激活 RMS、Fisher、GW，平均 0.014367。相对五准则降低 0.004207，26 胜 7 平 17 负，去掉第 91 期仍降低 0.00296。去掉 L1 的另一组合也能降低 0.002184，但再去除幅值中剩下的一项则损伤明显变大。固定等权时去权重 RMS 反而变差。不能概括为权重 RMS 总是无用。
- 在上述优先组合中去 Fisher 增加 0.002891，去 GW 增加 0.005540，去二者增加 0.003234。GW 贡献更一致。两者同时保留适合作为默认对照，只有 L1 和激活两项的精简版也应保留。Top-1 下降与 CE 的最优组合不同。
- 复用五准则与 500 张五准则的平均差约 0.000005，但单独使用激活时与 500 张的选组重合率只有 62.8%。额外 32 张单独打分噪声更大。复用只能省去独立校准前向，仍有统计开销。用固定 batch 的冻结模拟不能替代在线训练实测。
- 过滤器冗余、门控 Taylor 和激活 RMS 均能以低分优先的方式接入。Taylor 的融合结果介于原 Cos 与 Act 之间。Red 单独表现差，余弦相似的两个通道可能互为最近邻，同时删除并不保证余下表示可替代。当前这一机制解释尚未直接验证。

下表把 8 种其他准则配置分别固定，比较加入一项后的平均变化。每项是 8×50 个配对，非 400 个独立样本。held、acc 分别为 CE 增量的变化、精度下降的变化，负数为改善。unique 是去重数改变量。

""" + tab(
    "marginal", "source added held acc unique without91", lambda r: r["pool"] == "mix33"
)
Path("report.md").write_text(text, encoding="utf8")
