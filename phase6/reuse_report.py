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
- Q5 = L1、权重 RMS、第三槽、Fisher、GW。第三槽由 source 指定。noL1/noRMS/noF/noG 各删一项。RAG = 权重 RMS、激活、GW。RAF 以 Fisher 代替 GW。AG 只留激活与 GW。RA 只留权重 RMS 与激活。移除准则后投影并归一化，纯零权重剔除。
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
