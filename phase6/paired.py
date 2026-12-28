"""Aggregate complete seed pairs only. Run from the repeat experiment directory."""

import sys
import tarfile
import time
import traceback
from pathlib import Path
from statistics import mean, stdev

from report import read, report, save

OUT = Path("full_report")
ARMS = "ABCEF"
SEEDS = range(101, 106)


def render():
    state = Path("status").read_text().strip()
    data = {k: [] for k in ("curves", "periods", "shadow", "summary")}
    for s in SEEDS:
        for dest, values in zip(data.values(), report("full", s, ARMS, True)):
            dest.extend({"seed": s, **x} for x in values)
    table = {(r["seed"], r["arm"]): r for r in data["summary"]}
    done = {k: r for k, r in table.items() if r["wall_s"]}
    progress = read(Path("progress.json"))
    md = [
        f"# P2 五组重复实验 · {state}",
        "",
        f"采样时间 {progress['time']}。新增完成 {len(done) - 5}/20，101 沿用原结果。",
        "",
        "A 等权，B 单 GW，C 固定 random1，E 压缩 16，F 完整 58。表内为已完成的最终测试 Top-1（%）或训练轮数。",
        "",
        "|种子|A|B|C|E|F|",
        "|---|---|---|---|---|---|",
    ]

    def cell(k):
        if k in done:
            return f"{done[k]['final']:.2f}%"
        p = Path("full") / str(k[0]) / k[1] / "status"
        return (
            f"{p.read_text().strip()} {table.get(k, {}).get('epochs', 0)}/205"
            if p.exists()
            else "排队"
        )

    for s in SEEDS:
        md.append(f"|{s}|" + "|".join(cell((s, a)) for a in ARMS) + "|")
    md += [
        "",
        "## 同种子测试精度差（百分点）",
        "",
        "正值代表前者领先。仅纳入双方均已完成的种子。离散程度采用配对差的样本标准差。",
        "",
        "|比较|种子|剪后均值|最终均值|标准差|胜/平/负|",
        "|---|---|---:|---:|---:|---|",
    ]
    pairs = []
    for a, b in ("EC", "FC", "EF", "EA", "FA", "EB", "FB"):
        rows = []
        for s in SEEDS:
            if (s, a) not in done or (s, b) not in done:
                continue
            x, y = done[s, a], done[s, b]
            rows.append(
                {
                    "pair": a + "-" + b,
                    "seed": s,
                    **{
                        k: round(x[k] - y[k], 8)
                        for k in (
                            "pruned",
                            "final",
                            "params",
                            "MACs",
                            "unique",
                            "forwards",
                            "decision_s",
                            "wall_s",
                        )
                    },
                }
            )
        pairs.extend(rows)
        for group in (rows, [r for r in rows if r["seed"] != 101]):
            if not group:
                continue
            v = [r["final"] for r in group]
            sd = f"{stdev(v):.3f}" if len(v) > 1 else "—"
            md.append(
                f"|{a}−{b}|{','.join(str(r['seed']) for r in group)}|{mean(r['pruned'] for r in group):+.3f}|{mean(v):+.3f}|{sd}|{sum(i > 0 for i in v)}/{v.count(0)}/{sum(i < 0 for i in v)}|"
            )
    data["paired"] = pairs
    md += [
        "",
        "## 完整训练成本与结构",
        "",
        "|组|完成数|平均搜索前向|平均决策秒|平均总分钟|平均 MACs（M）|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a in ARMS:
        g = [x for (s, k), x in done.items() if k == a]
        md.append(
            f"|{a}|{len(g)}|{mean(x['forwards'] for x in g):.1f}|{mean(x['decision_s'] for x in g):.1f}|{mean(x['wall_s'] for x in g) / 60:.2f}|{mean(x['MACs'] for x in g) / 1e6:.2f}|"
        )
    seeds = [s for s in SEEDS if (s, "F") in done and (s, "E") in done]
    sh = [x for x in data["shadow"] if x["seed"] in seeds]
    md += [
        "",
        f"在 F 轨迹的 {len(sh)} 个状态中，16 与 58 候选选择同一集合 {sum(x['same_set'] for x in sh)} 次。平均独立诊断 CE 差（E−F）为 {mean(x['held_E_minus_F'] for x in sh):+.6f}。",
        "",
        "E 相比 F 的配对累计节省比例",
    ]
    for k, title in (
        ("forwards", "搜索前向"),
        ("decision_s", "决策时间"),
        ("wall_s", "全程时间"),
    ):
        e, f = [sum(done[s, a][k] for s in seeds) for a in "EF"]
        md.append(f"- {title} {1 - e / f:.2%}")
    md += [
        "",
        "总时间包含诊断、压紧和存盘。组数预算一致，MACs 可不同。101 已用于前期判断，另列新增种子。相同数据划分下的重复仅反映训练随机性。",
    ]
    if state == "PASSED":
        assert (
            len(done) == 25
            and len(sh) == 500
            and len(data["periods"]) == 2500
            and len(data["curves"]) == 5125
        )
    for k, v in data.items():
        save(OUT / (k + ".csv"), v)
    tmp = OUT / "report.tmp"
    tmp.write_text("\n".join(md) + "\n", encoding="utf8")
    tmp.replace(OUT / "report.md")
    return state


if __name__ == "__main__":
    if "--watch" not in sys.argv:
        render()
    else:
        while True:
            try:
                state = render()
                if state in ("PASSED", "FAILED"):
                    with tarfile.open("results.tmp", "w:gz") as tar:
                        for p in sorted(Path(".").rglob("*")):
                            if p.is_file() and (
                                p.suffix
                                in {
                                    ".json",
                                    ".jsonl",
                                    ".npz",
                                    ".csv",
                                    ".md",
                                    ".log",
                                    ".py",
                                    ".rev",
                                }
                                or p.name == "status"
                            ):
                                tar.add(p)
                    Path("results.tmp").replace("results.tgz")
                    break
            except (OSError, ValueError, tarfile.TarError):
                traceback.print_exc()
            time.sleep(30)
