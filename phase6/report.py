"""Run from sweep directory. No GPU or training dependencies."""

import csv
import json
import sys
import tarfile
import time
from pathlib import Path
from statistics import mean

arms = "ABCDEF"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def rows(p):
    return (
        [
            json.loads(x)
            for x in p.read_bytes().splitlines(keepends=True)
            if x.endswith(b"\n")
        ]
        if p.exists()
        else []
    )


def save(p, data):
    if data:
        with p.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=data[0])
            w.writeheader()
            w.writerows(data)


def report(stage, seed=101, groups=arms, collect=False):
    out = Path(stage + "_report")
    out.mkdir(exist_ok=True)
    pools = read(Path("protocol.json"))["pools"]["pools"]
    curves, periods, paired, summary = [], [], [], []
    state = Path("status").read_text().strip()
    title = "短程检查，仅验证流程" if stage == "smoke" else "完整训练 · " + state
    md = [
        "# P2 · Seed 101 · " + title,
        "",
        "|组|完成轮数|最新验证 Top-1|剪后端点|微调端点|累计搜索前向|决策秒|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a in groups:
        d = Path(stage) / str(seed) / a
        es = rows(d / "epochs.jsonl")
        if not es:
            md.append(f"|{a}|0|—|—|—|—|—|")
            continue
        for x in es:
            curves.append(
                {
                    "arm": a,
                    "stage": "warm" if x.get("period", 0) < 0 else x["stage"],
                    "epoch": x["epoch"],
                    "period": x.get("period"),
                    "lr": x["lr"],
                    "seconds": x["seconds"],
                    "train_loss": x["train_loss"],
                    **x["validation"],
                }
            )
        events = rows(d / "diagnostics/zo.jsonl")
        dec = [x for x in events if x["event"] == "decision"]
        times = [x for x in events if x["event"] == "period_time"]
        commits = [x for x in events if x["event"] == "commit"]
        for x, t, c in zip(dec, times, commits):
            assert c["match"] and x["period"] == c["period"] == t["period"]
            h = x["held"]

            def loss(k, h=h):
                return mean(h[k]["losses"])

            periods.append(
                {
                    k: x[k]
                    for k in (
                        "arm",
                        "period",
                        "rule",
                        "raw",
                        "unique",
                        "changed",
                        "swaps",
                        "forwards",
                        "audit_forwards",
                        "generation_s",
                        "eval_s",
                        "apply_s",
                        "decision_s",
                        "diagnostic_s",
                    )
                }
                | {
                    "update_s": t["seconds"],
                    "quota": c["quota"],
                    "shared_n": len(x["shared"]),
                    "held_actual": loss("actual"),
                    "held_minus_equal": loss("actual") - loss("equal"),
                    "held_minus_previous_rule": loss("actual") - loss("prior"),
                }
            )
            if a == "F":
                i, j = (x["choices"][x[k]] for k in ("shadow", "rule"))
                gap = (
                    0
                    if i == j
                    else mean(x["sets"][i]["search"]) - mean(x["sets"][j]["search"])
                )
                assert gap >= -1e-9
                paired.append(
                    {
                        "period": x["period"],
                        "E": x["shadow"],
                        "F": x["rule"],
                        "same_set": int(i == j),
                        "F_rule_in_E": int(x["rule"] in pools["E"]),
                        "unique_E": len({x["choices"][k] for k in pools["E"]}),
                        "unique_F": x["unique"],
                        "search_E_minus_F": gap,
                        "held_E_minus_F": loss("E") - loss("actual"),
                        "swaps": len(set(h["E"]["selected"]) - set(c["selected"])),
                    }
                )
        r = [x for x in periods if x["arm"] == a]
        audit = read(d / "audit.json") if (d / "audit.json").exists() else {}
        f = (
            read(d / "final.json")
            if audit
            else read(d / "pruned.json")
            if (d / "pruned.json").exists()
            else {}
        )
        pr = f.get("pruned", {}).get("top1", "—")
        ft = f.get("finetuned", {}).get("top1", "—")
        sums = {
            k: sum(x[k] for x in r)
            for k in (
                "unique",
                "changed",
                "swaps",
                "shared_n",
                "forwards",
                "audit_forwards",
                "generation_s",
                "eval_s",
                "apply_s",
                "decision_s",
                "diagnostic_s",
                "update_s",
            )
        }
        summary.append(
            {
                "arm": a,
                "epochs": len(es),
                "commits": len(r),
                "pruned": pr,
                "final": ft,
                "params": f.get("compact", {}).get("params"),
                "MACs": f.get("compact", {}).get("conv_linear_macs"),
                "wall_s": audit.get("wall_s"),
                "held_delta": mean(x["held_minus_equal"] for x in r) if r else None,
                **sums,
            }
        )
        md.append(
            f"|{a}|{len(es)}|{es[-1]['validation']['top1']:.2f}|{pr}|{ft}|{sums['forwards']}|{sums['decision_s']:.2f}|"
        )
    if collect:
        return curves, periods, paired, summary
    md += [
        "",
        "A 等权，B 单 GW，C 固定 random1，D 局部 10，E 压缩 16，F 完整 58。短程端点用验证集，正式端点用测试集。最新验证值可能来自不同轮次。",
        "",
        "## 相同轮次的验证 Top-1（%）",
        "",
        "|微调轮次|A|B|C|D|E|F|E−F|E−C|F−C|",
        "|---|" + "---:|" * 9,
    ]
    for n in (0, 1, 3, 5, 10, 20, 30, 50, 75, 100):
        v = {
            x["arm"]: x["top1"]
            for x in curves
            if (x["stage"] == "finetune" and x["epoch"] == n)
            or (not n and x["period"] == (2 if stage == "smoke" else 99))
        }
        if v:
            md.append(
                f"|{n}|"
                + "|".join(
                    [f"{v[a]:.2f}" if a in v else "—" for a in arms]
                    + [
                        f"{v[a] - v[b]:+.2f}" if a in v and b in v else "—"
                        for a, b in ("EF", "EC", "FC")
                    ]
                )
                + "|"
            )
    md += [
        "",
        "第 0 轮为物理压紧前最后一次验证。P2 预训练可能见过验证样本。单种子差异仅用于探索。",
    ]
    if paired:
        md += [
            "",
            f"在 F 的 {len(paired)} 个状态下，E 和 F 选中相同集合 {sum(x['same_set'] for x in paired)} 次。E 减 F 的平均搜索 CE 为 {mean(x['search_E_minus_F'] for x in paired):+.6f}，独立诊断 CE 为 {mean(x['held_E_minus_F'] for x in paired):+.6f}。该比较只衡量当期差异。",
        ]
    if len(summary) == 6 and all(x["wall_s"] for x in summary):
        e, f = summary[-2:]
        for k in ("pruned", "final"):
            v = {x["arm"]: x[k] for x in summary}
            md += [
                "",
                ("剪后" if k == "pruned" else "微调结束")
                + "端点差值（百分点） "
                + "，".join(
                    f"{a}−{b} {v[a] - v[b]:+.2f}"
                    for a, b in ("EF", "EA", "FA", "EB", "FB", "EC", "FC", "ED", "FD")
                ),
            ]
        md += [
            "",
            "E 相对 F 的节省比例 "
            + "，".join(
                f"{name} {1 - e[k] / f[k]:.1%}"
                for k, name in (
                    ("forwards", "搜索前向"),
                    ("decision_s", "决策用时"),
                    ("wall_s", "全程用时"),
                )
                if f[k]
            ),
            "",
            "全程计时包括额外诊断、导出和检查。单卡并行负载与压紧后 MACs 也会影响耗时。",
        ]
    for name, data in zip(
        ("curves", "periods", "shadow", "summary"), (curves, periods, paired, summary)
    ):
        save(out / (name + ".csv"), data)
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf8")


if __name__ == "__main__":
    if "--watch" not in sys.argv:
        report(sys.argv[1])
    else:
        while True:
            status = Path("status").read_text().strip()
            try:
                report("full")
                if status in ("PASSED", "FAILED"):
                    with tarfile.open("results.tmp", "w:gz") as tar:
                        for p in sorted(Path(".").rglob("*")):
                            if (
                                p.is_file()
                                and p.suffix
                                in {
                                    ".json",
                                    ".jsonl",
                                    ".npz",
                                    ".csv",
                                    ".md",
                                    ".log",
                                    ".py",
                                }
                                or p.name == "status"
                                and p.is_file()
                            ):
                                tar.add(p)
                    Path("results.tmp").replace("results.tgz")
                    break
            except (OSError, ValueError):
                if status in ("PASSED", "FAILED"):
                    raise
            time.sleep(30)
