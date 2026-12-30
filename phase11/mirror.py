"""Run locally to mirror Seed 42 logs. Read-only on the remote, never schedules jobs."""

import csv
import datetime
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from statistics import mean

from run import rows, tasks, write

dest = Path(sys.argv[1]).resolve()
dest.mkdir(exist_ok=True, parents=True)
host = "192.168.209.203"
root = "/workspace/OTOv2_v2/experiments/adamcf_phase11/a7a9986897ac382fbc594a23d9191081f136b12f/run"


def read(p):
    return json.loads(p.read_bytes()) if p.exists() else {}


def save(k, v):
    if not v:
        return
    p = dest / (k + ".csv")
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(v[0]))
        w.writeheader()
        w.writerows(v)


def summarize():
    trace = []
    summary = []
    candidates = []
    for net, a in tasks:
        d = dest / "full" / str(net) / a
        meta = read(d / "meta.json")
        if not meta:
            continue
        prev = None
        allids = set()
        hist = []
        for p, r in enumerate(rows(d / "periods.jsonl")):
            m = r["map"]
            j = r["winner"]
            k = m[j]
            sel = r["sets"][k]
            assert sel["ids"] == r["chosen"] and r["verified"] and r["period"] == p + 1
            assert j == min(
                range(len(m)), key=lambda t, m=m, r=r: sum(r["sets"][m[t]]["search"])
            )
            assert r["alpha"] == meta["weights"][j]
            assert (
                not allids.intersection(sel["ids"])
                and len(sel["ids"]) == meta["quotas"][p]
            )
            allids.update(sel["ids"])
            c = r["sets"][r["references"]["C"]]
            gap = mean(sel["held"]) - mean(c["held"])
            delta = None if prev is None else int(m[prev] != k)
            u = dict(
                net=net,
                arm=a,
                period=p + 1,
                quota=r["quota"],
                L=r["alpha"][0],
                Act=r["alpha"][1],
                GW=r["alpha"][2],
                unique=r["unique"],
                equivalent=m.count(k),
                weight_changed=None if prev is None else int(prev != j),
                vs_previous_rule=delta,
                held_minus_previous=None
                if prev is None
                else mean(sel["held"]) - mean(r["sets"][m[prev]]["held"]),
                strict_improvement_previous=None
                if prev is None
                else int(sum(sel["search"]) < sum(r["sets"][m[prev]]["search"])),
                vs_C_swaps=len(set(sel["ids"]) - set(c["ids"])),
                diag_gap_C=gap,
                diag_damage=mean(sel["held"]) - mean(r["base"]),
                **{
                    s: r[s]
                    for s in (
                        "score_s",
                        "generation_s",
                        "decision_s",
                        "diagnostic_s",
                        "search_fw",
                        "extra_fw",
                    )
                },
            )
            prev = j
            hist.append(u)
            for b, ix in enumerate(m):
                v = r["sets"][ix]
                candidates.append(
                    {
                        "net": net,
                        "arm": a,
                        "period": p + 1,
                        "index": b,
                        "weight": meta["weights"][b],
                        "selected": b == j,
                        "structure": ix,
                        "ids": v["ids"],
                        "search": mean(v["search"]),
                        "held": mean(v["held"]),
                    }
                )
        trace.extend(hist)
        f = read(d / "final.json")
        pr = read(d / "pruned.json")
        ft = [x for x in rows(d / "epochs.jsonl") if x["stage"] == "ft"]
        if f:
            assert len(hist) == 100 and len(allids) == (536 if net == 56 else 1064)
            assert len(ft) == (100 if net == 56 else 240) and all(
                x["n"] == 50000 for x in ft
            )
            assert f["best"] == max(x["test"]["top1"] for x in ft)
        summary.append(
            {
                "net": net,
                "arm": a,
                "periods": len(hist),
                "distinct": len({(v["L"], v["Act"], v["GW"]) for v in hist}),
                "real_choice": sum(v["unique"] > 1 for v in hist),
                "switch": sum(v["weight_changed"] or 0 for v in hist),
                "effective": sum(v["vs_previous_rule"] or 0 for v in hist),
                "diff_C": sum(v["vs_C_swaps"] > 0 for v in hist),
                "mean_gap_C": mean(v["diag_gap_C"] for v in hist) if hist else None,
                "forwards": sum(v["search_fw"] for v in hist),
                "decision_s": sum(v["decision_s"] for v in hist),
                "pruned": pr.get("pruned", {}).get("top1"),
                "macs": pr.get("compact", {}).get("macs"),
                "ft": len(ft),
                "best": f.get("best"),
                "last": f.get("last"),
                "best_epoch": f.get("best_epoch"),
            }
        )
    save("weights", trace)
    save("summary", summary)
    save("candidates", candidates)
    lines = [
        "# Seed 42 · " + (dest / "status").read_text(),
        "",
        "|网络|方法|剪枝期|多结构期|权重切换|切换有效|与 C 不同|微调轮|最佳|末轮|",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for x in summary:
        lines.append(
            "|"
            + "|".join(
                str(x[k]) if x[k] is not None else "—"
                for k in [
                    "net",
                    "arm",
                    "periods",
                    "real_choice",
                    "switch",
                    "effective",
                    "diff_C",
                    "ft",
                    "best",
                    "last",
                ]
            )
            + "|"
        )
    lines += [
        "",
        "切换有效表示上一期权重在本期重新排序后会选择不同的删除集合。与 C 不同按当前状态对照。未完成分组不报告终点。",
    ]
    for n in (56, 110):
        g = {x["arm"]: x for x in summary if x["net"] == n and x["last"] is not None}
        if "C" in g and "G21" in g:
            lines.append(
                f"\nResNet-{n} G21 减 C 的百分点差 "
                + "，".join(
                    f"{k} {g['G21'][k] - g['C'][k]:+.2f}"
                    for k in ["pruned", "best", "last"]
                )
            )
    write(dest / "analysis.md", "\n".join(lines))


def sync():
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host]

    if address := os.environ.get("ADAMCF_SSH_BIND"):
        cmd[1:1]=["-b",address]

    def fetch(full):
        path = dest / ("results.tgz" if full else "progress.tgz")
        tmp = path.with_suffix(".part")
        files = "status gate.json report.md full"
        files += " monitor.jsonl sweep.log smoke" if full else ""
        flags = "--exclude=checkpoints --exclude='*.pt' " + (
            "" if full else "--exclude=scores --exclude='*.npz'"
        )
        with tmp.open("wb") as f:
            subprocess.run(
                cmd + [f"cd {root} && tar czf - {flags} {files}"],
                stdout=f,
                check=True,
                timeout=300,
            )
        with tarfile.open(tmp) as z:
            z.extractall(dest, filter="data")
        tmp.replace(path)

    fetch(False)
    done = (dest / "status").read_text().strip() in ["PASSED", "FAILED"]
    if done:
        fetch(True)
    summarize()
    return done


if __name__ == "__main__":
    while True:
        try:
            done = sync()
            write(dest / "sync_status.txt", f"{datetime.datetime.now()} synced")
            print(datetime.datetime.now(), "synced", done, flush=True)
            if done:
                break
        except (
            OSError,
            subprocess.SubprocessError,
            tarfile.TarError,
            ValueError,
        ) as exc:
            write(
                dest / "sync_status.txt",
                f"{datetime.datetime.now()} SSH sync pending: {exc}",
            )
            print(datetime.datetime.now(), str(exc), flush=True)
        time.sleep(120)
