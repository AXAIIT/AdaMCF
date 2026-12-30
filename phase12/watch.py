"""Run locally with an output directory and the full and refit run paths."""

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

dest = Path(sys.argv[1])
dest.mkdir(exist_ok=True, parents=True)
ssh = [
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=12",
    "-o",
    "ServerAliveInterval=15",
]
if os.getenv("ADAMCF_SSH_BIND"):
    ssh += ["-b", os.environ["ADAMCF_SSH_BIND"]]
ssh += ["192.168.209.203"]
roots = sys.argv[2:4]


def fetch(done):
    for i, root in enumerate(roots):
        tmp = dest / f"transfer{i}.tmp"
        files = "full/" + ("FT*" if i else "[MH]")
        opts = (
            "--exclude=checkpoints --exclude=scores"
            if not done
            else "--exclude=epoch_*.pt"
        )
        with tmp.open("wb") as f:
            subprocess.run(
                ssh + [f"cd {root} && tar czf - {opts} {files}"],
                stdout=f,
                check=True,
                timeout=240,
            )
        with tarfile.open(tmp) as t:
            t.extractall(dest, filter="data")
        tmp.replace(dest / f"results{i}.tgz")


def report():
    lines = [
        "# ResNet-56 · CIFAR-10 · Seed 42",
        "",
        "论文 M 的 Top-1 为 93.40%，FLOPs 和参数量分别减少 53.53% 和 65.73%。论文 H 对应 93.27%、66.60% 和 73.99%。仅当最佳精度严格更高且两项压缩率均不低于论文时标记为超过。",
        "",
        "|实验|状态|预热及剪枝轮|微调轮|FLOPs 减少%|参数减少%|微调前%|最佳%|最佳轮|最新%|超过 M|超过 H|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    states = []
    for job in ("M", "H", "FT21", "FT66"):
        d = dest / "full" / job
        state = (d / "status").read_text().strip()
        states.append(state)

        def load(name, d=d):
            p = d / (name + ".json")
            return json.loads(p.read_bytes()) if p.exists() else {}

        e = d / "epochs.jsonl"
        es = (
            [
                json.loads(r)
                for r in e.read_bytes().splitlines(keepends=True)
                if r.endswith(b"\n")
            ]
            if e.exists()
            else []
        )
        ft = [x for x in es if x["stage"] == "ft"]
        acc = [x["test"]["top1"] for x in ft]
        best = max(acc, default=None)
        th = load("thop")
        f, p = [round(th[k + "_cut"], 2) if th else None for k in ["flops", "params"]]
        pre = load("pruned").get("pruned", {}).get("top1")
        answers = ["—", "—"]
        if state == "PASSED":
            final = load("final")
            assert len(ft) == 300 and len(es) == (300 if job.startswith("FT") else 460)
            assert all(x["n"] == 50000 and x["steps"] == 391 for x in ft)
            assert (
                best == final["best"]
                and acc[-1] == final["last"]
                and acc.index(best) + 1 == final["best_epoch"]
            )
            answers = [
                "是" if best > a and f >= b and p >= c else "否"
                for a, b, c in [(93.40, 53.53, 65.73), (93.27, 66.60, 73.99)]
            ]
        values = [
            job,
            state,
            len(es) - len(ft),
            len(ft),
            f,
            p,
            pre,
            best,
            acc.index(best) + 1 if acc else None,
            acc[-1] if acc else None,
            *answers,
        ]
        lines.append(
            "|" + "|".join(str(x) if x is not None else "—" for x in values) + "|"
        )
    lines.extend(
        [
            "",
            "M、H 使用 G21 从预训练模型重新剪枝，FT21、FT66 复用上一轮物理压紧后的模型。均微调 300 轮，初始学习率 0.03。最佳轮按测试集选取，存在选择偏差。",
            "",
            time.strftime("%Y-%m-%d %H:%M:%S"),
        ]
    )
    (dest / "report.md").write_text("\n".join(lines), encoding="utf8")
    return states


if __name__ == "__main__":
    while True:
        try:
            fetch(False)
            states = report()
            if "FAILED" in states:
                sys.exit("Failed trial")
            if all(s == "PASSED" for s in states):
                fetch(True)
                assert report() == states
                for d in (dest / "full").iterdir():
                    for name in ("best", "last", "pruned_initial"):
                        assert (d / "checkpoints" / (name + ".pt")).stat().st_size > 0
                print((dest / "report.md").read_text(encoding="utf8"))
                break
        except (
            OSError,
            subprocess.SubprocessError,
            tarfile.TarError,
            ValueError,
        ) as exc:
            print(time.ctime(), exc, flush=True)
        time.sleep(120)
