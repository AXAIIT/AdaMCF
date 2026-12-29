"""Dense frozen comparisons. One process per GPU, no optimizer."""

import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
jobs = [(net, s) for s in [42, 0, 1, 2, 3] for net in [110, 56]]


def work(i):
    import torch

    sys.path.insert(0, str(ROOT / "phase5"))
    from pretrain_origin import base, dataset, model, root, sha, ten

    depth, seed = jobs[i]
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    small = depth == 56
    ck = (
        ten.parent / "pretrain_resnet56_cifar10/model/resnet56-4bfd9763.th"
        if small
        else root / "experiments/adamcf_pretrain/public01/mit_compatible.pth"
    )
    assert sha(ck) == (
        "4bfd97631478d6b638d2764fd2baff3edb1d7d82252d54439343b6596b9b5367"
        if small
        else "b46e05872aceb7692da8e8787901d41d2e9eabdcfed7b3ac4c9da4960294dd86"
    )
    state = {
        k.removeprefix("module."): v
        for k, v in torch.load(ck, weights_only=True, map_location="cpu")[
            "state_dict"
        ].items()
    }
    m = model(ck.parent.parent if small else base, depth)
    # Legacy Option A checkpoint predates BN counters. Snapshot loaded buffers too.
    m.load_state_dict(state, strict=True)
    assert all(
        k.endswith("num_batches_tracked") for k in set(m.state_dict()) - set(state)
    )
    state = {k: v.clone() for k, v in m.state_dict().items()}
    m.cuda().eval()
    out = Path(f"{depth}_{seed}")
    out.mkdir(exist_ok=True)
    mu, std = (
        ([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.201])
        if small
        else ([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761])
    )

    def normalize(b):
        return (b - b.new_tensor(mu)[None, :, None, None]) / b.new_tensor(std)[
            None, :, None, None
        ]

    def tensor(data):
        return (
            torch.as_tensor(data, device="cuda")
            .permute(0, 3, 1, 2)
            .contiguous()
            .float()
            / 255
        )

    if seed == 42:
        tx, ty = dataset(ten=small)
        with torch.no_grad():
            pred = torch.cat(
                [m(normalize(b)) for b in tensor(tx).split(250 if small else 32)]
            )
            print(
                "dense",
                depth,
                int((pred.argmax(1) == torch.as_tensor(ty, device="cuda")).sum()),
                flush=True,
            )
    data, y = dataset(ten=small, train=True)
    old = (
        root
        / "experiments/adamcf_phase9/0c27f7035e522f279922a3ced5fc3d15343432ee/run"
        / out
    )
    h = json.loads((old / "data.json").read_bytes())
    assert h["checkpoint"] == sha(ck)
    a = np.load(old / "scores.npz")
    z = a["z"]
    ids = a["ids"]
    layers = h["layers"]
    count = h["count"]
    params = dict(m.named_parameters())
    x = normalize(tensor(data[ids]))
    y = torch.as_tensor(y[ids], device="cuda")
    assert len(set(ids)) == 1500 and z.shape == (9, count)

    def order(mat, w):
        scores = np.asarray(w, np.float32) @ mat
        eligible = np.ones(count, bool)
        for g in layers:
            l = g["start"]
            b = l + g["size"]
            if eligible[l:b].all():
                eligible[b - 1 - np.argmax(scores[l:b][::-1])] = False
        rank = np.argsort(scores, kind="stable")
        return rank[eligible[rank]]

    with torch.no_grad():
        frozen = copy.deepcopy(m)
        fp = dict(frozen.named_parameters())
        gate = torch.ones(count, device="cuda")
        inp = torch.zeros((250, 3, 32, 32), device="cuda")

        def infer():
            for g in layers:
                scale = gate[g["start"] : g["start"] + g["size"]]
                for k in g["names"]:
                    fp[k].copy_(params[k] * scale.view(-1, *([1] * (fp[k].ndim - 1))))
            return frozen(inp)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                infer()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            pred = infer()

        def measure(k, start):
            gate.fill_(1)
            if k:
                gate[list(k)] = 0
            pieces = []
            for b in x[start : start + 500].split(250):
                inp.copy_(b)
                graph.replay()
                pieces.append(pred.clone())
            logits = torch.cat(pieces)
            target = y[start : start + 500]
            loss = torch.nn.functional.cross_entropy(logits, target, reduction="none")
            acc = (logits.argmax(1) == target).float() * 100
            return torch.stack([loss, acc]).reshape(2, 4, 125).mean(2).cpu().numpy()

        def both(k):
            return np.concatenate([measure(k, 500), measure(k, 1000)], axis=1)

        baseline = both(())
        assert np.allclose(baseline, h["baseline"], atol=1e-5)
        previous = {
            tuple(v): np.array(h["metrics"][i]) for i, v in enumerate(h["sets"])
        }
        rng = np.random.default_rng(42 + seed)
        sets = {}
        results = []
        cycles = []
        grids = {"Equal": [(1 / 3,) * 3]}
        for n in [1, 2, 3, 4, 5, 10]:
            grid = [
                (l / n, b / n, (n - l - b) / n)
                for l in range(n + 1)
                for b in range(n - l + 1)
            ]
            grids["S3" if n == 1 else "G" + str(len(grid))] = grid
        for src, index in [("Reuse", 5), ("Cal500", 8)]:
            mat = z[[0, index, 4]]
            for q in h["budgets"]:
                for label in rng.permutation(list(grids)):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    structs = [
                        tuple(sorted(order(mat, w)[:q].tolist())) for w in grids[label]
                    ]
                    distinct = list(dict.fromkeys(structs))
                    gen = time.perf_counter()
                    losses = (
                        {k: measure(k, 500) for k in distinct}
                        if len(distinct) > 1
                        else {}
                    )
                    winner = (
                        min(distinct, key=lambda k: losses[k][0].mean(dtype=np.float64))
                        if losses
                        else distinct[0]
                    )
                    end = time.perf_counter()
                    for k in distinct:
                        if k not in sets:
                            v = (
                                np.concatenate([losses[k], measure(k, 1000)], axis=1)
                                if losses
                                else both(k)
                            )
                            assert np.isfinite(v).all()
                            if k in previous:
                                assert np.allclose(v, previous[k], atol=1e-5)
                            sets[k] = len(sets)
                            results.append(v.tolist())
                        if losses:
                            assert np.allclose(
                                losses[k], np.array(results[sets[k]])[:, :4], atol=1e-6
                            )
                    cycles.append(
                        {
                            "src": src,
                            "q": q,
                            "pool": str(label),
                            "indices": [sets[k] for k in structs],
                            "chosen": sets[winner],
                            "generation": gen - start,
                            "decision": end - start,
                            "diagnostics": time.perf_counter() - end,
                            "forward250": 2 * len(losses),
                        }
                    )
                print(depth, seed, src, q, len(sets), flush=True)
        assert np.array_equal(both(()), baseline)
        assert all(torch.equal(v.cpu(), state[k]) for k, v in m.state_dict().items())
        result = {
            "depth": depth,
            "seed": seed,
            "checkpoint": sha(ck),
            "scores": sha(old / "scores.npz"),
            "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
            "internal": h["internal"],
            "grids": grids,
            "cycles": cycles,
            "sets": list(sets),
            "metrics": results,
            "base": baseline.tolist(),
            "verified": len(set(sets) & set(previous)),
        }
        (out / "data.json").write_text(json.dumps(result, allow_nan=False))
        np.savez_compressed(out / "input.npz", ids=ids, z=z)
        print("PASSED", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        work(int(sys.argv[1]))
    else:
        import concurrent.futures
        import queue

        q = queue.Queue()
        for i in [0, 2, 4, 1, 6, 8, 3, 5, 7, 9]:
            q.put(i)

        def worker(gpu):
            while True:
                try:
                    i = q.get_nowait()
                except queue.Empty:
                    return
                with open(f"job{i}.log", "w") as h:
                    subprocess.run(
                        [sys.executable, "-u", __file__, str(i)],
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                        stdout=h,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                print(time.time(), jobs[i], gpu, flush=True)

        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            tasks = [pool.submit(worker, g) for g in range(4)]
            while not all(t.done() for t in tasks):
                stats = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,utilization.gpu,memory.used,power.draw",
                        "--format=csv,noheader",
                    ],
                    text=True,
                )
                with open("gpu.jsonl", "a") as f:
                    print(
                        json.dumps(
                            {
                                "time": time.time(),
                                "stats": stats,
                                "done": len(list(Path().glob("*/data.json"))),
                            }
                        ),
                        file=f,
                    )
                time.sleep(10)
            for t in tasks:
                t.result()
        Path("PASSED").touch()
