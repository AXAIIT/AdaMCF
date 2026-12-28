"""Launch from a new directory alongside p2_101_dd8daf9."""

import shutil
import threading
from pathlib import Path

import numpy as np
from run import (
    REV,
    audit,
    check_pairing,
    monitor,
    now,
    read,
    read_status,
    spec,
    stage,
    write,
)

BASE = Path("../p2_101_dd8daf9")
OLD = "dd8daf99a3c5893a16593a8e8186efbf395df8a2"
ARMS = "ABCEF"
ORDER = "FEACB"
JOBS = [(102 + i, ORDER[(w + i) % 5]) for w in range(5) for i in range(4)]
REF = BASE / "full/101/A"


def check(d):
    meta = read(d / "meta.json")
    ref = read(REF / "meta.json")
    for k in (
        "checkpoint",
        "model_source",
        "mean",
        "std",
        "epochs",
        "quotas",
        "initial",
        "batch_size",
        "prune_lr",
        "finetune_lr",
        "lr_schedule",
        "split_seed",
    ):
        assert meta[k] == ref[k], k
    with np.load(REF / "ids.npz") as a, np.load(d / "ids.npz") as b:
        assert all(np.array_equal(a[k], b[k]) for k in a.files)


def launch():
    assert __debug__ and REV and read_status(BASE) == "PASSED"
    assert (
        set(JOBS) == {(s, a) for s in range(102, 106) for a in ARMS} and len(JOBS) == 20
    )
    original = read(BASE / "protocol.json")
    assert original["rev"] == OLD and original["pools"] == spec
    write(
        "protocol.json",
        {
            **original,
            "seed": list(range(101, 106)),
            "rev": REV,
            "reference_rev": OLD,
            "order": JOBS,
            "arms": ARMS,
            "started": now(),
            "reference": str(BASE),
            "paired": ["EC", "FC", "EF"],
        },
    )
    for a in ARMS:
        d = BASE / "full/101" / a
        assert read_status(d) == "PASSED"
        audit(d, a, False, 101, OLD)
        check(d)
        shutil.copytree(
            d,
            Path("full/101") / a,
            ignore=shutil.ignore_patterns("checkpoints", "export"),
        )
    check_pairing(Path("full/101"), False, ARMS)
    write("status", "TRAINING")
    stage(False, JOBS)
    results = []
    for s in range(101, 106):
        root = Path("full") / str(s)
        check_pairing(root, False, ARMS)
        for a in ARMS:
            d = root / a
            assert read_status(d) == "PASSED"
            check(d)
            results.append({"seed": s, **read(d / "audit.json")})
    write("full.json", results)


if __name__ == "__main__":
    stop = threading.Event()
    t = threading.Thread(target=monitor, args=(stop, 30), daemon=True)
    t.start()
    try:
        write("status", "CHECKING")
        launch()
        write("status", "PASSED")
    except BaseException:
        write("status", "FAILED")
        raise
    finally:
        stop.set()
        t.join()
