import csv
from concurrent.futures import ProcessPoolExecutor

from grid import out, save
from guard import authorize
from screen import run, score

if __name__ == "__main__":
    authorize()
    with (out / "bounds.csv").open(encoding="utf-8-sig") as f:
        pts = [
            (float(r["F"]), float(r["P"]), True)
            for r in csv.DictReader(f)
            if int(r["lower"]) <= 48
        ]
    with ProcessPoolExecutor(5) as ex:
        groups = list(ex.map(run, pts, chunksize=3))
    save("tight", [r for g in groups for r in g])
    print(len(groups))
    for g in sorted(groups, key=score)[:7]:
        print(
            g[0]["key"],
            score(g),
            [
                (x["minimum"], x["changes"], x["events"], x["stage2"], x["stage3"])
                for x in g
            ],
        )
