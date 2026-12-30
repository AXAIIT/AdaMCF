"""Refine the tight grid around the minimax and lower-intervention points."""

from concurrent.futures import ProcessPoolExecutor

from grid import save
from guard import authorize
from screen import run, score

if __name__ == "__main__":
    authorize()
    pts = [(i / 20, j / 20, True) for i in range(1010, 1031) for j in range(1118, 1129)]
    with ProcessPoolExecutor(5) as ex:
        groups = list(ex.map(run, pts, chunksize=3))
    save("fine", [r for g in groups for r in g])
    for g in sorted(groups, key=score)[:8]:
        print(
            g[0]["key"],
            score(g),
            sum(x["events"] for x in g),
            [(x["changes"], x["events"]) for x in g],
        )
    for g in sorted(
        [t for t in groups if score(t)[0] <= 47],
        key=lambda t: (sum(x["events"] for x in t), score(t)[2]),
    )[:3]:
        print(g[0]["key"], score(g), sum(x["events"] for x in g))
