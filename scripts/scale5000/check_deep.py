"""Recheck C's 5,000-image metrics from the ten relevant ranks per query."""
import csv
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from image_retrieval.metrics import average_precision

DATA = ROOT / "results/C/deep5000"


def read(name):
    with (DATA / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    rows = read("ap_queries.csv")
    assert len({(r["query"], r["mode"]) for r in rows}) == len(rows) == 432
    for row in rows:
        pos = list(map(int, row["positions"].split()))
        assert len(pos) == 10 and pos == sorted(set(pos)) and 1 <= pos[0] <= pos[-1] <= 5000
        assert int(row["top1"]) == (pos[0] == 1)
        assert int(row["hits5"]) == sum(p <= 5 for p in pos)
        ap = average_precision(range(1, 5001), set(pos))
        assert math.isclose(ap, float(row["ap"]), abs_tol=1e-12)
    summary = read("map_summary.csv")
    assert len(summary) == 30
    for s in summary:
        group = s["group"]
        sub = [r for r in rows if r["mode"] == s["mode"] and
               (r["group"] == group or r["query"].endswith("_" + group))]
        assert len(sub) == int(s["n"])
        for field, key in [("top1", "top1"), ("hits5", "hits5"), ("depth", "pairs")]:
            assert sum(int(r[field]) for r in sub) == int(s[key])
        assert float(s["p5_pct"]) == round(int(s["hits5"]) * 20 / len(sub), 2)
        assert math.isclose(sum(float(r["ap"]) for r in sub) / len(sub), float(s["mAP"]))
    print("Verified 432 AP values and 30 summaries.")


if __name__ == "__main__":
    main()
