"""Run from the repository root after loading the formal gallery index."""
import csv
import sys
from pathlib import Path
from time import perf_counter

import cv2

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from image_retrieval.app import _open_gallery
from image_retrieval.config import load_config
from image_retrieval.retrieval import _search_with_features
from image_retrieval.robust import retry_weak
from image_retrieval.verification import verify_and_rerank, _read_formal_features


def read(name):
    with (root / "data/annotations" / name).open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main():
    cv2.setNumThreads(min(8, cv2.getNumberOfCPUs()))
    cfg = load_config()
    cfg["retrieval"]["candidate_count"] = 25
    cfg["verification"].update(workers=4, mutual_nearest=True, reuse_gallery_features=True,
                               formal_gallery_cache=True, notice_min_inliers=12, retry_weak=True)
    index, model = _open_gallery(root / "cache", cfg, False)
    positives = {(r["query_id"], r["image_id"]) for r in read("qrels.csv") if r["relevant"] == "1"}
    rows = []
    for run, order in enumerate(((25, 20), (20, 25)), 1):
        for first in order:
            _read_formal_features.cache_clear()
            cfg["verification"]["first_pass"] = first
            for query in read("queries.csv"):
                key = query["query_id"]
                path = query["relative_path"]
                start = perf_counter()
                initial, feat = _search_with_features(path, index, model, cfg)
                ranked = verify_and_rerank(feat, initial, index, cfg)
                result, _, _ = retry_weak(path, index, model, cfg, ranked, feat)
                elapsed = 1000 * (perf_counter() - start)
                top = [c.image_id for c in result.candidates[:5]]
                rows.append(dict(run=run, first=first, query=key, checked=len(result.candidates),
                                 hits5=sum((key, image) in positives for image in top),
                                 ms=round(elapsed, 2), top5="|".join(top)))
    with (root / "results/C/adaptive/retest.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
