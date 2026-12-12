"""对比正式图库的原演示配置与优化配置，在项目根目录运行。"""
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from image_retrieval.app import _open_gallery
from image_retrieval.config import load_config
from image_retrieval.retrieval import _search_with_features
from image_retrieval.robust import retry_weak
from image_retrieval.verification import _read_cached_features, _read_formal_features, verify_and_rerank


def read_labels(name):
    with (root / "data/annotations" / name).open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main(output):
    cfg = load_config()
    cfg["retrieval"]["candidate_count"] = 25
    cfg["verification"].update(workers=4, mutual_nearest=True, reuse_gallery_features=True,
                               notice_min_inliers=12, retry_weak=True)
    index, model = _open_gallery(root / "cache", cfg, False)
    queries = read_labels("queries.csv")
    truth = defaultdict(set)
    for label in read_labels("qrels.csv"):
        if label["relevant"] == "1":
            truth[label["query_id"]].add(label["image_id"])
    reference = {}
    rows = []
    default_threads = cv2.getNumThreads()
    for run, modes in enumerate([(False, True), (True, False)], 1):
        order = list(queries)
        random.Random(92 + run).shuffle(order)
        for formal in modes:
            cv2.setNumThreads(min(8, cv2.getNumberOfCPUs()) if formal else default_threads)
            cfg["verification"]["formal_gallery_cache"] = formal
            cache = _read_formal_features if formal else _read_cached_features
            cache.cache_clear()
            for q in order:
                path, key = q["relative_path"], q["query_id"]
                start = perf_counter()
                initial, feat = _search_with_features(path, index, model, cfg)
                ranked = verify_and_rerank(feat, initial, index, cfg)
                result, _, _ = retry_weak(path, index, model, cfg, ranked, feat)
                ms = (perf_counter() - start) * 1000
                items = result.candidates
                detail = [(c.image_id, c.matches, c.inliers, c.verification_status) for c in items]
                assert len(items) == 25 and detail == reference.setdefault(key, detail), key
                rows.append(dict(run=run, optimized=formal, query=key, threads=cv2.getNumThreads(),
                                 ms=round(ms, 2), hits5=sum(c.image_id in truth[key] for c in items[:5])))
            cache.cache_clear()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for formal in (False, True):
        group = [r for r in rows if r["optimized"] == formal]
        print(formal, len(group), mean(r["ms"] for r in group), sum(r["hits5"] for r in group))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
