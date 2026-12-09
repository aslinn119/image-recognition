"""用三张真实图片验算评测指标。候选顺序手工指定，样例耗时不能用于评价 B 的检索。"""
import argparse
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from image_retrieval.config import load_config
from image_retrieval.contracts import Candidate, GalleryIndex, SearchResult
from image_retrieval.evaluate import evaluate
from image_retrieval.features import extract_features, save_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("query", "different", "same"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    cfg = load_config()
    initial = []
    cache = {}
    # A 的真实特征缓存和 C 的重排照常运行；只替代尚待交付的索引、检索入口。
    with TemporaryDirectory(dir=ROOT / "cache") as directory:
        temp = Path(directory)
        qrels = temp / "qrels.csv"
        with qrels.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["query_id", "image_id", "relevant"])
            for rank, path in enumerate((args.different, args.same), 1):
                features = extract_features(path, cfg)
                assert features.status == "ok"
                fp = temp / f"{rank}.npz"
                save_features(features, fp)
                cache[features.image_id] = fp.relative_to(ROOT).as_posix()
                initial.append(Candidate(features.image_id, features.relative_path, 1/rank, rank))
                writer.writerow(["book", features.image_id, int(rank == 2)])
        queries = temp / "queries.csv"
        with queries.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows([["query_id", "relative_path"], ["book", args.query.as_posix()]])
        index = GalleryIndex(np.empty((0, 128)), np.empty((0, 0)), [], {"feature_cache": cache})
        query = extract_features(args.query, cfg)
        with patch("image_retrieval.build_index.load_index", return_value=index), \
             patch("image_retrieval.retrieval.build_retrieval_model", return_value=None), \
             patch("image_retrieval.retrieval._search_with_features", return_value=(SearchResult(initial), query)):
            output = temp / "out"
            modes = evaluate(queries, qrels, temp, cfg, output)["modes"]
            assert modes["off"]["top1"] == 0 and modes["on"]["top1"] == 1
            assert modes["on"]["precision_at_5"] == modes["off"]["precision_at_5"] == 0.2
            print("Fixed two-candidate example: Top-1 0 -> 1, Precision@5 0.2 -> 0.2")
            for name in ("queries.csv", "rankings.csv", "summary.json", "config.json", "environment.json"):
                assert (output / name).stat().st_size > 0
            with patch("image_retrieval.retrieval._search_with_features", return_value=(SearchResult([]), query)):
                empty = evaluate(queries, qrels, temp, cfg, output)["modes"]
                assert empty["on"]["top1"] == empty["on"]["precision_at_5"] == 0
                qrels.write_text("query_id,image_id,relevant\nbook,unrelated,0\n", encoding="utf-8")
                negative = evaluate(queries, qrels, temp, cfg, output)["modes"]
                assert negative["on"]["no_target_count"] == 1 and negative["off"]["top1"] is None
                print("Empty results and explicit no-target query: passed")


if __name__ == "__main__":
    main()
