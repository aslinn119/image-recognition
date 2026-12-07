"""从仓库根目录运行 python results/C/check_book_pairs.py 查询图 异目标图 同目标图。"""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from image_retrieval.config import load_config
from image_retrieval.contracts import Candidate, GalleryIndex, SearchResult
from image_retrieval.features import extract_features, save_features
from image_retrieval.verification import save_match_visualization, verify_and_rerank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("query", "different", "same"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    config = load_config()
    query, different, same = [extract_features(path, config)
                              for path in (args.query, args.different, args.same)]
    assert all(f.status == "ok" for f in (query, different, same)), "请检查三张输入图"
    cache = {}
    candidates = []
    for rank, f in enumerate((different, same), 1):
        path = Path("cache/c-pair-demo") / f"{rank}.npz"
        save_features(f, path)
        cache[f.image_id] = path.as_posix()
        candidates.append(Candidate(f.image_id, f.relative_path, 1 / rank, rank))
    # 仅验证候选接口，此处不训练词典或模拟 B 的搜索耗时。
    index = GalleryIndex(np.empty((0, 128)), np.empty((0, 0)), [], {"feature_cache": cache})
    initial = SearchResult(candidates)
    result = verify_and_rerank(query, initial, index, config)
    for item in result.candidates:
        print(item.relative_path, item.initial_rank, "->", item.final_rank,
              item.verification_status, item.inliers, "/", item.matches)
    assert [item.image_id for item in result.candidates] == [same.image_id, different.image_id]
    assert [item.verified for item in result.candidates] == [True, False]
    for f, name in ((same, "same"), (different, "different")):
        save_match_visualization(query, f, f"results/C/raw/{name}.jpg", config)
    disabled = {**config, "verification": {**config["verification"], "enabled": False}}
    off = verify_and_rerank(query, initial, index, disabled)
    assert [c.final_rank for c in off.candidates] == [1, 2]
    assert [c.image_id for c in off.candidates] == [different.image_id, same.image_id]
    missing = verify_and_rerank(query, initial, replace(index, metadata={}), config)
    assert all(c.verification_status == "cache_missing" for c in missing.candidates)
    assert all(c.final_rank is None for c in initial.candidates)


if __name__ == "__main__":
    main()
