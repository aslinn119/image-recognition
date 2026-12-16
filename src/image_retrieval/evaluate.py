"""C负责公共评测；A与B分别提交自己的实验配置和结果。"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import argparse
import csv
import json
import platform
from importlib.metadata import packages_distributions, version
from statistics import mean
from time import perf_counter

from .metrics import average_precision, reranked_ids
from .config import PROJECT_ROOT, load_config, resolve_project_path


def _read_csv(path, fields):
    with (PROJECT_ROOT / path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not set(fields).issubset(reader.fieldnames or []):
            raise ValueError(f"{path} 需要列 {fields}")
        return list(reader)


def _annotations(query_manifest, relevance_file):
    queries = _read_csv(query_manifest, ["query_id", "relative_path"])
    labels = {q["query_id"]: {} for q in queries}
    if not queries or "" in labels or len(labels) != len(queries):
        raise ValueError("查询清单须包含唯一且非空的 query_id")
    for row in _read_csv(relevance_file, ["query_id", "image_id", "relevant"]):
        qid, image, value = row["query_id"], row["image_id"], row["relevant"]
        if qid not in labels or not image or value not in ("0", "1"):
            raise ValueError(f"无效相关性标注 {row}")
        if image in labels[qid] and labels[qid][image] != int(value):
            raise ValueError(f"同一图对存在冲突标注 {qid}, {image}")
        labels[qid][image] = int(value)
    if any(not values for values in labels.values()):
        raise ValueError("每个查询须有标注，无相关目标的查询请显式填写负例")
    return queries, labels


def _write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(query_manifest: str | Path, relevance_file: str | Path,
             index_dir: str | Path, config: dict[str, Any],
             output_dir: str | Path) -> dict[str, Any]:
    """输出逐查询CSV、汇总指标、配置、环境和失败记录。"""
    from .build_index import load_index
    from .retrieval import load_retrieval_model, _search_with_features, build_retrieval_model
    from .verification import verify_and_rerank

    queries, labels = _annotations(query_manifest, relevance_file)
    index_path = PROJECT_ROOT / index_dir
    start = perf_counter()
    index = load_index(index_path)
    model_dir = index_path.parent / "retrieval"
    if "model" in config["paths"]:
        model_dir = PROJECT_ROOT / config["paths"]["model"]
    elif not (model_dir / "retrieval.npz").is_file() and (index_path / "retrieval.npz").is_file():
        model_dir = index_path
    if (model_dir / "retrieval.npz").is_file() or "model" in config["paths"]:
        model = load_retrieval_model(model_dir)
    else:
        model = build_retrieval_model(index, config)
    load_ms = (perf_counter() - start) * 1000
    rows = []
    rankings = []
    full_rows = []
    on = {**config, "verification": {**config["verification"], "enabled": True}}
    off = {**config, "verification": {**config["verification"], "enabled": False}}
    for query in queries:
        qid = query["query_id"]
        path = resolve_project_path(query["relative_path"])
        relevant = {key for key, value in labels[qid].items() if value}
        start = perf_counter()
        full_ids = []
        initial, features = _search_with_features(path, index, model, off, full_ids=full_ids)
        search_ms = initial.timings_ms.get("total_ms", 0.0)
        start = perf_counter()
        if features is None or features.status == "read_error":
            raise ValueError(f"查询图片无法读取，请修正后重跑：{qid} {path}")
        verified = verify_and_rerank(features, initial, index, on)
        extra_ms = (perf_counter() - start) * 1000
        for mode, result, elapsed in (("off", initial, search_ms),
                                      ("on", verified, search_ms + extra_ms)):
            ids = [c.image_id for c in result.candidates]
            if len(ids) != len(set(ids)):
                raise ValueError(f"候选包含重复 image_id：{qid}")
            order = reranked_ids(full_ids, ids)
            ap = average_precision(order, relevant)
            full_rows.append(dict(query_id=qid, mode=mode, image_ids=json.dumps(order, ensure_ascii=False)))
            rows.append(dict(ap=ap, query_id=qid, mode=mode, positive=bool(relevant),
                             returned=len(ids), top1=int(bool(ids) and ids[0] in relevant) if relevant else None,
                             precision_at_5=len(relevant.intersection(ids[:5])) / 5 if relevant else None,
                             online_ms=elapsed, query_status=features.status, message=result.message))
            for rank, c in enumerate(result.candidates, 1):
                rankings.append(dict(query_id=qid, mode=mode, rank=rank, image_id=c.image_id,
                                     initial_rank=c.initial_rank, initial_score=c.initial_score,
                                     relevant=int(c.image_id in relevant), status=c.verification_status,
                                     matches=c.matches, inliers=c.inliers, inlier_ratio=c.inlier_ratio))

    out = PROJECT_ROOT / output_dir
    out.mkdir(parents=True, exist_ok=True)
    summary = {"load_ms": load_ms, "query_count": len(queries), "modes": {}}
    for mode in ("off", "on"):
        group = [row for row in rows if row["mode"] == mode]
        positives = [row for row in group if row["positive"]]
        summary["modes"][mode] = dict(positive_count=len(positives),
            no_target_count=len(group) - len(positives),
            mAP=mean(r["ap"] for r in positives) if positives else None,
            top1=mean(r["top1"] for r in positives) if positives else None,
            precision_at_5=mean(r["precision_at_5"] for r in positives) if positives else None,
            mean_online_ms=mean(r["online_ms"] for r in group))
    _write_rows(out / "queries.csv", rows)
    _write_rows(out / "full_rankings.csv", full_rows)
    rank_file = out / "rankings.csv"
    if rankings:
        _write_rows(rank_file, rankings)
    else:
        rank_file.write_text("query_id,mode,rank,image_id,initial_rank,initial_score,relevant,status,matches,inliers,inlier_ratio\n", encoding="utf-8-sig")
    packages = packages_distributions()
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "processor": platform.processor(), "machine": platform.machine(),
           "packages": {p: version(p) for module in ("cv2", "numpy") for p in packages.get(module, [])}}
    for name, data in (("summary", summary), ("config", config), ("environment", env)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="在同一初排上对比几何重排开关")
    for argument in ("queries", "qrels", "index_dir", "output_dir"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.queries, args.qrels, args.index_dir,
                              load_config(args.config), args.output_dir), indent=2))
