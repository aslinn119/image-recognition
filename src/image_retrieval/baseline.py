"""B负责：直接 SIFT 特征匹配 Baseline 与词袋 TF-IDF 初排对比实验。"""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from .build_index import load_index
from .config import PROJECT_ROOT, load_config, resolve_project_path
from .contracts import Candidate, FeatureSet, SearchResult
from .features import extract_features, load_features, save_features
from .retrieval import _check_model, build_retrieval_model, load_retrieval_model, search as bow_search

PER_QUERY_FIELDS = [
    "query_id",
    "query_path",
    "query_type",
    "status",
    "num_relevant",
    "returned_count",
    "precision_at_5",
    "top1_hit",
    "top1_score",
    "top5_ids",
    "feature_ms",
    "search_ms",
    "total_ms",
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_qrels(path: Path) -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}
    for row in _read_csv(path):
        if row.get("relevant", "").strip() == "1":
            qid = row["query_id"].strip()
            qrels.setdefault(qid, set()).add(row["image_id"].strip())
    return qrels


def _feat_cache_path(cache_dir: Path, rel_path: str) -> Path:
    digest = sha256(rel_path.encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"{digest}.npz"


def _same_feature_cfg(cached: dict[str, Any], cfg: dict[str, Any]) -> bool:
    fcfg = cfg["features"]
    return all(cached.get(k) == fcfg.get(k) for k in ("method", "max_image_side", "max_features"))


def _get_features(rel_path: str, cfg: dict[str, Any], cache_dir: Path, use_cache: bool) -> FeatureSet:
    cache_path = _feat_cache_path(cache_dir, rel_path)
    if use_cache and cache_path.is_file():
        try:
            feat = load_features(cache_path)
            if feat.relative_path == rel_path and _same_feature_cfg(feat.extraction_config, cfg):
                return feat
        except (OSError, ValueError):
            pass

    feat = extract_features(rel_path, cfg)
    if use_cache:
        save_features(feat, cache_path)
    return feat


def _load_gallery_features(
    gallery_rows: list[dict[str, str]],
    cfg: dict[str, Any],
    cache_dir: Path,
    use_cache: bool,
) -> tuple[list[tuple[str, FeatureSet]], list[dict[str, str]], float]:
    start = perf_counter()
    db_feats: list[tuple[str, FeatureSet]] = []
    bad_rows: list[dict[str, str]] = []
    for row in gallery_rows:
        image_id = row["image_id"].strip()
        rel_path = row["relative_path"].strip()
        feat = _get_features(rel_path, cfg, cache_dir, use_cache)
        if feat.status == "ok":
            db_feats.append((image_id, feat))
        else:
            bad_rows.append({"image_id": image_id, "relative_path": rel_path, "status": feat.status, "message": feat.message})
    prep_ms = (perf_counter() - start) * 1000
    return db_feats, bad_rows, prep_ms


def baseline_search(
    query_path: str | Path,
    db_feats: list[tuple[str, FeatureSet]],
    cfg: dict[str, Any],
    ratio: float | None = None,
) -> tuple[SearchResult, FeatureSet | None]:
    """不使用词袋，直接对 SIFT 描述子做 BFMatcher + Lowe's ratio test 排序。"""
    if not db_feats:
        return SearchResult([], message="图库没有可用特征"), None

    q_path = (PROJECT_ROOT / query_path).resolve()
    if not q_path.is_relative_to(PROJECT_ROOT) or not q_path.is_file():
        return SearchResult([], message="查询图片不存在或路径不在项目目录内"), None

    t0 = perf_counter()
    q_feat = extract_features(q_path, cfg)
    t1 = perf_counter()
    times = {"feature_ms": (t1 - t0) * 1000}
    if q_feat.status != "ok" or len(q_feat.descriptors) == 0:
        msg = "查询图片无法读取" if q_feat.status == "read_error" else "查询图片没有可用特征"
        times["total_ms"] = times["feature_ms"]
        return SearchResult([], times, msg), q_feat

    ratio_thr = float(cfg["verification"]["ratio_threshold"] if ratio is None else ratio)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    q_size = q_path.stat().st_size
    q_bytes: bytes | None = None
    scored: list[tuple[float, str, str]] = []

    for entry_id, db_feat in db_feats:
        db_path = resolve_project_path(db_feat.relative_path)
        if entry_id == q_feat.image_id or db_feat.image_id == q_feat.image_id or db_path == q_path:
            continue
        # 与 retrieval.py 一致：排除字节完全相同的图库原图。
        if db_path.is_file() and db_path.stat().st_size == q_size:
            if q_bytes is None:
                q_bytes = q_path.read_bytes()
            if db_path.read_bytes() == q_bytes:
                continue
        if len(db_feat.descriptors) < 2:
            continue

        pairs = bf.knnMatch(q_feat.descriptors, db_feat.descriptors, k=2)
        good = sum(1 for p in pairs if len(p) == 2 and p[0].distance < ratio_thr * p[1].distance)
        if good > 0:
            scored.append((float(good), entry_id, db_feat.relative_path))

    # 分数降序，并列按 image_id 字典序打破。
    scored.sort(key=lambda item: (-item[0], item[1]))
    top_n = int(cfg["retrieval"]["candidate_count"])
    cands = [
        Candidate(image_id=eid, relative_path=rel, initial_score=score, initial_rank=i + 1, final_rank=i + 1)
        for i, (score, eid, rel) in enumerate(scored[:top_n])
    ]
    t2 = perf_counter()
    times["match_ms"] = (t2 - t1) * 1000
    times["total_ms"] = (t2 - t0) * 1000
    msg = "" if cands else "没有可返回的候选图片"
    return SearchResult(cands, times, msg), q_feat


def _eval_queries(
    method: str,
    query_rows: list[dict[str, str]],
    qrels: dict[str, set[str]],
    prep_ms: float,
    search_fn,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    per_query: list[dict[str, Any]] = []
    pos_p5: list[float] = []
    pos_top1: list[float] = []
    pos_top1_scores: list[float] = []
    neg_top1_scores: list[float] = []
    neg_with_res = 0
    neg_total = 0
    bad_count = 0
    feat_ms_list: list[float] = []
    search_ms_list: list[float] = []
    total_ms_list: list[float] = []

    for row in query_rows:
        qid = row["query_id"].strip()
        q_rel = row["relative_path"].strip()
        rel_ids = qrels.get(qid, set())
        q_type = "positive" if rel_ids else "distractor"

        res: SearchResult = search_fn(q_rel)
        cands = res.candidates
        top5 = cands[:5]
        top1_score = cands[0].initial_score if cands else 0.0
        is_bad = res.message == "查询图片无法读取"

        t = res.timings_ms
        f_ms = float(t.get("feature_ms", 0.0))
        s_ms = float(t.get("match_ms", t.get("encode_ms", 0.0) + t.get("rank_ms", 0.0)))
        tot_ms = float(t.get("total_ms", f_ms + s_ms))

        if is_bad:
            bad_count += 1
            p5 = ""
            top1_hit = ""
            status = "read_error"
        else:
            feat_ms_list.append(f_ms)
            search_ms_list.append(s_ms)
            total_ms_list.append(tot_ms)
            status = "ok" if cands else ("no_features" if "没有可用特征" in res.message else "empty")

            if q_type == "positive":
                hits5 = sum(1 for c in top5 if c.image_id in rel_ids)
                # INTERFACES.md 口径：Precision@5 分母固定为 5，正查询无结果计为未命中。
                p5 = hits5 / 5.0
                top1_hit = 1.0 if (cands and cands[0].image_id in rel_ids) else 0.0
                pos_p5.append(p5)
                pos_top1.append(top1_hit)
                if cands:
                    pos_top1_scores.append(top1_score)
            else:
                neg_total += 1
                p5 = ""
                top1_hit = ""
                if cands:
                    neg_with_res += 1
                    neg_top1_scores.append(top1_score)

        per_query.append({
            "query_id": qid,
            "query_path": q_rel,
            "query_type": q_type,
            "status": status,
            "num_relevant": len(rel_ids),
            "returned_count": len(cands),
            "precision_at_5": f"{p5:.4f}" if isinstance(p5, float) else "",
            "top1_hit": int(top1_hit) if isinstance(top1_hit, float) else "",
            "top1_score": f"{top1_score:.4f}",
            "top5_ids": "|".join(c.image_id for c in top5),
            "feature_ms": f"{f_ms:.3f}",
            "search_ms": f"{s_ms:.3f}",
            "total_ms": f"{tot_ms:.3f}",
        })

    def _mean(vals: list[float]) -> float:
        return sum(vals) / len(vals) if vals else 0.0

    summary = {
        "method": method,
        "num_pos_queries": len(pos_p5),
        "num_distractor_queries": neg_total,
        "num_bad_queries": bad_count,
        "precision_at_5": f"{_mean(pos_p5):.4f}",
        "top1_accuracy": f"{_mean(pos_top1):.4f}",
        "avg_total_ms": f"{_mean(total_ms_list):.3f}",
        "avg_feature_ms": f"{_mean(feat_ms_list):.3f}",
        "avg_search_ms": f"{_mean(search_ms_list):.3f}",
        "gallery_prep_ms": f"{prep_ms:.3f}",
        "distractor_with_results": neg_with_res,
        "distractor_avg_top1_score": f"{_mean(neg_top1_scores):.4f}",
        "pos_avg_top1_score": f"{_mean(pos_top1_scores):.4f}",
    }
    return summary, per_query


def _try_load_bow(cache_root: Path, cfg: dict[str, Any]):
    index_dir = cache_root / "index"
    model_dir = cache_root / "retrieval"
    t0 = perf_counter()
    try:
        index = load_index(index_dir)
    except (NotImplementedError, FileNotFoundError, OSError, ValueError):
        return None

    model = None
    if (model_dir / "retrieval.npz").is_file():
        try:
            loaded = load_retrieval_model(model_dir)
            _check_model(index, loaded)
            model = loaded
        except (OSError, ValueError, KeyError):
            model = None
    if model is None:
        model = build_retrieval_model(index, cfg)
    return index, model, (perf_counter() - t0) * 1000


def run_baseline(
    cfg: dict[str, Any],
    gallery_csv: Path,
    queries_csv: Path,
    qrels_csv: Path,
    output_dir: Path,
    ratio: float | None = None,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    for p in (gallery_csv, queries_csv, qrels_csv):
        if not p.is_file():
            raise FileNotFoundError(f"缺少输入标注文件：{p}")

    gallery_rows = _read_csv(gallery_csv)
    query_rows = _read_csv(queries_csv)
    qrels = _load_qrels(qrels_csv)

    cache_root = resolve_project_path(cfg["paths"]["cache"])
    feat_cache = cache_root / "features"
    db_feats, bad_gallery, prep_ms = _load_gallery_features(gallery_rows, cfg, feat_cache, use_cache)
    if bad_gallery:
        print(f"[警告] 图库存在 {len(bad_gallery)} 张异常或无特征图片，未参与检索。")

    summaries: list[dict[str, Any]] = []
    raw_dir = output_dir / "raw"

    base_summary, base_rows = _eval_queries(
        "baseline_bf_sift",
        query_rows,
        qrels,
        prep_ms,
        lambda q_rel: baseline_search(q_rel, db_feats, cfg, ratio=ratio)[0],
    )
    summaries.append(base_summary)
    _write_csv(raw_dir / "baseline_per_query.csv", PER_QUERY_FIELDS, base_rows)

    bow = _try_load_bow(cache_root, cfg)
    if bow is None:
        print("提示：cache/ 下尚未生成词袋索引（GalleryIndex），本次仅输出 Baseline 评测结果。")
    else:
        index, model, bow_load_ms = bow
        bow_summary, bow_rows = _eval_queries(
            "bow_tfidf",
            query_rows,
            qrels,
            bow_load_ms,
            lambda q_rel: bow_search(q_rel, index, model, cfg),
        )
        summaries.append(bow_summary)
        _write_csv(raw_dir / "bow_per_query.csv", PER_QUERY_FIELDS, bow_rows)

    _write_csv(output_dir / "comparison_summary.csv", list(summaries[0].keys()), summaries)

    meta = {
        "config": cfg,
        "ratio_threshold": float(cfg["verification"]["ratio_threshold"] if ratio is None else ratio),
        "use_cache": use_cache,
        "gallery_csv": gallery_csv.as_posix(),
        "queries_csv": queries_csv.as_posix(),
        "qrels_csv": qrels_csv.as_posix(),
        "gallery_total": len(gallery_rows),
        "gallery_valid": len(db_feats),
        "bad_gallery": bad_gallery,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "summaries": summaries,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)

    for s in summaries:
        print(
            f"[{s['method']}] 正查询={s['num_pos_queries']} | P@5={s['precision_at_5']} | "
            f"Top-1={s['top1_accuracy']} | 平均总耗时={s['avg_total_ms']} ms | "
            f"干扰查询={s['num_distractor_queries']} (返回候选={s['distractor_with_results']}, "
            f"平均Top1分={s['distractor_avg_top1_score']})"
        )
        if int(s["num_bad_queries"]) > 0:
            print(f"[警告] [{s['method']}] 存在 {s['num_bad_queries']} 张无法读取的查询坏图，请修复后重跑。")
    return summaries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行直接 SIFT 匹配 Baseline 及与词袋 TF-IDF 的对比实验")
    parser.add_argument("--config", type=Path, default=None, help="配置文件路径")
    parser.add_argument("--gallery", type=Path, default=None, help="图库清单 CSV")
    parser.add_argument("--queries", type=Path, default=None, help="查询清单 CSV")
    parser.add_argument("--qrels", type=Path, default=None, help="相关性标注 CSV")
    parser.add_argument("--output", type=Path, default=None, help="实验输出目录")
    parser.add_argument("--ratio", type=float, default=None, help="Lowe ratio test 阈值")
    parser.add_argument("--no-cache", action="store_true", help="禁用图库特征缓存，重新提取")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    ann_dir = resolve_project_path(cfg["paths"]["annotations"])
    out_dir = args.output or (resolve_project_path(cfg["paths"]["results"]) / "B")
    gallery_csv = args.gallery or (ann_dir / "gallery.csv")
    queries_csv = args.queries or (ann_dir / "queries.csv")
    qrels_csv = args.qrels or (ann_dir / "qrels.csv")

    try:
        run_baseline(cfg, gallery_csv, queries_csv, qrels_csv, out_dir, ratio=args.ratio, use_cache=not args.no_cache)
    except FileNotFoundError as exc:
        print(f"运行失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
