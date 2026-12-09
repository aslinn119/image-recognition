"""在项目根目录运行，输入为成员 C 的 52 张雕像照片和三份标注。"""
import csv
import json
import platform
import sys
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "src"))
from image_retrieval.baseline import baseline_search
from image_retrieval.config import load_config
from image_retrieval.contracts import GalleryIndex
from image_retrieval.features import extract_features, save_features
from image_retrieval.verification import verify_and_rerank, save_match_visualization

def read(name):
    with (root / "data/annotations" / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def write(name, rows):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

cfg = load_config()
cv2.setNumThreads(4)
cv2.setRNGSeed(42)
out = root / "results/C/sculpture_baseline"
out.mkdir(parents=True, exist_ok=True)
db = []
cache = {}
for g in read("gallery"):
    feat = extract_features(g["relative_path"], cfg)
    assert feat.status == "ok" and feat.image_id == g["image_id"]
    path = Path("cache/sculpture") / (Path(feat.relative_path).stem + ".npz")
    save_features(feat, path)
    cache[feat.image_id] = path.as_posix()
    db.append((feat.image_id, feat))
index = GalleryIndex(np.empty((0,128)), np.empty((0,0)), [], {"feature_cache":cache})
labels = {(r["query_id"], r["image_id"]): int(r["relevant"]) for r in read("qrels")}
rows, ranks = [], []
for q in read("queries"):
    qid = q["query_id"]
    t = perf_counter()
    initial, feat = baseline_search(q["relative_path"], db, cfg)
    base_ms = (perf_counter()-t)*1000
    assert len(initial.candidates) == 20 and feat.status == "ok"
    for n in (0, 5, 10, 20):
        result = initial
        elapsed = base_ms
        if n:
            t = perf_counter()
            result = verify_and_rerank(feat, replace(initial,candidates=initial.candidates[:n]), index, cfg)
            elapsed += (perf_counter()-t)*1000
            assert not any(c.verification_status.startswith("cache_") for c in result.candidates)
        hits = [labels[qid,c.image_id] for c in result.candidates[:5]]
        rows.append(dict(query=qid, n_verified=n, top1=hits[0], p5=sum(hits)/5, online_ms=elapsed))
        for i,c in enumerate(result.candidates,1):
            ranks.append(dict(query=qid,n_verified=n,rank=i,relevant=labels[qid,c.image_id],**asdict(c)))
    if qid == read("queries")[0]["query_id"]:
        match = dict(db)[result.candidates[0].image_id]
        save_match_visualization(feat, match, out/"example.jpg", cfg)
write("queries.csv",rows)
write("rankings.csv",ranks)
summary=[]
for n in (0,5,10,20):
    group=[r for r in rows if r["n_verified"]==n]
    summary.append(dict(n_verified=n,queries=len(group),top1=mean(r["top1"] for r in group),
        p5=mean(r["p5"] for r in group),mean_online_ms=mean(r["online_ms"] for r in group)))
write("summary.csv",summary)
(out/"run.json").write_text(json.dumps(dict(config=cfg, min_inlier_ratio=0.4, seed=42,
    python=sys.version, system=platform.platform(),processor=platform.processor(),
    cv2=cv2.__version__, numpy=np.__version__,opencv_threads=4),indent=2),encoding="utf-8")
print(summary)
