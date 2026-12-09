"""从联合快照根目录运行；需要上次的 40 张图库、特征缓存和本包的新查询。"""
import csv
import json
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
from image_retrieval.features import load_features
from image_retrieval.verification import verify_and_rerank

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

out = root / "results/C/holdout"
out.mkdir(parents=True, exist_ok=True)
cfg = load_config()
cfg["retrieval"]["candidate_count"] = 10
cv2.setNumThreads(4)
cv2.setRNGSeed(42)
gallery = read(root / "data/annotations/gallery.csv")
targets = {r["image_id"]: r["target_id"] for r in gallery}
paths = {r["image_id"]: "cache/sculpture/" + Path(r["relative_path"]).stem + ".npz" for r in gallery}
db = [(key, load_features(path)) for key, path in paths.items()]
index = GalleryIndex(np.empty((0,128)), np.empty((0,0)), [], {"feature_cache": paths})
rows, ranks = [], []
for i, q in enumerate(read(root / "data/holdout/manifest.csv")):
    t = perf_counter()
    initial, feat = baseline_search(q["path"], db, cfg)
    base_ms = 1000*(perf_counter()-t)
    assert len(initial.candidates)==10 and feat.status=="ok"
    signatures = {}
    modes = ["original", "mutual", "mutual_cache"]
    for mode in ["off"] + modes[i%3:] + modes[:i%3]:
        cfg["verification"].update(mutual_nearest=mode.startswith("mutual"),
                                   reuse_gallery_features=mode=="mutual_cache")
        result, verify_ms = initial, 0
        if mode!="off":
            t = perf_counter()
            result = verify_and_rerank(feat,initial,index,cfg)
            verify_ms = 1000*(perf_counter()-t)
            assert all(not c.verification_status.startswith("cache_") for c in result.candidates)
        hits = [int(targets[c.image_id]==q["target"]) for c in result.candidates]
        signatures[mode] = [asdict(c) for c in result.candidates]
        rows.append(dict(query=q["path"],mode=mode,top1=hits[0],p5=sum(hits[:5])/5,
                         verification_ms=verify_ms,online_ms=base_ms+verify_ms))
        for c,h in zip(result.candidates,hits):
            ranks.append(dict(query=q["path"],mode=mode,relevant=h,**asdict(c)))
    assert signatures["mutual"]==signatures["mutual_cache"]
summary = []
for mode in ("off","original","mutual","mutual_cache"):
    g = [r for r in rows if r["mode"]==mode]
    assert len(g)==12
    summary.append(dict(mode=mode,top1_hits=sum(r["top1"] for r in g),p5=mean(r["p5"] for r in g),
                        verification_ms=mean(r["verification_ms"] for r in g),
                        online_ms=mean(r["online_ms"] for r in g)))
for name,data in (("summary",summary),("queries",rows),("rankings",ranks)):
    with (out/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
print(json.dumps(summary))
