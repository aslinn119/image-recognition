"""用书封作为图库中不存在的目标，观察错误通过几何验证的候选数。"""
import csv
import sys
from pathlib import Path
import cv2
import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "src"))
from image_retrieval.baseline import baseline_search
from image_retrieval.config import load_config
from image_retrieval.contracts import GalleryIndex
from image_retrieval.features import load_features
from image_retrieval.verification import verify_and_rerank

cfg = load_config()
cfg["retrieval"]["candidate_count"] = 10
cv2.setNumThreads(4)
cv2.setRNGSeed(42)
with (root/"data/annotations/gallery.csv").open(encoding="utf-8-sig") as f:
    paths = {g["image_id"]: "cache/sculpture/"+Path(g["relative_path"]).stem+".npz"
             for g in csv.DictReader(f)}
index = GalleryIndex(np.empty((0,128)), np.empty((0,0)), [], {"feature_cache":paths})
db = [(key,load_features(p)) for key,p in paths.items()]
rows=[]
for query in sys.argv[1:]:
    initial,feat = baseline_search(query,db,cfg)
    assert feat.status=="ok" and len(initial.candidates)==10
    for mutual in (False,True):
        cfg["verification"]["mutual_nearest"]=mutual
        result=verify_and_rerank(feat,initial,index,cfg)
        assert not any(c.verification_status.startswith("cache_") for c in result.candidates)
        rows.append(dict(query=query,mutual=mutual,returned=len(result.candidates),
                         falsely_verified=sum(c.verified for c in result.candidates)))
with (root/"results/C/holdout/negative.csv").open("w",newline="",encoding="utf-8-sig") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
print(rows)
