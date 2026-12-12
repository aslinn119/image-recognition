"""Run from the repository root after building the gallery and loading it in the app."""
from pathlib import Path
import csv
import sys

root = Path.cwd()
sys.path.insert(0, str(root / "src"))
from image_retrieval.config import load_config
from image_retrieval.build_index import load_index
from image_retrieval.retrieval import _search_with_features, load_retrieval_model
from image_retrieval.verification import verify_and_rerank


out = Path(sys.argv[1])
out.mkdir(exist_ok=True,parents=True)
def read(name):
    with (root/"data/annotations"/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
def save(name,rows):
    with (out/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
cfg=load_config()
idx=load_index(root/"cache/index")
model=load_retrieval_model(root/"cache/retrieval")
queries=read("queries.csv")
positive={(r["query_id"],r["image_id"]) for r in read("qrels.csv") if r["relevant"]=="1"}
import cv2

from tempfile import TemporaryDirectory
from dataclasses import replace
from image_retrieval.retrieval import build_retrieval_model
from image_retrieval.features import read_image
cfg["verification"].update(enabled=True, mutual_nearest=True, reuse_gallery_features=True,workers=4)
cfg["retrieval"]["candidate_count"]=20
from image_retrieval.robust import retry_weak
cfg["verification"].update(retry_weak=True,notice_min_inliers=12)
rows=[]
def variants(im):
    yield "original",im
    yield "rotate90",cv2.rotate(im,cv2.ROTATE_90_CLOCKWISE)
    mask=im.copy()
    mask[:,:round(im.shape[1]*.35)]=0
    yield "cover35",mask
    yield "dark30",cv2.convertScaleAbs(im,alpha=.30)
    yield "blur",cv2.GaussianBlur(im,(0,0),max(im.shape[:2])*3/1024)
with TemporaryDirectory(dir=root/"cache") as folder:
    for q in queries:
        key=q["query_id"]
        keep=[i for i,e in enumerate(idx.entries) if (key,e.image_id) not in positive]
        if not 0 < len(keep) < len(idx.entries):
            raise ValueError(f"请检查 {key} 的相关标注与图库索引")
        reduced=replace(idx,entries=[idx.entries[i] for i in keep],counts=idx.counts[keep])
        other=build_retrieval_model(reduced,cfg)
        for mode,im in variants(read_image(root/q["relative_path"])):
            path=Path(folder)/"input.png"
            if mode=="original": path=root/q["relative_path"]
            else: path.write_bytes(cv2.imencode(".png",im)[1].tobytes())
            for absent,index,weights in [(False,idx,model),(True,reduced,other)]:
                initial,feat=_search_with_features(path,index,weights,cfg)
                base=verify_and_rerank(feat,initial,index,cfg) if initial.candidates else initial
                result,_,action=retry_weak(path,index,weights,cfg,base,feat)
                items=result.candidates
                assert all(not c.verification_status.startswith("cache") for c in items)
                best=items[0] if items else None
                first = base.candidates[0] if base.candidates else None
                rows.append(dict(
                    action=action,
                    before=int(bool(first and first.verified and (key, first.image_id) in positive)),
                    query=key, mode=mode, absent=absent,
                    accepted=sum(c.verified for c in items),
                    correct=int(bool(best and best.verified and (key, best.image_id) in positive)),
                    top=best.image_id if best else "",
                    inliers=best.inliers if best else 0,
                    hits5=sum((key, c.image_id) in positive for c in items[:5]),
                    wrong_verified=sum(c.verified and (key, c.image_id) not in positive for c in items),
                ))
        save("stress.csv",rows)
for mode in dict.fromkeys(r["mode"] for r in rows):
    for absent in [False,True]:
        g=[r for r in rows if r["mode"]==mode and r["absent"]==absent]
        print(mode,absent,sum(r["correct"] for r in g),sum(r["accepted"]>0 for r in g),sum(r["hits5"] for r in g),sum(r["wrong_verified"] for r in g))
