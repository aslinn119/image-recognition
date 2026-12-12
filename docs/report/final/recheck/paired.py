from image_retrieval.baseline import baseline_search
from image_retrieval.config import load_config
from image_retrieval.features import load_features
from image_retrieval.retrieval import load_retrieval_model,_search_with_features
from image_retrieval.build_index import load_index
from image_retrieval.verification import verify_and_rerank,_read_formal_features
from time import perf_counter
from pathlib import Path
import csv,cv2,platform,numpy,statistics
cv2.setNumThreads(8)
cfg=load_config()
cfg["verification"].update(workers=4,reuse_gallery_features=True,formal_gallery_cache=True)
idx=load_index(Path("cache/index"))
model=load_retrieval_model(Path("cache/retrieval"))
db=[(e.image_id,load_features(idx.metadata["feature_cache"][e.image_id])) for e in idx.entries]
def read(f):
 with open("data/annotations/"+f+".csv",encoding="utf-8-sig") as h:return list(csv.DictReader(h))
q=read("queries")
truth={(r["query_id"],r["image_id"]) for r in read("qrels") if r["relevant"]=="1"}
rows=[]
print(platform.processor(),platform.platform(),platform.python_version(),cv2.__version__,numpy.__version__,flush=True)
for run in [1,2]:
 for method in (["direct","bow","rerank"] if run==1 else ["rerank","bow","direct"]):
  _read_formal_features.cache_clear()
  for x in q:
   path=x["relative_path"]
   start=perf_counter()
   if method=="direct":res,_=baseline_search(path,db,cfg)
   else:
    res,feat=_search_with_features(path,idx,model,cfg)
    if method=="rerank":res=verify_and_rerank(feat,res,idx,cfg)
   ms=1000*(perf_counter()-start)
   ids=[c.image_id for c in res.candidates[:5]]
   hits=[int((x["query_id"],i) in truth) for i in ids]
   rows.append(dict(run=run,method=method,query=x["query_id"],ms=ms,top1=hits[0],hits5=sum(hits),images="|".join(ids)))
  print(run,method,statistics.mean(r["ms"] for r in rows[-36:]),sum(r["top1"] for r in rows[-36:]),sum(r["hits5"] for r in rows[-36:]),flush=True)
  with open("paired.csv","w",newline="",encoding="utf-8-sig") as h:
   w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
