import os,sys,hashlib,json,csv,random,platform
from pathlib import Path
from time import perf_counter as now
from concurrent.futures import ThreadPoolExecutor
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
root=Path(os.getenv('IMAGE_PROJECT',str(Path(__file__).resolve().parents[2]))).resolve()
sys.path.insert(0,str(root/'src'))
import cv2,numpy as np
from image_retrieval import features as F, vocabulary as V, retrieval as R, verification as G
from image_retrieval.contracts import GalleryEntry,GalleryIndex,SearchResult
from image_retrieval.config import load_config
from image_retrieval.build_index import load_index
out=root/'cache/scale5000_results'
(out/'joint256').mkdir(parents=True,exist_ok=True)
cache=root/'cache/scale_food500_v1'
cfg=load_config(root/'configs/experiments/k256.json')
idx=root/'cache/a_k256/index'
voc=np.load(idx/'vocabulary.npy')
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):
 with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(name,rows):
 with open(out/name,'w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def build():
 import pyarrow.parquet as pq
 cv2.setNumThreads(1)
 cache.mkdir(exist_ok=True,parents=True)
 data=Path(os.getenv('FOOD_DATA',str(root/'cache/Food500Cap/data')))
 items=[]
 for p in sorted(data.glob('test*.parquet')):
  i=0
  for batch in pq.ParquetFile(p).iter_batches(128,columns=['image','cat']):
   for r in batch.to_pylist():
    items.append((p.name,i,r['cat'],r['image']['bytes']));i+=1
 if len(items)!=4938: raise ValueError('请检查 FOOD_DATA，需 Food500Cap 测试集两份 parquet，共 4938 张')
 random.Random(42).shuffle(items)
 seen={sha((root/r['relative_path']).read_bytes()) for f in [idx/'gallery.csv',root/'data/annotations/queries.csv'] for r in read(f)}
 tasks=[]
 for name,i,cat,b in items:
  h=sha(b)
  if h in seen:continue
  seen.add(h)
  tasks.append((name,i,cat,b,h))
 print('input, unique:',len(items),len(tasks),flush=True)
 def one(task):
  name,i,cat,b,h=task
  jpg=cache/(h+'.jpg');npz=jpg.with_suffix('.npz')
  if not jpg.exists():jpg.write_bytes(b)
  t=now()
  f=F.extract_features(jpg,cfg)
  if f.status!='ok':return None
  c=V.encode_counts(f.descriptors,voc)
  F.save_features(f,npz)
  return dict(image_id=f.image_id,source=name,row0=i,category=cat,sha256=h,features=int(c.sum()),worker_ms=(now()-t)*1000),c
 rows=[];counts=[];start=now()
 with ThreadPoolExecutor(8) as pool:
  for res in pool.map(one,tasks[:4880]):
   if res:rows.append(res[0]);counts.append(res[1])
   if len(rows)%250==0:print(len(rows),round(now()-start,2),flush=True)
 for task in tasks[4880:]:
  if len(rows)==4880:break
  res=one(task)
  if res:rows.append(res[0]);counts.append(res[1])
 assert len(rows)==4880
 write('manifest.csv',rows);np.save(out/'counts.npy',counts)
 (out/'build.json').write_text(json.dumps(dict(input=len(items),unique=len(tasks),vocabulary_sha256=sha(voc.tobytes()),seconds=now()-start,threads=8,seed=42),indent=2))
if __name__=='__main__':build()
