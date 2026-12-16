from build import *
from contextlib import redirect_stdout
import time
dest=out/'joint256'
cv2.setNumThreads(8)
base=load_index(idx)
ids=[x['image_id'] for x in read(out/'gallery.csv')]
assert len(set(ids))==5000 and ids[:120]==[e.image_id for e in base.entries]
paths={**base.metadata['feature_cache'],**{i:i[:-4]+'.npz' for i in ids[120:]}}
def load(i):
 f=F.load_features(root/paths[i])
 assert f.image_id==i and f.status=='ok' and len(f.descriptors)
 return f
print('pid',os.getpid(),flush=True)
t=now()
with ThreadPoolExecutor(6) as pool:fs=list(pool.map(load,ids))
sizes=np.array([len(f.descriptors) for f in fs])
assert np.array_equal(sizes,np.vstack([base.counts,np.load(out/'counts.npy')]).sum(1))
info=dict(samples=int(np.minimum(sizes,300).sum()),images=len(fs),total=int(sizes.sum()),cache_s=now()-t,config=cfg,opencv=cv2.__version__,numpy=np.__version__,threads=cv2.getNumThreads())
def save():
 (dest/'training.json').write_text(json.dumps(info,indent=2))
 print({k:v for k,v in info.items() if k!='config'},flush=True)
save()
for n in (5000,120):
 start=now()
 with open(dest/f'log{n}.txt','w',encoding='utf8',buffering=1) as file,redirect_stdout(file):
  v=V.train_vocabulary(fs[:n],cfg)
 info[f'train{n}_s']=now()-start
 np.save(dest/f'vocabulary{n}.npy',v)
 info[f'hash{n}']=sha(v.tobytes())
 save()
 if n==5000:
  start=now()
  cv2.setNumThreads(1)
  with ThreadPoolExecutor(8) as pool:c=np.stack(list(pool.map(lambda f:V.encode_counts(f.descriptors,v),fs)))
  cv2.setNumThreads(8)
  assert np.array_equal(c.sum(1),sizes)
  np.save(dest/'counts5000.npy',c)
  info['encode5000_s']=now()-start;save()
 else:print('baseline identical',np.array_equal(v,voc))
