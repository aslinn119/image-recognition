from build import *
cv2.setNumThreads(1)
entries=read(out/'gallery.csv')
gold=np.vstack([np.load(idx/'gallery_counts.npy'),np.load(out/'counts.npy')])
def extract(item):
 f=F.extract_features(root/item['image_id'],cfg)
 assert f.status=='ok'
 return V.encode_counts(f.descriptors,voc)
rows=[];old=0;elapsed=0;allc=[]
with ThreadPoolExecutor(8) as pool:
 for n in (120,500,1000,2000,5000):
  t=now()
  allc.extend(pool.map(extract,entries[old:n]))
  elapsed+=now()-t
  t=now()
  c=np.stack(allc)
  e=[GalleryEntry(r['image_id'],r['image_id'],'ok',int(v.sum())) for r,v in zip(entries,c)]
  model=R.build_retrieval_model(GalleryIndex(voc,c,e,dict(config=cfg)),cfg)
  prep=now()-t
  diff=int(np.any(c!=gold[:n],axis=1).sum())
  rows.append(dict(size=n,cumulative_extract_encode_s=elapsed,model_s=prep,offline_s=elapsed+prep,changed_rows=diff))
  write('offline.csv',rows);print(rows[-1],flush=True);old=n
