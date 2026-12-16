from build import *
cv2.setNumThreads(8)
cfg['verification'].update(workers=4,mutual_nearest=False,min_inlier_ratio=0.4,reuse_gallery_features=True,formal_gallery_cache=True)
base=load_index(idx)
queries=read(root/'data/annotations/queries.csv')
labels=read(root/'data/annotations/qrels.csv')
assert len(queries)==36 and len(base.entries)==120
allids=[e.image_id for e in base.entries]
assert not {sha((root/e.relative_path).read_bytes()) for e in base.entries}&{sha((root/q['relative_path']).read_bytes()) for q in queries}
if not (out/'build.json').exists(): raise FileNotFoundError('先运行 build.py')
assert sha(voc.tobytes())==json.loads((out/'build.json').read_text())['vocabulary_sha256']
items=read(out/'manifest.csv')
counts=np.vstack([base.counts,np.load(out/'counts.npy')])
entries=base.entries+[GalleryEntry(r['image_id'],r['image_id'],'ok',int(r['features'])) for r in items]
ids=[e.image_id for e in entries]
assert len(set(ids))==5000 and counts.shape==(5000,256) and np.all(counts.sum(1)>0)
mapping={**base.metadata['feature_cache'],**{i:i[:-4]+'.npz' for i in ids[120:]}}
assert all((root/mapping[i]).is_file() for i in ids)
(out/'joint256'/'evaluation.json').write_text(json.dumps(dict(platform=platform.platform(),python=sys.version,cv=cv2.__version__,np=np.__version__,opencv_threads=cv2.getNumThreads(),config=cfg,source_hash={p.name:sha(p.read_bytes()) for p in (root/'src/image_retrieval').glob('*.py')}),indent=2))
dest=out/'joint256'
original=voc
original_counts=counts
new=np.load(dest/'vocabulary5000.npy')
newcounts=np.load(dest/'counts5000.npy')
assert new.shape==(256,128) and not np.array_equal(original,new)
assert newcounts.shape==counts.shape and np.array_equal(counts.sum(1),newcounts.sum(1))
assert all(sha((root/r['image_id']).read_bytes())==r['sha256'] for r in items)
print('all hashes verified',flush=True)
rows=[];summary=[];checks=[];ranks={}
n=5000
for trial,train_n in [(1,120),(1,5000),(2,5000),(2,120)]:
 voc,counts=(original,original_counts) if train_n==120 else (new,newcounts)
 start=now()
 index=GalleryIndex(voc,counts[:n],entries[:n],dict(base.metadata,feature_cache={x:mapping[x] for x in ids[:n]}))
 model=R.build_retrieval_model(index,cfg)
 prep=(now()-start)*1000
 if train_n==5000 and trial==1: R.save_retrieval_model(model,dest/'model')
 G._read_formal_features.cache_clear()
 for q in queries:
  qid=q['query_id'];truth={r['image_id'] for r in labels if r['query_id']==qid and r['relevant']=='1'}
  assert len(truth)==10 and truth<=set(allids)
  start=now()
  init,f=R._search_with_features(root/q['relative_path'],index,model,cfg)
  mid=now()
  rer=G.verify_and_rerank(f,init,index,cfg)
  end=now()
  assert len(rer.candidates)==20
  for c in rer.candidates:
   assert c.verification_status in ('verified','insufficient_inliers','insufficient_matches','model_failed'),c
   checks.append(dict(train=train_n,trial=trial,size=n,query=qid,id=c.image_id,initial=c.initial_rank,final=c.final_rank,inliers=c.inliers,status=c.verification_status,relevant=int(c.image_id in truth)))
  sim=np.clip(model.gallery_vectors@R._normalize(V.encode_counts(f.descriptors,voc)*model.idf),0,1)
  order=sorted(range(n),key=lambda i:(-sim[i],ids[i]))
  assert [ids[i] for i in order[:20]]==[c.image_id for c in init.candidates]
  for mode,res,stop in [('off',init,mid),('on',rer,end)]:
   ranking=[order[c.initial_rank-1] for c in res.candidates]+order[20:]
   ranks[f'{trial}_{train_n}_{mode}_{qid}']=np.asarray(ranking,dtype=np.uint16)
   pos=[i for i,j in enumerate(ranking,1) if ids[j] in truth]
   assert len(pos)==10
   rows.append(dict(train=train_n,trial=trial,size=n,mode=mode,query=qid,top1=int(pos[0]==1),hits5=sum(i<=5 for i in pos),hits20=sum(i<=20 for i in pos),ap=sum(j/i for j,i in enumerate(pos,1))/10,online_ms=(stop-start)*1000,rank_ms=init.timings_ms['rank_ms'],first=pos[0],food20=sum(i>=120 for i in order[:20]),food5=sum(i>=120 for i in ranking[:5])))
 for mode in ['off','on']:
  sub=[r for r in rows if r['train']==train_n and r['trial']==trial and r['mode']==mode]
  def total(key):return sum(r[key] for r in sub)
  summary.append(dict(train=train_n,trial=trial,size=n,mode=mode,top1=total('top1'),hits5=total('hits5'),precision5=total('hits5')/180,recall20=total('hits20')/360,mAP=total('ap')/36,online_ms=total('online_ms')/36,rank_ms=total('rank_ms')/36,model_prep_ms=prep,zero20=sum(r['hits20']==0 for r in sub),food20=total('food20'),food5=total('food5')))
  print(summary[-1],flush=True)
 write('joint256/summary.csv',summary);write('joint256/details.csv',rows);write('joint256/verification.csv',checks)
 np.savez_compressed(dest/'rankings.npz',**ranks)
