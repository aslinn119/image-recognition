from build import *
from zipfile import ZipFile,ZIP_DEFLATED
d=out/'joint256'
s=read(d/'summary.csv');assert len(s)==8
r=np.load(d/'rankings.npz');assert len(r.files)==288
g=[x['image_id'] for x in read(out/'gallery.csv')]
qrels=read(root/'data/annotations/qrels.csv')
qs=read(root/'data/annotations/queries.csv')
model=R.load_retrieval_model(d/'model')
counts=np.load(d/'counts5000.npy')
assert np.allclose(model.gallery_vectors,R._normalize(counts*model.idf))
result=[]
for n in [120,5000]:
 for mode in ['off','on']:
  a,b=[x for x in s if int(x['train'])==n and x['mode']==mode]
  metrics=[]
  for q in qs:
   k=q['query_id']
   first,second=[r[f'{t}_{n}_{mode}_{k}'] for t in [1,2]]
   assert np.array_equal(first,second) and np.array_equal(np.sort(first),np.arange(5000))
   true=[g.index(x['image_id']) for x in qrels if x['query_id']==k and x['relevant']=='1']
   hits=np.flatnonzero(np.isin(first,true))+1
   assert len(hits)==10
   metrics.append([hits[0]==1,np.sum(hits<=5),np.sum(hits<=20),np.mean(np.arange(1,11)/hits)])
  top,h5,h20,ap=np.sum(metrics,axis=0)
  assert np.allclose([top,h5,h20/360,ap/36],[float(a[x]) for x in ('top1','hits5','recall20','mAP')])
  result.append(dict(训练图数=n,检索图数=5000,方法='初排' if mode=='off' else '重排',首位命中=int(top),首位命中率=f'{top/36:.2%}',前五命中=int(h5),前五查准率=f'{h5/180:.2%}',前20召回率=f'{h20/360:.2%}',mAP=f'{ap/36:.2%}',两轮平均在线毫秒=round((float(a['online_ms'])+float(b['online_ms']))/2,2)))
write('joint256/词典对比.csv',result)
print(result)
